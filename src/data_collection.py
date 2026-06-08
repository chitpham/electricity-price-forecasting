""" For forecasting electricity price in UK market, data required: 

A. Market data: 
    1. Price - Halfhourly, BMRS (https://bmrs.elexon.co.uk/api-documentation/endpoint/balancing/pricing/market-index)
    2. Actual load - Halfhourly, BMRS (https://bmrs.elexon.co.uk/api-documentation/endpoint/demand/actual/total)
    3. Generation data:  (https://bmrs.elexon.co.uk/api-documentation/endpoint/generation/actual/per-type)
    - wind, solar, gas 

B. Weather data: 
    1. wind speed
    2. solar radiation
    3. temperature
    #for location to extract weather data, we choose: 
    London for demand driver, solar 
    Edinburge, Humberside for wind

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from datetime import datetime
from dateutil.relativedelta import relativedelta
import os
from pathlib import Path


# DEFINE PATH
ROOT_DIR      = Path(os.getcwd())
RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# DATA PERIOD
start_date = datetime(2023, 1, 1)
end_date = datetime(2025, 12, 31)

# DEF FUNCTION TO FETCH BMRS DATA
def fetch_json(url):
    response = requests.get(url,timeout=60)
    response.raise_for_status()
    return response.json()

def week_range(start,end):
    #as BMRS allow for max 7days per request
    current = start
    while current < end:
        next_week = current + relativedelta(days = 5)
        yield current,min(end,next_week)
        current = next_week

DATASETS = {"price": {"unit": "GBP/MWh",
                  "base_url": "https://data.elexon.co.uk/bmrs/api/v1/balancing/pricing/market-index",
                  "tail_url": "&settlementPeriodFrom=1&settlementPeriodTo=48&dataProviders=APXMIDP&format=json"},
        "load": {"unit":"MW",
                 "base_url": "https://data.elexon.co.uk/bmrs/api/v1/demand/actual/total",
                 "tail_url": "&settlementPeriodFrom=1&settlementPeriodTo=48&format=json"},
        "production": {"unit": "MWh",
                       "base_url": "https://data.elexon.co.uk/bmrs/api/v1/generation/actual/per-type",
                       "tail_url": "&settlementPeriodFrom=1&settlementPeriodTo=48&format=json"},
        }

def parse_production(df: pd.DataFrame) -> pd.DataFrame:
    import ast
    rows = []
    for _, row in df.iterrows():
        # Parse string representation of list if needed
        data = row["data"]
        if isinstance(data, str):
            data = ast.literal_eval(data)

        record = {
            "startTime":        row["startTime"],
            "settlementPeriod": row["settlementPeriod"],
        }
        for item in data:
            psr = item["psrType"]
            qty = item["quantity"]
            if psr == "Wind Offshore":
                record["wind_offshore"] = qty
            elif psr == "Wind Onshore":
                record["wind_onshore"] = qty
            elif psr == "Solar":
                record["solar"] = qty
            elif psr == "Fossil Gas":
                record["gas"] = qty

        rows.append(record)

    result = pd.DataFrame(rows)
    # Combine offshore + onshore into single wind column
    result["wind"] = result["wind_offshore"].fillna(0) + result["wind_onshore"].fillna(0)
    result = result.drop(columns=["wind_offshore", "wind_onshore"])
    return result

def fetch_bmrs(name: str, config: dict) -> pd.DataFrame: 
    base_url = config['base_url']
    tail_url = config['tail_url']
    
    def generate_url(start_date,end_date):
        return(
            f'{base_url}' 
            f"?from={start.strftime('%Y-%m-%d')}"
            f"&to={end.strftime('%Y-%m-%d')}"
            f"{tail_url}"
        )
    records = []
    for start,end in week_range(start_date,end_date):
        url = generate_url(start,end)
        try: 
            fetch = fetch_json(url)
            data=pd.DataFrame(fetch['data'])
            records.append(data)
        except Exception as e:
                print(f"❌ Failed: {start.date()} – {e}")
    df = pd.concat(records, ignore_index=True)
    if name == "production":
        df = parse_production(df)
    
    return df.sort_values('startTime')

# DEFINE FUNCTION TO FETCH DATA API OOPEN METEO

WEATHER_LOCATIONS = {
    "london": {
        "lat": 51.51, "lon": -0.13,
        "variables": "temperature_2m,shortwave_radiation",
        "columns":   ["temperature_london", "solar_radiation_london"],
    },
    "edinburgh": {
        "lat": 55.95, "lon": -3.19,
        "variables": "wind_speed_10m",
        "columns":   ["wind_speed_edin"],
    },
    "humberside": {
        "lat": 53.74, "lon": -0.33,
        "variables": "wind_speed_10m",
        "columns":   ["wind_speed_humber"],
    },
}


def fetch_weather_location(name: str, config: dict) -> pd.DataFrame:
    """Fetch hourly ERA5 weather for a single location from Open-Meteo"""
    print(f"\n[Open-Meteo] Fetching '{name}' "
          f"({config['lat']}N, {config['lon']}E) -- {config['variables']}")
 
    url    = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":   config["lat"],
        "longitude":  config["lon"],
        "start_date": "2020-01-01",
        "end_date":   "2025-12-31",
        "hourly":     config["variables"],
        "timezone":   "UTC",
    }
 
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
 
    # Map API variable names to descriptive column names
    api_vars = config["variables"].split(",")
    col_map  = dict(zip(api_vars, config["columns"]))
 
    data = {"timestamp": pd.to_datetime(hourly["time"], utc=True)}
    for var in api_vars:
        data[col_map[var]] = hourly[var]
 
    df = pd.DataFrame(data).set_index("timestamp")
    print(f"  Done -- {len(df):,} hourly records "
          f"({df.index.min().date()} to {df.index.max().date()})")
    return df
 
 
def fetch_weather() -> pd.DataFrame:
    """Fetch and merge weather from all locations into one DataFrame."""
    dfs = [fetch_weather_location(name, cfg)
           for name, cfg in WEATHER_LOCATIONS.items()]
    weather = pd.concat(dfs, axis=1)
    print(f"\n[Open-Meteo] All locations merged -- "
          f"{len(weather.columns)} columns: {list(weather.columns)}")
    return weather

#FETCH DATA:
    # Fetch market datasets 
def main():
    bmrs_dfs = {}
    for name, config in DATASETS.items():
        df = fetch_bmrs(name, config)
        out = RAW_DIR / f"bmrs_{name}.csv"
        df.to_csv(out)
        print(f"  Saved → {out}")
        bmrs_dfs[name] = df
 
    #Fetch weather 
    weather_df = fetch_weather()
    out = RAW_DIR / "weather.csv"
    weather_df.to_csv(out)
    print(f"  Saved → {out}")

if __name__ == "__main__":
    main()


# DATA PROCESSING
load       = pd.read_csv(RAW_DIR / "bmrs_load.csv",       index_col=0)
price      = pd.read_csv(RAW_DIR / "bmrs_price.csv",      index_col=0)
production = pd.read_csv(RAW_DIR / "bmrs_production.csv", index_col=0)
weather    = pd.read_csv(RAW_DIR / "weather.csv")

price = price.drop_duplicates().sort_values(['settlementDate','settlementPeriod']).iloc[:,2:5]

# LOAD
load = load.drop_duplicates().sort_values(['settlementDate','settlementPeriod'])
load = (load.sort_values("publishTime")
        .drop_duplicates(subset=["settlementDate", "settlementPeriod"], keep="last")).iloc[:,2:]

# PRODUCTION
production = production.drop_duplicates().sort_values(['startTime'])
production['settlementDate'] = pd.to_datetime(production['startTime']).dt.date.astype(str)
production = production.iloc[:,1:]
production = production.groupby(['settlementDate','settlementPeriod']).sum().reset_index()

# MERGE BMRS DATA
df = price.merge(load, on = ['settlementDate','settlementPeriod'],
                how = 'left').merge(production,
                                   on = ['settlementDate','settlementPeriod'],
                                   how = 'left')
df['year'] = pd.to_datetime(df['settlementDate']).dt.year.astype(str)
df['month'] = pd.to_datetime(df['settlementDate']).dt.month.astype(str)

# DIAGNOSE DATA 
print(f"There are {df['gas'].isna().sum()} missing gas output values")
print(f"There are {df['solar'].isna().sum()} missing solar output values")
print(f"There are {df['wind'].isna().sum()} missing wind output values")
print(f"There are {df['quantity'].isna().sum()} missing actual load values")
missing_load = df[df["quantity"].isna()]

#For actual load missing values
print(f"Missing load rows: {len(missing_load)}")
print(f"\n Missing by year:")
print(missing_load.groupby('year').size())
print(f"\n Missing by month (2023):")
print(missing_load[missing_load["year"]=="2023"].groupby('month').size())
print(f"Take data from 2023 August")

# FILTER AND FFILL
df = df[df['settlementDate']>="2023-08-01"] 
df[["quantity", "gas", "wind", "solar"]] = df[["quantity", "gas", "wind", "solar"]].ffill()
print(df[["quantity", "gas", "wind", "solar"]].isna().sum())

#HOURLY - CONVERT TO HOURLY DATA
df["datetime"] = pd.to_datetime(df["settlementDate"]) + pd.to_timedelta((df["settlementPeriod"] - 1) * 30, unit="m")
df = df.groupby(pd.Grouper(key="datetime", freq="h")).mean(numeric_only=True).reset_index()
df['date']=pd.to_datetime(df['datetime']).dt.date.astype(str)
df['hour']=pd.to_datetime(df['datetime']).dt.hour.astype(str)
df = df[['datetime','date','hour','price','quantity','gas','solar','wind']]

#WEATHER
weather['date']=pd.to_datetime(weather['timestamp']).dt.date.astype(str)
weather['hour']=pd.to_datetime(weather['timestamp']).dt.hour.astype(str)

# FINAL DATA SET
dataset = df.merge(weather.iloc[:,1:],on=['date','hour'],how='left')

print("\n Saving...")
 
out_path = PROCESSED_DIR / "dataset.csv"
dataset.to_csv(out_path, index=False)
 
print(f"  ✅ Done! Saved → {out_path}")
