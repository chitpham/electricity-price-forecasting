"""
1. We see clear cyclical pattern (hour, weekday, month, season or even weekday/weekend), thus we add calendar features: 
    - hour, 
    - day_of_week, 
    - month, 
    - is_weekend, 
    - season

2. Lag features: -> to capture autocorrelation, 168h for weekly pattern we detect
    - price_lag_24, 
    - price_lag_48 (two last days), 
    - price_lag_168 (one week) 

3. Rolling statistics: average price in recent periods: 
    - price_roll_mean_24, 
    - price_roll_std_24, 
    - price_roll_mean_168 (still week)

Other note: As discussed,we drop solar_radiation  

"""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import os

plt.rcParams.update({
    "figure.dpi":      150,
    "figure.figsize":  (14, 5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid":       True,
    "grid.alpha":      0.3,
    "font.size":       11,
})
def style_axis(ax):
    ax.tick_params(axis='both', which='major', labelsize=8, width=0.5, length=3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(0.5)
    ax.spines['left'].set_linewidth(0.5)
    ax.grid(alpha=0.3, lw=0.5)


# FIGURES
def save(fig, name):
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight",transparent=True)
    print(f"  Saved → {path}")
    plt.close(fig)

# PATH
ROOT_DIR      = Path(os.getcwd())
RAW_DIR       = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
INPUT_PATH    = PROCESSED_DIR / "dataset.csv"
OUTPUT_PATH   = PROCESSED_DIR / "dataset_features.csv"

df = pd.read_csv(INPUT_PATH)
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)
df = df.dropna(subset=["price"])

# DROP SOLAR
df = df.drop(columns = ['solar_radiation_london'],errors= 'ignore')

# 1. CALENDAR FEATURES (5)
df["hour"]        = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek 
df["month"]       = df["datetime"].dt.month
df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)

def get_season(month):
    if month in [12, 1, 2]:
        return 0   # Winter
    elif month in [3, 4, 5]:
        return 1   # Spring
    elif month in [6, 7, 8]:
        return 2   # Summer
    else:
        return 3   # Autumn

df["season"] = df["month"].apply(get_season)

print("  Added (5) calender features. ")

# 2.  ADD LAG FEATURES (3)
df["price_lag_24"]  = df["price"].shift(24)    
df["price_lag_48"]  = df["price"].shift(48)    
df["price_lag_168"] = df["price"].shift(168)
df = df.dropna(subset=["price_lag_168"])

print("  Added (3) lag features. ")

# 3. ADD ROLLING STATS
df["price_roll_mean_24"]  = df["price"].shift(1).rolling(window=24,  min_periods=1).mean()
df["price_roll_std_24"]   = df["price"].shift(1).rolling(window=24,  min_periods=1).std().fillna(0)
df["price_roll_mean_168"] = df["price"].shift(1).rolling(window=168, min_periods=1).mean()

# CHECK
lag_roll_cols = ["price_lag_24", "price_lag_48", "price_lag_168",
                 "price_roll_mean_24", "price_roll_std_24", "price_roll_mean_168"]

df[lag_roll_cols] = df[lag_roll_cols].ffill().bfill()

# SUMMARY AGAIN
print("\n Final dataset summary...")
print(f"  Shape   : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  Columns : {list(df.columns)}")
print(f"  Date range: {df['datetime'].min()} → {df['datetime'].max()}")
print(f"\n  Missing values:\n{df.isna().sum()[df.isna().sum() > 0].to_string()}")
df.to_csv(OUTPUT_PATH, index=False)

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
price_series = df.set_index(pd.to_datetime(df["datetime"]))["price"]

# Plot ACF and PACF
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

plot_acf(price_series, lags=72, ax=axes[0], color="steelblue")
axes[0].set_title("ACF — Autocorrelation Function (up to 72 lags / 3 days)")
axes[0].set_xlabel("Lag (hours)")
style_axis(axes[0])
plot_pacf(price_series, lags=72, ax=axes[1], color="steelblue", method="ywm")
axes[1].set_title("PACF — Partial Autocorrelation Function (up to 72 lags / 3 days)")
axes[1].set_xlabel("Lag (hours)")
style_axis(axes[1])
plt.tight_layout()

FIGURES_DIR = ROOT_DIR / "reports" / "figures"

# SARIMAX setup
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
price_series = df.set_index(pd.to_datetime(df["datetime"]))["price"]

# Plot ACF and PACF
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

plot_acf(price_series, lags=72, ax=axes[0], color="steelblue")
axes[0].set_title("ACF — Autocorrelation Function (up to 72 lags / 3 days)")
axes[0].set_xlabel("Lag (hours)")
style_axis(axes[0])
plot_pacf(price_series, lags=72, ax=axes[1], color="steelblue", method="ywm")
axes[1].set_title("PACF — Partial Autocorrelation Function (up to 72 lags / 3 days)")
axes[1].set_xlabel("Lag (hours)")
style_axis(axes[1])

save(fig, "04_ACF_and_PACF")

from statsmodels.tsa.stattools import adfuller

result = adfuller(price_series.dropna())
print("ADF Test Results:")
print(f"  ADF Statistic : {result[0]:.4f}")
print(f"  p-value       : {result[1]:.4f}")
print(f"  Critical Values:")
for key, val in result[4].items():
    print(f"    {key}: {val:.4f}")

if result[1] < 0.05:
    print("\n✅ p-value < 0.05 → Reject null hypothesis → Series is STATIONARY")
    print("   → d=0 may be sufficient, but d=1 still safe for electricity prices")
else:
    print("\n❌ p-value > 0.05 → Fail to reject null → Series is NON-STATIONARY")
    print("   → d=1 ")