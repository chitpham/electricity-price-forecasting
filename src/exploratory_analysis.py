""" EXPLORATORY DATA ANALYSIS
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pyplot as mdates
import seaborn as sns

from pathlib import Path
import os

from statsmodels.tsa.seasonal import seasonal_decompose

# PATH AND SETUP
ROOT_DIR      = Path(os.getcwd())
RAW_DIR       = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# LOAD DATASET
df       = pd.read_csv(PROCESSED_DIR / "dataset.csv")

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

# DEFINE FUNCTION TO SAVE FIGURES
def save(fig,name):
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", transparent=True)
    print(f"  Saved → {path}")
    plt.close(fig)

# SUMMARY STATISTICS OF DATASETS
print(f"\nShape       : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Date range  : {df['datetime'].min()} → {df['datetime'].max()}")
print(f"Columns     : {list(df.columns)}")
print(f"\nDtypes:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isna().sum()}")
print(f"\nDuplicate timestamps: {df['datetime'].duplicated().sum()}")
print(f"\nBasic statistics:\n{df.describe().round(2)}")

# 1. PRICE ANALYSIS
print(f"Price Analysis")

#1a. Timeseries
fig, ax = plt.subplots()
ax.plot(df.groupby('date')['price'].mean(),lw=0.6, color="steelblue", alpha=0.8)
ax.set_title("Market Index Price — UK (08-08-2024 – 31-12-2025)")
ax.set_ylabel("£/MWh")
style_axis(ax)
save(fig, "01a_price_timeseries")

#1b. Price distribution
fig, axes = plt.subplots(1,2, figsize=(14,5))
axes[0].hist(df['price'],bins=100,color="steelblue", edgecolor="white", linewidth=0.3)
axes[0].set_title("Price Distribution")
axes[0].set_xlabel("£/MWh")
axes[0].set_ylabel("Count")
style_axis(axes[0])

#log-scale
axes[1].hist(df["price"].clip(lower=0), bins=100, color="steelblue",
             edgecolor="white", linewidth=0.3, log=True)
axes[1].set_title("Price Distribution (log y-scale)")
axes[1].set_xlabel("£/MWh")
axes[1].set_ylabel("Count (log)")
style_axis(axes[1])
plt.tight_layout()
save(fig, "01b_price_distribution")

#1c. by year
fig, ax = plt.subplots()
df["year"] = pd.to_datetime(df['datetime']).dt.year.astype(str)
df.boxplot(column="price", by="year", ax=ax,
           boxprops=dict(color="darkorange"),
           medianprops=dict(color="darkred", linewidth=2),
           whiskerprops=dict(color="darkorange"),
           capprops=dict(color="darkorange"),
           flierprops=dict(marker=".", markersize=1, alpha=0.5, color="gray"))
ax.set_title("Price Distribution by Year")
ax.set_xlabel("Year")
ax.set_ylabel("£/MWh")
ax.set_ylim(-100, 400) 
style_axis(ax)
plt.suptitle("")
save(fig, "01c_price_by_year")

#1d. by hour and month
fig, axes = plt.subplots(2,1, figsize=(14, 12))
df.groupby('hour')["price"].median().plot(
    ax=axes[0], color="steelblue", marker="o", ms=4)
axes[0].set_title("Median Price by Hour of Day")
axes[0].set_xlabel("Hour")
axes[0].set_ylabel("£/MWh")
axes[0].set_xticks(range(0, 24, 2))
style_axis(axes[0])

df['month'] = pd.to_datetime(df['datetime']).dt.month.astype(str)
df.groupby('month')["price"].median().plot(
    ax=axes[1], color="steelblue", marker="o", ms=4)
axes[1].set_title("Median Price by Month")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("£/MWh")
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(
    ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
style_axis(axes[1])
save(fig, "01d_price_seasonality_hour_month")

n_negative = (df["price"] < 0).sum()
pct_negative = n_negative / len(df) * 100
print(f"\nNegative price hours : {n_negative:,} ({pct_negative:.1f}%)")
print(f"Max price            : {df['price'].max():.1f} €/MWh")
print(f"Min price            : {df['price'].min():.1f} €/MWh")

# 1e. Anomaly (spikes)
p99 = df["price"].quantile(0.99)
p01 = df["price"].quantile(0.01)
spikes    = df[df["price"] > p99]
negatives = df[df["price"] < 0]
print(f"\n  99th percentile threshold : {p99:.1f} £/MWh")
print(f"  Price spike hours (>p99)  : {len(spikes):,}")
print(f"  Negative price hours      : {len(negatives):,}")
print(f"\n  Spike distribution by year:")
print(spikes.groupby('year').size().to_string())
fig, ax = plt.subplots()
ax.plot(df.index, df["price"], lw=0.2, color="steelblue", alpha=0.7, label="Price")
ax.scatter(spikes.index, spikes["price"], color="red", s=2, zorder=5,
           alpha=0.6, label=f"Spikes (>{p99:.0f} €/MWh)")
ax.scatter(negatives.index, negatives["price"], color="green", s=2, zorder=5,
           alpha=0.6, label="Negative prices")
ax.set_title("Price Anomalies: Spikes & Negative Prices")
ax.set_ylabel("£/MWh")
style_axis(ax)
ax.legend(fontsize=9)
save(fig, "01e_price_anomalies")

# 1f. Seasonality:

price_daily = (df.set_index(pd.to_datetime(df["datetime"]))["price"]
                 .resample("D")
                 .mean()
                 .dropna())

decomp = seasonal_decompose(price_daily, model="additive", period=7, extrapolate_trend="freq")

fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
decomp.observed.plot(ax=axes[0], lw=0.8, color="steelblue")
axes[0].set_ylabel("Observed")
style_axis(axes[0])
decomp.trend.plot(ax=axes[1], lw=1.5, color="darkorange")
axes[1].set_ylabel("Trend")
style_axis(axes[1])
decomp.seasonal.plot(ax=axes[2], lw=0.8, color="green")
axes[2].set_ylabel("Seasonal (Weekly)")
style_axis(axes[2])
decomp.resid.plot(ax=axes[3], lw=0.5, color="gray", alpha=0.7)
axes[3].set_ylabel("Residual")
axes[3].set_xlabel("")
style_axis(axes[3])
fig.suptitle("Price Seasonal Decomposition (Daily, Weekly Period)", fontsize=13)
save(fig, "01f_seasonal_decomposition")

# 2. PRICE vs OTHER FEATURES
df = df.rename(columns={'quantity':'load'})
features = ['price', 'load', 'temperature_london', 'gas',np.nan,
            'solar', 'solar_radiation_london', 
            'wind', 'wind_speed_edin', 'wind_speed_humber']
# 2a. Distribution
fig, axes = plt.subplots(2, 5, figsize=(18,8))
axes = axes.flatten()
for i, col in enumerate(features):
    if col not in df.columns:
        continue
    axes[i].hist(df[col].dropna(), bins=80, color="steelblue",
                 edgecolor="white", linewidth=0.3)
    axes[i].set_title(col)
    axes[i].set_ylabel("Count")
    style_axis(axes[i])
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
fig.suptitle("Feature Distributions", fontsize=13, y=1.01)
save(fig, "02a_feature_distributions")

# 2b. Correlation matrix (heatmap)
fig, ax = plt.subplots(figsize=(9, 7))
features = ['price', 'load', 'temperature_london', 'gas',
            'solar', 'solar_radiation_london', 
            'wind', 'wind_speed_edin', 'wind_speed_humber']
corr = df[features].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, ax=ax, square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix")
style_axis(ax)
save(fig, "02b_correlation_matrix")

# 2c. Scatterplot
dfs = df.iloc[::6].copy()
driver_features = ["load", "gas", "wind", "solar", "temperature_london", 
                   "wind_speed_humber", "wind_speed_edin"]

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for i, col in enumerate(driver_features):
    axes[i].scatter(dfs[col], dfs["price"], alpha=0.1, s=3, color="steelblue")
    axes[i].set_xlabel(col)
    axes[i].set_ylabel("Price (£/MWh)")
    axes[i].set_title(f"Price vs {col}")
    axes[i].set_ylim(-100, 400)  
axes[-1].set_visible(False)

plt.suptitle("Price vs Feature Scatter Plots", fontsize=13)
plt.tight_layout()

save(fig, "02c_price_vs_features")

# 3. WEATHER AND GENERATION


fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Wind speed (Humberside) vs wind production
axes[0].scatter(dfs["wind_speed_humber"], dfs["wind"],
                alpha=0.15, s=3, color="steelblue")
axes[0].set_xlabel("Wind Speed Humberside (km/h)")
axes[0].set_ylabel("Wind Production (MW)")
axes[0].set_title("Wind Speed vs Wind Production")
style_axis(axes[0])

# Solar radiation vs solar production
axes[1].scatter(dfs["solar_radiation_london"], dfs["solar"],
                alpha=0.15, s=3, color="goldenrod")
axes[1].set_xlabel("Solar Radiation London (W/m²)")
axes[1].set_ylabel("Solar Production (MW)")
axes[1].set_title("Solar Radiation vs Solar Production")
style_axis(axes[1])
# Temperature vs load
axes[2].scatter(dfs["temperature_london"], dfs["load"],
                alpha=0.15, s=3, color="darkorange")
axes[2].set_xlabel("Temperature London (°C)")
axes[2].set_ylabel("Actual Load (MW)")
axes[2].set_title("Temperature vs Load")
style_axis(axes[2])

save(fig, "03_weather_vs_generation")
