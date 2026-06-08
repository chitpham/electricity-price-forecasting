"""
SARIMAX: 
1. Parameters: 
    - p=2, non-seasonal AR (as PACF cut off after lag 2)
    - q=0, no MA
    - d=0, stationary (ADF test)
    - P=1, seasonal AR (daily)
    - Q=1, seasonal MA (ACF spikes at 24, 48, 72)
    - D=1 -> to remove daily pattern
    - s =24 (daily)
2. Exogenous vars:
    - load, wind, solar, gas (production)
    - temperature_london, wind_speed_humber, wind_speed_edin
    - calendar feature: hour, day_of_week, is_weekend, month, season

APPROACH: 
    Work on two versions: 
    A - Raw price & B - Log price (transformed_price) (as right-skewed distribution of price)

    Train data period: 2023-08-08 - 2024-12-31
    Test data period: 2025-01-01 - 2025-12-31

INPUT: data/processed/data_features.csv
OUTPUT: 
    - Compare: forecast raw & log 
    - Compare: residual raw & log
    - Model metrics (MAE, MSE)
"""


import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path 
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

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



#PATH & LOAD DATA
PROCESSED_DIR = Path("data/processed")
FIGURES_DIR   = Path("reports/figures")
REPORTS_DIR   = Path("reports")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
print("Load data...")

df = pd.read_csv(PROCESSED_DIR / "dataset_features.csv")
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.set_index("datetime").sort_index()
df = df.rename(columns={'quantity':'load'})
offset = abs(df["price"].min()) + 1
df["log_price"] = np.log(df["price"] + offset)

# CONFIGURATION
TRAIN_START = "2023-08-08"
TRAIN_END   = "2025-05-31"
TEST_START  = "2025-06-01"
TEST_END    = "2025-12-31"
 
EXOG_FEATURES = [
    "wind", "solar", "gas", "load",
    "temperature_london", "wind_speed_humber", "wind_speed_edin",
    "hour", "day_of_week", "month", "is_weekend", "season",
]

ORDER          = (2, 0, 0) #p, q, d
SEASONAL_ORDER = (1, 1, 1, 24) #P, Q, D, s

print("  SARIMAX Model -- UK Electricity Price Forecasting")
print(f"  Order: (p,q,d)={ORDER} x (P,Q,D,s)={SEASONAL_ORDER}")

# SPLIT DATA FOR TRAIN AND TEST
print("Split data...")
train = df[TRAIN_START:TRAIN_END]
test  = df[TEST_START:TEST_END]


# FUNCTIONS
"Fitting"
def fit_sarimax(endog,exog,label):
    print(f"Fitting SARIMAX on {label} price...")
    model = SARIMAX(
        endog = endog,
        exog = exog,
        order = ORDER,
        seasonal_order = SEASONAL_ORDER,
        enforce_stationarity  = False,
        enforce_invertibility = False,
    )
    result = model.fit(disp=False)
    print(f"  Done. AIC: {result.aic:.2f}")
    return result

"Evaluate & Plot"
def evaluate(actual,predicted,label):
    """Compute MAE, MSE, MAPE on original price scale."""
    actual    = actual.reset_index(drop=True)
    predicted = predicted.reset_index(drop=True)
    
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mask = actual.abs() > 1
    mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    print(f"\n  {label} Test Performance:")
    print(f"    MAE  : £{mae:.2f}/MWh")
    print(f"    RMSE : £{rmse:.2f}/MWh")
    print(f"    MAPE : {mape:.2f}%")
    return {"label": label, "mae": mae, "rmse": rmse, "mape": mape}

def plot_forecast(actual, predicted, conf_int, label, filename):
    #Plot 2 first weeks
    plot_steps = min(336, len(actual)-1)
    actual    = actual.reset_index(drop=True)
    predicted = predicted.reset_index(drop=True)
    conf_int  = conf_int.reset_index(drop=True)
    
    fig, ax = plt.subplots(figsize=(14,5))
    ax.plot(actual.loc[:plot_steps],
            lw=1, color="steelblue", label="Actual price")
    ax.plot(predicted.loc[:plot_steps],
            lw=1, color="darkorange", linestyle="--", label=f"SARIMAX forecast ({label})")
    ax.fill_between(
        conf_int.loc[:plot_steps].index,
        conf_int.loc[:plot_steps].iloc[:, 0],
        conf_int.loc[:plot_steps].iloc[:, 1],
        alpha=0.2, color="darkorange", label="95% confidence interval"
    )
    ax.set_title(f"SARIMAX Forecast vs Actual — {label} (First 2 Weeks of Test)")
    ax.set_ylabel("£/MWh")
    ax.set_ylim(-100, 400)
    ax.legend(frameon=False)
    style_axis(ax)
    
    plt.savefig(FIGURES_DIR / filename, bbox_inches="tight", dpi=150, transparent=True)
    print(f"  Saved -> reports/figures/{filename}")

def plot_residuals(actual, predicted, label, filename_prefix):
    actual    = actual.reset_index(drop=True)
    predicted = predicted.reset_index(drop=True)
    residuals = actual - predicted

    # Plot 1 — Residuals over time
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(residuals, lw=0.7, color="gray", alpha=0.8)
    ax.axhline(0, color="red", lw=1, linestyle="--")
    ax.set_title(f"Residuals Over Time — {label}")
    ax.set_ylabel("Residual (£/MWh)")
    
    style_axis(ax)
    
    plt.savefig(FIGURES_DIR / f"06_{filename_prefix}_residuals_time.png", bbox_inches="tight", dpi=150, transparent=True)
    plt.close()

    # Plot 2 — Residual distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=60, color="mediumturquoise", edgecolor="white", linewidth=0.3)
    ax.set_title(f"Residual Distribution — {label}")
    ax.set_xlabel("Residual (£/MWh)")
    ax.set_ylim(0, 800)
    style_axis(ax)
    
    plt.savefig(FIGURES_DIR / f"07_{filename_prefix}_residuals_dist.png", bbox_inches="tight", dpi=150, transparent=True)
    plt.close()

    # Plot 3 — Actual vs predicted
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(actual, predicted, alpha=0.1, s=3, color="mediumturquoise")
    ax.plot([actual.min(), actual.max()],
            [actual.min(), actual.max()],
            color="red", lw=1, linestyle="--", label="Perfect forecast")
    ax.set_title(f"Actual vs Predicted — {label}")
    ax.set_xlabel("Actual Price (£/MWh)")
    ax.set_ylabel("Predicted Price (£/MWh)")
    ax.set_xlim(-100, 400)
    ax.set_ylim(-100, 400)
    ax.legend(frameon=False)
    style_axis(ax)
    
    plt.savefig(FIGURES_DIR / f"08_{filename_prefix}_scatter.png", bbox_inches="tight", dpi=150, transparent=True)
    plt.close()

    print(f"  Saved 3 residual plots → {filename_prefix}_residuals_time/dist/scatter.png")

# BASELINE - TO CHANGE TO LINEAR REGRESSION 
print("\n Baseline (price_t = price_(t-24))...")
naive_pred   = test["price"].shift(24).dropna()
naive_actual = test["price"].iloc[24:]
naive_mae    = mean_absolute_error(naive_actual, naive_pred)
naive_rmse   = np.sqrt(mean_squared_error(naive_actual, naive_pred))
print(f"  Naive MAE  : £{naive_mae:.2f}/MWh")
print(f"  Naive RMSE : £{naive_rmse:.2f}/MWh")


# FIT SARIMAX
print(" Fit SARIMAX")
result_raw = fit_sarimax(train["price"], train[EXOG_FEATURES], "raw")
 
forecast_raw  = result_raw.get_forecast(steps=len(test), exog=test[EXOG_FEATURES])
pred_raw      = forecast_raw.predicted_mean
conf_int_raw  = forecast_raw.conf_int(alpha=0.05)
 
metrics_raw = evaluate(test["price"], pred_raw, "Raw price")
plot_forecast(test["price"], pred_raw, conf_int_raw, "Raw Price", "05_sarimax_forecast_raw.png")
plot_residuals(test["price"], pred_raw, "SARIMAX", "sarimax")

# COMPARE
print("  MODEL COMPARISON")
comparison = pd.DataFrame([
    {"Model": "Naive baseline",       "MAE": naive_mae,          "RMSE": naive_rmse,          "MAPE": None},
    {"Model": "SARIMAX (raw)",        "MAE": metrics_raw["mae"], "RMSE": metrics_raw["rmse"], "MAPE": metrics_raw["mape"]},
])
comparison["MAE"]  = comparison["MAE"].round(2)
comparison["RMSE"] = comparison["RMSE"].round(2)
comparison["MAPE"] = comparison["MAPE"].round(2)
print(comparison.to_string(index=False))

pred_df = pd.DataFrame({
    "datetime": test.index,
    "actual":   test["price"].values,
    "sarimax":  pred_raw.values
}).head(168)
pred_df.to_csv(REPORTS_DIR / "predictions_dashboard.csv", index=False)
print("  Saved -> reports/predictions_dashboard.csv")

metrics_text = f"""
SARIMAX Model -- UK Electricity Price Forecasting
==================================================
Order          : SARIMAX{ORDER}{SEASONAL_ORDER}
Train period   : {TRAIN_START} to {TRAIN_END} ({len(train):,} rows)
Test period    : {TEST_START} to {TEST_END} ({len(test):,} rows)
Log offset     : {offset:.2f}
 
Model Comparison (evaluated on original price scale):
{comparison.to_string(index=False)}
 
Improvement of best model over naive baseline:
  MAE  improvement : {((1 - metrics_raw['mae'])/naive_mae)*100:.1f}%
  RMSE improvement : {((1 - metrics_raw['rmse'])/naive_rmse)*100:.1f}%
"""
with open(REPORTS_DIR / "sarimax_metrics.txt", "w") as f:
    f.write(metrics_text)
print(metrics_text)
 
print("=" * 60)
print("  SARIMAX modeling complete!")
print("=" * 60)
