"""
Light GBM

1. Hyperparameters:
    - n_estimators = 500, number of trees
    - learning_rate = 0.05, step size
    - num_leaves = 31 (default), maximum leaf nodes in each tree
                                try 2^(max_depth)
    - max_depth = -1 (unlimited)
    - min_child_samples = 20: min samples per leaf (same as RF)
    - subsample = 0.8, 80% of rows per tree -> regularization
    - colsample_bytree = 0.8, 80% of features per tree -> diversity
    - reg_alpha = 0, no L1 regularization to start
    - reg_lambda = 0,  no L2 regularization to start

2. Features - consistent with RF
    - Demand & Generation: wind, solar, gas, load 
    - Weather: temperature_london, wind_speed_humber, wind_speed_edin
    - Calendar: hour, day_of_week, month, is_weekend, season
    - Lags: price_lag_24, price_lag_48, price_lag_168
    - Rolling: price_roll_mean_24, price_roll_std_24, price_roll_mean_168

3. Performance Metrics: MAE, RMSE, MAPE
4. Comparison to naive baseline & SARIMAX

"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import lightgbm as lgb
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

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR   = Path("reports/figures")
REPORTS_DIR   = Path("reports")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_START = "2023-08-08"
TRAIN_END   = "2025-05-31"
TEST_START  = "2025-06-01"
TEST_END    = "2025-12-31"

FEATURES = [
    "wind", "solar", "gas", "load",
    "temperature_london", "wind_speed_humber", "wind_speed_edin",
    "hour", "day_of_week", "month", "is_weekend", "season",
    "price_lag_24", "price_lag_48", "price_lag_168",
    "price_roll_mean_24", "price_roll_std_24", "price_roll_mean_168",
]

TARGET = "price"
print("Light GBM")

# DATA LOAD & SPLIT
print(f'LOAD & SPLIT DATA')
df = pd.read_csv(PROCESSED_DIR / "dataset_features.csv")
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.rename(columns={"quantity": "load"})
df = df.sort_values("datetime").reset_index(drop=True)

train = df[(df["datetime"] >= TRAIN_START) & (df["datetime"] <= TRAIN_END)]
test  = df[(df["datetime"] >= TEST_START)  & (df["datetime"] <= TEST_END)]

X_train = train[FEATURES]
y_train = train[TARGET]
X_test  = test[FEATURES]
y_test  = test[TARGET]

print(f"  Train: {len(train):,} rows ({TRAIN_START} to {TRAIN_END})")
print(f"  Test : {len(test):,} rows  ({TEST_START} to {TEST_END})")
print(f"  Features: {len(FEATURES)}")

# BASELINE
print("\n Naive baseline (price_t = price_(t-24))...")
naive_pred   = test["price_lag_24"].values
naive_actual = y_test.values
naive_mae    = mean_absolute_error(naive_actual, naive_pred)
naive_rmse   = np.sqrt(mean_squared_error(naive_actual, naive_pred))
print(f"  Naive MAE  : £{naive_mae:.2f}/MWh")
print(f"  Naive RMSE : £{naive_rmse:.2f}/MWh")

# TRAINING LightGBM
model = lgb.LGBMRegressor(
    n_estimators      = 500,
    learning_rate     = 0.05,
    num_leaves        = 31,
    max_depth         = -1,
    min_child_samples = 20,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    reg_alpha         = 0.0,
    reg_lambda        = 0.0,
    random_state      = 42,
    verbose           = -1,
)
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    callbacks=[lgb.early_stopping(50, verbose=False),
               lgb.log_evaluation(100)]
)
print(f"  Best iteration: {model.best_iteration_}")

# EVALUATE
print("\n Evaluating...")
train_pred = model.predict(X_train)
test_pred  = model.predict(X_test)

train_mae  = mean_absolute_error(y_train, train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))

test_mae   = mean_absolute_error(y_test, test_pred)
test_rmse  = np.sqrt(mean_squared_error(y_test, test_pred))
mask       = y_test.abs() > 1
test_mape  = np.mean(np.abs((y_test[mask] - test_pred[mask]) / y_test[mask])) * 100

print(f"\n  Train Performance:")
print(f"    MAE  : £{train_mae:.2f}/MWh")
print(f"    RMSE : £{train_rmse:.2f}/MWh")
print(f"\n  Test Performance:")
print(f"    MAE  : £{test_mae:.2f}/MWh")
print(f"    RMSE : £{test_rmse:.2f}/MWh")
print(f"    MAPE : {test_mape:.2f}%")

print(f"\n  Overfitting check:")
print(f"    Train MAE : £{train_mae:.2f}")
print(f"    Test MAE  : £{test_mae:.2f}")
print(f"    Gap       : £{test_mae - train_mae:.2f} ({'OK' if test_mae - train_mae < 10 else 'Possible overfitting'})")

# COMPARE WWITH BASELINE AND SARIMAX

print("\n Model comparison...")
comparison = pd.DataFrame([
    {"Model": "Naive baseline", "MAE": naive_mae, "RMSE": naive_rmse, "MAPE": None},
    {"Model": "SARIMAX (raw)",  "MAE": 17.69,     "RMSE": 24.20,     "MAPE": 93.46},
    {"Model": "Random Forest",  "MAE": 11.71,     "RMSE": 17.17,     "MAPE": 54.43},
    {"Model": "LightGBM",       "MAE": test_mae,  "RMSE": test_rmse, "MAPE": test_mape},
])
comparison["MAE"]  = comparison["MAE"].round(2)
comparison["RMSE"] = comparison["RMSE"].round(2)
comparison["MAPE"] = comparison["MAPE"].round(2)
print(comparison.to_string(index=False))

#PLOT
plot_steps = min(336, len(test)-1)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(y_test.values[:plot_steps],
        lw=1, color="steelblue", label="Actual price")
ax.plot(test_pred[:plot_steps],
        lw=1, color="#5b3d8a", linestyle="--", label="LightGBM forecast")
ax.set_title("LightGBM Forecast vs Actual (First 2 Weeks of Test)")
ax.set_ylabel("£/MWh")
ax.set_ylim(-100, 400)
ax.legend(frameon=False)
style_axis(ax)

plt.savefig(FIGURES_DIR / "14_lgbm_forecast.png", bbox_inches="tight", dpi=150, transparent=True)
plt.close()
print("  Saved -> reports/figures/14_lgbm_forecast.png")

def plot_residuals(actual, predicted, label, prefix):
    actual    = pd.Series(actual).reset_index(drop=True)
    predicted = pd.Series(predicted).reset_index(drop=True)
    residuals = actual - predicted

    # Residuals over time
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(residuals, lw=0.7, color="gray", alpha=0.8)
    ax.axhline(0, color="red", lw=1, linestyle="--")
    ax.set_title(f"Residuals Over Time — {label}")
    ax.set_ylabel("Residual (£/MWh)")
    
    style_axis(ax)
    
    plt.savefig(FIGURES_DIR / f"15_{prefix}_residuals_time.png", bbox_inches="tight", dpi=150, transparent=True)
    plt.close()

    # Residual distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=60, color="#5b3d8a", edgecolor="white", linewidth=0.3)
    ax.set_title(f"Residual Distribution — {label}")
    ax.set_xlabel("Residual (£/MWh)")
    ax.set_ylim(0, 800)
    style_axis(ax)
    
    plt.savefig(FIGURES_DIR / f"16_{prefix}_residuals_dist.png", bbox_inches="tight", dpi=150, transparent=True)
    plt.close()

    # Actual vs predicted
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(actual, predicted, alpha=0.1, s=3, color="#5b3d8a")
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
    
    plt.savefig(FIGURES_DIR / f"17_{prefix}_scatter.png", bbox_inches="tight", dpi=150, transparent=True)
    plt.close()

plot_residuals(y_test.values, test_pred, "LightGBM", "lgbm")

importance_df = pd.DataFrame({
    "feature":    FEATURES,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
colors = ["steelblue" if "price" in f
          else "darkorange" if f in ["wind","solar","gas","load"]
          else "green" if "speed" in f or "temp" in f
          else "gray"
          for f in importance_df["feature"]]

ax.barh(importance_df["feature"], importance_df["importance"],
        color=colors, edgecolor="white", linewidth=0.3)
ax.set_title("LightGBM Feature Importance")
ax.set_xlabel("Importance (Split count)")
legend_elements = [
    Patch(facecolor="steelblue",  label="Lag / Rolling features"),
    Patch(facecolor="darkorange", label="Generation features"),
    Patch(facecolor="green",      label="Weather features"),
    Patch(facecolor="gray",       label="Calendar features"),
]
ax.legend(handles=legend_elements, loc="lower right", frameon=False)
style_axis(ax)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "18_lgbm_feature_importance.png", bbox_inches="tight", dpi=150, transparent=True)
plt.close()
print("\nTop 5 features:")
print(importance_df.tail(5)[["feature","importance"]].iloc[::-1].to_string(index=False))

#MERGE PREDICTIONS DATA
print("\n Updating dashboard predictions CSV...")
pred_path = REPORTS_DIR / "predictions_dashboard.csv"
existing  = pd.read_csv(pred_path)

existing["datetime"] = pd.to_datetime(existing["datetime"]).dt.strftime("%m/%d/%Y %H:%M")

lgbm_df = pd.DataFrame({
    "datetime": pd.to_datetime(test["datetime"]).dt.strftime("%m/%d/%Y %H:%M"),
    "lgbm":     test_pred
}).head(168)

merged = existing.merge(lgbm_df, on="datetime", how="left")
merged.to_csv(pred_path, index=False)

#SAVE METRICS
print("\n[11] Saving metrics...")
metrics_text = f"""
LightGBM Model -- UK Electricity Price Forecasting
===================================================
Parameters:
  n_estimators      : 500
  learning_rate     : 0.05
  num_leaves        : 31 (LightGBM default)
  max_depth         : -1 (unlimited)
  min_child_samples : 20
  subsample         : 0.8
  colsample_bytree  : 0.8
  reg_alpha         : 0.0
  reg_lambda        : 0.0
  best_iteration    : {model.best_iteration_}

Train period : {TRAIN_START} to {TRAIN_END} ({len(train):,} rows)
Test period  : {TEST_START} to {TEST_END} ({len(test):,} rows)
Features     : {len(FEATURES)}

Train Performance:
  MAE  : £{train_mae:.2f}/MWh
  RMSE : £{train_rmse:.2f}/MWh

Test Performance:
  MAE  : £{test_mae:.2f}/MWh
  RMSE : £{test_rmse:.2f}/MWh
  MAPE : {test_mape:.2f}%

Model Comparison:
{comparison.to_string(index=False)}

Improvement over naive baseline:
  MAE  : {(1 - test_mae/naive_mae)*100:.1f}%
  RMSE : {(1 - test_rmse/naive_rmse)*100:.1f}%

Improvement over Random Forest:
  MAE  : {(1 - test_mae/11.71)*100:.1f}%
  RMSE : {(1 - test_rmse/17.17)*100:.1f}%

Top 5 features:
{importance_df.tail(5)[['feature','importance']].iloc[::-1].to_string(index=False)}
"""
with open(REPORTS_DIR / "lgbm_metrics.txt", "w") as f:
    f.write(metrics_text)
print(metrics_text)

print("  LightGBM modeling complete!")

