# UK Electricity Price Forecasting

> Forecasting GB day-ahead wholesale electricity prices using market generation data and weather reanalysis. Classical and machine learning models benchmarked on an out-of-sample 2025 test period.

**[View Dashboard →](https://chitpham.github.io/electricity-price-forecasting/)**

---

## Overview

This project builds and compares three forecasting models for GB hourly day-ahead electricity prices (Market Index Price, MIP) sourced from the Elexon Balancing Mechanism Reporting Service (BMRS). Weather reanalysis data from Open-Meteo ERA5 is incorporated as exogenous features to capture generation-side drivers.

| Model | MAE (£/MWh) | RMSE (£/MWh) | MAPE (%) | vs Naive MAE |
|---|---|---|---|---|
| Naive Baseline | 20.60 | 31.31 | — | — |
| SARIMAX (2,0,0)(1,1,1,24) | 17.69 | 24.20 | 93.46 | ↓ 14.1% |
| Random Forest | 11.71 | 17.17 | 54.43 | ↓ 43.1% |
| **LightGBM** | **11.18** | **16.31** | **44.59** | **↓ 45.7%** |

Test period: June – December 2025.

---

## Data Sources

| Source | Data | Access |
|---|---|---|
| [Elexon BMRS](https://bmrs.elexon.co.uk/api-documentation) | Price (MIP), load, wind, solar, gas generation | Public source |
| [Open-Meteo ERA5](https://open-meteo.com) | Temperature (London), wind speed (Humberside, Edinburgh) | Public source |

**Coverage:** August 2023 – December 2025, hourly resolution (~21,000 observations)

**Train / Test split:** August 2023 – May 2025 (train) · June – December 2025 (test)

---

## Key Findings

**Gas as marginal price setter** - Gas generation shows the strongest correlation with price (r=0.57) and highest feature importance (RF: 27%) despite being the second-largest source. In GB's merit order, gas plants are the marginal unit in most hours. Incorporating actual NBP gas spot prices could further improve model accuracy.

**Wind speed signals price ahead of output** - Humberside wind speed correlates more strongly with price (r=−0.42) than actual wind production (r=−0.29), suggesting offshore wind conditions are efficiently priced into the market before generation materialises.

**Non-linear models dominate** - Both RF and LightGBM substantially outperform SARIMAX, consistent with the non-linear, conditional relationships between generation mix and price identified in EDA. LightGBM's marginal 4.5% MAE improvement over RF reflects the boosting algorithm's ability to capture price volatility dynamics (price_roll_std_24 ranked #1 in LightGBM vs #3 in RF).

**Computational efficiency** - RF and LightGBM train in seconds with near-instant inference. SARIMAX requires substantially longer fitting time - a relevant consideration for real-time trading applications.

---

## Project Structure

```
electricity-price-forecasting/
│
├── index.html                  # Interactive dashboard (GitHub Pages)
│
├── src/
│   ├── data_collection.py      # Elexon BMRS + Open-Meteo API fetch, cleaning and resampling.
│   ├── exploratory_analysis.py # Analysis and Generate plots
│   ├── feature_engineering.py  # Calendar, lag, rolling features
│   ├── run_sarimax.py          # SARIMAX(2,0,0)(1,1,1,24)
│   ├── run_random_forest.py    # Random Forest (200 trees)
│   └── run_lightgbm.py         # LightGBM (500 trees)
│
├── notebook.ipynb              # Full EDA notebook
│
├── reports/
│   ├── predictions_dashboard.csv
│   ├── sarimax_metrics.txt
│   ├── rf_metrics.txt
│   ├── lgbm_metrics.txt
│   └── figures/                # All generated plots
│
└── README.md
```

---

## Feature Engineering

| Group | Features |
|---|---|
| Generation | `wind`, `solar`, `gas`, `load` |
| Weather | `temperature_london`, `wind_speed_humber`, `wind_speed_edin` |
| Calendar | `hour`, `day_of_week`, `month`, `is_weekend`, `season` |
| Lags | `price_lag_24`, `price_lag_48`, `price_lag_168` |
| Rolling | `price_roll_mean_24`, `price_roll_std_24`, `price_roll_mean_168` |

---

## SARIMAX Parameter Selection

Parameters selected via ACF/PACF analysis on the training series:

- **ADF test p=0.000** → series stationary → `d=0`
- **PACF cuts off at lag 2** → `p=2`
- **ACF slow decay** → AR process → `q=0`
- **Spikes at lag 24, 48, 72** → seasonal period `s=24`, `Q=1`
- **PACF spike at lag 24** → `P=1`
- **Seasonal differencing** → `D=1` to remove daily pattern

Final order: **SARIMAX(2,0,0)(1,1,1,24)**

---

## Limitations & Future Work

- **Gas spot prices (NBP)**: actual wholesale gas prices would likely be the most impactful additional feature, directly capturing the fuel cost of marginal generation
- **Longer data history**: only 2.4 years available from the Elexon Insights Solution API backfill; more data would improve seasonal pattern estimation
- **Day-ahead forecasts**: in a real trading context, weather and generation forecasts (not actuals) would be used as inputs; this project uses actuals as a proof of concept
- **LightGBM hyperparameter tuning**: default parameters used; systematic tuning (e.g. Optuna) could yield further marginal gains

---

## License
Free to use, modify, and distribute with attribution.
