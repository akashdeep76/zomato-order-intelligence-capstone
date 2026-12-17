# Part B — Stage 1: ETA Regression Report

- Train rows: 9568 | Test rows: 2392 | Seed: 42
- `data/train.csv` SHA-256 (`data_version`): `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

## 1. Engineered Features Summary

| Feature(s) | Category | Definition (Zero-Leakage) |
| --- | --- | --- |
| hour | Temporal | Hour of order placement extracted from order_ts (10-23) |
| day_of_week | Temporal | Day of week from order_ts (0=Mon .. 6=Sun) |
| is_weekend | Temporal | Binary indicator for Saturday/Sunday (day_of_week >= 5) |
| is_peak | Temporal | Binary dinner-peak indicator (19 <= hour <= 21) |
| dist_x_load | Interaction | Product distance_km * rider_load capturing congestion delay |
| value_per_item | Ratio | order_value_inr / clip(items, lower=1) |
| is_heavy_rain | Indicator | Binary indicator for weather == 'heavy_rain' |
| restaurant_freq | Freq-Enc | Train-only normalized order frequency for restaurant_id |
| customer_freq | Freq-Enc | Train-only normalized order frequency for customer_id |
| rating, avg_prep_min, price_tier, cuisine | Restaurant Join | Static metadata joined from data/restaurants.csv |

## 2. Linear Design Matrix Full-Rank Verification

| Check | Rows | Columns | Matrix Rank | Condition Number | Status |
| --- | --- | --- | --- | --- | --- |
| X_lin (no intercept) | 9568 | 32 | 32 | 9.94 | PASS (Full-Rank) |
| [1, X_lin] (with intercept) | 9568 | 33 | 33 | - | PASS (Full-Rank) |

- Final transformed feature count: 32

## 3. Experiment Log (14 Runs across 7 Model Families, 5-Fold CV)

| run_id | model | params | cv_rmse | test_rmse | test_mae | test_r2 | runtime_sec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eta_01 | LinearRegression | `{"fit_intercept": true}` | 4.7970 | 4.9224 | 3.5363 | 0.8886 | 0.328 |
| eta_02 | KNN | `{"n_neighbors": 5, "weights": "uniform"}` | 7.8531 | 7.9579 | 6.0459 | 0.7089 | 0.454 |
| eta_03 | KNN | `{"n_neighbors": 15, "weights": "distance"}` | 7.5844 | 7.6817 | 5.7776 | 0.7287 | 0.485 |
| eta_04 | Ridge | `{"alpha": 1.0, "random_state": 42}` | 4.7970 | 4.9224 | 3.5363 | 0.8886 | 0.364 |
| eta_05 | Ridge | `{"alpha": 10.0, "random_state": 42}` | 4.7971 | 4.9228 | 3.5364 | 0.8886 | 0.302 |
| eta_06 | Lasso | `{"alpha": 0.05, "random_state": 42}` | 4.7960 | 4.9167 | 3.5241 | 0.8889 | 0.321 |
| eta_07 | Lasso | `{"alpha": 0.1, "random_state": 42}` | 4.8048 | 4.9241 | 3.5308 | 0.8885 | 0.318 |
| eta_08 | ElasticNet | `{"alpha": 0.05, "l1_ratio": 0.5, "random_state": 42}` | 4.8403 | 4.9701 | 3.5740 | 0.8864 | 0.330 |
| eta_09 | ElasticNet | `{"alpha": 0.1, "l1_ratio": 0.7, "random_state": 42}` | 4.8737 | 5.0006 | 3.6012 | 0.8850 | 0.309 |
| eta_10 | RandomForest | `{"max_depth": 10, "n_estimators": 100, "random_state": 42}` | 5.2885 | 5.3219 | 3.8761 | 0.8698 | 2.126 |
| eta_11 | RandomForest | `{"max_depth": 14, "min_samples_leaf": 3, "n_estimators": 150, "random_state": 42}` | 5.2522 | 5.3007 | 3.8487 | 0.8708 | 3.301 |
| eta_12 | XGBoost | `{"learning_rate": 0.05, "max_depth": 3, "n_estimators": 200, "random_state": 42, "subsample": 0.8}` | 4.9413 | 5.0349 | 3.6551 | 0.8835 | 1.128 |
| eta_13 | XGBoost | `{"colsample_bytree": 0.8, "learning_rate": 0.05, "max_depth": 4, "n_estimators": 300, "random_state": 42, "subsample": 0.8}` | 4.9310 | 4.9887 | 3.6274 | 0.8856 | 1.303 |
| eta_14 | XGBoost | `{"learning_rate": 0.03, "max_depth": 5, "n_estimators": 400, "random_state": 42, "reg_lambda": 2.0}` | 5.0013 | 5.0467 | 3.6557 | 0.8829 | 1.857 |

## 4. Residual Analysis (Winning Model on Test Set)

| Metric | Value |
| --- | --- |
| Residual Mean (y - y_hat) | -0.0552 min |
| Residual Std Dev | 4.9174 min |
| Residual Median | -0.0768 min |
| Residual P5 / P95 | -7.4119 / 7.1588 min |
| Residual Skewness | 1.5827 |

### Residuals by Distance Bucket (Heteroscedasticity Check)

| Distance Bucket | Count | Mean Residual | Residual Std | MAE |
| --- | --- | --- | --- | --- |
| short (<=3 km) | 950 | -0.1701 | 3.5916 | 2.8112 |
| medium (3-7 km) | 1112 | -0.0524 | 5.6283 | 3.8891 |
| long (>7 km) | 330 | 0.2661 | 5.6049 | 4.3461 |

## 5. Final Model Selection & Artifact Verification

| Attribute | Value |
| --- | --- |
| Selected Run ID (min cv_rmse) | eta_06 |
| Model Family | Lasso |
| Parameters | `{"alpha": 0.05, "random_state": 42}` |
| 5-Fold CV RMSE | 4.7960 min |
| Test RMSE | 4.9167 min |
| Test MAE | 3.5241 min |
| Test R2 | 0.8889 |
| Artifact Path | models/eta_pipeline.joblib |
| Artifact Size | 0.0090 MB (< 25 MB PASS) |
| Reload Max Prediction Diff | 0.00e+00 (PASS) |
