# Model Card — Stage 1 ETA Regression (`models/eta_pipeline.joblib`)

## Overview
- **Task:** Predict food delivery duration (`delivery_time_min`) at order placement.
- **Model Family & Run ID:** `Lasso(alpha=0.05, random_state=42)` (`run_id=eta_06`) inside a full scikit-learn `Pipeline` (`FunctionTransformer(build_features)` -> `ColumnTransformer` -> `Lasso`).
- **Artifact Size:** `0.0090 MB` (`< 25 MB` gate PASS).

## Training & Evaluation Data
- **Source:** `data/train.csv` (`9,568` rows) and `data/test.csv` (`2,392` rows) from 80/20 stratified split of `11,960` cleaned orders (`src/cleaning.py`), enriched with static restaurant metadata (`data/restaurants.csv`).
- **Features (`32` transformed columns, full rank `32/32`, condition number `9.94`):**
  - Order & restaurant features (`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`, `is_value_outlier`, `rating`, `avg_prep_min`, `price_tier`, OHE `city`, `payment_mode`, `cuisine`, `weather_rain`).
  - Temporal features (`hour`, `day_of_week`, `is_weekend`, `is_peak`).
  - Interactions/encodings (`dist_x_load`, `value_per_item`, `is_heavy_rain`, train-only `restaurant_freq`, `customer_freq`).
- **Excluded Leaky/ID Columns:** `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `delivery_time_min`, `cancelled`, `refund_issued`.

## Performance
- **5-Fold CV RMSE:** `4.7960` min
- **Test RMSE:** `4.9167` min | **Test MAE:** `3.5241` min | **Test R2:** `0.8889`
- **Residual Heteroscedasticity:** MAE rises from `2.8112` min (`<=3 km`) to `4.3461` min (`>7 km`), matching distance-scaled delivery variance.

## Intended Use, Limitations & Responsible AI
- **Intended Use:** Real-time checkout ETA estimation via `/predict/eta`.
- **Limitations:** Trained on synthetic Jan–Apr 2026 Indian metro order distributions; requires recalibration if dispatch routing, city geography, or weather definitions change.
- **Monitoring:** Continuous PSI/KS drift checks on `distance_km`, `prep_time_min`, `rider_load`, `weather`, and sliced MAE/RMSE fairness tracking across `city` and `payment_mode`.
