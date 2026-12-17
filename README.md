# Zomato-Style Order-Intelligence Capstone

## Data Dictionary — `data/orders.csv`

| Column | Type | Description |
| --- | --- | --- |
| `order_id` | int | Unique order identifier (`100001`–`112000`; raw CSV contains 400 exact duplicate rows) |
| `customer_id` | int | Foreign key referencing `data/customers.csv` (`1`–`1800`) |
| `restaurant_id` | int | Foreign key referencing `data/restaurants.csv` (`1`–`240`) |
| `order_ts` | string / datetime | Order placement timestamp (`%Y-%m-%d %H:%M` or `%d/%m/%Y %H:%M` in raw CSV; `2026-01-01` to `2026-04-30`) |
| `city` | string | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`; noisy case/whitespace/`Bangalore` in raw CSV) |
| `items` | int | Number of items in the order (`1`–`6` normal, `25`–`39` injected anomalies, `0` corrupted rows dropped during cleaning) |
| `order_value_inr` | float / string | Total order value in INR (includes `"INR x,xxx"` formatted strings in raw CSV; `14,000`–`40,000` for injected anomalies) |
| `distance_km` | float | Delivery distance in kilometers (`0.4`–`18.0`, ~4% missing, `-1.0` corrupted rows dropped during cleaning) |
| `prep_time_min` | float | Kitchen preparation time in minutes (`4.0`–`50.0`, ~3% missing in raw CSV) |
| `rider_load` | float / int | Concurrent active rider load (`Poisson(2.0)`, ~3% missing in raw CSV) |
| `weather` | string | Delivery weather condition (`clear`, `rain`, `heavy_rain`; literal `"NA"` strings in raw CSV converted to `NaN`) |
| `payment_mode` | string | Payment method used (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | int | Binary promo flag (`0` = no promo, `1` = promo applied) |
| `delivery_time_min` | float | Actual delivery time in minutes (`>= 8.0`; Stage 1 ETA regression target, excluded from cancellation models) |
| `cancelled` | int | Binary cancellation target (`0` = fulfilled, `1` = cancelled; Stage 2/3 classification target) |
| `refund_issued` | int | Binary post-order refund indicator (`1` if cancelled else ~1% random; post-outcome leaky column excluded from modeling) |

## Other Generated Files in `data/`

- `data/restaurants.csv`: 240 restaurant profiles (`restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier`).
- `data/customers.csv`: 1,800 customer profiles across 3 latent segments (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`).
- `data/anomaly_truth.csv`: Ground-truth `order_id` labels for the 120 injected extreme-basket anomaly orders.
- `data/interactions.csv`: 19,694 user-restaurant rating pairs (`user_id`, `restaurant_id`, `rating`) for recommendation modeling.
- `data/tickets.csv`: 600 labeled support ticket texts (`ticket_id`, `text`, `category`) across 6 support categories.
- `data/help_center.json`: 18 policy documents (`doc_id`, `text`) used for help-center retrieval and RAG grounding.
- `data/golden_set.json`: 16 evaluation question-to-document pairs (`question`, `expected_doc_id`) for RAG retrieval evaluation.
- `data/train.csv`: 80% stratified training split with train-only IQR `is_value_outlier` flag and un-imputed missing values preserved.
- `data/test.csv`: 20% stratified test split with train-only IQR `is_value_outlier` flag and un-imputed missing values preserved.
- `data/train_imputed.csv`: Training split with train-only numeric medians and `weather` mode imputed (zero missing values).
- `data/test_imputed.csv`: Test split imputed with training numeric medians and `weather` mode (zero missing values).
