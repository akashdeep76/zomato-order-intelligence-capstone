# Zomato-Style Order-Intelligence Capstone

End-to-end machine learning, customer intelligence, guarded RAG support assistant, and FastAPI MLOps platform covering data foundation, ETA regression, cancellation risk classification (linear + PyTorch MLP challenger), segmentation, anomaly detection, collaborative filtering, ChromaDB + cross-encoder RAG with input/output guardrails, and automated release/drift/fairness checks.

## Repository Layout

```text
zomato-order-intelligence-capstone/
|-- app/
|   |-- __init__.py
|   `-- main.py
|-- data/
|   |-- generate_data.py
|   `-- oos_questions.json
|-- docs/
|   |-- decisions.md
|   |-- model_card_cancel_risk.md
|   |-- model_card_eta.md
|   `-- verification_log.md
|-- experiments/
|   `-- experiment_log.csv
|-- guardrails/
|   |-- __init__.py
|   |-- input_guard.py
|   `-- output_guard.py
|-- mlops/
|   |-- __init__.py
|   |-- drift.py
|   |-- monitoring.py
|   `-- pipeline_gates.py
|-- models/
|   |-- cancel_mlp.pt
|   |-- cancel_pipeline.joblib
|   |-- cancel_threshold.json
|   `-- eta_pipeline.joblib
|-- prompts/
|   |-- judge_rubric.txt
|   |-- rag_answer.txt
|   |-- triage_few_shot.txt
|   `-- triage_zero_shot.txt
|-- reports/
|   |-- partA_data_audit.md
|   |-- partB_eta_model.md
|   |-- partB_cancel_risk.md
|   |-- partB_neural_challenger.md
|   |-- partC_customer_intelligence.md
|   |-- partD_support_assistant.md
|   `-- partE_serving_and_responsible_ai.md
|-- scripts/
|   |-- partA_clean_and_audit.py
|   |-- partB_eta_model.py
|   |-- partB_cancel_risk.py
|   |-- partB_neural_challenger.py
|   |-- partC_customer_intelligence.py
|   |-- partD_build_index.py
|   |-- partD_support_assistant.py
|   `-- partE_run_checks.py
|-- src/
|   |-- cleaning.py
|   |-- customer_intelligence.py
|   `-- features.py
|-- tests/
|   `-- api_checks.py
|-- Dockerfile
|-- README.md
`-- requirements.txt
```

## Setup & Reproduction Commands

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe data/generate_data.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_eta_model.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_cancel_risk.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_neural_challenger.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partC_customer_intelligence.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partD_build_index.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partD_support_assistant.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe tests/api_checks.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partE_run_checks.py
```

### Linux / macOS
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python data/generate_data.py
PYTHONPATH=. .venv/bin/python scripts/partA_clean_and_audit.py
PYTHONPATH=. .venv/bin/python scripts/partB_eta_model.py
PYTHONPATH=. .venv/bin/python scripts/partB_cancel_risk.py
PYTHONPATH=. .venv/bin/python scripts/partB_neural_challenger.py
PYTHONPATH=. .venv/bin/python scripts/partC_customer_intelligence.py
PYTHONPATH=. .venv/bin/python scripts/partD_build_index.py
PYTHONPATH=. .venv/bin/python scripts/partD_support_assistant.py
PYTHONPATH=. .venv/bin/python tests/api_checks.py
PYTHONPATH=. .venv/bin/python scripts/partE_run_checks.py
```

### Serving Locally or via Docker
```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
```
```bash
docker build -t zomato-order-intelligence .
docker run -p 8000:8000 zomato-order-intelligence
```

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

## Other Files in `data/`

- `data/restaurants.csv`: 240 restaurant profiles (`restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier`).
- `data/customers.csv`: 1,800 customer profiles across 3 latent segments (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`).
- `data/anomaly_truth.csv`: Ground-truth `order_id` labels for the 120 injected extreme-basket anomaly orders.
- `data/interactions.csv`: 19,694 user-restaurant rating pairs (`user_id`, `restaurant_id`, `rating`) for collaborative filtering.
- `data/tickets.csv`: 600 labeled support ticket texts (`ticket_id`, `text`, `category`) across 6 support categories.
- `data/help_center.json`: 18 policy documents (`doc_id`, `text`) used for help-center retrieval and RAG grounding.
- `data/golden_set.json`: 16 evaluation question-to-document pairs (`question`, `expected_doc_id`) for retrieval and judge benchmarking.
- `data/oos_questions.json`: 10 out-of-scope questions used to calibrate abstention thresholds and guardrail refusals.
- `data/train.csv`: 80% stratified training split (`9,568` rows) with train-only IQR `is_value_outlier` flag and un-imputed missing values preserved.
- `data/test.csv`: 20% stratified test split (`2,392` rows) with train-only IQR `is_value_outlier` flag and un-imputed missing values preserved.
- `data/train_imputed.csv`: Training split imputed with train-only numeric medians and `weather` mode (zero missing values).
- `data/test_imputed.csv`: Test split imputed with training numeric medians and `weather` mode (zero missing values).
