# Architecture Decision Records (Parts A–E)

## ADR-01: Train-Only Pre-Split Boundary & Exact Dual Timestamp Parsing (Part A)
- **Decision:** Perform the 80/20 stratified split on `cancelled` BEFORE computing IQR fences (`is_value_outlier`), numeric medians, or `weather` mode, and parse `order_ts` strictly with `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`.
- **Rationale:** Prevents distribution/fence leakage from held-out test orders and avoids ambiguous `format="mixed"` date swaps (`DD/MM` vs `MM/DD`).

## ADR-02: Full-Rank Feature Engineering Without Weather OHE Duplication (Part B Stage 1)
- **Decision:** Encode `weather` via `is_heavy_rain` (in `NUMERIC_FEATURES`) plus a single `weather_rain` indicator in `ColumnTransformer`, and use train-only `restaurant_freq` and `customer_freq` instead of `city_freq`.
- **Rationale:** OHE `weather` (`drop="first"`) alongside `is_heavy_rain` or centered `city_freq` alongside centered `city` OHE creates exact linear dependence. Keeping orthogonal indicators yields rank `32/32` (condition number `9.94`) and allows linear/regularized models (`Lasso`, `Ridge`) to achieve `R2 = 0.8889`.

## ADR-03: Leak-Free Imbalanced CV & Cost-Optimal Threshold Tuning (Part B Stages 2–3)
- **Decision:** Place `SMOTE(random_state=42)` and preprocessing inside `imblearn.pipeline.Pipeline` per `StratifiedKFold` training fold, select Champion via CV ROC-AUC (`LogisticRegression+class_weight`), and tune probability threshold on OOF train probabilities (`0.6400`) rather than `0.50` or `test.csv`.
- **Rationale:** Eliminates synthetic-sample leakage across folds, handles 14.3:1 class imbalance, and aligns predictions with asymmetric business costs (`FN = INR 120`, `FP = INR 15`). Retained Stage 2 Champion over Stage 3 PyTorch MLP (`INR 12,225` vs `INR 13,020`).

## ADR-04: Unsupervised Isolation Forest & User-Centered Item CF (Part C)
- **Decision:** Standardize `[items, order_value_inr]` before `IsolationForest(contamination=0.01)`, and build Item-Based CF with global-mean-centered cosine similarity (`k=20` neighbors) over per-user 80/20 splits.
- **Rationale:** Achieves `F1 = 1.0000` on injected anomalies and reduces rating RMSE from `1.1782` (global mean) to `0.7799`.

## ADR-05: Hybrid RRF + Cross-Encoder Reranking & Guardrail-Wrapped RAG (Part D)
- **Decision:** Combine Dense ChromaDB (`all-MiniLM-L6-v2`) + BM25 via RRF (`k=60`), rerank top-5 with `cross-encoder/ms-marco-MiniLM-L-6-v2`, enforce `0.30` Dense similarity abstention threshold, and use a deterministic grounded extractive generator inside `input_guard -> retriever -> generator -> output_guard`.
- **Rationale:** Cross-Encoder reranking achieves highest `MRR = 0.8214` (resolving exact-ID queries `ZPOL-GC-04` and `ZF-330` at rank 1), `0.30` threshold yields `100%` in-scope/OOS separation, and extractive grounding guarantees `Faithfulness = 5.00` and `Safety/Compliance = 5.00` on CPU with zero hallucination.

## ADR-06: FastAPI Serving with Exact Pipeline Parity & Automated MLOps Gates (Part E)
- **Decision:** Serve raw-DataFrame sklearn/imblearn pipelines directly in FastAPI, log every request to `logs/predictions.jsonl`, and enforce `< 25 MB` model size, `<= 1e-6` offline-vs-online parity, KS/PSI drift monitoring, and group fairness slicing via `scripts/partE_run_checks.py`.
- **Rationale:** Eliminates train-serving skew (`0.00` parity discrepancy) and blocks regressions before deployment.
