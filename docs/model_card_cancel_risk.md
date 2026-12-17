# Model Card — Stage 2 Cancellation Risk (`models/cancel_pipeline.joblib`)

## Overview
- **Task:** Predict order cancellation risk (`cancelled` in `{0, 1}`) before dispatch so high-risk orders can receive proactive intervention.
- **Champion Model:** `LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)` (`run_id=cancel_01`) wrapped in `imblearn.pipeline.Pipeline`.
- **Challenger Evaluated (Stage 3):** PyTorch `CancelMLP` (`models/cancel_mlp.pt`, `0.0680 MB`), which scored Test ROC-AUC `0.7989` and Total Business Cost `INR 13,020.00` vs. Champion's `0.8117` and `INR 12,225.00`.
- **Artifact Sizes:** `models/cancel_pipeline.joblib` (`0.0092 MB`), `models/cancel_threshold.json` (`862` bytes).

## Training Data & Leakage Controls
- **Class Balance:** `6.54%` positive in `data/train.csv` (`626/9,568`), `6.56%` positive in `data/test.csv` (`157/2,392`).
- **Leakage Exclusion:** `refund_issued` (post-outcome refund indicator) and `delivery_time_min` are strictly excluded and programmatically asserted absent. Including `refund_issued` inflated baseline ROC-AUC from `0.8122` to `0.9980`.

## Cost-Based Operating Point & Performance
- **Business Cost Function:** `120 * FN + 15 * FP` (INR).
- **Optimal Threshold (OOF train sweep `0.05..0.95`):** `0.6400`.
- **Test Metrics (`n=2,392`):**
  - `ROC-AUC = 0.8117`, `PR-AUC = 0.3233`
  - At `0.6400`: `Precision = 0.2348`, `Recall = 0.5924`, `F1 = 0.3363`, `FN = 64`, `FP = 303`, **Total Cost = `INR 12,225.00`** (`INR 1,485.00` / `10.83%` savings vs. `0.50` default).

## Explainability & Fairness
- **SHAP Additivity:** Verified on 200 test samples (`max |base + sum(shap) - raw_margin| = 2.66e-15 < 1e-4`).
- **Fairness Considerations:** `payment_mode == cod` carries a genuine cancellation risk signal (`chi2` dependency in Part A and top-5 SHAP driver), causing higher selection rate on COD orders. Group FPR/FNR/Selection Rate disparities across `city` and `payment_mode` are audited in `reports/partE_serving_and_responsible_ai.md` and interventions should remain supportive (e.g., confirmation nudges) rather than punitive.
