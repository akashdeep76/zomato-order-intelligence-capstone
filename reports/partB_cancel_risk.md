# Part B — Stage 2: Cancellation Risk Classification Report

- Train rows: 9568 | Test rows: 2392 | Seed: 42
- `data/train.csv` SHA-256 (`data_version`): `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

## 1. Class Imbalance & Leakage Audit

| Split | Total Rows | Cancelled (1) | Fulfilled (0) | Cancel Rate |
| --- | --- | --- | --- | --- |
| train.csv | 9568 | 626 | 8942 | 0.0654 (6.54%) |
| test.csv | 2392 | 157 | 2235 | 0.0656 (6.56%) |

| Baseline Variant | Test ROC-AUC | Test F1 (thr=0.50) | Leakage Verdict |
| --- | --- | --- | --- |
| WITH `refund_issued` (Leaky) | 0.9980 | 0.9273 | LEAKY (post-outcome feature) |
| WITHOUT `refund_issued` (Clean) | 0.8122 | 0.1136 | CLEAN (excluded) |

- Assertion PASS: `refund_issued` and `delivery_time_min` are strictly excluded from all downstream feature sets and pipelines.

## 2. 5-Fold Stratified CV Comparison (SMOTE & Imbalance Strategies)

| run_id | model | cv_roc_auc | cv_pr_auc | cv_f1 | test_roc_auc | test_pr_auc | test_f1 | runtime_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cancel_01 | LogisticRegression+class_weight | 0.7866 | 0.2523 | 0.2533 | 0.8117 | 0.3233 | 0.2706 | 0.544 |
| cancel_02 | LogisticRegression+SMOTE | 0.7855 | 0.2509 | 0.2476 | 0.8088 | 0.3181 | 0.2657 | 0.707 |
| cancel_03 | RandomForest+SMOTE | 0.7584 | 0.2125 | 0.2578 | 0.7674 | 0.2262 | 0.2453 | 3.045 |
| cancel_04 | XGBoost+scale_pos_weight | 0.7747 | 0.2503 | 0.2685 | 0.7916 | 0.3128 | 0.2932 | 1.117 |
| cancel_05 | XGBoost+SMOTE | 0.7620 | 0.2361 | 0.1620 | 0.7834 | 0.2644 | 0.1562 | 1.395 |
| cancel_06 | XGBoost+scale_pos_weight_tuned | 0.7838 | 0.2611 | 0.2652 | 0.8033 | 0.3314 | 0.2788 | 0.988 |

## 3. Cost-Based Threshold Tuning (FN = INR 120, FP = INR 15)

- Winning pipeline (max CV ROC-AUC): `cancel_01` (`LogisticRegression+class_weight`)
- OOF train optimal threshold (sweep 0.05..0.95): `0.6400` (OOF min cost: INR 52335.00)

| Test Threshold | Precision | Recall | F1 | FN | FP | Total Cost (INR) |
| --- | --- | --- | --- | --- | --- | --- |
| Default (0.5000) | 0.1659 | 0.7325 | 0.2706 | 42 | 578 | 13710.00 |
| Optimal (0.6400) | 0.2348 | 0.5924 | 0.3363 | 64 | 303 | 12225.00 |

- Test Cost Savings vs. 0.50: INR 1485.00 (10.83% reduction)

## 4. SHAP Explainability & Additivity Verification

- Test sample slice size: 200 (seed=42)
- SHAP base_value: -0.488124
- SHAP additivity max |base_value + sum(shap) - raw_margin|: 2.66e-15 (< 1e-4 PASS)

| Rank | Feature | Mean |SHAP| |
| --- | --- | --- |
| 1 | items | 0.590246 |
| 2 | distance_km | 0.473646 |
| 3 | value_per_item | 0.386180 |
| 4 | rider_load | 0.373674 |
| 5 | payment_mode_cod | 0.359991 |
| 6 | order_value_inr | 0.349212 |
| 7 | promo_used | 0.286360 |
| 8 | avg_prep_min | 0.156813 |
| 9 | is_heavy_rain | 0.152141 |
| 10 | day_of_week | 0.145462 |

## 5. Pipeline Artifact & Reload Verification

| Attribute | Value |
| --- | --- |
| Winning Run ID | cancel_01 |
| Model | LogisticRegression+class_weight |
| CV ROC-AUC / PR-AUC / F1 | 0.7866 / 0.2523 / 0.2533 |
| Test ROC-AUC / PR-AUC / F1@0.50 | 0.8117 / 0.3233 / 0.2706 |
| Pipeline Artifact | models/cancel_pipeline.joblib |
| Threshold Artifact | models/cancel_threshold.json |
| Artifact Size | 0.0092 MB (< 25 MB PASS) |
| Reload Max Proba Diff | 0.00e+00 (<= 1e-6 PASS) |
