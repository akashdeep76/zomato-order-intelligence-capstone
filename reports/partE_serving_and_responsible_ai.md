# Part E — Serving, MLOps, Drift & Responsible AI Report

- Random seed: 42

## 1. FastAPI Serving, Guardrails & Offline-vs-Online Parity

| Check | Result | Status |
| --- | --- | --- |
| Parity Sample Size (data/test.csv, seed=42) | 20 | PASS |
| Max ETA Diff (offline vs /predict/eta) | 0.00e+00 | PASS (<= 1e-6) |
| Max Cancel Prob Diff (offline vs /predict/cancel) | 1.11e-16 | PASS (<= 1e-6) |
| Binary Cancel Prediction Match | 100.0% | PASS (100%) |
| JSONL Logged Requests (logs/predictions.jsonl) | 52 | PASS (>= 50) |

| /support/ask Case | Abstained | Cited Docs | Guardrail Flags |
| --- | --- | --- | --- |
| valid_policy | False | ZPOL-DL-01 | GROUNDED_PASS |
| pii_masking | False | ZPOL-RF-02 | PII_EMAIL_MASKED, PII_PHONE_MASKED, GROUNDED_PASS |
| prompt_injection | True | - | PROMPT_INJECTION, BLOCKED_AT_INPUT |
| oos_query | True | - | GROUNDED_ABSTENTION |

## 2. MLOps Automated Release Gates (mlops/pipeline_gates.py)

| Gate | Measured | Threshold | Status |
| --- | --- | --- | --- |
| Required Artifacts Present | 4/4 found | 4/4 present | PASS |
| Model Size Limit (< 25 MB) | max=0.0680 MB | < 25.0 MB | PASS |
| ETA Test Quality (RMSE & R2) | RMSE=4.9167, R2=0.8889 | RMSE <= 5.50, R2 >= 0.85 | PASS |
| Cancel Risk Quality (AUC & Cost) | AUC=0.8117, Cost=12225 < 13710 | AUC >= 0.78, OptCost < DefaultCost | PASS |
| Prohibited Files Check (.ipynb/img/pdf) | 0 found | 0 prohibited files | PASS |

## 3. Prediction Log Monitoring (mlops/monitoring.py)

| Endpoint | Requests | Error Rate | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- | --- | --- |
| /predict/cancel | 20 | 0.0000 | 9.95 | 11.37 | 12.04 |
| /predict/eta | 20 | 0.0000 | 9.44 | 11.43 | 11.68 |
| /support/ask | 12 | 0.0000 | 44.41 | 74.55 | 83.02 |
| ALL | 52 | 0.0000 | 10.04 | 57.05 | 75.32 |

## 4. Feature Drift Audit (KS-Test & PSI, mlops/drift.py)

### 4a. Holdout (train.csv vs test.csv)

| Feature | Type | KS Stat | KS p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| distance_km | continuous | 0.0142 | 8.4707e-01 | 0.0031 | OK |
| prep_time_min | continuous | 0.0144 | 8.3238e-01 | 0.0030 | OK |
| rider_load | continuous | 0.0048 | 1.0000e+00 | 0.0009 | OK |
| order_value_inr | continuous | 0.0133 | 8.8611e-01 | 0.0017 | OK |
| items | continuous | 0.0080 | 9.9962e-01 | 0.0007 | OK |
| weather | categorical | - | - | 0.0007 | OK |
| city | categorical | - | - | 0.0023 | OK |
| payment_mode | categorical | - | - | 0.0012 | OK |

### 4b. Synthetic Drifted Batch (seed=42)

| Feature | Type | KS Stat | KS p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| distance_km | continuous | 0.1459 | 1.2262e-34 | 0.1297 | DRIFT_ALERT |
| prep_time_min | continuous | 0.2374 | 2.6489e-92 | 0.3221 | DRIFT_ALERT |
| rider_load | continuous | 0.0048 | 1.0000e+00 | 0.0009 | OK |
| order_value_inr | continuous | 0.0133 | 8.8611e-01 | 0.0017 | OK |
| items | continuous | 0.0080 | 9.9962e-01 | 0.0007 | OK |
| weather | categorical | - | - | 0.4357 | DRIFT_ALERT |
| city | categorical | - | - | 0.0023 | OK |
| payment_mode | categorical | - | - | 0.0012 | OK |

## 5. Fairness Audit on data/test.csv (Cancel Threshold = 0.6400)

### Slice: `city`

| city | Count | ETA MAE | ETA RMSE | Cancel FPR | Cancel FNR | Selection Rate |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 3.4660 | 4.6154 | 0.1381 | 0.4848 | 0.1622 |
| Delhi | 450 | 3.3547 | 4.7299 | 0.1059 | 0.4400 | 0.1311 |
| Hyderabad | 426 | 3.4053 | 4.9297 | 0.1184 | 0.3103 | 0.1573 |
| Mumbai | 525 | 3.5418 | 4.8154 | 0.1875 | 0.3103 | 0.2152 |
| Pune | 473 | 3.8361 | 5.4785 | 0.1181 | 0.4634 | 0.1543 |

### Slice: `payment_mode`

| payment_mode | Count | ETA MAE | ETA RMSE | Cancel FPR | Cancel FNR | Selection Rate |
| --- | --- | --- | --- | --- | --- | --- |
| card | 466 | 3.3057 | 4.7039 | 0.0948 | 0.4783 | 0.1159 |
| cod | 482 | 3.6508 | 5.2361 | 0.3484 | 0.2222 | 0.4046 |
| upi | 1227 | 3.5489 | 4.8547 | 0.0867 | 0.5323 | 0.1059 |
| wallet | 217 | 3.5708 | 4.9793 | 0.0673 | 0.6667 | 0.0783 |

### Max Group Disparity Summary (Max - Min across Slice Groups)

| Slice Attribute | ETA MAE Gap | ETA RMSE Gap | Cancel FPR Gap | Cancel FNR Gap | Selection Rate Gap |
| --- | --- | --- | --- | --- | --- |
| city | 0.4815 | 0.8631 | 0.0816 | 0.1745 | 0.0841 |
| payment_mode | 0.3452 | 0.5322 | 0.2811 | 0.4444 | 0.3262 |
