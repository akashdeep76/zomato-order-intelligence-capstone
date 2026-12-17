# Part B — Stage 3: PyTorch MLP Challenger Report

- Inner Train: 7654 (pos=501, 0.0655) | Inner Val: 1914 (pos=125, 0.0653) | Test: 2392 (pos=157, 0.0656)
- Seeds fixed: random/numpy/torch = 42 | Feature count = 32
- `data/train.csv` SHA-256: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

## 1. PyTorch MLP Architecture & Training Log

- Architecture: `Input(32) -> [Linear(64)->BN->ReLU->Drop(0.25)] -> [Linear(32)->BN->ReLU->Drop(0.25)] -> Linear(1)`
- Initialization: He normal (`kaiming_normal_`, `nonlinearity='relu'`) | BatchNorm1d strictly before ReLU (verified)
- Loss: `BCEWithLogitsLoss(pos_weight=14.2774)` | Early stopping patience=7 | Best epoch=26 (val_loss=0.9820) | Runtime=3.42s

| Epoch | Train Loss | Val Loss | Val ROC-AUC | Checkpoint Status |
| --- | --- | --- | --- | --- |
| 1 | 1.2733 | 1.1770 | 0.7644 | BEST |
| 2 | 1.1877 | 1.1069 | 0.7949 | BEST |
| 3 | 1.1443 | 1.0653 | 0.8031 | BEST |
| 4 | 1.1307 | 1.0395 | 0.8095 | BEST |
| 5 | 1.1032 | 1.0222 | 0.8105 | BEST |
| 6 | 1.1007 | 1.0114 | 0.8147 | BEST |
| 7 | 1.0683 | 1.0073 | 0.8145 | BEST |
| 8 | 1.0709 | 1.0061 | 0.8123 | BEST |
| 9 | 1.0443 | 1.0025 | 0.8126 | BEST |
| 10 | 1.0525 | 1.0018 | 0.8111 | BEST |
| 11 | 1.0413 | 0.9944 | 0.8152 | BEST |
| 13 | 1.0195 | 0.9895 | 0.8155 | BEST |
| 18 | 1.0044 | 0.9893 | 0.8144 | BEST |
| 19 | 0.9906 | 0.9822 | 0.8176 | BEST |
| 20 | 0.9884 | 0.9822 | 0.8176 | BEST |
| 26 | 0.9709 | 0.9820 | 0.8185 | BEST |
| 33 | 0.9384 | 0.9953 | 0.8140 | wait (7/7) |

## 2. Validation Cost Threshold Tuning & MLP Test Performance

- Validation optimal threshold (sweep 0.05..0.95): `0.6900` (val min cost: INR 8970.00)
- MLP Test ROC-AUC: `0.7989` | Test PR-AUC: `0.3085`

| MLP Test Threshold | Precision | Recall | F1 | FN | FP | Total Cost (INR) |
| --- | --- | --- | --- | --- | --- | --- |
| Default (0.5000) | 0.1596 | 0.7452 | 0.2629 | 40 | 616 | 14040.00 |
| Optimal (0.6900) | 0.2343 | 0.5223 | 0.3235 | 75 | 268 | 13020.00 |

## 3. Stage 2 Champion vs. Stage 3 PyTorch MLP Challenger (Test Set)

| Metric | Stage 2 Champion (LogisticRegression+class_weight) | Stage 3 Challenger (PyTorch CancelMLP) |
| --- | --- | --- |
| Test ROC-AUC | 0.8117 | 0.7989 |
| Test PR-AUC | 0.3233 | 0.3085 |
| Optimal Threshold | 0.6400 | 0.6900 |
| Precision @ Opt Thr | 0.2348 | 0.2343 |
| Recall @ Opt Thr | 0.5924 | 0.5223 |
| F1 @ Opt Thr | 0.3363 | 0.3235 |
| False Negatives (FN) | 64 | 75 |
| False Positives (FP) | 303 | 268 |
| Total Business Cost (INR) | 12225.00 | 13020.00 |
| Artifact Path | models/cancel_pipeline.joblib | models/cancel_mlp.pt |
| Artifact Size | 0.0092 MB | 0.0680 MB |

## 4. Checkpoint Verification & Conclusion

- Checkpoint saved: `models/cancel_mlp.pt` (0.0680 MB < 25 MB PASS)
- Reload verification (`weights_only=True` + metadata reconstruction): max |prob diff| = 0.00e+00 (<= 1e-6 PASS)
- Cost/AUC Comparison Winner: Stage 2 Champion (`LogisticRegression+class_weight`)
