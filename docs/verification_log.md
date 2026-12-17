# End-to-End Verification Log (Parts A–E)

Full sequential clean run executed inside `D:\Massai\zomato-order-intelligence-capstone` using `.\.venv\Scripts\python.exe` (Python `3.11.16`) with `$env:PYTHONPATH="."`. Every script exited with code `0` and passed all assertions.

## 1. Sequential Execution Log (1 -> 10)

| Order | Script | Command (Windows PowerShell) | Exit Code | Runtime | Headline Verified Metrics | Report / Artifact |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `data/generate_data.py` | `.\.venv\Scripts\python.exe data/generate_data.py` | `0` | `0.79s` | `12,400` raw orders (`12,000` unique, `400` duplicates), `240` restaurants, `1,800` customers, `19,694` interactions, `600` tickets, `18` docs, `16` golden queries | `data/*` |
| 2 | `scripts/partA_clean_and_audit.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py` | `0` | `1.57s` | `11,960` cleaned rows (`9,568` train / `2,392` test); `0` left-only merges; NumPy parity diff `1.07e-13`; all 4 hypothesis tests passed | `reports/partA_data_audit.md` |
| 3 | `scripts/partB_eta_model.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_eta_model.py` | `0` | `15.68s` | Full rank `32/32` (cond `9.94`); 14 runs / 7 families; Winner `eta_06` (`Lasso`, `alpha=0.05`): CV RMSE `4.7960`, Test RMSE `4.9167`, MAE `3.5241`, R2 `0.8889`; reload diff `0.00e+00` | `reports/partB_eta_model.md`, `models/eta_pipeline.joblib` |
| 4 | `scripts/partB_cancel_risk.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_cancel_risk.py` | `0` | `12.83s` | Leakage audit (`0.9980` vs `0.8122` AUC); 6 runs; Winner `cancel_01` (`LogReg+class_weight`): CV AUC `0.7866`, Test AUC `0.8117`, Opt Thr `0.6400`, Test Cost `INR 12,225.00` (`INR 1,485.00` / `10.83%` savings); SHAP additivity diff `2.66e-15` | `reports/partB_cancel_risk.md`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json` |
| 5 | `scripts/partB_neural_challenger.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_neural_challenger.py` | `0` | `8.22s` | `CancelMLP` (`torch 2.5.1+cpu`, best epoch `26`, val loss `0.9820`); Opt Thr `0.6900`, Test AUC `0.7989`, Test Cost `INR 13,020.00`; reload diff `0.00e+00` | `reports/partB_neural_challenger.md`, `models/cancel_mlp.pt` |
| 6 | `scripts/partC_customer_intelligence.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partC_customer_intelligence.py` | `0` | `3.05s` | KMeans optimal `K=3` (Sil `0.7057`, Dunn `0.3342`); PCA PC1+PC2 `93.87%` var; Isolation Forest `F1=1.0000`; Item-CF RMSE `0.7799` vs `1.1782` baseline (`HitRate@5=0.2386`) | `reports/partC_customer_intelligence.md` |
| 7 | `scripts/partD_build_index.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partD_build_index.py` | `0` | `39.22s` | Indexed `18` `<doc_id>: <text>` policy docs into `chroma_store/help_center` (`cosine`) | `chroma_store/` |
| 8 | `scripts/partD_support_assistant.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partD_support_assistant.py` | `0` | `7.28s` | Triage Zero-Shot `Acc=0.9500` / Few-Shot `0.8300`; Cross-Encoder `MRR=0.8214` (exact IDs rank `1`); Thr `0.30` (`1.0000` combined acc); 6/6 guardrail tests PASS; Judge overall `4.47/5.00` | `reports/partD_support_assistant.md` |
| 9 | `tests/api_checks.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe tests/api_checks.py` | `0` | `6.64s` | `20`-row parity diff: ETA `0.00e+00`, Cancel Prob `1.11e-16`, `100.0%` binary match; `52` requests logged to `logs/predictions.jsonl` | `logs/predictions.jsonl` |
| 10 | `scripts/partE_run_checks.py` | `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partE_run_checks.py` | `0` | `7.59s` | 5/5 release gates PASS; P50 `9.13ms` / P95 `47.83ms` / P99 `58.27ms` (`0.0000` err); holdout PSI `<=0.0031`, synthetic drift alerts triggered; city/payment fairness gaps logged | `reports/partE_serving_and_responsible_ai.md` |

## 2. Model Artifact Sizes (`models/`)

| Artifact | Size (Bytes) | Size (MB) | Limit (< 25 MB) |
| --- | --- | --- | --- |
| `models/eta_pipeline.joblib` | `9425` | `0.0090` | PASS |
| `models/cancel_pipeline.joblib` | `9650` | `0.0092` | PASS |
| `models/cancel_threshold.json` | `862` | `0.0008` | PASS |
| `models/cancel_mlp.pt` | `71330` | `0.0680` | PASS |

## 3. Repository Hygiene Checks

- **Prohibited Files (`.ipynb`, `.png`, `.jpg`, `.jpeg`, `.gif`, `.svg`, `.pdf`):** `0` found across repository (excluding `.venv/` and `.git/`).
- **External Links (HTTP/HTTPS URLs in `README.md`, `reports/*.md`, `docs/*.md`):** `0` found.
- **`data/generate_data.py` Seed Check:** `np.random.default_rng(2026)` unmodified.
- **Git Ignore Hygiene:** `.venv/`, `logs/`, `chroma_store/`, `GEMINI.md`, `.agents/` properly ignored (no untracked junk in `git status`).
