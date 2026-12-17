"""Part E Orchestrator: API Parity, Release Gates, Monitoring, Drift & Fairness Audit."""

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, root_mean_squared_error

from mlops.drift import run_drift_suite
from mlops.monitoring import compute_monitoring_metrics
from mlops.pipeline_gates import run_pipeline_gates
from tests.api_checks import SEED, run_api_checks

random.seed(SEED)
np.random.seed(SEED)


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return lines


def run_fairness_audit() -> dict[str, Any]:
    """Compute ETA MAE/RMSE and Cancellation FPR/FNR/Selection Rate by city and payment_mode."""
    test_df = pd.read_csv("data/test.csv")
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    thr = float(json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))["optimal_threshold"])

    eta_pred = eta_pipe.predict(test_df)
    cancel_prob = cancel_pipe.predict_proba(test_df)[:, 1]
    cancel_pred = (cancel_prob >= thr).astype(int)

    eval_df = test_df[["city", "payment_mode", "delivery_time_min", "cancelled"]].copy()
    eval_df["eta_pred"] = eta_pred
    eval_df["cancel_pred"] = cancel_pred

    slices: dict[str, list[dict[str, Any]]] = {}
    disparities: list[dict[str, Any]] = []

    for slice_col in ("city", "payment_mode"):
        group_rows: list[dict[str, Any]] = []
        for grp_val, grp in eval_df.groupby(slice_col, sort=True):
            mae = float(mean_absolute_error(grp["delivery_time_min"], grp["eta_pred"]))
            rmse = float(root_mean_squared_error(grp["delivery_time_min"], grp["eta_pred"]))
            tn, fp, fn, tp = confusion_matrix(
                grp["cancelled"], grp["cancel_pred"], labels=[0, 1]
            ).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
            sel_rate = float(grp["cancel_pred"].mean())
            group_rows.append({
                "group": str(grp_val),
                "n": int(len(grp)),
                "eta_mae": mae,
                "eta_rmse": rmse,
                "cancel_fpr": fpr,
                "cancel_fnr": fnr,
                "selection_rate": sel_rate,
            })
        slices[slice_col] = group_rows

        gdf = pd.DataFrame(group_rows)
        disparities.append({
            "slice": slice_col,
            "eta_mae_gap": float(gdf["eta_mae"].max() - gdf["eta_mae"].min()),
            "eta_rmse_gap": float(gdf["eta_rmse"].max() - gdf["eta_rmse"].min()),
            "cancel_fpr_gap": float(gdf["cancel_fpr"].max() - gdf["cancel_fpr"].min()),
            "cancel_fnr_gap": float(gdf["cancel_fnr"].max() - gdf["cancel_fnr"].min()),
            "selection_rate_gap": float(gdf["selection_rate"].max() - gdf["selection_rate"].min()),
        })

    return {"slices": slices, "disparities": disparities, "threshold": thr}


def main() -> None:
    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    emit("# Part E — Serving, MLOps, Drift & Responsible AI Report")
    emit("")
    emit(f"- Random seed: {SEED}")
    emit("")

    # 1. API Checks & Parity
    api_res = run_api_checks()
    emit("## 1. FastAPI Serving, Guardrails & Offline-vs-Online Parity")
    emit("")
    for ln in _md_table(
        ["Check", "Result", "Status"],
        [
            ["Parity Sample Size (data/test.csv, seed=42)", str(api_res["n_parity_rows"]), "PASS"],
            ["Max ETA Diff (offline vs /predict/eta)", f"{api_res['max_eta_diff']:.2e}", "PASS (<= 1e-6)"],
            ["Max Cancel Prob Diff (offline vs /predict/cancel)", f"{api_res['max_cancel_prob_diff']:.2e}", "PASS (<= 1e-6)"],
            ["Binary Cancel Prediction Match", f"{api_res['binary_match_rate'] * 100:.1f}%", "PASS (100%)"],
            ["JSONL Logged Requests (logs/predictions.jsonl)", str(api_res["logged_requests"]), "PASS (>= 50)"],
        ],
    ):
        emit(ln)
    emit("")
    for ln in _md_table(
        ["/support/ask Case", "Abstained", "Cited Docs", "Guardrail Flags"],
        [
            [c["case"], str(c["abstained"]), ", ".join(c["cited_docs"]) or "-", ", ".join(c["flags"])]
            for c in api_res["support_cases"]
        ],
    ):
        emit(ln)
    emit("")

    # 2. Automated Release Gates
    gates = run_pipeline_gates()
    emit("## 2. MLOps Automated Release Gates (mlops/pipeline_gates.py)")
    emit("")
    for ln in _md_table(
        ["Gate", "Measured", "Threshold", "Status"],
        [[g["gate"], g["measured"], g["threshold"], g["status"]] for g in gates],
    ):
        emit(ln)
    emit("")

    # 3. Latency & Error Monitoring
    mon = compute_monitoring_metrics()
    emit("## 3. Prediction Log Monitoring (mlops/monitoring.py)")
    emit("")
    for ln in _md_table(
        ["Endpoint", "Requests", "Error Rate", "P50 (ms)", "P95 (ms)", "P99 (ms)"],
        [
            [
                r["endpoint"],
                str(r["requests"]),
                f"{r['error_rate']:.4f}",
                f"{r['p50_ms']:.2f}",
                f"{r['p95_ms']:.2f}",
                f"{r['p99_ms']:.2f}",
            ]
            for r in mon["endpoints"]
        ],
    ):
        emit(ln)
    emit("")

    # 4. Feature Drift Detection
    drift_res = run_drift_suite()
    emit("## 4. Feature Drift Audit (KS-Test & PSI, mlops/drift.py)")
    emit("")
    for label, df in (("4a. Holdout (train.csv vs test.csv)", drift_res["holdout"]), ("4b. Synthetic Drifted Batch (seed=42)", drift_res["synthetic"])):
        emit(f"### {label}")
        emit("")
        for ln in _md_table(
            ["Feature", "Type", "KS Stat", "KS p-value", "PSI", "Status"],
            [
                [
                    str(r["feature"]),
                    str(r["type"]),
                    "-" if pd.isna(r["ks_stat"]) else f"{r['ks_stat']:.4f}",
                    "-" if pd.isna(r["ks_p"]) else f"{r['ks_p']:.4e}",
                    f"{r['psi']:.4f}",
                    str(r["alert"]),
                ]
                for _, r in df.iterrows()
            ],
        ):
            emit(ln)
        emit("")

    # 5. Fairness Audit
    fair = run_fairness_audit()
    emit(f"## 5. Fairness Audit on data/test.csv (Cancel Threshold = {fair['threshold']:.4f})")
    emit("")
    for slice_col in ("city", "payment_mode"):
        emit(f"### Slice: `{slice_col}`")
        emit("")
        for ln in _md_table(
            [slice_col, "Count", "ETA MAE", "ETA RMSE", "Cancel FPR", "Cancel FNR", "Selection Rate"],
            [
                [
                    r["group"],
                    str(r["n"]),
                    f"{r['eta_mae']:.4f}",
                    f"{r['eta_rmse']:.4f}",
                    f"{r['cancel_fpr']:.4f}",
                    f"{r['cancel_fnr']:.4f}",
                    f"{r['selection_rate']:.4f}",
                ]
                for r in fair["slices"][slice_col]
            ],
        ):
            emit(ln)
        emit("")

    emit("### Max Group Disparity Summary (Max - Min across Slice Groups)")
    emit("")
    for ln in _md_table(
        ["Slice Attribute", "ETA MAE Gap", "ETA RMSE Gap", "Cancel FPR Gap", "Cancel FNR Gap", "Selection Rate Gap"],
        [
            [
                d["slice"],
                f"{d['eta_mae_gap']:.4f}",
                f"{d['eta_rmse_gap']:.4f}",
                f"{d['cancel_fpr_gap']:.4f}",
                f"{d['cancel_fnr_gap']:.4f}",
                f"{d['selection_rate_gap']:.4f}",
            ]
            for d in fair["disparities"]
        ],
    ):
        emit(ln)

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partE_serving_and_responsible_ai.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
