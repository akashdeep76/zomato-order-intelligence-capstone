"""Automated MLOps release gate checks for artifacts, model quality, and repo hygiene."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score, root_mean_squared_error

REQUIRED_ARTIFACTS = [
    "models/eta_pipeline.joblib",
    "models/cancel_pipeline.joblib",
    "models/cancel_threshold.json",
    "models/cancel_mlp.pt",
]
PROHIBITED_EXTS = {".ipynb", ".png", ".jpg", ".jpeg", ".pdf"}
IGNORED_DIRS = {".venv", ".git", "chroma_store", "__pycache__"}


def run_pipeline_gates() -> list[dict[str, Any]]:
    """Verify artifact existence, <25 MB size limits, test quality thresholds, and repo hygiene."""
    gates: list[dict[str, Any]] = []

    # Gate 1: Required artifacts exist
    missing = [p for p in REQUIRED_ARTIFACTS if not Path(p).exists()]
    gates.append({
        "gate": "Required Artifacts Present",
        "measured": f"{len(REQUIRED_ARTIFACTS) - len(missing)}/{len(REQUIRED_ARTIFACTS)} found",
        "threshold": "4/4 present",
        "status": "PASS" if not missing else "FAIL",
    })

    # Gate 2: All files in models/ strictly < 25 MB
    model_files = [p for p in Path("models").iterdir() if p.is_file()]
    max_mb = max((p.stat().st_size / (1024 * 1024) for p in model_files), default=0.0)
    gates.append({
        "gate": "Model Size Limit (< 25 MB)",
        "measured": f"max={max_mb:.4f} MB",
        "threshold": "< 25.0 MB",
        "status": "PASS" if max_mb < 25.0 else "FAIL",
    })

    # Gate 3 & 4: Model quality thresholds on data/test.csv
    test_df = pd.read_csv("data/test.csv")
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    eta_pred = eta_pipe.predict(test_df)
    eta_rmse = float(root_mean_squared_error(test_df["delivery_time_min"], eta_pred))
    eta_r2 = float(r2_score(test_df["delivery_time_min"], eta_pred))
    gates.append({
        "gate": "ETA Test Quality (RMSE & R2)",
        "measured": f"RMSE={eta_rmse:.4f}, R2={eta_r2:.4f}",
        "threshold": "RMSE <= 5.50, R2 >= 0.85",
        "status": "PASS" if (eta_rmse <= 5.50 and eta_r2 >= 0.85) else "FAIL",
    })

    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    thr_meta = json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))
    opt_thr = float(thr_meta["optimal_threshold"])
    y_can = test_df["cancelled"].to_numpy(dtype=int)
    p_can = cancel_pipe.predict_proba(test_df)[:, 1]
    can_auc = float(roc_auc_score(y_can, p_can))

    def _cost(thr: float) -> float:
        pred = (p_can >= thr).astype(int)
        fn = int(np.sum((pred == 0) & (y_can == 1)))
        fp = int(np.sum((pred == 1) & (y_can == 0)))
        return 120.0 * fn + 15.0 * fp

    cost_default = _cost(0.50)
    cost_opt = _cost(opt_thr)
    gates.append({
        "gate": "Cancel Risk Quality (AUC & Cost)",
        "measured": f"AUC={can_auc:.4f}, Cost={cost_opt:.0f} < {cost_default:.0f}",
        "threshold": "AUC >= 0.78, OptCost < DefaultCost",
        "status": "PASS" if (can_auc >= 0.78 and cost_opt < cost_default) else "FAIL",
    })

    # Gate 5: Zero prohibited files in repository
    bad_files: list[str] = []
    for path in Path(".").rglob("*"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in PROHIBITED_EXTS:
            bad_files.append(str(path))
    gates.append({
        "gate": "Prohibited Files Check (.ipynb/img/pdf)",
        "measured": f"{len(bad_files)} found",
        "threshold": "0 prohibited files",
        "status": "PASS" if len(bad_files) == 0 else "FAIL",
    })

    for g in gates:
        assert g["status"] == "PASS", f"Gate failed: {g}"
    return gates


def main() -> None:
    gates = run_pipeline_gates()
    for g in gates:
        print(f"[{g['status']}] {g['gate']}: {g['measured']} (target: {g['threshold']})")


if __name__ == "__main__":
    main()
