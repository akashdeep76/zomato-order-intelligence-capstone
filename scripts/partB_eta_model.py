"""Part B — Stage 1: ETA Regression Pipeline, Full-Rank Check, CV Benchmark, and Residual Audit."""

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import FEATURE_CATALOG, SEED, compute_freq_counts, make_preprocessor

random.seed(SEED)
np.random.seed(SEED)

TARGET_COL = "delivery_time_min"
STAGE_NAME = "stage1_eta"


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return lines


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_model_configs() -> list[tuple[str, str, dict[str, Any], Any]]:
    return [
        ("eta_01", "LinearRegression", {"fit_intercept": True}, LinearRegression(fit_intercept=True)),
        ("eta_02", "KNN", {"n_neighbors": 5, "weights": "uniform"}, KNeighborsRegressor(n_neighbors=5, weights="uniform")),
        ("eta_03", "KNN", {"n_neighbors": 15, "weights": "distance"}, KNeighborsRegressor(n_neighbors=15, weights="distance")),
        ("eta_04", "Ridge", {"alpha": 1.0, "random_state": SEED}, Ridge(alpha=1.0, random_state=SEED)),
        ("eta_05", "Ridge", {"alpha": 10.0, "random_state": SEED}, Ridge(alpha=10.0, random_state=SEED)),
        ("eta_06", "Lasso", {"alpha": 0.05, "random_state": SEED}, Lasso(alpha=0.05, max_iter=5000, random_state=SEED)),
        ("eta_07", "Lasso", {"alpha": 0.1, "random_state": SEED}, Lasso(alpha=0.1, max_iter=5000, random_state=SEED)),
        ("eta_08", "ElasticNet", {"alpha": 0.05, "l1_ratio": 0.5, "random_state": SEED}, ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=SEED)),
        ("eta_09", "ElasticNet", {"alpha": 0.1, "l1_ratio": 0.7, "random_state": SEED}, ElasticNet(alpha=0.1, l1_ratio=0.7, max_iter=5000, random_state=SEED)),
        ("eta_10", "RandomForest", {"n_estimators": 100, "max_depth": 10, "random_state": SEED}, RandomForestRegressor(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1)),
        ("eta_11", "RandomForest", {"n_estimators": 150, "max_depth": 14, "min_samples_leaf": 3, "random_state": SEED}, RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=3, random_state=SEED, n_jobs=-1)),
        ("eta_12", "XGBoost", {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "random_state": SEED}, XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=SEED, n_jobs=-1, verbosity=0)),
        ("eta_13", "XGBoost", {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": SEED}, XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbosity=0)),
        ("eta_14", "XGBoost", {"n_estimators": 400, "max_depth": 5, "learning_rate": 0.03, "reg_lambda": 2.0, "random_state": SEED}, XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.03, reg_lambda=2.0, random_state=SEED, n_jobs=-1, verbosity=0)),
    ]


def main() -> None:
    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    train_path = Path("data/train.csv")
    test_path = Path("data/test.csv")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    data_version = _sha256_file(train_path)

    y_train = train_df[TARGET_COL].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.float64)

    emit("# Part B — Stage 1: ETA Regression Report")
    emit("")
    emit(f"- Train rows: {len(train_df)} | Test rows: {len(test_df)} | Seed: {SEED}")
    emit(f"- `data/train.csv` SHA-256 (`data_version`): `{data_version}`")
    emit("")

    # 1. Engineered features summary
    emit("## 1. Engineered Features Summary")
    emit("")
    feat_rows = [[name, kind, desc] for name, kind, desc in FEATURE_CATALOG]
    for ln in _md_table(["Feature(s)", "Category", "Definition (Zero-Leakage)"], feat_rows):
        emit(ln)
    emit("")

    # 2. Full-rank linear design matrix check
    fc_full = compute_freq_counts(train_df)
    prep_full = make_preprocessor(freq_counts=fc_full, scale_numeric=True)
    X_lin = prep_full.fit_transform(train_df)
    feat_names = list(prep_full.named_steps["columns"].get_feature_names_out())
    rank_x = int(np.linalg.matrix_rank(X_lin))
    n_cols = int(X_lin.shape[1])
    assert rank_x == n_cols, f"Design matrix is rank-deficient: rank={rank_x}, cols={n_cols}"

    X_lin_intercept = np.column_stack([np.ones(X_lin.shape[0]), X_lin])
    rank_with_intercept = int(np.linalg.matrix_rank(X_lin_intercept))
    assert rank_with_intercept == n_cols + 1, (
        f"Design matrix with intercept is rank-deficient: {rank_with_intercept} != {n_cols + 1}"
    )
    cond_number = float(np.linalg.cond(X_lin))

    emit("## 2. Linear Design Matrix Full-Rank Verification")
    emit("")
    for ln in _md_table(
        ["Check", "Rows", "Columns", "Matrix Rank", "Condition Number", "Status"],
        [
            ["X_lin (no intercept)", str(X_lin.shape[0]), str(n_cols), str(rank_x), f"{cond_number:.2f}", "PASS (Full-Rank)"],
            ["[1, X_lin] (with intercept)", str(X_lin.shape[0]), str(n_cols + 1), str(rank_with_intercept), "-", "PASS (Full-Rank)"],
        ],
    ):
        emit(ln)
    emit("")
    emit(f"- Final transformed feature count: {len(feat_names)}")
    emit("")

    # 3. 5-Fold CV + Test evaluation across 7 model families (>= 12 runs)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(kf.split(train_df))
    configs = _build_model_configs()
    assert len(configs) >= 12, f"Expected >= 12 runs, got {len(configs)}"

    experiment_rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for run_id, model_name, params, estimator in configs:
        t0 = time.perf_counter()
        oof_preds = np.zeros(len(train_df), dtype=np.float64)

        for tr_idx, val_idx in folds:
            tr_fold = train_df.iloc[tr_idx]
            val_fold = train_df.iloc[val_idx]
            fc_fold = compute_freq_counts(tr_fold)
            fold_pipe = Pipeline([
                ("prep", make_preprocessor(freq_counts=fc_fold, scale_numeric=True)),
                ("model", clone(estimator)),
            ])
            fold_pipe.fit(tr_fold, y_train[tr_idx])
            oof_preds[val_idx] = fold_pipe.predict(val_fold)

        cv_rmse = float(root_mean_squared_error(y_train, oof_preds))

        # Fit final full-train pipeline (strictly train-only freq_counts and transformers)
        full_pipe = Pipeline([
            ("prep", make_preprocessor(freq_counts=fc_full, scale_numeric=True)),
            ("model", clone(estimator)),
        ])
        full_pipe.fit(train_df, y_train)
        test_preds = full_pipe.predict(test_df)

        test_rmse = float(root_mean_squared_error(y_test, test_preds))
        test_mae = float(mean_absolute_error(y_test, test_preds))
        test_r2 = float(r2_score(y_test, test_preds))
        runtime_sec = float(time.perf_counter() - t0)

        experiment_rows.append({
            "run_id": run_id,
            "stage": STAGE_NAME,
            "data_version": data_version,
            "model": model_name,
            "params": json.dumps(params, sort_keys=True),
            "cv_rmse": round(cv_rmse, 4),
            "test_rmse": round(test_rmse, 4),
            "test_mae": round(test_mae, 4),
            "test_r2": round(test_r2, 4),
            "runtime_sec": round(runtime_sec, 3),
        })
        fitted_pipelines[run_id] = full_pipe

    exp_df = pd.DataFrame(experiment_rows)
    Path("experiments").mkdir(parents=True, exist_ok=True)
    exp_df.to_csv("experiments/experiment_log.csv", index=False)

    emit(f"## 3. Experiment Log ({len(exp_df)} Runs across 7 Model Families, 5-Fold CV)")
    emit("")
    exp_table_rows = [
        [
            r["run_id"],
            r["model"],
            f"`{r['params']}`",
            f"{r['cv_rmse']:.4f}",
            f"{r['test_rmse']:.4f}",
            f"{r['test_mae']:.4f}",
            f"{r['test_r2']:.4f}",
            f"{r['runtime_sec']:.3f}",
        ]
        for r in experiment_rows
    ]
    for ln in _md_table(
        ["run_id", "model", "params", "cv_rmse", "test_rmse", "test_mae", "test_r2", "runtime_sec"],
        exp_table_rows,
    ):
        emit(ln)
    emit("")

    # Select winning model strictly by lowest CV RMSE (zero test leakage)
    best_idx = int(exp_df["cv_rmse"].idxmin())
    best_row = exp_df.iloc[best_idx]
    best_run_id = str(best_row["run_id"])
    winning_pipe = fitted_pipelines[best_run_id]

    # Save and verify artifact
    Path("models").mkdir(parents=True, exist_ok=True)
    model_path = Path("models/eta_pipeline.joblib")
    joblib.dump(winning_pipe, model_path, compress=3)

    size_bytes = model_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    assert size_mb < 25.0, f"Model exceeds 25 MB limit: {size_mb:.2f} MB"

    reloaded_pipe = joblib.load(model_path)
    orig_test_pred = winning_pipe.predict(test_df)
    reload_test_pred = reloaded_pipe.predict(test_df)
    max_pred_diff = float(np.max(np.abs(orig_test_pred - reload_test_pred)))
    assert np.allclose(orig_test_pred, reload_test_pred, atol=1e-9), (
        f"Reloaded predictions differ: max_diff={max_pred_diff}"
    )

    # 4. Residual Analysis on Test Set
    residuals = y_test - orig_test_pred
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1))
    res_med = float(np.median(residuals))
    res_p5 = float(np.percentile(residuals, 5))
    res_p95 = float(np.percentile(residuals, 95))
    res_skew = float(stats.skew(residuals, bias=False))

    eval_df = test_df.copy()
    eval_df["pred_eta"] = orig_test_pred
    eval_df["residual"] = residuals
    eval_df["abs_error"] = np.abs(residuals)
    eval_df["dist_bucket"] = pd.cut(
        eval_df["distance_km"].fillna(train_df["distance_km"].median()),
        bins=[0.0, 3.0, 7.0, 100.0],
        labels=["short (<=3 km)", "medium (3-7 km)", "long (>7 km)"],
    )

    emit("## 4. Residual Analysis (Winning Model on Test Set)")
    emit("")
    for ln in _md_table(
        ["Metric", "Value"],
        [
            ["Residual Mean (y - y_hat)", f"{res_mean:.4f} min"],
            ["Residual Std Dev", f"{res_std:.4f} min"],
            ["Residual Median", f"{res_med:.4f} min"],
            ["Residual P5 / P95", f"{res_p5:.4f} / {res_p95:.4f} min"],
            ["Residual Skewness", f"{res_skew:.4f}"],
        ],
    ):
        emit(ln)
    emit("")
    emit("### Residuals by Distance Bucket (Heteroscedasticity Check)")
    emit("")
    bucket_rows = []
    for bucket, grp in eval_df.groupby("dist_bucket", observed=False):
        bucket_rows.append([
            str(bucket),
            str(len(grp)),
            f"{grp['residual'].mean():.4f}",
            f"{grp['residual'].std(ddof=1):.4f}",
            f"{grp['abs_error'].mean():.4f}",
        ])
    for ln in _md_table(["Distance Bucket", "Count", "Mean Residual", "Residual Std", "MAE"], bucket_rows):
        emit(ln)
    emit("")

    emit("## 5. Final Model Selection & Artifact Verification")
    emit("")
    for ln in _md_table(
        ["Attribute", "Value"],
        [
            ["Selected Run ID (min cv_rmse)", best_run_id],
            ["Model Family", str(best_row["model"])],
            ["Parameters", f"`{best_row['params']}`"],
            ["5-Fold CV RMSE", f"{best_row['cv_rmse']:.4f} min"],
            ["Test RMSE", f"{best_row['test_rmse']:.4f} min"],
            ["Test MAE", f"{best_row['test_mae']:.4f} min"],
            ["Test R2", f"{best_row['test_r2']:.4f}"],
            ["Artifact Path", str(model_path).replace("\\", "/")],
            ["Artifact Size", f"{size_mb:.4f} MB (< 25 MB PASS)"],
            ["Reload Max Prediction Diff", f"{max_pred_diff:.2e} (PASS)"],
        ],
    ):
        emit(ln)

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partB_eta_model.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
