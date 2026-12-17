"""Part B — Stage 2: Cancellation Risk Classification, Leakage Audit, SMOTE CV, Cost Tuning & SHAP."""

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import SEED, build_features, compute_freq_counts, make_preprocessor

random.seed(SEED)
np.random.seed(SEED)

TARGET_COL = "cancelled"
STAGE_NAME = "stage2_cancel"
FN_COST_INR = 120.0
FP_COST_INR = 15.0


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


def _eval_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(FN_COST_INR * fn + FP_COST_INR * fp)
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "total_cost_inr": total_cost,
    }


def _build_configs(pos_weight: float) -> list[dict[str, Any]]:
    return [
        {
            "run_id": "cancel_01",
            "model": "LogisticRegression+class_weight",
            "use_smote": False,
            "params": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000, "random_state": SEED},
            "estimator": LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED),
        },
        {
            "run_id": "cancel_02",
            "model": "LogisticRegression+SMOTE",
            "use_smote": True,
            "params": {"C": 1.0, "smote": True, "max_iter": 1000, "random_state": SEED},
            "estimator": LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
        },
        {
            "run_id": "cancel_03",
            "model": "RandomForest+SMOTE",
            "use_smote": True,
            "params": {"n_estimators": 150, "max_depth": 10, "smote": True, "random_state": SEED},
            "estimator": RandomForestClassifier(
                n_estimators=150, max_depth=10, random_state=SEED, n_jobs=-1
            ),
        },
        {
            "run_id": "cancel_04",
            "model": "XGBoost+scale_pos_weight",
            "use_smote": False,
            "dynamic_spw": True,
            "params": {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05, "scale_pos_weight": round(pos_weight, 2), "random_state": SEED},
            "estimator": XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
                verbosity=0,
            ),
        },
        {
            "run_id": "cancel_05",
            "model": "XGBoost+SMOTE",
            "use_smote": True,
            "params": {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05, "smote": True, "random_state": SEED},
            "estimator": XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
                verbosity=0,
            ),
        },
        {
            "run_id": "cancel_06",
            "model": "XGBoost+scale_pos_weight_tuned",
            "use_smote": False,
            "dynamic_spw": True,
            "params": {"n_estimators": 250, "max_depth": 2, "learning_rate": 0.05, "colsample_bytree": 0.8, "scale_pos_weight": round(pos_weight, 2), "random_state": SEED},
            "estimator": XGBClassifier(
                n_estimators=250,
                max_depth=2,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
                verbosity=0,
            ),
        },
    ]


def _make_imb_pipeline(
    freq_counts: dict[str, dict[Any, float]],
    estimator: Any,
    use_smote: bool,
) -> ImbPipeline:
    prep = make_preprocessor(freq_counts=freq_counts, scale_numeric=True)
    steps: list[tuple[str, Any]] = list(prep.steps)
    if use_smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("model", clone(estimator)))
    return ImbPipeline(steps)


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

    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    emit("# Part B — Stage 2: Cancellation Risk Classification Report")
    emit("")
    emit(f"- Train rows: {len(train_df)} | Test rows: {len(test_df)} | Seed: {SEED}")
    emit(f"- `data/train.csv` SHA-256 (`data_version`): `{data_version}`")
    emit("")

    # 1. Class balance & Leakage Audit
    tr_pos = int(y_train.sum())
    te_pos = int(y_test.sum())
    tr_rate = float(y_train.mean())
    te_rate = float(y_test.mean())

    fc_full = compute_freq_counts(train_df)
    built_train = build_features(train_df, freq_counts=fc_full)
    built_test = build_features(test_df, freq_counts=fc_full)
    assert "refund_issued" not in built_train.columns and "refund_issued" not in built_test.columns
    assert "delivery_time_min" not in built_train.columns and "delivery_time_min" not in built_test.columns

    prep_check = make_preprocessor(freq_counts=fc_full, scale_numeric=True)
    X_tr_clean = prep_check.fit_transform(train_df)
    X_te_clean = prep_check.transform(test_df)
    clean_feature_names = list(prep_check.named_steps["columns"].get_feature_names_out())
    assert "refund_issued" not in clean_feature_names
    assert "delivery_time_min" not in clean_feature_names

    # Baseline WITHOUT refund_issued
    lr_clean = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_clean.fit(X_tr_clean, y_train)
    p_clean = lr_clean.predict_proba(X_te_clean)[:, 1]
    auc_without = float(roc_auc_score(y_test, p_clean))
    f1_without = float(f1_score(y_test, (p_clean >= 0.5).astype(int), zero_division=0))

    # Leaky baseline WITH refund_issued
    refund_scaler = StandardScaler()
    refund_tr = refund_scaler.fit_transform(train_df[["refund_issued"]].to_numpy(dtype=float))
    refund_te = refund_scaler.transform(test_df[["refund_issued"]].to_numpy(dtype=float))
    X_tr_leaky = np.hstack([X_tr_clean, refund_tr])
    X_te_leaky = np.hstack([X_te_clean, refund_te])
    lr_leaky = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_leaky.fit(X_tr_leaky, y_train)
    p_leaky = lr_leaky.predict_proba(X_te_leaky)[:, 1]
    auc_with = float(roc_auc_score(y_test, p_leaky))
    f1_with = float(f1_score(y_test, (p_leaky >= 0.5).astype(int), zero_division=0))

    emit("## 1. Class Imbalance & Leakage Audit")
    emit("")
    for ln in _md_table(
        ["Split", "Total Rows", "Cancelled (1)", "Fulfilled (0)", "Cancel Rate"],
        [
            ["train.csv", str(len(train_df)), str(tr_pos), str(len(train_df) - tr_pos), f"{tr_rate:.4f} ({tr_rate * 100:.2f}%)"],
            ["test.csv", str(len(test_df)), str(te_pos), str(len(test_df) - te_pos), f"{te_rate:.4f} ({te_rate * 100:.2f}%)"],
        ],
    ):
        emit(ln)
    emit("")
    for ln in _md_table(
        ["Baseline Variant", "Test ROC-AUC", "Test F1 (thr=0.50)", "Leakage Verdict"],
        [
            ["WITH `refund_issued` (Leaky)", f"{auc_with:.4f}", f"{f1_with:.4f}", "LEAKY (post-outcome feature)"],
            ["WITHOUT `refund_issued` (Clean)", f"{auc_without:.4f}", f"{f1_without:.4f}", "CLEAN (excluded)"],
        ],
    ):
        emit(ln)
    emit("")
    emit("- Assertion PASS: `refund_issued` and `delivery_time_min` are strictly excluded from all downstream feature sets and pipelines.")
    emit("")

    # 2. 5-Fold Stratified CV with leak-free SMOTE inside each fold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(train_df, y_train))
    full_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    configs = _build_configs(full_pos_weight)

    exp_rows: list[dict[str, Any]] = []
    oof_store: dict[str, np.ndarray] = {}
    fitted_pipes: dict[str, ImbPipeline] = {}

    for cfg in configs:
        t0 = time.perf_counter()
        oof_probs = np.zeros(len(train_df), dtype=np.float64)

        for tr_idx, val_idx in folds:
            tr_fold = train_df.iloc[tr_idx]
            val_fold = train_df.iloc[val_idx]
            y_tr_fold = y_train[tr_idx]
            fc_fold = compute_freq_counts(tr_fold)

            est = clone(cfg["estimator"])
            if cfg.get("dynamic_spw"):
                fold_spw = float((y_tr_fold == 0).sum() / (y_tr_fold == 1).sum())
                est.set_params(scale_pos_weight=fold_spw)

            fold_pipe = _make_imb_pipeline(fc_fold, est, cfg["use_smote"])
            fold_pipe.fit(tr_fold, y_tr_fold)
            oof_probs[val_idx] = fold_pipe.predict_proba(val_fold)[:, 1]

        cv_roc_auc = float(roc_auc_score(y_train, oof_probs))
        cv_pr_auc = float(average_precision_score(y_train, oof_probs))
        cv_f1 = float(f1_score(y_train, (oof_probs >= 0.5).astype(int), zero_division=0))

        # Fit final full-train pipeline
        full_pipe = _make_imb_pipeline(fc_full, cfg["estimator"], cfg["use_smote"])
        full_pipe.fit(train_df, y_train)
        test_probs = full_pipe.predict_proba(test_df)[:, 1]

        test_roc_auc = float(roc_auc_score(y_test, test_probs))
        test_pr_auc = float(average_precision_score(y_test, test_probs))
        test_f1 = float(f1_score(y_test, (test_probs >= 0.5).astype(int), zero_division=0))
        runtime_sec = float(time.perf_counter() - t0)

        exp_rows.append({
            "run_id": cfg["run_id"],
            "stage": STAGE_NAME,
            "data_version": data_version,
            "model": cfg["model"],
            "params": json.dumps(cfg["params"], sort_keys=True),
            "cv_roc_auc": round(cv_roc_auc, 4),
            "cv_pr_auc": round(cv_pr_auc, 4),
            "cv_f1": round(cv_f1, 4),
            "test_roc_auc": round(test_roc_auc, 4),
            "test_pr_auc": round(test_pr_auc, 4),
            "test_f1": round(test_f1, 4),
            "runtime_sec": round(runtime_sec, 3),
        })
        oof_store[cfg["run_id"]] = oof_probs
        fitted_pipes[cfg["run_id"]] = full_pipe

    exp_log_path = Path("experiments/experiment_log.csv")
    stage2_df = pd.DataFrame(exp_rows)
    if exp_log_path.exists():
        existing_df = pd.read_csv(exp_log_path)
        existing_df = existing_df[existing_df["stage"] != STAGE_NAME]
        combined_df = pd.concat([existing_df, stage2_df], ignore_index=True, sort=False)
    else:
        combined_df = stage2_df
    exp_log_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(exp_log_path, index=False)

    emit("## 2. 5-Fold Stratified CV Comparison (SMOTE & Imbalance Strategies)")
    emit("")
    for ln in _md_table(
        ["run_id", "model", "cv_roc_auc", "cv_pr_auc", "cv_f1", "test_roc_auc", "test_pr_auc", "test_f1", "runtime_sec"],
        [
            [
                r["run_id"],
                r["model"],
                f"{r['cv_roc_auc']:.4f}",
                f"{r['cv_pr_auc']:.4f}",
                f"{r['cv_f1']:.4f}",
                f"{r['test_roc_auc']:.4f}",
                f"{r['test_pr_auc']:.4f}",
                f"{r['test_f1']:.4f}",
                f"{r['runtime_sec']:.3f}",
            ]
            for r in exp_rows
        ],
    ):
        emit(ln)
    emit("")

    # Select winning model strictly by highest CV ROC-AUC
    best_idx = int(stage2_df["cv_roc_auc"].idxmax())
    best_row = stage2_df.iloc[best_idx]
    best_run_id = str(best_row["run_id"])
    winning_pipe = fitted_pipes[best_run_id]
    winning_oof = oof_store[best_run_id]
    winning_test_probs = winning_pipe.predict_proba(test_df)[:, 1]

    # 3. Cost-based threshold tuning strictly on OOF train probabilities
    thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
    oof_sweep = [_eval_threshold(y_train, winning_oof, float(t)) for t in thresholds]
    best_thr_info = min(oof_sweep, key=lambda d: (d["total_cost_inr"], abs(d["threshold"] - 0.5)))
    opt_threshold = float(best_thr_info["threshold"])

    test_default = _eval_threshold(y_test, winning_test_probs, 0.50)
    test_optimal = _eval_threshold(y_test, winning_test_probs, opt_threshold)
    savings_inr = test_default["total_cost_inr"] - test_optimal["total_cost_inr"]
    savings_pct = (100.0 * savings_inr / test_default["total_cost_inr"]) if test_default["total_cost_inr"] > 0 else 0.0

    Path("models").mkdir(parents=True, exist_ok=True)
    threshold_meta = {
        "winning_run_id": best_run_id,
        "winning_model": str(best_row["model"]),
        "data_version": data_version,
        "fn_cost_inr": FN_COST_INR,
        "fp_cost_inr": FP_COST_INR,
        "optimal_threshold": opt_threshold,
        "oof_optimal_cost_inr": best_thr_info["total_cost_inr"],
        "test_default_050": test_default,
        "test_optimal": test_optimal,
        "test_savings_inr": savings_inr,
        "test_savings_pct": round(savings_pct, 2),
    }
    Path("models/cancel_threshold.json").write_text(
        json.dumps(threshold_meta, indent=2) + "\n", encoding="utf-8"
    )

    emit("## 3. Cost-Based Threshold Tuning (FN = INR 120, FP = INR 15)")
    emit("")
    emit(f"- Winning pipeline (max CV ROC-AUC): `{best_run_id}` (`{best_row['model']}`)")
    emit(f"- OOF train optimal threshold (sweep 0.05..0.95): `{opt_threshold:.4f}` (OOF min cost: INR {best_thr_info['total_cost_inr']:.2f})")
    emit("")
    for ln in _md_table(
        ["Test Threshold", "Precision", "Recall", "F1", "FN", "FP", "Total Cost (INR)"],
        [
            [
                "Default (0.5000)",
                f"{test_default['precision']:.4f}",
                f"{test_default['recall']:.4f}",
                f"{test_default['f1']:.4f}",
                str(test_default["fn"]),
                str(test_default["fp"]),
                f"{test_default['total_cost_inr']:.2f}",
            ],
            [
                f"Optimal ({opt_threshold:.4f})",
                f"{test_optimal['precision']:.4f}",
                f"{test_optimal['recall']:.4f}",
                f"{test_optimal['f1']:.4f}",
                str(test_optimal["fn"]),
                str(test_optimal["fp"]),
                f"{test_optimal['total_cost_inr']:.2f}",
            ],
        ],
    ):
        emit(ln)
    emit("")
    emit(f"- Test Cost Savings vs. 0.50: INR {savings_inr:.2f} ({savings_pct:.2f}% reduction)")
    emit("")

    # 4. SHAP Analysis & Additivity Check on a test sample slice (seed 42)
    sample_test_df = test_df.sample(n=min(200, len(test_df)), random_state=SEED).reset_index(drop=True)
    prep_step = SklearnPipeline(list(winning_pipe.steps[:2]))
    model_step = winning_pipe.named_steps["model"]
    X_train_proc = prep_step.transform(train_df)
    X_slice_proc = prep_step.transform(sample_test_df)
    feature_names = list(winning_pipe.named_steps["columns"].get_feature_names_out())

    if isinstance(model_step, LogisticRegression):
        explainer = shap.LinearExplainer(model_step, X_train_proc)
        shap_vals = np.asarray(explainer.shap_values(X_slice_proc), dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[0])
        raw_margin = model_step.decision_function(X_slice_proc).astype(np.float64)
    elif isinstance(model_step, XGBClassifier):
        explainer = shap.TreeExplainer(model_step)
        shap_vals = np.asarray(explainer.shap_values(X_slice_proc), dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[0])
        raw_margin = model_step.predict(X_slice_proc, output_margin=True).astype(np.float64)
    else:
        explainer = shap.TreeExplainer(model_step)
        sv = explainer.shap_values(X_slice_proc)
        if isinstance(sv, list):
            shap_vals = np.asarray(sv[1], dtype=np.float64)
        elif np.ndim(sv) == 3:
            shap_vals = np.asarray(sv[:, :, 1], dtype=np.float64)
        else:
            shap_vals = np.asarray(sv, dtype=np.float64)
        ev = np.asarray(explainer.expected_value).ravel()
        base_val = float(ev[1] if len(ev) > 1 else ev[0])
        raw_margin = model_step.predict_proba(X_slice_proc)[:, 1].astype(np.float64)

    reconstructed = base_val + shap_vals.sum(axis=1)
    max_shap_diff = float(np.max(np.abs(reconstructed - raw_margin)))
    assert max_shap_diff < 1e-4, f"SHAP additivity failed: max_diff={max_shap_diff}"

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:10]

    emit("## 4. SHAP Explainability & Additivity Verification")
    emit("")
    emit(f"- Test sample slice size: {len(sample_test_df)} (seed={SEED})")
    emit(f"- SHAP base_value: {base_val:.6f}")
    emit(f"- SHAP additivity max |base_value + sum(shap) - raw_margin|: {max_shap_diff:.2e} (< 1e-4 PASS)")
    emit("")
    for ln in _md_table(
        ["Rank", "Feature", "Mean |SHAP|"],
        [
            [str(rank + 1), feature_names[idx], f"{mean_abs_shap[idx]:.6f}"]
            for rank, idx in enumerate(top_idx)
        ],
    ):
        emit(ln)
    emit("")

    # 5. Save and verify winning end-to-end pipeline artifact
    model_path = Path("models/cancel_pipeline.joblib")
    joblib.dump(winning_pipe, model_path, compress=3)
    size_mb = model_path.stat().st_size / (1024 * 1024)
    assert size_mb < 25.0, f"Model exceeds 25 MB limit: {size_mb:.2f} MB"

    reloaded_pipe = joblib.load(model_path)
    reload_test_probs = reloaded_pipe.predict_proba(test_df)[:, 1]
    reload_diff = float(np.max(np.abs(winning_test_probs - reload_test_probs)))
    assert reload_diff <= 1e-6, f"Reload prediction diff too high: {reload_diff}"

    emit("## 5. Pipeline Artifact & Reload Verification")
    emit("")
    for ln in _md_table(
        ["Attribute", "Value"],
        [
            ["Winning Run ID", best_run_id],
            ["Model", str(best_row["model"])],
            ["CV ROC-AUC / PR-AUC / F1", f"{best_row['cv_roc_auc']:.4f} / {best_row['cv_pr_auc']:.4f} / {best_row['cv_f1']:.4f}"],
            ["Test ROC-AUC / PR-AUC / F1@0.50", f"{best_row['test_roc_auc']:.4f} / {best_row['test_pr_auc']:.4f} / {best_row['test_f1']:.4f}"],
            ["Pipeline Artifact", "models/cancel_pipeline.joblib"],
            ["Threshold Artifact", "models/cancel_threshold.json"],
            ["Artifact Size", f"{size_mb:.4f} MB (< 25 MB PASS)"],
            ["Reload Max Proba Diff", f"{reload_diff:.2e} (<= 1e-6 PASS)"],
        ],
    ):
        emit(ln)

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partB_cancel_risk.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
