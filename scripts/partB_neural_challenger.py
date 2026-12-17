"""Part B — Stage 3: PyTorch MLP Challenger for Cancellation Risk Classification."""

import copy
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    WEATHER_COLUMN,
    build_features,
    compute_freq_counts,
    make_preprocessor,
)

TARGET_COL = "cancelled"
FN_COST_INR = 120.0
FP_COST_INR = 15.0


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


class CancelMLP(nn.Module):
    """MLP with He init and BatchNorm1d strictly before ReLU in every hidden block."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]
        self.in_features = in_features
        self.hidden_dims = list(hidden_dims)
        self.dropout = float(dropout)

        blocks: list[nn.Module] = []
        prev_dim = in_features
        for h_dim in self.hidden_dims:
            lin = nn.Linear(prev_dim, h_dim)
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)
            blocks.extend([
                lin,
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(p=self.dropout),
            ])
            prev_dim = h_dim

        self.hidden_net = nn.Sequential(*blocks)
        self.head = nn.Linear(prev_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden_net(x)).squeeze(-1)


def _verify_architecture_order(model: CancelMLP) -> None:
    layers = list(model.hidden_net.children())
    assert len(layers) == 4 * len(model.hidden_dims)
    for i in range(0, len(layers), 4):
        assert isinstance(layers[i], nn.Linear)
        assert isinstance(layers[i + 1], nn.BatchNorm1d)
        assert isinstance(layers[i + 2], nn.ReLU)
        assert isinstance(layers[i + 3], nn.Dropout)


def _extract_preprocessor_metadata(
    prep: Any, freq_counts: dict[str, dict[Any, float]]
) -> dict[str, Any]:
    ct = prep.named_steps["columns"]
    num_pipe = ct.named_transformers_["num"]
    cat_pipe = ct.named_transformers_["cat"]
    w_pipe = ct.named_transformers_["weather_rain"]

    return {
        "feature_names": [str(c) for c in ct.get_feature_names_out()],
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "weather_column": list(WEATHER_COLUMN),
        "freq_counts": {
            outer_k: {str(k): float(v) for k, v in inner_d.items()}
            for outer_k, inner_d in freq_counts.items()
        },
        "num_imputer_medians": [float(v) for v in num_pipe.named_steps["imputer"].statistics_],
        "num_scaler_mean": [float(v) for v in num_pipe.named_steps["scaler"].mean_],
        "num_scaler_scale": [float(v) for v in num_pipe.named_steps["scaler"].scale_],
        "cat_imputer_most_frequent": [
            str(v) for v in cat_pipe.named_steps["imputer"].statistics_
        ],
        "cat_ohe_categories": [
            [str(x) for x in cats]
            for cats in cat_pipe.named_steps["ohe"].categories_
        ],
        "weather_imputer_most_frequent": [
            str(v) for v in w_pipe.named_steps["imputer"].statistics_
        ],
    }


def _transform_from_metadata(df: pd.DataFrame, meta: dict[str, Any]) -> np.ndarray:
    """Reproduce exact feature matrix purely from saved checkpoint metadata."""
    fc = {
        outer_k: {int(k) if str(k).isdigit() else k: float(v) for k, v in inner_d.items()}
        for outer_k, inner_d in meta["freq_counts"].items()
    }
    feat_df = build_features(df, freq_counts=fc)

    # Numeric block
    x_num = feat_df[meta["numeric_features"]].to_numpy(dtype=np.float64)
    medians = np.asarray(meta["num_imputer_medians"], dtype=np.float64)
    nan_mask = np.isnan(x_num)
    if nan_mask.any():
        x_num[nan_mask] = np.take(medians, np.where(nan_mask)[1])
    mean = np.asarray(meta["num_scaler_mean"], dtype=np.float64)
    scale = np.asarray(meta["num_scaler_scale"], dtype=np.float64)
    x_num = (x_num - mean) / scale

    # Categorical block (drop="first")
    cat_blocks: list[np.ndarray] = []
    for col_idx, col_name in enumerate(meta["categorical_features"]):
        fill_val = meta["cat_imputer_most_frequent"][col_idx]
        col_vals = feat_df[col_name].fillna(fill_val).astype(str).to_numpy()
        cats = meta["cat_ohe_categories"][col_idx]
        for cat in cats[1:]:
            cat_blocks.append((col_vals == cat).astype(np.float64)[:, None])

    # Weather == 'rain' block
    w_fill = meta["weather_imputer_most_frequent"][0]
    w_vals = feat_df[meta["weather_column"][0]].fillna(w_fill).astype(str).to_numpy()
    w_rain = (w_vals == "rain").astype(np.float64)[:, None]

    return np.hstack([x_num] + cat_blocks + [w_rain]).astype(np.float32)


def main() -> None:
    set_all_seeds(SEED)
    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    train_path = Path("data/train.csv")
    test_path = Path("data/test.csv")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    data_version = _sha256_file(train_path)

    # 1. Stratified 80/20 inner train/val split on train.csv
    inner_train_df, inner_val_df = train_test_split(
        train_df,
        test_size=0.2,
        random_state=SEED,
        stratify=train_df[TARGET_COL],
    )
    inner_train_df = inner_train_df.reset_index(drop=True)
    inner_val_df = inner_val_df.reset_index(drop=True)

    y_tr = inner_train_df[TARGET_COL].to_numpy(dtype=np.float32)
    y_va = inner_val_df[TARGET_COL].to_numpy(dtype=np.float32)
    y_te = test_df[TARGET_COL].to_numpy(dtype=int)

    # Fit preprocessing strictly on inner_train_df
    fc_inner = compute_freq_counts(inner_train_df)
    prep = make_preprocessor(freq_counts=fc_inner, scale_numeric=True)
    X_tr = prep.fit_transform(inner_train_df).astype(np.float32)
    X_va = prep.transform(inner_val_df).astype(np.float32)
    X_te = prep.transform(test_df).astype(np.float32)

    feat_names = list(prep.named_steps["columns"].get_feature_names_out())
    assert "refund_issued" not in feat_names and "delivery_time_min" not in feat_names
    assert not np.isnan(X_tr).any() and not np.isnan(X_va).any() and not np.isnan(X_te).any()

    emit("# Part B — Stage 3: PyTorch MLP Challenger Report")
    emit("")
    emit(
        f"- Inner Train: {len(inner_train_df)} (pos={int(y_tr.sum())}, {y_tr.mean():.4f}) | "
        f"Inner Val: {len(inner_val_df)} (pos={int(y_va.sum())}, {y_va.mean():.4f}) | "
        f"Test: {len(test_df)} (pos={int(y_te.sum())}, {y_te.mean():.4f})"
    )
    emit(f"- Seeds fixed: random/numpy/torch = {SEED} | Feature count = {X_tr.shape[1]}")
    emit(f"- `data/train.csv` SHA-256: `{data_version}`")
    emit("")

    # 2. Build & train PyTorch MLP with He init, BN before ReLU, pos_weight, early stopping
    hidden_dims = [64, 32]
    dropout = 0.25
    model = CancelMLP(in_features=X_tr.shape[1], hidden_dims=hidden_dims, dropout=dropout)
    _verify_architecture_order(model)

    pos_weight_val = float((y_tr == 0).sum() / (y_tr == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=128,
        shuffle=True,
        generator=g,
        drop_last=(len(X_tr) % 128 == 1),
    )

    X_va_t = torch.from_numpy(X_va)
    y_va_t = torch.from_numpy(y_va)
    X_te_t = torch.from_numpy(X_te)

    max_epochs = 60
    patience = 7
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history_rows: list[list[str]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(bx)
            n_seen += len(bx)
        tr_loss = tr_loss_sum / max(1, n_seen)

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t)
            va_loss = float(criterion(va_logits, y_va_t).item())
            va_probs = torch.sigmoid(va_logits).numpy()
            va_auc = float(roc_auc_score(y_va, va_probs))

        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            status = "BEST"
        else:
            no_improve += 1
            status = f"wait ({no_improve}/{patience})"

        if epoch <= 5 or status == "BEST" or no_improve >= patience or epoch == max_epochs:
            history_rows.append([
                str(epoch),
                f"{tr_loss:.4f}",
                f"{va_loss:.4f}",
                f"{va_auc:.4f}",
                status,
            ])

        if no_improve >= patience:
            break

    train_runtime = float(time.perf_counter() - t0)
    model.load_state_dict(best_state)
    model.eval()

    emit("## 1. PyTorch MLP Architecture & Training Log")
    emit("")
    emit(f"- Architecture: `Input({X_tr.shape[1]}) -> [Linear(64)->BN->ReLU->Drop(0.25)] -> [Linear(32)->BN->ReLU->Drop(0.25)] -> Linear(1)`")
    emit(f"- Initialization: He normal (`kaiming_normal_`, `nonlinearity='relu'`) | BatchNorm1d strictly before ReLU (verified)")
    emit(f"- Loss: `BCEWithLogitsLoss(pos_weight={pos_weight_val:.4f})` | Early stopping patience={patience} | Best epoch={best_epoch} (val_loss={best_val_loss:.4f}) | Runtime={train_runtime:.2f}s")
    emit("")
    for ln in _md_table(
        ["Epoch", "Train Loss", "Val Loss", "Val ROC-AUC", "Checkpoint Status"],
        history_rows,
    ):
        emit(ln)
    emit("")

    # 3. Validation-set cost threshold tuning (FN = 120, FP = 15)
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_va_t)).numpy()
        test_probs = torch.sigmoid(model(X_te_t)).numpy()

    thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
    val_sweep = [_eval_threshold(y_va.astype(int), val_probs, float(t)) for t in thresholds]
    best_val_thr = min(val_sweep, key=lambda d: (d["total_cost_inr"], abs(d["threshold"] - 0.5)))
    mlp_opt_thr = float(best_val_thr["threshold"])

    mlp_test_roc = float(roc_auc_score(y_te, test_probs))
    mlp_test_pr = float(average_precision_score(y_te, test_probs))
    mlp_test_050 = _eval_threshold(y_te, test_probs, 0.50)
    mlp_test_opt = _eval_threshold(y_te, test_probs, mlp_opt_thr)

    emit("## 2. Validation Cost Threshold Tuning & MLP Test Performance")
    emit("")
    emit(f"- Validation optimal threshold (sweep 0.05..0.95): `{mlp_opt_thr:.4f}` (val min cost: INR {best_val_thr['total_cost_inr']:.2f})")
    emit(f"- MLP Test ROC-AUC: `{mlp_test_roc:.4f}` | Test PR-AUC: `{mlp_test_pr:.4f}`")
    emit("")
    for ln in _md_table(
        ["MLP Test Threshold", "Precision", "Recall", "F1", "FN", "FP", "Total Cost (INR)"],
        [
            [
                "Default (0.5000)",
                f"{mlp_test_050['precision']:.4f}",
                f"{mlp_test_050['recall']:.4f}",
                f"{mlp_test_050['f1']:.4f}",
                str(mlp_test_050["fn"]),
                str(mlp_test_050["fp"]),
                f"{mlp_test_050['total_cost_inr']:.2f}",
            ],
            [
                f"Optimal ({mlp_opt_thr:.4f})",
                f"{mlp_test_opt['precision']:.4f}",
                f"{mlp_test_opt['recall']:.4f}",
                f"{mlp_test_opt['f1']:.4f}",
                str(mlp_test_opt["fn"]),
                str(mlp_test_opt["fp"]),
                f"{mlp_test_opt['total_cost_inr']:.2f}",
            ],
        ],
    ):
        emit(ln)
    emit("")

    # 4. Save checkpoint to models/cancel_mlp.pt & verify clean reload
    prep_meta = _extract_preprocessor_metadata(prep, fc_inner)
    ckpt_path = Path("models/cancel_mlp.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": {
            "in_features": int(X_tr.shape[1]),
            "hidden_dims": hidden_dims,
            "dropout": dropout,
        },
        "preprocessor_metadata": prep_meta,
        "optimal_threshold": mlp_opt_thr,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "pos_weight": pos_weight_val,
        "seed": SEED,
        "data_version": data_version,
    }
    torch.save(checkpoint, ckpt_path)

    ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    assert ckpt_size_mb < 25.0, f"Checkpoint exceeds 25 MB limit: {ckpt_size_mb:.4f} MB"

    loaded_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    reloaded_model = CancelMLP(**loaded_ckpt["architecture"])
    reloaded_model.load_state_dict(loaded_ckpt["state_dict"])
    reloaded_model.eval()
    X_te_reconstructed = _transform_from_metadata(test_df, loaded_ckpt["preprocessor_metadata"])
    with torch.no_grad():
        reloaded_probs = torch.sigmoid(
            reloaded_model(torch.from_numpy(X_te_reconstructed))
        ).numpy()
    reload_max_diff = float(np.max(np.abs(test_probs - reloaded_probs)))
    assert reload_max_diff <= 1e-6, f"Reload prediction diff too high: {reload_max_diff}"

    # 5. Side-by-side comparison vs. Stage 2 Champion
    champ_pipe = joblib.load("models/cancel_pipeline.joblib")
    champ_meta = json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))
    champ_thr = float(champ_meta["optimal_threshold"])
    champ_probs = champ_pipe.predict_proba(test_df)[:, 1]
    champ_roc = float(roc_auc_score(y_te, champ_probs))
    champ_pr = float(average_precision_score(y_te, champ_probs))
    champ_eval = _eval_threshold(y_te, champ_probs, champ_thr)
    champ_size_mb = Path("models/cancel_pipeline.joblib").stat().st_size / (1024 * 1024)

    emit("## 3. Stage 2 Champion vs. Stage 3 PyTorch MLP Challenger (Test Set)")
    emit("")
    for ln in _md_table(
        ["Metric", f"Stage 2 Champion ({champ_meta['winning_model']})", "Stage 3 Challenger (PyTorch CancelMLP)"],
        [
            ["Test ROC-AUC", f"{champ_roc:.4f}", f"{mlp_test_roc:.4f}"],
            ["Test PR-AUC", f"{champ_pr:.4f}", f"{mlp_test_pr:.4f}"],
            ["Optimal Threshold", f"{champ_thr:.4f}", f"{mlp_opt_thr:.4f}"],
            ["Precision @ Opt Thr", f"{champ_eval['precision']:.4f}", f"{mlp_test_opt['precision']:.4f}"],
            ["Recall @ Opt Thr", f"{champ_eval['recall']:.4f}", f"{mlp_test_opt['recall']:.4f}"],
            ["F1 @ Opt Thr", f"{champ_eval['f1']:.4f}", f"{mlp_test_opt['f1']:.4f}"],
            ["False Negatives (FN)", str(champ_eval["fn"]), str(mlp_test_opt["fn"])],
            ["False Positives (FP)", str(champ_eval["fp"]), str(mlp_test_opt["fp"])],
            ["Total Business Cost (INR)", f"{champ_eval['total_cost_inr']:.2f}", f"{mlp_test_opt['total_cost_inr']:.2f}"],
            ["Artifact Path", "models/cancel_pipeline.joblib", "models/cancel_mlp.pt"],
            ["Artifact Size", f"{champ_size_mb:.4f} MB", f"{ckpt_size_mb:.4f} MB"],
        ],
    ):
        emit(ln)
    emit("")

    winner_label = (
        "Stage 2 Champion (`LogisticRegression+class_weight`)"
        if champ_eval["total_cost_inr"] <= mlp_test_opt["total_cost_inr"] and champ_roc >= mlp_test_roc
        else "Stage 3 Challenger (`PyTorch CancelMLP`)"
    )
    emit("## 4. Checkpoint Verification & Conclusion")
    emit("")
    emit(f"- Checkpoint saved: `models/cancel_mlp.pt` ({ckpt_size_mb:.4f} MB < 25 MB PASS)")
    emit(f"- Reload verification (`weights_only=True` + metadata reconstruction): max |prob diff| = {reload_max_diff:.2e} (<= 1e-6 PASS)")
    emit(f"- Cost/AUC Comparison Winner: {winner_label}")

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partB_neural_challenger.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
