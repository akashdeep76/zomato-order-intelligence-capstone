"""Part C: Customer Segmentation, Anomaly Detection & Item-Based Collaborative Filtering."""

import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import clean_orders, load_raw_orders
from src.customer_intelligence import (
    SEED,
    detect_order_anomalies,
    evaluate_item_cf,
    run_customer_segmentation,
)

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


def main() -> None:
    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    emit("# Part C — Customer Intelligence Report")
    emit("")
    emit(f"- Random seed: {SEED}")
    emit("")

    # 1. Customer Segmentation
    customers_df = pd.read_csv("data/customers.csv")
    seg = run_customer_segmentation(customers_df, k_values=(2, 3, 4, 5, 6, 7), random_state=SEED)
    k_df = seg["k_metrics"]
    best_k = seg["best_k"]
    profiles = seg["cluster_profiles"]

    emit("## 1. Customer Segmentation (K-Means & PCA on data/customers.csv)")
    emit("")
    emit(f"- Customers analyzed: {len(customers_df)} | Standardized features: `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`")
    emit(f"- Selected optimal K (Silhouette + Dunn Index): **K = {best_k}**")
    emit("")
    for ln in _md_table(
        ["K", "Inertia", "Silhouette Score", "Dunn Index"],
        [
            [
                str(int(r["k"])),
                f"{r['inertia']:.2f}",
                f"{r['silhouette']:.4f}",
                f"{r['dunn_index']:.4f}",
            ]
            for _, r in k_df.iterrows()
        ],
    ):
        emit(ln)
    emit("")
    emit(f"### Cluster Sizes & Unscaled Mean Feature Profiles (K = {best_k})")
    emit("")
    for ln in _md_table(
        ["Cluster", "Size", "Share", "monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share", "Business Persona"],
        [
            [
                str(int(r["cluster"])),
                str(int(r["size"])),
                f"{r['pct']:.2f}%",
                f"{r['monthly_orders']:.2f}",
                f"{r['avg_order_value_inr']:.2f}",
                f"{r['promo_share']:.3f}",
                f"{r['late_night_share']:.3f}",
                str(r["persona"]),
            ]
            for _, r in profiles.iterrows()
        ],
    ):
        emit(ln)
    emit("")
    emit("### PCA Explained Variance & PC1/PC2 Loadings")
    emit("")
    evr = seg["explained_variance_ratio"]
    cvr = seg["cumulative_variance_ratio"]
    for ln in _md_table(
        ["Component", "Explained Variance Ratio", "Cumulative Variance Ratio"],
        [
            [f"PC{i + 1}", f"{evr[i]:.4f} ({evr[i] * 100:.2f}%)", f"{cvr[i]:.4f} ({cvr[i] * 100:.2f}%)"]
            for i in range(len(evr))
        ],
    ):
        emit(ln)
    emit("")
    load_df = seg["pca_loadings"]
    for ln in _md_table(
        ["Feature", "PC1 Loading", "PC2 Loading"],
        [
            [str(idx), f"{row['PC1_loading']:.4f}", f"{row['PC2_loading']:.4f}"]
            for idx, row in load_df.iterrows()
        ],
    ):
        emit(ln)
    emit("")

    # 2. Anomaly Detection
    raw_orders = load_raw_orders("data/orders.csv")
    cleaned_orders = clean_orders(raw_orders)
    truth_df = pd.read_csv("data/anomaly_truth.csv")
    assert int(cleaned_orders["order_id"].isin(truth_df["order_id"]).sum()) == len(truth_df), (
        "Not all ground-truth anomalies survived cleaning"
    )
    anom_df = detect_order_anomalies(cleaned_orders, truth_df, random_state=SEED)
    iso_row = anom_df[anom_df["detector"].str.startswith("IsolationForest")].iloc[0]
    assert float(iso_row["f1"]) >= 0.90, f"IsolationForest F1 too low: {iso_row['f1']}"

    emit("## 2. Anomaly Detection (Cleaned Orders vs. data/anomaly_truth.csv)")
    emit("")
    emit(f"- Cleaned orders evaluated: {len(cleaned_orders)} | Injected ground-truth anomalies: {len(truth_df)}")
    emit("")
    for ln in _md_table(
        ["Detector", "Flagged", "TP", "FP", "FN", "Precision", "Recall", "F1-Score"],
        [
            [
                str(r["detector"]),
                str(int(r["flagged"])),
                str(int(r["tp"])),
                str(int(r["fp"])),
                str(int(r["fn"])),
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1']:.4f}",
            ]
            for _, r in anom_df.iterrows()
        ],
    ):
        emit(ln)
    emit("")
    emit(f"- Assertion PASS: Isolation Forest F1 = {iso_row['f1']:.4f} (>= 0.90)")
    emit("")

    # 3. Item-Based Collaborative Filtering
    interactions_df = pd.read_csv("data/interactions.csv")
    restaurants_df = pd.read_csv("data/restaurants.csv")
    cf_res = evaluate_item_cf(
        interactions_df,
        restaurants_df,
        k_neighbors=20,
        top_n=5,
        sample_users_count=3,
        random_state=SEED,
    )
    assert cf_res["cf_rmse"] < cf_res["baseline_rmse"], "CF did not beat global-mean RMSE"
    assert cf_res["cf_mae"] < cf_res["baseline_mae"], "CF did not beat global-mean MAE"

    emit("## 3. Item-Based Collaborative Filtering (data/interactions.csv)")
    emit("")
    emit(
        f"- Train interactions: {cf_res['train_rows']} | Test interactions: {cf_res['test_rows']} | "
        f"Users with held-out liked items (rating >= 4): {cf_res['n_eval_users_liked']}"
    )
    emit("")
    for ln in _md_table(
        ["Model", "Test RMSE", "Test MAE"],
        [
            ["Global-Mean Baseline", f"{cf_res['baseline_rmse']:.4f}", f"{cf_res['baseline_mae']:.4f}"],
            ["Item-Based CF (Cosine, k=20)", f"{cf_res['cf_rmse']:.4f}", f"{cf_res['cf_mae']:.4f}"],
        ],
    ):
        emit(ln)
    emit("")
    for ln in _md_table(
        ["Ranking Metric (Held-Out Liked >= 4)", "Score"],
        [
            ["Precision@5", f"{cf_res['precision_at_5']:.4f}"],
            ["Recall@5", f"{cf_res['recall_at_5']:.4f}"],
            ["HitRate@5", f"{cf_res['hit_rate_at_5']:.4f}"],
        ],
    ):
        emit(ln)
    emit("")
    emit("### Sample Top-5 Restaurant Recommendations for 3 Users")
    emit("")
    for sample in cf_res["samples"]:
        emit(
            f"- **User {sample['user_id']}** (train ratings={sample['train_count']}, "
            f"all train cuisines={sample['train_cuisines']}, liked >=4 cuisines={sample['liked_train_cuisines']}):"
        )
        emit("")
        for ln in _md_table(
            ["Rank", "restaurant_id", "Cuisine", "Restaurant Rating", "Predicted Score"],
            [
                [
                    str(idx + 1),
                    str(rec["restaurant_id"]),
                    rec["cuisine"],
                    f"{rec['rest_rating']:.1f}",
                    f"{rec['pred_score']:.3f}",
                ]
                for idx, rec in enumerate(sample["recommendations"])
            ],
        ):
            emit(ln)
        emit("")

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partC_customer_intelligence.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
