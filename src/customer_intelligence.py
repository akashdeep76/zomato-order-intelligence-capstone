"""Part C: Customer Segmentation, Anomaly Detection, and Item-Based Collaborative Filtering."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

SEED = 42
SEGMENT_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


def compute_dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute Dunn Index: min inter-cluster distance / max intra-cluster diameter."""
    dist_mat = cdist(X, X, metric="euclidean")
    unique_labels = np.unique(labels)
    clusters = [np.where(labels == lbl)[0] for lbl in unique_labels]

    max_intra_diam = 0.0
    for idx in clusters:
        if len(idx) > 1:
            diam = float(np.max(dist_mat[np.ix_(idx, idx)]))
            if diam > max_intra_diam:
                max_intra_diam = diam

    min_inter_dist = float("inf")
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            d = float(np.min(dist_mat[np.ix_(clusters[i], clusters[j])]))
            if d < min_inter_dist:
                min_inter_dist = d

    if max_intra_diam <= 0.0:
        return 0.0
    return float(min_inter_dist / max_intra_diam)


def _assign_persona(profile_row: pd.Series, all_profiles: pd.DataFrame) -> str:
    """Assign a clear business persona based on dominant unscaled cluster characteristics."""
    if profile_row["promo_share"] == all_profiles["promo_share"].max() and profile_row["monthly_orders"] == all_profiles["monthly_orders"].max():
        return "Frequent Promo Hunters"
    if profile_row["avg_order_value_inr"] == all_profiles["avg_order_value_inr"].max() and profile_row["late_night_share"] == all_profiles["late_night_share"].max():
        return "Late-Night High Spenders"
    if profile_row["monthly_orders"] == all_profiles["monthly_orders"].min():
        return "Casual Low-Frequency Diners"
    return f"Balanced Segment (AOV {profile_row['avg_order_value_inr']:.0f})"


def run_customer_segmentation(
    customers_df: pd.DataFrame,
    k_values: tuple[int, ...] = (2, 3, 4, 5, 6, 7),
    random_state: int = SEED,
) -> dict[str, Any]:
    """Run StandardScaler + KMeans (K=2..7), Dunn/Silhouette selection, and PCA."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customers_df[SEGMENT_FEATURES].to_numpy(dtype=np.float64))

    k_metrics: list[dict[str, Any]] = []
    models: dict[int, KMeans] = {}
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        dunn = compute_dunn_index(X_scaled, labels)
        k_metrics.append({
            "k": int(k),
            "inertia": float(km.inertia_),
            "silhouette": sil,
            "dunn_index": dunn,
        })
        models[k] = km

    metrics_df = pd.DataFrame(k_metrics)
    # Combined rank selection: highest Silhouette + Dunn Index
    sil_rank = metrics_df["silhouette"].rank(ascending=False)
    dunn_rank = metrics_df["dunn_index"].rank(ascending=False)
    best_idx = int((sil_rank + dunn_rank).idxmin())
    best_k = int(metrics_df.loc[best_idx, "k"])
    best_labels = models[best_k].labels_

    prof_df = customers_df[SEGMENT_FEATURES].copy()
    prof_df["cluster"] = best_labels
    cluster_sizes = prof_df["cluster"].value_counts().sort_index()
    cluster_means = prof_df.groupby("cluster")[SEGMENT_FEATURES].mean().sort_index()
    cluster_means["size"] = cluster_sizes
    cluster_means["pct"] = 100.0 * cluster_sizes / len(customers_df)
    cluster_means["persona"] = [
        _assign_persona(row, cluster_means) for _, row in cluster_means.iterrows()
    ]

    pca = PCA(n_components=len(SEGMENT_FEATURES), random_state=random_state)
    pca.fit(X_scaled)
    loadings_df = pd.DataFrame(
        pca.components_[:2].T,
        index=SEGMENT_FEATURES,
        columns=["PC1_loading", "PC2_loading"],
    )

    return {
        "k_metrics": metrics_df,
        "best_k": best_k,
        "cluster_profiles": cluster_means.reset_index(),
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
        "pca_loadings": loadings_df,
    }


def detect_order_anomalies(
    cleaned_orders: pd.DataFrame,
    truth_df: pd.DataFrame,
    random_state: int = SEED,
) -> pd.DataFrame:
    """Compare Z-score, IQR, and Isolation Forest on items & order_value_inr against truth."""
    truth_ids = set(truth_df["order_id"].tolist())
    y_true = cleaned_orders["order_id"].isin(truth_ids).to_numpy(dtype=int)

    items = cleaned_orders["items"].to_numpy(dtype=np.float64)
    val = cleaned_orders["order_value_inr"].to_numpy(dtype=np.float64)

    # 1. Z-score (z > 3.0 on order_value_inr or items)
    z_items = (items - np.mean(items)) / np.std(items, ddof=0)
    z_val = (val - np.mean(val)) / np.std(val, ddof=0)
    pred_z = ((z_items > 3.0) | (z_val > 3.0)).astype(int)

    # 2. IQR (> Q3 + 1.5 * IQR)
    q1_i, q3_i = np.percentile(items, [25, 75])
    q1_v, q3_v = np.percentile(val, [25, 75])
    upper_i = q3_i + 1.5 * (q3_i - q1_i)
    upper_v = q3_v + 1.5 * (q3_v - q1_v)
    pred_iqr = ((items > upper_i) | (val > upper_v)).astype(int)

    # 3. Isolation Forest on standardized [items, order_value_inr]
    X_anom = StandardScaler().fit_transform(
        cleaned_orders[["items", "order_value_inr"]].to_numpy(dtype=np.float64)
    )
    iso = IsolationForest(contamination=0.01, random_state=random_state)
    pred_iso = (iso.fit_predict(X_anom) == -1).astype(int)

    results: list[dict[str, Any]] = []
    for name, y_pred in (
        ("Z-score (z > 3.0)", pred_z),
        ("IQR (> Q3 + 1.5*IQR)", pred_iqr),
        ("IsolationForest (contam=0.01)", pred_iso),
    ):
        tp = int(np.sum((y_pred == 1) & (y_true == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))
        results.append({
            "detector": name,
            "flagged": int(np.sum(y_pred)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        })

    return pd.DataFrame(results)


def split_interactions(
    interactions_df: pd.DataFrame,
    test_frac: float = 0.2,
    min_user_interactions: int = 3,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic per-user ~80/20 split keeping users with history in both splits."""
    rng = np.random.default_rng(random_state)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, grp in interactions_df.groupby("user_id", sort=True):
        n = len(grp)
        if n < min_user_interactions:
            train_parts.append(grp)
            continue
        n_test = max(1, int(round(test_frac * n)))
        n_test = min(n_test, n - 1)
        perm = rng.permutation(n)
        test_idx = perm[:n_test]
        train_idx = perm[n_test:]
        test_parts.append(grp.iloc[test_idx])
        train_parts.append(grp.iloc[train_idx])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, test_df


class ItemBasedCF:
    """Item-based collaborative filtering with centered cosine similarity."""

    def __init__(self, k_neighbors: int = 20) -> None:
        self.k_neighbors = k_neighbors
        self.user_ids: list[int] = []
        self.item_ids: list[int] = []
        self.user_to_idx: dict[int, int] = {}
        self.item_to_idx: dict[int, int] = {}
        self.rating_mat: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.global_mean: float = 0.0
        self.item_means: np.ndarray = np.empty(0, dtype=np.float64)
        self.item_sim: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def fit(self, train_df: pd.DataFrame) -> "ItemBasedCF":
        self.user_ids = sorted(train_df["user_id"].unique().tolist())
        self.item_ids = sorted(train_df["restaurant_id"].unique().tolist())
        self.user_to_idx = {u: idx for idx, u in enumerate(self.user_ids)}
        self.item_to_idx = {i: idx for idx, i in enumerate(self.item_ids)}

        mat = np.full((len(self.user_ids), len(self.item_ids)), np.nan, dtype=np.float64)
        u_idx = train_df["user_id"].map(self.user_to_idx).to_numpy()
        i_idx = train_df["restaurant_id"].map(self.item_to_idx).to_numpy()
        mat[u_idx, i_idx] = train_df["rating"].to_numpy(dtype=np.float64)
        self.rating_mat = mat

        self.global_mean = float(np.nanmean(mat))
        with np.errstate(all="ignore"):
            means = np.nanmean(mat, axis=0)
        self.item_means = np.where(np.isnan(means), self.global_mean, means)

        centered = np.where(np.isnan(mat), 0.0, mat - self.global_mean)
        sim = cosine_similarity(centered.T)
        np.fill_diagonal(sim, 0.0)
        self.item_sim = sim
        return self

    def predict_user_all_items(self, user_id: int) -> np.ndarray:
        """Predict ratings for all catalog items for a given user_id."""
        if user_id not in self.user_to_idx:
            return self.item_means.copy()

        u = self.user_to_idx[user_id]
        u_ratings = self.rating_mat[u]
        rated_mask = ~np.isnan(u_ratings)
        if not rated_mask.any():
            return self.item_means.copy()

        rated_idx = np.where(rated_mask)[0]
        rated_dev = u_ratings[rated_idx] - self.item_means[rated_idx]

        # Similarity between all target items and this user's rated items: (n_items, n_rated)
        sims = self.item_sim[:, rated_idx]
        if len(rated_idx) > self.k_neighbors:
            # Keep top-k neighbors by |similarity| per target item
            top_k_idx = np.argpartition(np.abs(sims), -self.k_neighbors, axis=1)[:, -self.k_neighbors :]
            row_idx = np.arange(sims.shape[0])[:, None]
            sims_k = sims[row_idx, top_k_idx]
            dev_k = rated_dev[top_k_idx]
        else:
            sims_k = sims
            dev_k = np.broadcast_to(rated_dev, sims_k.shape)

        denom = np.sum(np.abs(sims_k), axis=1)
        numer = np.sum(sims_k * dev_k, axis=1)
        preds = np.where(denom > 1e-12, self.item_means + numer / denom, self.item_means)
        return np.clip(preds, 1.0, 5.0)

    def predict_pairs(self, df: pd.DataFrame) -> np.ndarray:
        preds = np.empty(len(df), dtype=np.float64)
        cache: dict[int, np.ndarray] = {}
        for pos, (uid, iid) in enumerate(zip(df["user_id"], df["restaurant_id"])):
            if uid not in cache:
                cache[int(uid)] = self.predict_user_all_items(int(uid))
            if iid in self.item_to_idx:
                preds[pos] = cache[int(uid)][self.item_to_idx[int(iid)]]
            else:
                preds[pos] = self.global_mean
        return preds

    def recommend_top_k(self, user_id: int, k: int = 5) -> list[tuple[int, float]]:
        scores = self.predict_user_all_items(user_id).copy()
        if user_id in self.user_to_idx:
            rated_mask = ~np.isnan(self.rating_mat[self.user_to_idx[user_id]])
            scores[rated_mask] = -np.inf
        top_idx = np.argsort(scores)[::-1][:k]
        return [(self.item_ids[idx], float(scores[idx])) for idx in top_idx]


def evaluate_item_cf(
    interactions_df: pd.DataFrame,
    restaurants_df: pd.DataFrame,
    k_neighbors: int = 20,
    top_n: int = 5,
    sample_users_count: int = 3,
    random_state: int = SEED,
) -> dict[str, Any]:
    """Train and evaluate Item-Based CF on rating error and Top-5 ranking metrics."""
    train_df, test_df = split_interactions(
        interactions_df, test_frac=0.2, min_user_interactions=3, random_state=random_state
    )
    cf = ItemBasedCF(k_neighbors=k_neighbors).fit(train_df)

    y_test = test_df["rating"].to_numpy(dtype=np.float64)
    cf_preds = cf.predict_pairs(test_df)
    global_preds = np.full_like(y_test, cf.global_mean)

    cf_rmse = float(root_mean_squared_error(y_test, cf_preds))
    cf_mae = float(mean_absolute_error(y_test, cf_preds))
    base_rmse = float(root_mean_squared_error(y_test, global_preds))
    base_mae = float(mean_absolute_error(y_test, global_preds))

    # Ranking quality on held-out liked items (rating >= 4)
    liked_test = test_df[test_df["rating"] >= 4].groupby("user_id")["restaurant_id"].apply(set)
    p_at_k: list[float] = []
    r_at_k: list[float] = []
    hit_at_k: list[float] = []

    for uid, rel_items in liked_test.items():
        recs = [rid for rid, _ in cf.recommend_top_k(int(uid), k=top_n)]
        hits = len(set(recs) & rel_items)
        p_at_k.append(hits / float(top_n))
        r_at_k.append(hits / float(len(rel_items)))
        hit_at_k.append(1.0 if hits > 0 else 0.0)

    # Sample 3 users with liked held-out items for qualitative Top-5 display
    rng = np.random.default_rng(random_state)
    eligible_sample_users = sorted(liked_test.index.tolist())
    chosen_users = [
        int(u) for u in rng.choice(eligible_sample_users, size=min(sample_users_count, len(eligible_sample_users)), replace=False)
    ]

    rest_lookup = restaurants_df.set_index("restaurant_id")
    samples: list[dict[str, Any]] = []
    for uid in chosen_users:
        u_hist = train_df[train_df["user_id"] == uid].merge(
            restaurants_df[["restaurant_id", "cuisine"]], on="restaurant_id", how="left"
        )
        liked_hist = u_hist[u_hist["rating"] >= 4]["cuisine"].value_counts().to_dict()
        all_hist = u_hist["cuisine"].value_counts().to_dict()
        top5 = cf.recommend_top_k(uid, k=top_n)
        rec_rows = []
        for rid, pred_score in top5:
            info = rest_lookup.loc[rid]
            rec_rows.append({
                "restaurant_id": rid,
                "cuisine": str(info["cuisine"]),
                "rest_rating": float(info["rating"]),
                "pred_score": round(pred_score, 3),
            })
        samples.append({
            "user_id": uid,
            "train_count": len(u_hist),
            "train_cuisines": all_hist,
            "liked_train_cuisines": liked_hist,
            "recommendations": rec_rows,
        })

    return {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "n_eval_users_liked": len(liked_test),
        "cf_rmse": cf_rmse,
        "cf_mae": cf_mae,
        "baseline_rmse": base_rmse,
        "baseline_mae": base_mae,
        "precision_at_5": float(np.mean(p_at_k)),
        "recall_at_5": float(np.mean(r_at_k)),
        "hit_rate_at_5": float(np.mean(hit_at_k)),
        "samples": samples,
    }
