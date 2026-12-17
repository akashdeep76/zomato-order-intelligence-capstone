"""Feature drift monitoring using KS-test and Population Stability Index (PSI)."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
CONTINUOUS_FEATURES = ["distance_km", "prep_time_min", "rider_load", "order_value_inr", "items"]
CATEGORICAL_FEATURES = ["weather", "city", "payment_mode"]
PSI_ALERT_THRESHOLD = 0.20
KS_ALPHA = 0.05


def compute_psi_numeric(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index using quantile bins defined on the reference array."""
    exp = expected[~np.isnan(expected)]
    act = actual[~np.isnan(actual)]
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.clip(exp_counts / max(1, len(exp)), 1e-6, None)
    act_pct = np.clip(act_counts / max(1, len(act)), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    """Compute PSI across categorical feature levels."""
    exp_s = expected.fillna("MISSING").astype(str)
    act_s = actual.fillna("MISSING").astype(str)
    cats = sorted(set(exp_s.unique()) | set(act_s.unique()))
    exp_dist = exp_s.value_counts(normalize=True)
    act_dist = act_s.value_counts(normalize=True)
    psi = 0.0
    for c in cats:
        p_e = max(float(exp_dist.get(c, 0.0)), 1e-6)
        p_a = max(float(act_dist.get(c, 0.0)), 1e-6)
        psi += (p_a - p_e) * np.log(p_a / p_e)
    return float(psi)


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame, batch_name: str) -> pd.DataFrame:
    """Run KS-test (continuous) and PSI (continuous + categorical) against ref_df."""
    rows: list[dict[str, Any]] = []
    for col in CONTINUOUS_FEATURES:
        ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
        cur_vals = cur_df[col].dropna().to_numpy(dtype=float)
        ks_stat, ks_p = stats.ks_2samp(ref_vals, cur_vals)
        psi = compute_psi_numeric(ref_vals, cur_vals, bins=10)
        alert = (psi > PSI_ALERT_THRESHOLD) or (ks_p < KS_ALPHA)
        rows.append({
            "batch": batch_name,
            "feature": col,
            "type": "continuous",
            "ks_stat": float(ks_stat),
            "ks_p": float(ks_p),
            "psi": float(psi),
            "alert": "DRIFT_ALERT" if alert else "OK",
        })

    for col in CATEGORICAL_FEATURES:
        psi = compute_psi_categorical(ref_df[col], cur_df[col])
        alert = psi > PSI_ALERT_THRESHOLD
        rows.append({
            "batch": batch_name,
            "feature": col,
            "type": "categorical",
            "ks_stat": np.nan,
            "ks_p": np.nan,
            "psi": float(psi),
            "alert": "DRIFT_ALERT" if alert else "OK",
        })
    return pd.DataFrame(rows)


def create_synthetic_drifted_batch(test_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Create synthetic drifted batch (+30% distance_km, +20% prep_time_min, shifted heavy_rain)."""
    rng = np.random.default_rng(seed)
    drifted = test_df.copy()
    drifted["distance_km"] = drifted["distance_km"] * 1.30
    drifted["prep_time_min"] = drifted["prep_time_min"] * 1.20
    clear_idx = drifted.index[drifted["weather"] == "clear"].to_numpy()
    n_shift = int(round(0.35 * len(clear_idx)))
    shift_idx = rng.choice(clear_idx, size=n_shift, replace=False)
    drifted.loc[shift_idx, "weather"] = "heavy_rain"
    return drifted


def run_drift_suite() -> dict[str, pd.DataFrame]:
    """Compare train.csv vs test.csv (stable) and vs synthetic drifted batch (alerts triggered)."""
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    drifted_df = create_synthetic_drifted_batch(test_df, seed=SEED)

    test_drift = evaluate_drift(train_df, test_df, "test.csv (Holdout)")
    syn_drift = evaluate_drift(train_df, drifted_df, "Synthetic Drifted Batch")

    assert (test_drift["psi"] <= PSI_ALERT_THRESHOLD).all(), (
        f"Unexpected high PSI on holdout test.csv:\n{test_drift}"
    )
    assert (syn_drift.loc[syn_drift["feature"].isin(["distance_km", "prep_time_min", "weather"]), "alert"] == "DRIFT_ALERT").all(), (
        f"Expected DRIFT_ALERT on all drifted features:\n{syn_drift}"
    )
    assert (syn_drift["psi"] > PSI_ALERT_THRESHOLD).sum() >= 2, (
        f"Expected PSI > 0.20 alerts on drifted features:\n{syn_drift}"
    )
    assert (syn_drift.loc[syn_drift["feature"].isin(["distance_km", "prep_time_min"]), "ks_p"] < KS_ALPHA).all(), (
        f"Expected KS p < 0.05 on drifted continuous features:\n{syn_drift}"
    )

    return {"holdout": test_drift, "synthetic": syn_drift}


def main() -> None:
    res = run_drift_suite()
    for key, df in res.items():
        print(f"--- Drift Check: {key} ---")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
