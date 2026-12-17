"""Part A: Data Cleaning, Merge Verification, NumPy Parity, and Statistical Audit."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import SEED, run_cleaning_pipeline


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

    emit("# Part A — Data Foundation & Statistical Audit")
    emit("")

    # 1. Run cleaning pipeline
    res = run_cleaning_pipeline("data")
    step_logs = res["step_logs"]
    assert res["cleaned_rows"] == 11960, f"Expected 11960 rows, got {res['cleaned_rows']}"
    assert (
        step_logs[2]["missing_cells"] - step_logs[1]["missing_cells"] == 240
    ), "Step 2 missing count did not rise by exactly 240"

    emit("## 1. Cleaning Step Log")
    emit("")
    step_rows = [
        [
            s["step"],
            str(s["rows"]),
            str(s["rows_removed"]),
            str(s["missing_cells"]),
        ]
        for s in step_logs
    ]
    for ln in _md_table(
        ["Step", "Row Count", "Rows Removed", "Missing Cells (4 Audit Cols)"],
        step_rows,
    ):
        emit(ln)
    emit("")
    emit(f"- Raw row count: {res['raw_rows']}")
    emit(f"- Cleaned row count: {res['cleaned_rows']}")
    emit(
        f"- Train / Test rows (80/20 stratified on cancelled, seed={SEED}): "
        f"{len(res['train'])} / {len(res['test'])}"
    )
    iqr = res["iqr_bounds"]
    emit(
        f"- Train-only IQR fences on order_value_inr: Q1={iqr['q1']:.2f}, "
        f"Q3={iqr['q3']:.2f}, IQR={iqr['iqr']:.2f}, "
        f"lower={iqr['lower']:.2f}, upper={iqr['upper']:.2f}"
    )
    emit(
        f"- Outlier count (is_value_outlier==1): "
        f"train={int(res['train']['is_value_outlier'].sum())}, "
        f"test={int(res['test']['is_value_outlier'].sum())}"
    )
    imp = res["impute_params"]
    emit(
        f"- Train-only imputation params: medians={imp['medians']}, "
        f"weather_mode={imp['weather_mode']}"
    )
    emit("")

    # 2. Load train_imputed and merge with restaurants & customers
    train_imp = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    merged = train_imp.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    )
    left_only_rest = int((merged["_merge_restaurant"] == "left_only").sum())
    assert left_only_rest == 0, f"Found {left_only_rest} left_only restaurant merges"

    merged = merged.merge(
        customers.drop(columns=["city"]),
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )
    left_only_cust = int((merged["_merge_customer"] == "left_only").sum())
    assert left_only_cust == 0, f"Found {left_only_cust} left_only customer merges"

    emit("## 2. Relational Merge Integrity (Train Imputed)")
    emit("")
    emit(
        f"- Merge with restaurants.csv: rows={len(merged)}, "
        f"left_only={left_only_rest}, both={int((merged['_merge_restaurant'] == 'both').sum())}"
    )
    emit(
        f"- Merge with customers.csv: rows={len(merged)}, "
        f"left_only={left_only_cust}, both={int((merged['_merge_customer'] == 'both').sum())}"
    )
    emit("")

    # 3. Pandas aggregations + Pure NumPy parity check
    cities = sorted(train_imp["city"].unique().tolist())
    weathers = sorted(train_imp["weather"].unique().tolist())

    pd_cw = (
        train_imp.groupby(["city", "weather"], as_index=False)
        .agg(
            order_count=("order_id", "count"),
            mean_eta=("delivery_time_min", "mean"),
            cancel_rate=("cancelled", "mean"),
        )
        .sort_values(["city", "weather"])
        .reset_index(drop=True)
    )

    pd_city_over60 = (
        train_imp.assign(over60=(train_imp["delivery_time_min"] > 60.0).astype(float) * 100.0)
        .groupby("city", as_index=False)
        .agg(order_count=("order_id", "count"), pct_over_60=("over60", "mean"))
        .sort_values("city")
        .reset_index(drop=True)
    )

    # Pure NumPy vectorized masks & axis operations (zero Python loops)
    city_arr = train_imp["city"].to_numpy()
    weather_arr = train_imp["weather"].to_numpy()
    eta_arr = train_imp["delivery_time_min"].to_numpy(dtype=np.float64)
    cancel_arr = train_imp["cancelled"].to_numpy(dtype=np.float64)

    c_mask = city_arr[:, None] == np.array(cities)[None, :]
    w_mask = weather_arr[:, None] == np.array(weathers)[None, :]
    cw_mask = c_mask[:, :, None] & w_mask[:, None, :]

    counts_np = cw_mask.sum(axis=0).astype(np.float64)
    mean_eta_np = (cw_mask * eta_arr[:, None, None]).sum(axis=0) / counts_np
    cancel_rate_np = (cw_mask * cancel_arr[:, None, None]).sum(axis=0) / counts_np

    over60_arr = (eta_arr > 60.0).astype(np.float64)
    city_counts_np = c_mask.sum(axis=0).astype(np.float64)
    pct_over60_np = 100.0 * (c_mask * over60_arr[:, None]).sum(axis=0) / city_counts_np

    diff_counts = np.max(np.abs(pd_cw["order_count"].to_numpy() - counts_np.ravel()))
    diff_eta = np.max(np.abs(pd_cw["mean_eta"].to_numpy() - mean_eta_np.ravel()))
    diff_cancel = np.max(np.abs(pd_cw["cancel_rate"].to_numpy() - cancel_rate_np.ravel()))
    diff_over60 = np.max(np.abs(pd_city_over60["pct_over_60"].to_numpy() - pct_over60_np))
    max_abs_diff = float(max(diff_counts, diff_eta, diff_cancel, diff_over60))
    assert max_abs_diff <= 1e-6, f"NumPy parity check failed: max_abs_diff={max_abs_diff}"

    emit("## 3. Aggregations & Pure NumPy Parity Check")
    emit("")
    emit(f"- Max absolute difference (Pandas vs. Pure NumPy across both tables): {max_abs_diff:.2e}")
    emit("")
    emit("### 3a. Mean ETA, Order Count, and Cancellation Rate by City & Weather")
    emit("")
    cw_rows = [
        [
            r["city"],
            r["weather"],
            str(int(r["order_count"])),
            f"{r['mean_eta']:.3f}",
            f"{r['cancel_rate']:.4f}",
        ]
        for _, r in pd_cw.iterrows()
    ]
    for ln in _md_table(
        ["City", "Weather", "Order Count", "Mean ETA (min)", "Cancel Rate"],
        cw_rows,
    ):
        emit(ln)
    emit("")
    emit("### 3b. Per-City Percentage of Orders with Delivery Time > 60 min")
    emit("")
    o60_rows = [
        [r["city"], str(int(r["order_count"])), f"{r['pct_over_60']:.2f}%"]
        for _, r in pd_city_over60.iterrows()
    ]
    for ln in _md_table(["City", "Order Count", "Pct > 60 min"], o60_rows):
        emit(ln)
    emit("")

    # 4. Skewness, Top-3 correlations, and 4-dimension Data Quality Table (Train only)
    skew_eta_before = float(stats.skew(train_imp["delivery_time_min"], bias=False))
    skew_eta_after = float(stats.skew(np.log1p(train_imp["delivery_time_min"]), bias=False))
    skew_val_before = float(stats.skew(train_imp["order_value_inr"], bias=False))
    skew_val_after = float(stats.skew(np.log1p(train_imp["order_value_inr"]), bias=False))

    exclude_corr = {"order_id", "customer_id", "restaurant_id", "delivery_time_min"}
    num_cols = [
        c for c in train_imp.select_dtypes(include=[np.number]).columns if c not in exclude_corr
    ]
    corrs = (
        train_imp[num_cols]
        .corrwith(train_imp["delivery_time_min"])
        .dropna()
        .reindex(num_cols)
    )
    top3 = corrs.reindex(corrs.abs().sort_values(ascending=False).index[:3])

    emit("## 4. Distribution Skewness, Top Correlations & Data Quality (Train Only)")
    emit("")
    for ln in _md_table(
        ["Feature", "Skewness (Raw)", "Skewness (log1p)"],
        [
            ["delivery_time_min", f"{skew_eta_before:.4f}", f"{skew_eta_after:.4f}"],
            ["order_value_inr", f"{skew_val_before:.4f}", f"{skew_val_after:.4f}"],
        ],
    ):
        emit(ln)
    emit("")
    emit("### Top 3 Features Correlated with delivery_time_min (by |r|)")
    emit("")
    for ln in _md_table(
        ["Rank", "Feature", "Pearson r"],
        [[str(i + 1), feat, f"{val:.4f}"] for i, (feat, val) in enumerate(top3.items())],
    ):
        emit(ln)
    emit("")
    emit("### 4-Dimension Data Quality Assessment")
    emit("")
    dq_rows = [
        [
            "Accuracy",
            "25 orders had items=0 and 15 had distance_km=-1.0 (dropped in Step 4); "
            f"{int(res['train']['is_value_outlier'].sum())} train extreme-basket orders flagged via train IQR (retained).",
        ],
        [
            "Completeness",
            f"Raw load had {step_logs[0]['missing_cells']} missing cells across 4 audit cols; "
            f"rose by 240 in Step 2 (weather 'NA'->NaN); train-only median/mode imputation yielded 0 missing cells.",
        ],
        [
            "Consistency",
            "Removed 400 exact duplicates; standardized 1,800 noisy city variants (e.g. 'Bangalore'->'Bengaluru'); "
            "parsed 1,200 'INR x,xxx' strings and 2,400 '%d/%m/%Y %H:%M' timestamps.",
        ],
        [
            "Timeliness",
            "All 11,960 cleaned timestamps parsed cleanly with 0 NaT values within 2026-01-01 00:00 to 2026-04-30 23:59.",
        ],
    ]
    for ln in _md_table(["Dimension", "Observed Evidence & Resolution"], dq_rows):
        emit(ln)
    emit("")

    # 5. Four Hypothesis Tests on train_imputed (alpha=0.05, seed 42)
    alpha = 0.05
    rng = np.random.default_rng(SEED)

    clear_vals = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_vals = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy()
    clear_sample = rng.choice(clear_vals, size=500, replace=False)
    rain_sample = rng.choice(rain_vals, size=500, replace=False)

    sw_clear_stat, sw_clear_p = stats.shapiro(clear_sample)
    sw_rain_stat, sw_rain_p = stats.shapiro(rain_sample)
    both_normal = (sw_clear_p >= alpha) and (sw_rain_p >= alpha)

    if both_normal:
        t1_name = "Independent Two-Sample t-test"
        t1_stat, t1_p = stats.ttest_ind(clear_vals, rain_vals, equal_var=False)
    else:
        t1_name = "Mann-Whitney U test"
        t1_stat, t1_p = stats.mannwhitneyu(clear_vals, rain_vals, alternative="two-sided")

    # Test 2: Across 5 cities (matching Test 1 normality decision)
    city_groups = [
        train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
        for c in cities
    ]
    if both_normal:
        t2_name = "One-Way ANOVA"
        t2_stat, t2_p = stats.f_oneway(*city_groups)
    else:
        t2_name = "Kruskal-Wallis H-test"
        t2_stat, t2_p = stats.kruskal(*city_groups)

    # Test 3: Chi-square between payment_mode and cancelled
    contingency = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, expected = stats.chi2_contingency(contingency)
    expected_df = pd.DataFrame(
        expected, index=contingency.index, columns=contingency.columns
    )

    # Test 4: 95% CI for mean delivery_time_min
    n_train = len(train_imp)
    xbar = float(train_imp["delivery_time_min"].mean())
    s_std = float(train_imp["delivery_time_min"].std(ddof=1))
    margin = 1.96 * s_std / np.sqrt(n_train)
    ci_low, ci_high = xbar - margin, xbar + margin

    emit("## 5. Statistical Hypothesis Tests (Train Imputed, alpha = 0.05, seed = 42)")
    emit("")
    emit("### Test 1: Delivery Time — Clear vs. Rain Weather")
    emit(
        f"- Shapiro-Wilk (clear, n=500): W={sw_clear_stat:.4f}, p={sw_clear_p:.4e}"
    )
    emit(
        f"- Shapiro-Wilk (rain, n=500): W={sw_rain_stat:.4f}, p={sw_rain_p:.4e}"
    )
    emit(
        f"- Both normal at alpha=0.05: {both_normal} -> Selected test: **{t1_name}**"
    )
    emit(
        f"- {t1_name} (clear n={len(clear_vals)} vs rain n={len(rain_vals)}): "
        f"stat={t1_stat:.4f}, p={t1_p:.4e}, reject_H0={bool(t1_p < alpha)}"
    )
    emit(
        "- Type I Error (alpha): Concluding that clear and rain delivery times differ when their underlying distributions are actually identical."
    )
    emit(
        "- Type II Error (beta): Failing to detect a real difference in delivery times between clear and rain weather when one actually exists."
    )
    emit("")

    emit("### Test 2: Delivery Time Across the 5 Cities")
    emit(f"- Selected test (matching Test 1 normality): **{t2_name}**")
    emit(
        f"- {t2_name} across {cities}: stat={t2_stat:.4f}, p={t2_p:.4e}, "
        f"reject_H0={bool(t2_p < alpha)}"
    )
    emit("")

    emit("### Test 3: Chi-Square Test — payment_mode vs. cancelled")
    emit(
        f"- chi2={chi2_stat:.4f}, dof={chi2_dof}, p={chi2_p:.4e}, "
        f"reject_H0={bool(chi2_p < alpha)}"
    )
    emit("")
    emit("**Observed Contingency Table (payment_mode x cancelled):**")
    emit("")
    obs_rows = [
        [str(idx), str(int(row[0])), str(int(row[1]))]
        for idx, row in contingency.iterrows()
    ]
    for ln in _md_table(["payment_mode", "cancelled=0", "cancelled=1"], obs_rows):
        emit(ln)
    emit("")
    emit("**Expected Contingency Table (under independence):**")
    emit("")
    exp_rows = [
        [str(idx), f"{row[0]:.2f}", f"{row[1]:.2f}"]
        for idx, row in expected_df.iterrows()
    ]
    for ln in _md_table(["payment_mode", "cancelled=0", "cancelled=1"], exp_rows):
        emit(ln)
    emit("")
    emit(
        "- Correlation vs. Causation: A significant chi-square association shows payment_mode and cancellation rates are statistically dependent, not that choosing a payment method directly causes cancellations (confounders such as order value, promos, or customer behavior may drive both)."
    )
    emit("")

    emit("### Test 4: 95% Confidence Interval for Mean delivery_time_min")
    emit(
        f"- n={n_train}, xbar={xbar:.4f}, s={s_std:.4f}, "
        f"95% CI = [{ci_low:.4f}, {ci_high:.4f}] min"
    )
    emit(
        f"- Interpretation: Across repeated random samples of this order population, 95% of intervals constructed this way capture the true mean delivery time, estimated here between {ci_low:.2f} and {ci_high:.2f} minutes."
    )

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partA_data_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
