"""Part A data loading, cleaning, outlier flagging, and train-only imputation."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
MISSING_AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def load_raw_orders(path: str | Path = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders CSV keeping literal 'NA' strings intact until Step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _count_missing(df: pd.DataFrame) -> int:
    return int(df[MISSING_AUDIT_COLS].isna().sum().sum())


def clean_orders(
    df: pd.DataFrame, return_log: bool = False
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run the 4-step deterministic cleaning pipeline and validate invariants."""
    logs: list[dict[str, Any]] = []
    work = df.copy()

    logs.append({
        "step": "Raw load",
        "rows": len(work),
        "rows_removed": 0,
        "missing_cells": _count_missing(work),
    })

    # Step 1: Drop exact duplicate rows (keep="first")
    prev_rows = len(work)
    work = work.drop_duplicates(keep="first").copy()
    logs.append({
        "step": "Step 1: Drop exact duplicates",
        "rows": len(work),
        "rows_removed": prev_rows - len(work),
        "missing_cells": _count_missing(work),
    })

    # Step 2: Normalize city text and convert literal "NA" in weather to np.nan
    prev_rows = len(work)
    work["city"] = (
        work["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    work["weather"] = work["weather"].replace("NA", np.nan)
    logs.append({
        "step": "Step 2: Normalize city & weather NA",
        "rows": len(work),
        "rows_removed": prev_rows - len(work),
        "missing_cells": _count_missing(work),
    })

    # Step 3: Parse order_value_inr to float and order_ts with two explicit formats
    prev_rows = len(work)
    work["order_value_inr"] = (
        work["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    ts_iso = pd.to_datetime(work["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    ts_dmy = pd.to_datetime(work["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    work["order_ts"] = ts_iso.fillna(ts_dmy)
    logs.append({
        "step": "Step 3: Parse currency & timestamps",
        "rows": len(work),
        "rows_removed": prev_rows - len(work),
        "missing_cells": _count_missing(work),
    })

    # Step 4: Drop impossible records (items == 0 or distance_km < 0), keep NaNs & extremes
    prev_rows = len(work)
    work = work[(work["items"] != 0) & ~(work["distance_km"] < 0)].copy()
    work = work.reset_index(drop=True)
    logs.append({
        "step": "Step 4: Drop items==0 & distance_km<0",
        "rows": len(work),
        "rows_removed": prev_rows - len(work),
        "missing_cells": _count_missing(work),
    })

    # Post-cleaning assertions
    assert int(work.duplicated().sum()) == 0, "Duplicate rows remain after cleaning"
    assert set(work["city"].unique()) == EXPECTED_CITIES, (
        f"Unexpected cities: {set(work['city'].unique())}"
    )
    assert (work["items"] >= 1).all(), "Found items < 1 after cleaning"
    non_null_dist = work.loc[work["distance_km"].notna(), "distance_km"]
    assert (non_null_dist > 0).all(), "Found non-positive distance_km after cleaning"
    assert work["order_ts"].notna().all(), "Unparsed order_ts values remain"
    assert (work["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all(), (
        "order_ts earlier than 2026-01-01 00:00"
    )
    assert (work["order_ts"] <= pd.Timestamp("2026-04-30 23:59")).all(), (
        "order_ts later than 2026-04-30 23:59"
    )
    assert pd.api.types.is_numeric_dtype(work["order_value_inr"]), (
        "order_value_inr is not numeric"
    )
    assert work["order_value_inr"].notna().all(), "Null order_value_inr after parsing"

    if return_log:
        return work, logs
    return work


def split_train_test(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform stratified 80/20 train/test split on cancelled."""
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["cancelled"],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
    data_dir: str | Path = "data",
    return_bounds: bool = False,
) -> (
    tuple[pd.DataFrame, pd.DataFrame]
    | tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]
):
    """Compute train-only IQR fences on order_value_inr, add is_value_outlier, and save."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    for frame in (train_out, test_out):
        s = frame["order_value_inr"]
        frame["is_value_outlier"] = ((s < lower) | (s > upper)).astype(int)

    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(out_dir / "train.csv", index=False)
    test_out.to_csv(out_dir / "test.csv", index=False)

    bounds = {"q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper}
    if return_bounds:
        return train_out, test_out, bounds
    return train_out, test_out


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    data_dir: str | Path = "data",
    return_params: bool = False,
) -> (
    tuple[pd.DataFrame, pd.DataFrame]
    | tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]
):
    """Fit train-only numeric medians and weather mode, apply to train & test, and save."""
    train_imp = train.copy()
    test_imp = test.copy()

    numeric_cols = [
        c
        for c in train_imp.select_dtypes(include=[np.number]).columns
        if train_imp[c].isna().any() or test_imp[c].isna().any()
    ]
    medians = {c: float(train_imp[c].median()) for c in numeric_cols}
    weather_mode = str(train_imp["weather"].mode(dropna=True).iloc[0])

    for frame in (train_imp, test_imp):
        for col, med in medians.items():
            frame[col] = frame[col].fillna(med)
        frame["weather"] = frame["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imputed"
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imputed"

    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_imp.to_csv(out_dir / "train_imputed.csv", index=False)
    test_imp.to_csv(out_dir / "test_imputed.csv", index=False)

    params = {"medians": medians, "weather_mode": weather_mode}
    if return_params:
        return train_imp, test_imp, params
    return train_imp, test_imp


def run_cleaning_pipeline(data_dir: str | Path = "data") -> dict[str, Any]:
    """Execute the complete Part A cleaning, splitting, outlier flagging, and imputation flow."""
    raw = load_raw_orders(Path(data_dir) / "orders.csv")
    cleaned, step_logs = clean_orders(raw, return_log=True)
    train_raw, test_raw = split_train_test(cleaned, test_size=0.2, random_state=SEED)
    train_flagged, test_flagged, iqr_bounds = flag_outliers(
        train_raw, test_raw, data_dir=data_dir, return_bounds=True
    )
    train_imp, test_imp, impute_params = impute_train_test(
        train_flagged, test_flagged, data_dir=data_dir, return_params=True
    )
    return {
        "raw_rows": len(raw),
        "cleaned_rows": len(cleaned),
        "step_logs": step_logs,
        "train": train_flagged,
        "test": test_flagged,
        "train_imputed": train_imp,
        "test_imputed": test_imp,
        "iqr_bounds": iqr_bounds,
        "impute_params": impute_params,
    }
