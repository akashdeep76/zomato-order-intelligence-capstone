"""Reusable, deterministic, leakage-free feature engineering for Part B stages."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42

DROP_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_value_outlier",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_peak",
    "dist_x_load",
    "value_per_item",
    "is_heavy_rain",
    "restaurant_freq",
    "customer_freq",
    "rating",
    "avg_prep_min",
    "price_tier",
]

CATEGORICAL_FEATURES = ["city", "payment_mode", "cuisine"]
WEATHER_COLUMN = ["weather"]


def compute_freq_counts(df: pd.DataFrame) -> dict[str, dict[Any, float]]:
    """Compute normalized train-only frequency encodings for entity IDs."""
    counts: dict[str, dict[Any, float]] = {}
    for col in ("restaurant_id", "customer_id"):
        if col in df.columns:
            vc = df[col].value_counts(normalize=True)
            counts[col] = {k: float(v) for k, v in vc.items()}
    return counts


def _load_restaurants(restaurants_path: str | Path = "data/restaurants.csv") -> pd.DataFrame | None:
    path = Path(restaurants_path)
    if not path.exists():
        return None
    return pd.read_csv(path)


def build_features(
    df: pd.DataFrame,
    freq_counts: dict[str, dict[Any, float]] | None = None,
    restaurants_path: str | Path = "data/restaurants.csv",
) -> pd.DataFrame:
    """Build deterministic, leakage-free order features from raw/cleaned order rows."""
    out = df.copy()

    # Join static restaurant metadata before dropping restaurant_id
    if "restaurant_id" in out.columns and not {"cuisine", "rating", "avg_prep_min", "price_tier"}.issubset(out.columns):
        rest = _load_restaurants(restaurants_path)
        if rest is not None:
            rest_cols = ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]
            missing_rest_cols = [c for c in rest_cols if c != "restaurant_id" and c not in out.columns]
            if missing_rest_cols:
                out = out.merge(rest[["restaurant_id"] + missing_rest_cols], on="restaurant_id", how="left")

    for col, default in (("cuisine", np.nan), ("rating", np.nan), ("avg_prep_min", np.nan), ("price_tier", np.nan)):
        if col not in out.columns:
            out[col] = default

    if "is_value_outlier" not in out.columns:
        out["is_value_outlier"] = 0

    # Temporal features from order_ts
    ts = pd.to_datetime(out["order_ts"], errors="coerce")
    out["hour"] = ts.dt.hour.astype(float)
    out["day_of_week"] = ts.dt.dayofweek.astype(float)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(float)
    out["is_peak"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(float)

    # Interaction and ratio features (NaN-safe for train-only imputation downstream)
    out["dist_x_load"] = out["distance_km"].astype(float) * out["rider_load"].astype(float)
    out["value_per_item"] = out["order_value_inr"].astype(float) / out["items"].astype(float).clip(lower=1.0)
    out["is_heavy_rain"] = (out["weather"].astype(str).str.strip().str.lower() == "heavy_rain").astype(float)

    # Train-only frequency encoding via freq_counts
    fc = freq_counts or {}
    if "restaurant_id" in out.columns:
        out["restaurant_freq"] = (
            out["restaurant_id"].map(fc.get("restaurant_id", {})).fillna(0.0).astype(float)
        )
    else:
        out["restaurant_freq"] = 0.0

    if "customer_id" in out.columns:
        out["customer_freq"] = (
            out["customer_id"].map(fc.get("customer_id", {})).fillna(0.0).astype(float)
        )
    else:
        out["customer_freq"] = 0.0

    # Drop target, ID, timestamp, and leaky columns
    to_drop = [c for c in DROP_COLUMNS if c in out.columns]
    out = out.drop(columns=to_drop)
    return out


def build_column_transformer(scale_numeric: bool = True) -> ColumnTransformer:
    """Create train-only imputation, scaling, and encoding ColumnTransformer."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "ohe",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    # Encode only weather=='rain' since is_heavy_rain is already in NUMERIC_FEATURES
    # (prevents linear dependence with weather_heavy_rain so X_lin remains full-rank).
    weather_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "ohe_rain",
            OneHotEncoder(
                categories=[["rain"]],
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ("weather_rain", weather_pipe, WEATHER_COLUMN),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_preprocessor(
    freq_counts: dict[str, dict[Any, float]] | None = None,
    scale_numeric: bool = True,
) -> Pipeline:
    """Wrap build_features and ColumnTransformer inside an sklearn Pipeline."""
    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("columns", build_column_transformer(scale_numeric=scale_numeric)),
    ])


FEATURE_CATALOG = [
    ("hour", "Temporal", "Hour of order placement extracted from order_ts (10-23)"),
    ("day_of_week", "Temporal", "Day of week from order_ts (0=Mon .. 6=Sun)"),
    ("is_weekend", "Temporal", "Binary indicator for Saturday/Sunday (day_of_week >= 5)"),
    ("is_peak", "Temporal", "Binary dinner-peak indicator (19 <= hour <= 21)"),
    ("dist_x_load", "Interaction", "Product distance_km * rider_load capturing congestion delay"),
    ("value_per_item", "Ratio", "order_value_inr / clip(items, lower=1)"),
    ("is_heavy_rain", "Indicator", "Binary indicator for weather == 'heavy_rain'"),
    ("restaurant_freq", "Freq-Enc", "Train-only normalized order frequency for restaurant_id"),
    ("customer_freq", "Freq-Enc", "Train-only normalized order frequency for customer_id"),
    ("rating, avg_prep_min, price_tier, cuisine", "Restaurant Join", "Static metadata joined from data/restaurants.csv"),
]
