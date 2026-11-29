"""Freight rate prediction: data cleaning, features, models and metrics.

All the reusable logic lives here. run_pipeline.py calls it step by step.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "posted_rate"
CAT_COLS = ["equipment", "pickup", "delivery", "lane"]
# Feature order matters only for readability; LightGBM uses the names.
BASE_NUM = [
    "log_distance", "distance", "weight_clean", "overweight", "weight_missing",
    "haversine", "dist_ratio", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "dow", "day_of_year", "week_cycle_sin", "week_cycle_cos",
]
SIGNAL_COLS = ["market_index", "quote_signal"]


# --------------------------------------------------------------------------- cleaning
def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3959 * 2 * np.arcsin(np.sqrt(a))


def clean(df: pd.DataFrame, daily_market: pd.Series | None = None) -> pd.DataFrame:
    """Fix the data problems found during exploration. Returns a new frame.

    1. weight < 0 (292 train rows): the absolute values look exactly like the positive
       ones (same distribution), so these are sign errors. We take abs().
    2. weight missing: fill with the median of the same equipment type + a missing flag.
    3. market_index missing: market_index is a DATE-level signal (std inside a day is 0.025,
       std between days is 0.17), so we fill it with the mean of that same date. If a date
       has no value at all we interpolate between neighbouring dates.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight_clean"] = out["weight"].abs()
    out["weight_clean"] = out["weight_clean"].fillna(out.groupby("equipment")["weight_clean"].transform("median"))
    out["weight_clean"] = out["weight_clean"].fillna(out["weight_clean"].median())
    out["overweight"] = (out["weight_clean"] > 45_000).astype(int)  # above the usual legal truckload limit

    if "market_index" in out.columns:
        daily = out.groupby("date")["market_index"].mean() if daily_market is None else daily_market
        daily = daily.sort_index().interpolate(limit_direction="both")
        out["market_index"] = out["market_index"].fillna(out["date"].map(daily))
    return out


# --------------------------------------------------------------------------- features
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["lane"] = out["pickup"] + " > " + out["delivery"]
    out["log_distance"] = np.log(out["distance"])
    out["haversine"] = haversine_miles(out.pickup_lat, out.pickup_lon, out.delivery_lat, out.delivery_lon)
    # distance / straight line distance. Normal values are ~1.1 to 1.3. Weird values = bad rows.
    out["dist_ratio"] = out["distance"] / out["haversine"].clip(lower=1)
    out["log_weight"] = np.log1p(out["weight_clean"])
    out["ton_miles"] = out["weight_clean"] * out["distance"] / 1e6
    out["dist_sq"] = out["distance"] ** 2 / 1e3
    out["dow"] = out["date"].dt.dayofweek
    out["day_of_year"] = out["date"].dt.dayofyear
    # market_index moves in a clear 7 day wave, so give the model that wave directly
    angle = 2 * np.pi * out["day_of_year"] / 7.0
    out["week_cycle_sin"], out["week_cycle_cos"] = np.sin(angle), np.cos(angle)
    for c in CAT_COLS:
        out[c] = out[c].astype("category")
    return out


def align_categories(train: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Give `other` exactly the same category levels as `train` (needed by LightGBM)."""
    other = other.copy()
    for c in CAT_COLS:
        other[c] = pd.Categorical(other[c].astype(str), categories=train[c].cat.categories)
    return other


def feature_list(with_signals: bool) -> list[str]:
    return BASE_NUM + (SIGNAL_COLS if with_signals else []) + CAT_COLS


# --------------------------------------------------------------------------- metrics
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(100 * np.mean(ape)),
        "MedianAPE_%": float(100 * np.median(ape)),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }
