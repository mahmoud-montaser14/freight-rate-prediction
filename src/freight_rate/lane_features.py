"""Extra features tried in v3 (time-ordered, no future information).

Lane stats are 'expanding': for a labeled row they use only EARLIER labeled rows (never itself, never later);
for an unlabeled row (the future) they use all labeled rows. Outlier rows are excluded from the stats.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .data_prep import TARGET

K = 5.0  # shrinkage: a lane with n past loads keeps n/(n+K) of its own average


def market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Daily market_index / quote_signal lags and rolling means. df must hold every row of the dates involved."""
    out = df.copy()
    daily = out.groupby("date")[["market_index", "quote_signal"]].mean().sort_index()
    daily = daily.asfreq("D").interpolate(limit_direction="both")
    f = pd.DataFrame(index=daily.index)
    f["mi_lag1"], f["mi_lag7"] = daily.market_index.shift(1), daily.market_index.shift(7)
    f["mi_roll7"], f["mi_roll28"] = daily.market_index.rolling(7, min_periods=1).mean(), daily.market_index.rolling(28, min_periods=1).mean()
    f["qs_roll7"] = daily.quote_signal.rolling(7, min_periods=1).mean()
    f["qs_roll28"] = daily.quote_signal.rolling(28, min_periods=1).mean()
    f["qs_minus_roll28"] = daily.quote_signal - f["qs_roll28"]
    f["mi_minus_roll28"] = daily.market_index - f["mi_roll28"]
    f = f.bfill()
    out = out.join(f, on="date")
    out["qs_over_mi"] = out["quote_signal"] / out["market_index"]
    out["qs_log"] = np.log(out["quote_signal"])
    return out


def interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eq = out["equipment"].astype(str)
    for e in ["Dry Van", "Reefer", "Flatbed"]:
        out["log_dist_" + e.replace(" ", "")] = np.where(eq == e, out["log_distance"], np.nan)
    out["weight_x_dist"] = out["weight_clean"] * out["distance"] / 1e6
    out["rev_lane"] = out["delivery"].astype(str) + " > " + out["pickup"].astype(str)
    return out


def lane_stats(df: pd.DataFrame, labeled: np.ndarray, resid: np.ndarray, keys: list[str], name: str) -> pd.DataFrame:
    """Expanding shrunken mean of `resid` per group (keys) plus the count, in date order.

    labeled: bool mask of rows whose label may be used (outliers must be False).
    resid: log price minus a simple distance/equipment baseline (NaN where not labeled).
    """
    d = df[keys + ["date"]].copy()
    d["res"] = np.where(labeled, resid, 0.0)
    d["lab"] = labeled.astype(float)
    d["pos"] = np.arange(len(d))
    d = d.sort_values(["date", "pos"])
    g = d.groupby(keys, observed=True)
    cs, cn = g["res"].cumsum() - d["res"], g["lab"].cumsum() - d["lab"]  # exclude the row itself
    # unlabeled rows (future) get the full labeled total of their group, not a running one
    tot_s, tot_n = g["res"].transform("sum"), g["lab"].transform("sum")
    is_lab = d["lab"] > 0
    s = np.where(is_lab, cs, tot_s)
    n = np.where(is_lab, cn, tot_n)
    d[name + "_te"] = s / (n + K)
    d[name + "_n"] = n
    return d.sort_values("pos")[[name + "_te", name + "_n"]].reset_index(drop=True)


def add_lane_features(df: pd.DataFrame, labeled_mask: np.ndarray) -> pd.DataFrame:
    """df holds labeled AND unlabeled rows (unlabeled = TARGET NaN or labeled_mask False)."""
    out = df.reset_index(drop=True).copy()
    rpm = out[TARGET] / out["distance"]
    # baseline: median log rpm by equipment and distance decile, from labeled rows only
    lab = labeled_mask
    bucket = pd.qcut(out["distance"], 20, labels=False, duplicates="drop")
    base = (np.log(rpm).where(lab).groupby([out["equipment"].astype(str), bucket]).transform("median"))
    base = base.fillna(np.log(rpm).where(lab).median())
    resid = (np.log(rpm) - base).values
    out["pickup_s"], out["delivery_s"] = out["pickup"].astype(str), out["delivery"].astype(str)
    out["lane_s"] = out["pickup_s"] + ">" + out["delivery_s"]
    out["rlane_s"] = out["delivery_s"] + ">" + out["pickup_s"]
    out["lane_eq_s"] = out["lane_s"] + "|" + out["equipment"].astype(str)
    for keys, name in [(["lane_s"], "lane"), (["lane_eq_s"], "laneeq"), (["pickup_s"], "pick"), (["delivery_s"], "deliv")]:
        out = out.join(lane_stats(out.assign(**{k: out[k] for k in keys}), lab, resid, keys, name))
    # reverse direction: shrunken mean residual of the OPPOSITE lane (all labeled rows; never uses the row's own label)
    r = pd.Series(np.where(lab, resid, np.nan))
    tot = r.groupby(out["lane_s"]).agg(["sum", "count"])
    key = out["rlane_s"]
    out["rlane_te"] = key.map(tot["sum"]).fillna(0) / (key.map(tot["count"]).fillna(0) + K)
    out["rlane_n"] = key.map(tot["count"]).fillna(0)
    return out.drop(columns=["pickup_s", "delivery_s", "lane_s", "rlane_s", "lane_eq_s"])
