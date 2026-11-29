"""End to end run (v4): explore, validate, train, predict, December chart inputs, run score.py.

Usage:  python run_pipeline.py
Inputs (in ./data):  train_test.csv, validation.csv, validation_predictions_template.csv,
                     december_chart_inputs.csv
Outputs (all in ./outputs): validation_predictions.csv, december_predictions.csv,
                     metrics.json, figures/*.png, scorer_results/candidate_december.png
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_rate.data_prep import (TARGET, add_features, align_categories, clean, feature_list, metrics)
from freight_rate.models import Model
from freight_rate.lane_features import interaction_features, market_features, add_lane_features

warnings.filterwarnings("ignore")
DATA, OUT, FIG = ROOT / "data", ROOT / "outputs", ROOT / "outputs" / "figures"
# Fail early with a clear message if the assessment data is not in place.
NEEDED_DATA = ["train_test.csv", "validation.csv", "validation_predictions_template.csv", "december_chart_inputs.csv"]
_missing = [name for name in NEEDED_DATA if not (DATA / name).is_file()]
if _missing:
    raise SystemExit(
        f"ERROR: missing data file(s) in {DATA}: {', '.join(_missing)}\n"
        "Put the four assessment CSVs in the 'data' folder next to run_pipeline.py, with these exact names:\n  "
        + "\n  ".join(NEEDED_DATA))
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42

# One place for the model settings. Small trees + strong regularisation because the
# signal is smooth (price ~ distance x equipment x weight x market) and the data is noisy.
LGB_PARAMS = dict(
    objective="regression", learning_rate=0.05, n_estimators=500, num_leaves=15,
    min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=5, cat_smooth=50, random_state=SEED, verbose=-1,
)
# Rate-per-mile limits used ONLY to drop bad training rows (see report: ~2% target outliers).
RPM_LOW, RPM_HIGH = 0.8, 5.0  # wide range, used only to COUNT data issues (and for the v1 baseline); the v4 training trim is CHOICE["trim"] = 1.2 to 4.0 below

# Tuned settings of the final model (trim limits, features, per-family parameters). Final model v4 = a single tuned LightGBM.
CHOICE = json.load(open(ROOT / "config" / "v4_final_choice.json"))
TRIM_LO, TRIM_HI = CHOICE["trim"]
TMODE, FEATS_FINAL = CHOICE["target"], CHOICE["features"]
ENSEMBLE = CHOICE["ensemble_families"]
MKT, LANE = CHOICE["market_cols"], CHOICE["lane_cols"]
V2_FEATS = CHOICE["v2_features"]


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# ----------------------------------------------------------------------------- load
section("1. Load and explore")
raw_train = pd.read_csv(DATA / "train_test.csv")
raw_val = pd.read_csv(DATA / "validation.csv")
template = pd.read_csv(DATA / "validation_predictions_template.csv")
dec_in = pd.read_csv(DATA / "december_chart_inputs.csv")

raw_train["date"] = pd.to_datetime(raw_train["date"])
raw_val["date"] = pd.to_datetime(raw_val["date"])
rpm_raw = raw_train[TARGET] / raw_train["distance"]
issues = {
    "train_rows": len(raw_train),
    "validation_rows": len(raw_val),
    "train_date_range": [str(raw_train.date.min().date()), str(raw_train.date.max().date())],
    "validation_date_range": [str(raw_val.date.min().date()), str(raw_val.date.max().date())],
    "weight_missing_train": int(raw_train.weight.isna().sum()),
    "weight_negative_train": int((raw_train.weight < 0).sum()),
    "weight_over_45000_train": int((raw_train.weight.abs() > 45000).sum()),
    "market_index_missing_train": int(raw_train.market_index.isna().sum()),
    "weight_missing_validation": int(raw_val.weight.isna().sum()),
    "market_index_missing_validation": int(raw_val.market_index.isna().sum()),
    "rate_per_mile_below_0.8": int((rpm_raw < RPM_LOW).sum()),
    "rate_per_mile_above_5": int((rpm_raw > RPM_HIGH).sum()),
    "duplicate_rows": int(raw_train.drop(columns="load_id").duplicated().sum()),
}
print(json.dumps(issues, indent=2))

# ----------------------------------------------------------------------------- clean + features
train = add_features(clean(raw_train))
train["rpm"] = train[TARGET] / train["distance"]
train["is_outlier"] = ~train["rpm"].between(TRIM_LO, TRIM_HI)
train["is_outlier_rep"] = ~train["rpm"].between(RPM_LOW, RPM_HIGH)
val = add_features(clean(raw_val))

# December chart rows. The December file has no market_index / quote_signal / coordinates. We rebuild them:
#  - city coordinates: constant per city, taken from the training data
#  - market_index and quote_signal: date-level signals, so we use the average of that date from validation.csv
#    (it has 6,164 December loads). No labels are used.
coords_p = raw_train.drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
coords_d = raw_train.drop_duplicates("delivery").set_index("delivery")[["delivery_lat", "delivery_lon"]]
daily = raw_val.groupby("date")[["market_index", "quote_signal"]].mean()
dec = dec_in.copy()
dec["date"] = pd.to_datetime(dec["date"])
dec = dec.join(coords_p, on="pickup").join(coords_d, on="delivery").join(daily, on="date")
assert dec[["pickup_lat", "delivery_lat", "market_index", "quote_signal"]].notna().all().all()
dec_f = add_features(clean(dec.assign(weight_missing=0), daily_market=daily["market_index"]))

# v3 market features: lags and rolling means of the DAILY market_index / quote_signal (backward looking only).
DATECOLS = [c for c in MKT if c not in ("qs_over_mi", "qs_log")]
dtab = market_features(pd.concat([train, val])).drop_duplicates("date").set_index("date")[DATECOLS]


def prep(df):
    out = df.join(dtab, on="date")
    out["qs_over_mi"], out["qs_log"] = out["quote_signal"] / out["market_index"], np.log(out["quote_signal"])
    return interaction_features(out)


train, val, dec_f = prep(train), prep(val), prep(dec_f)


def with_lane(frames, cutoff=None):
    """Concatenate frames and add the lane target-encoding features. Labels are used only for TRAIN rows dated
    before `cutoff` (None = all) and inside the trim limits. Each labeled row only sees EARLIER rows."""
    base = pd.concat(frames, ignore_index=True)
    lab = (base[TARGET] / base["distance"]).between(TRIM_LO, TRIM_HI).values
    if cutoff is not None:
        lab = lab & (base["date"] < pd.Timestamp(cutoff)).values
    d = base.copy()
    d.loc[~lab, TARGET] = np.nan
    lf = add_lane_features(d, lab)[LANE]
    out = pd.concat([base, lf], axis=1)
    return out


class Ensemble:
    """Geometric mean (= mean of log predictions) of the tuned models in ENSEMBLE (fit on the rows given)."""

    def __init__(self, fams=None):
        self.fams, self.models = fams or ENSEMBLE, []

    def fit(self, d):
        self.models = [Model(f, CHOICE["best_params"][f], FEATS_FINAL, TMODE).fit(d) for f in self.fams]
        return self

    def predict(self, df):
        return np.exp(np.mean([np.log(m.predict(df)) for m in self.models], axis=0))


# The model used in the first version, kept only as a reference line in the comparison tables.
LGB_V1 = dict(objective="regression", learning_rate=0.05, n_estimators=500, num_leaves=15,
              min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, cat_smooth=50)


def v1_predict(tr, va):
    d = tr[tr["rpm"].between(RPM_LOW, RPM_HIGH)]
    return Model("lightgbm", LGB_V1, feature_list(True), "rate").fit(d).predict(va)


# ----------------------------------------------------------------------------- validate
section("2. Time-based validation (the real test set is the FUTURE: Nov-Dec 2025)")


def baseline_predict(tr, va):
    """Very simple model: median rate-per-mile for (equipment, distance bucket) x distance."""
    edges = np.quantile(tr["distance"], np.linspace(0, 1, 11))[1:-1]
    key_tr = list(zip(tr["equipment"].astype(str), np.digitize(tr["distance"], edges)))
    med = tr.assign(k=key_tr).groupby("k")["rpm"].median()
    key_va = list(zip(va["equipment"].astype(str), np.digitize(va["distance"], edges)))
    return np.array([med[k] for k in key_va]) * va["distance"].values


def split_at(cut, end=None):
    """Train rows before `cut` (lane features only from those rows) and the test rows from cut to end."""
    d = with_lane([train], cut)
    d["is_outlier"] = d["is_outlier"].astype(bool)
    tr_all = d[d.date < cut]
    te = d[(d.date >= cut) & (d.date < end)] if end else d[d.date >= cut]
    return tr_all, te


FOLDS = [("2025-05-01", "2025-06-15"), ("2025-06-15", "2025-08-01"),
         ("2025-08-01", "2025-09-15"), ("2025-09-01", "2025-11-01")]
rows = []
for start, end in FOLDS:
    tr, va = split_at(start, end)
    y = va[TARGET].values
    non_out = ~va["is_outlier_rep"].values
    models = Ensemble().fit(tr[~tr["is_outlier"]])
    for name, pred in {
        "baseline (median rate/mile)": baseline_predict(tr, va),
        "v1: LightGBM hand-set params, trim 0.8-5": v1_predict(tr, va),
        "v4 single tuned LightGBM (chosen)": models.predict(va),
    }.items():
        a, b = metrics(y, pred), metrics(y[non_out], pred[non_out])
        rows.append({"fold": f"train<{start}, test {start} to {end}", "model": name,
                     **{f"all_{k}": v for k, v in a.items()}, **{f"clean_{k}": v for k, v in b.items()}})
bt = pd.DataFrame(rows)
summary = bt.groupby("model")[["all_MAE", "all_MAPE_%", "all_MedianAPE_%", "all_RMSE",
                               "clean_MAE", "clean_MAPE_%"]].mean().round(2)
print(summary.to_string())
bt.to_csv(OUT / "backtest_by_fold.csv", index=False)
summary.to_csv(OUT / "backtest_summary.csv")

# The headline hold-out: train Jan-Aug, test Sep-Oct (the last two months, closest to Nov-Dec)
hold_tr, hold_va = split_at("2025-09-01")
p_hold = Ensemble().fit(hold_tr[~hold_tr["is_outlier"]]).predict(hold_va)
nm = ~hold_va["is_outlier_rep"].values
headline = {"all_rows": metrics(hold_va[TARGET], p_hold),
            "non_outlier_rows": metrics(hold_va[TARGET][nm], p_hold[nm])}
print("Headline hold-out (Sep-Oct 2025):", json.dumps(headline, indent=1))

# ----------------------------------------------------------------------------- final fit
section("3. Final model on ALL labeled data and validation predictions")
full = with_lane([train, val.assign(**{TARGET: np.nan}), dec_f.assign(**{TARGET: np.nan})])
n_tr, n_va = len(train), len(val)
f_tr, f_va, f_dec = full.iloc[:n_tr], full.iloc[n_tr:n_tr + n_va], full.iloc[n_tr + n_va:]
final = Ensemble().fit(f_tr[f_tr["is_outlier"].astype(bool) == False])
val["predicted_rate"] = final.predict(f_va)
sub = template[["load_id"]].merge(val[["load_id", "predicted_rate"]], on="load_id", how="left")
assert sub.predicted_rate.notna().all() and (sub.predicted_rate > 0).all() and len(sub) == 12_000
sub["predicted_rate"] = sub["predicted_rate"].round(2)
sub.to_csv(OUT / "validation_predictions.csv", index=False)
print("saved validation_predictions.csv", sub.shape, sub.predicted_rate.describe().round(1).to_dict())

imp = final.models[0].importance().round(1).head(12)  # first model of the ensemble (LightGBM)
imp.to_csv(OUT / "feature_importance.csv", header=["gain_pct"])
print(imp.head(8).to_string())

# ----------------------------------------------------------------------------- December
section("4. December chart (one lane, fixed inputs, only the date changes)")
dec_f = dec_f.copy()
dec_f["predicted_rate"] = final.predict(f_dec)
# Sensitivity: the same LightGBM trained WITHOUT any market_index / quote_signal based feature.
FEATS_NS = [f for f in FEATS_FINAL if f not in ("market_index", "quote_signal") + tuple(MKT)]
m_ns = Model("lightgbm", CHOICE["best_params"]["lightgbm"], FEATS_NS, TMODE).fit(f_tr[f_tr["is_outlier"].astype(bool) == False])
dec_f["pred_no_signals"] = m_ns.predict(f_dec)
print(dec_f[["date", "market_index", "predicted_rate", "pred_no_signals"]].round(2).to_string(index=False))

dec_out = dec_in.copy()
dec_out["predicted_rate"] = dec_f["predicted_rate"].round(2).values
dec_out.to_csv(OUT / "december_predictions.csv", index=False)

lane_hist = raw_train[(raw_train.pickup == "Lexington") & (raw_train.delivery == "Fort Wayne")]
print("history of this lane: n=%d, median rate/mile %.2f, median rate for 360 mi Dry Van approx %.0f"
      % (len(lane_hist), (lane_hist[TARGET] / lane_hist.distance).median(),
         360 * (lane_hist[TARGET] / lane_hist.distance).median()))

# ----------------------------------------------------------------------------- figures for the report
section("5. Figures")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(rpm_raw.clip(0, 8), bins=120, color="#064A56"); ax[0].set_title("Rate per mile (raw)")
ax[0].axvline(RPM_LOW, c="r", ls="--"); ax[0].axvline(RPM_HIGH, c="r", ls="--")
ax[0].set_xlabel("$/mile, red = 0.8 and 5 (issue-count range; v4 trims 1.2 to 4)")
s = train.sample(6000, random_state=SEED)
for eq, c in zip(["Dry Van", "Reefer", "Flatbed"], ["#064A56", "#E07A1F", "#7A8F3C"]):
    q = s[s.equipment == eq]; ax[1].scatter(q.distance, q.rpm.clip(0, 6), s=3, alpha=.4, c=c, label=eq)
ax[1].set_title("Rate per mile vs distance"); ax[1].legend(markerscale=4); ax[1].set_xlabel("miles")
dd = train.groupby("date")["market_index"].mean(); ax[2].plot(dd.index, dd.values, c="#064A56", lw=1)
dv = raw_val.groupby("date")["market_index"].mean(); ax[2].plot(dv.index, dv.values, c="#E07A1F", lw=1)
ax[2].set_title("Daily market_index (blue train, orange validation)")
fig.tight_layout(); fig.savefig(FIG / "eda.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(hold_va[TARGET][~hold_va.is_outlier_rep], p_hold[~hold_va.is_outlier_rep.values], s=2, alpha=.3, c="#064A56")
lim = [0, 12000]; ax[0].plot(lim, lim, "r--"); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel("actual"); ax[0].set_ylabel("predicted"); ax[0].set_title("Hold-out Sep-Oct (outliers hidden)")
imp.head(10)[::-1].plot.barh(ax=ax[1], color="#064A56"); ax[1].set_title("Feature importance (gain %)")
fig.tight_layout(); fig.savefig(FIG / "holdout.png", dpi=130); plt.close(fig)

# ----------------------------------------------------------------------------- score.py
section("6. Official scorer")
cmd = [sys.executable, "scorer/score.py", "--predictions", str(OUT / "validation_predictions.csv"),
       "--december-predictions", str(OUT / "december_predictions.csv"),
       "--output-dir", str(OUT / "scorer_results")]
res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
print(res.stdout, res.stderr)
res.check_returncode()

json.dump({"data_issues": issues, "headline_holdout": headline,
           "backtest_summary": summary.to_dict(),
           "december_range": [float(dec_out.predicted_rate.min()), float(dec_out.predicted_rate.max())]},
          open(OUT / "metrics.json", "w"), indent=2)
print("done")
