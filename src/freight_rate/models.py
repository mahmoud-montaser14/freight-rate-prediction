"""Four model families behind one small interface, used by run_pipeline.py.

Every model is trained on a log target (either log(rate) or log(rate per mile)) and returns
dollar predictions. Categorical columns are handled in the way each library prefers.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from .data_prep import CAT_COLS, TARGET

SEED = 42
FAMILIES = ["lightgbm", "xgboost", "catboost", "histgb"]


def _to_codes(train: pd.DataFrame, df: pd.DataFrame, cols) -> pd.DataFrame:
    """Integer codes using TRAIN categories (unseen category -> -1 / missing)."""
    out = df.copy()
    for c in cols:
        out[c] = pd.Categorical(df[c].astype(str), categories=train[c].cat.categories).codes
    return out


class Model:
    """fit(train_df) / predict(df) -> dollars. `params` is the family's hyper-parameter dict."""

    def __init__(self, family: str, params: dict, feats: list[str], target_mode: str = "rate", seed: int = SEED):
        self.family, self.params, self.feats, self.target_mode, self.seed = family, dict(params), feats, target_mode, seed

    # target transform: log(rate) or log(rate per mile)
    def _y(self, d: pd.DataFrame) -> np.ndarray:
        y = d[TARGET].values / (d["distance"].values if self.target_mode == "rpm" else 1.0)
        return np.log(y)

    def _back(self, d: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        return np.exp(p) * (d["distance"].values if self.target_mode == "rpm" else 1.0)

    def _prep(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feats]
        cats = [c for c in CAT_COLS if c in self.feats]
        if self.family == "lightgbm":
            out = X.copy()
            for c in cats:
                out[c] = pd.Categorical(df[c].astype(str), categories=self.cats[c])
            return out
        if self.family == "xgboost":
            out = X.copy()
            for c in cats:
                out[c] = pd.Categorical(df[c].astype(str), categories=self.cats[c])
            return out
        if self.family == "catboost":
            out = X.copy()
            for c in cats:
                out[c] = df[c].astype(str)
            return out
        out = X.copy()  # histgb: integer codes
        for c in cats:
            out[c] = pd.Categorical(df[c].astype(str), categories=self.cats[c]).codes
        return out

    def fit(self, d: pd.DataFrame) -> "Model":
        cats = [c for c in CAT_COLS if c in self.feats]
        self.cats = {c: list(d[c].astype(str).unique()) for c in cats}
        X, y, p = self._prep(d), self._y(d), self.params
        if self.family == "lightgbm":
            self.m = lgb.LGBMRegressor(**p, random_state=self.seed, verbose=-1, n_jobs=1).fit(X, y)
        elif self.family == "xgboost":
            self.m = xgb.XGBRegressor(**p, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
                                      random_state=SEED, n_jobs=1).fit(X, y)
        elif self.family == "catboost":
            self.m = CatBoostRegressor(**p, random_seed=SEED, verbose=0, thread_count=1,
                                       cat_features=cats).fit(X, y)
        else:
            # sklearn allows at most 255 levels per categorical column (lane has more): those columns
            # stay as plain integer codes.
            small = [X.columns.get_loc(c) for c in cats if len(self.cats[c]) <= 255]
            self.m = HistGradientBoostingRegressor(**p, categorical_features=small, random_state=SEED).fit(X, y)
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        return self.m.predict(self._prep(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._back(df, self.predict_log(df))

    def importance(self) -> pd.Series:
        if self.family == "lightgbm":
            v = self.m.booster_.feature_importance("gain")
        elif self.family == "xgboost":
            v = self.m.feature_importances_
        elif self.family == "catboost":
            v = self.m.get_feature_importance()
        else:
            return pd.Series(dtype=float)
        s = pd.Series(v, index=self.feats)
        return (100 * s / s.sum()).sort_values(ascending=False)


# ----------------------------------------------------------------------------- search spaces
def sample_params(family: str, rng: np.random.Generator) -> dict:
    """One random draw from the family's search space (random search, fixed seed)."""
    u = lambda a, b: float(rng.uniform(a, b))
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    ri = lambda a, b: int(rng.integers(a, b + 1))
    if family == "lightgbm":
        return dict(objective=str(rng.choice(["regression", "huber", "regression_l1"])),
                    learning_rate=lu(0.02, 0.1), n_estimators=ri(200, 900), num_leaves=ri(7, 63),
                    min_child_samples=ri(20, 300), subsample=u(0.6, 1.0), subsample_freq=1,
                    colsample_bytree=u(0.5, 1.0), reg_lambda=lu(0.1, 30), cat_smooth=lu(5, 100),
                    min_split_gain=0.0, alpha=0.3)  # alpha = huber delta on the log scale
    if family == "xgboost":
        return dict(objective=str(rng.choice(["reg:squarederror", "reg:pseudohubererror", "reg:absoluteerror"])),
                    learning_rate=lu(0.02, 0.15), n_estimators=ri(200, 900), max_depth=ri(3, 9),
                    min_child_weight=lu(1, 100), subsample=u(0.6, 1.0), colsample_bytree=u(0.5, 1.0),
                    reg_lambda=lu(0.1, 30), reg_alpha=lu(1e-3, 1), gamma=lu(1e-3, 0.1))
    if family == "catboost":
        return dict(loss_function=str(rng.choice(["RMSE", "Huber:delta=0.3", "MAE"])),
                    iterations=ri(300, 900), learning_rate=lu(0.03, 0.2), depth=ri(4, 9),
                    l2_leaf_reg=lu(1, 30), random_strength=lu(0.1, 3), bagging_temperature=u(0, 1))
    return dict(loss="squared_error" if rng.random() < 0.5 else "absolute_error",
                learning_rate=lu(0.03, 0.2), max_iter=ri(200, 800), max_leaf_nodes=ri(7, 63),
                min_samples_leaf=ri(20, 300), l2_regularization=lu(0.01, 30), max_features=u(0.5, 1.0))
