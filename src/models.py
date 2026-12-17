"""Baselines and gradient-boosting models with a common fit(df) / predict(df) interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src import config
from src.features import FeatureBuilder

DIST_BINS = [0, 150, 250, 350, 500, 700, 1000, 1300, 1700, 2200, 5000]


# --------------------------------------------------------------------- targets
def to_target(df: pd.DataFrame, kind: str) -> np.ndarray:
    y = df[config.TARGET].to_numpy(float)
    if kind == "log":
        return np.log(y)
    return y if kind == "rate" else y / df["distance"].to_numpy(float)


def from_target(p: np.ndarray, df: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "log":
        return np.exp(p)
    return p if kind == "rate" else p * df["distance"].to_numpy(float)


# ------------------------------------------------------------------- baselines
class GlobalRpm:
    """(a) global median rate-per-mile x distance."""

    name = "B1 global median rpm"

    def fit(self, df: pd.DataFrame) -> "GlobalRpm":
        self.rpm_ = float((df[config.TARGET] / df["distance"]).median())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.rpm_ * df["distance"].to_numpy(float)


class LaneRpm:
    """(b) median rpm by equipment x distance band, times a lane factor with fallback.

    factor = median(rpm / base) for lane+equipment (n >= min_n) -> lane (n >= min_n)
             -> geometric mean of pickup and delivery factors -> 1.
    Medians make it robust to the outlier rows.
    """

    name = "B2 lane+equipment rpm (hierarchical)"

    def __init__(self, min_n: int = 3):
        self.min_n = min_n

    def _base(self, df: pd.DataFrame) -> np.ndarray:
        band = pd.cut(df["distance"], DIST_BINS, labels=False)
        key = pd.MultiIndex.from_arrays([df["equipment"], band])
        return self.base_.reindex(key).to_numpy()

    def fit(self, df: pd.DataFrame) -> "LaneRpm":
        rpm = df[config.TARGET] / df["distance"]
        band = pd.cut(df["distance"], DIST_BINS, labels=False)
        self.base_ = rpm.groupby([df["equipment"], band]).median()
        ratio = pd.Series(rpm.to_numpy() / self._base(df), index=df.index)

        def med(keys: list[str]) -> pd.Series:
            g = ratio.groupby([df[k] for k in keys])
            s = g.median()
            return s[g.size() >= self.min_n]

        self.le_, self.l_, self.p_, self.d_ = med(["lane", "equipment"]), med(["lane"]), med(["pickup"]), med(["delivery"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        f = self.le_.reindex(pd.MultiIndex.from_arrays([df["lane"], df["equipment"]])).to_numpy()
        f = np.where(np.isnan(f), self.l_.reindex(df["lane"]).to_numpy(), f)
        pd_f = np.sqrt(self.p_.reindex(df["pickup"]).fillna(1).to_numpy() * self.d_.reindex(df["delivery"]).fillna(1).to_numpy())
        f = np.where(np.isnan(f), pd_f, f)
        return self._base(df) * f * df["distance"].to_numpy(float)


class RidgeLog:
    """(c) Ridge on log(rate): one-hot equipment / pickup / delivery (+ optional lane), numeric inputs.

    Options (each must earn its place in CV):
      spline      - cubic spline on log(distance) instead of a quadratic
      lane        - one-hot lane effects on top of pickup + delivery
      half_life   - exponential recency weights (days) instead of a linear time trend
      trim        - robust two-pass fit: drop training rows whose log residual exceeds `trim`, refit
      mi_x_equip  - market_index x equipment interaction
    """

    def __init__(self, fb: FeatureBuilder, alpha: float = 1.0, spline: bool = False, lane: bool = False,
                 half_life: float | None = None, trim: float | None = None, mi_x_equip: bool = False,
                 name: str = "B3 Ridge log(rate)"):
        self.fb, self.alpha, self.spline, self.lane = fb, alpha, spline, lane
        self.half_life, self.trim, self.mi_x_equip, self.name = half_life, trim, mi_x_equip, name

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.fb.transform(df)
        if not self.lane:
            X = X.drop(columns=["lane"], errors="ignore")
        X["log_distance_sq"] = X["log_distance"] ** 2
        for e in ["Reefer", "Flatbed"]:  # equipment-specific distance curve
            X[f"logd_x_{e}"] = X["log_distance"] * (X["equipment"] == e)
            if self.mi_x_equip and "market_index" in X:
                X[f"mi_x_{e}"] = X["market_index"] * (X["equipment"] == e)
        return X

    def _pipe(self, X: pd.DataFrame):
        cats = [c for c in ["equipment", "pickup", "delivery", "lane"] if c in X]
        nums = [c for c in X.columns if c not in cats and c != "log_distance"]
        parts = [("oh", OneHotEncoder(handle_unknown="ignore"), cats), ("num", StandardScaler(), nums)]
        parts.append(("ld", SplineTransformer(n_knots=8, degree=3, extrapolation="linear") if self.spline else StandardScaler(), ["log_distance"]))
        return make_pipeline(ColumnTransformer(parts), Ridge(alpha=self.alpha))

    def fit(self, df: pd.DataFrame) -> "RidgeLog":
        self.fb.fit(df)
        X, y = self._X(df), to_target(df, "log")
        w = None
        if self.half_life:
            age = (df["date"].max() - df["date"]).dt.days.to_numpy()
            w = 0.5 ** (age / self.half_life)
        self.model_ = self._pipe(X).fit(X, y, ridge__sample_weight=w)
        if self.trim:
            keep = np.abs(y - self.model_.predict(X)) < self.trim
            self.n_trimmed_ = int((~keep).sum())
            self.model_ = self._pipe(X).fit(X[keep], y[keep], ridge__sample_weight=None if w is None else w[keep])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model_.predict(self._X(df)))


# ------------------------------------------------------------------------ GBMs
LGB_DEFAULT = dict(n_estimators=800, learning_rate=0.05, num_leaves=63, min_child_samples=40, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
CB_DEFAULT = dict(iterations=1500, learning_rate=0.06, depth=6, l2_leaf_reg=3.0, verbose=0, allow_writing_files=False)


@dataclass
class LGBM:
    """LightGBM. City IDs as native categoricals (the 4k-level lane is dropped); unseen levels -> NaN."""

    fb: FeatureBuilder
    target: str = "log"
    objective: str = "l2"
    params: dict[str, Any] = field(default_factory=dict)
    name: str = "LightGBM"

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.fb.transform(df).drop(columns=["lane"], errors="ignore")
        for c in self.cats_:
            X[c] = pd.Categorical(X[c], categories=self.levels_[c])
        return X

    def fit(self, df: pd.DataFrame) -> "LGBM":
        self.fb.fit(df)
        X0 = self.fb.transform(df).drop(columns=["lane"], errors="ignore")
        self.cats_ = FeatureBuilder.cat_columns(X0)
        self.levels_ = {c: sorted(X0[c].unique()) for c in self.cats_}
        p = {**LGB_DEFAULT, **self.params, "objective": self.objective, "random_state": config.SEED}
        self.model_ = LGBMRegressor(**p).fit(self._X(df), to_target(df, self.target))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return from_target(self.model_.predict(self._X(df)), df, self.target)


@dataclass
class CatBoost:
    """CatBoost with native ordered target statistics for equipment / pickup / delivery / lane."""

    fb: FeatureBuilder
    target: str = "log"
    loss: str = "RMSE"
    params: dict[str, Any] = field(default_factory=dict)
    name: str = "CatBoost"

    def fit(self, df: pd.DataFrame) -> "CatBoost":
        self.fb.fit(df)
        X = self.fb.transform(df)
        self.cats_ = FeatureBuilder.cat_columns(X)
        p = {**CB_DEFAULT, **self.params, "loss_function": self.loss, "random_seed": config.SEED, "thread_count": -1}
        self.model_ = CatBoostRegressor(**p).fit(X, to_target(df, self.target), cat_features=self.cats_)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return from_target(self.model_.predict(self.fb.transform(df)), df, self.target)


@dataclass
class RidgeResidualGBM:
    """Hybrid: trimmed Ridge on log(rate), then a small, heavily regularised LightGBM on its log residuals."""

    fb: FeatureBuilder
    ridge_kw: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    name: str = "Ridge + LightGBM residual"

    def fit(self, df: pd.DataFrame) -> "RidgeResidualGBM":
        self.ridge_ = RidgeLog(self.fb, **self.ridge_kw).fit(df)
        res = to_target(df, "log") - np.log(self.ridge_.predict(df))
        keep = np.abs(res) < self.ridge_kw.get("trim", np.inf)
        gb = {**LGB_DEFAULT, "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 200,
              **self.params, "random_state": config.SEED}
        self.gbm_ = LGBM(self.fb, target="log", params=gb)
        sub = df[keep].copy()
        sub[config.TARGET] = np.exp(res[keep])  # LGBM's log target -> residual
        self.gbm_.fit(sub)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.ridge_.predict(df) * self.gbm_.predict(df)
