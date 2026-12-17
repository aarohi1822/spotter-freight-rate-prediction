"""Leakage-safe feature engineering.

Everything learned from data (imputation values, category levels) is fit on the
training fold only. market_index aggregates use model INPUTS only (never the
target), and the trailing mean looks backwards in time only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CATS = ["equipment", "pickup", "delivery", "lane"]


def daily_market_index(*frames: pd.DataFrame) -> pd.DataFrame:
    """Daily mean market_index from input frames, plus a trailing 7-day mean (past days only)."""
    mi = pd.concat([f[["date", "market_index"]] for f in frames]).groupby("date")["market_index"].mean()
    mi = mi.asfreq("D")
    return pd.DataFrame({"mi_day": mi, "mi_7d": mi.rolling(7, min_periods=1).mean(),
                         "mi_28d": mi.rolling(28, min_periods=1).mean()})


@dataclass
class FeatureBuilder:
    """Builds the model matrix. Options are ablation switches."""

    mi_daily: pd.DataFrame | None = None
    use_mi: str = "none"          # "none" | "raw" | "7d" | "both" | "dev" (raw minus trailing 28-day mean)
    use_coords: bool = True
    use_time: str = "dow"         # "none" | "dow" | "trend" | "both" (trend = linear t_days)
    use_city_cats: bool = True
    use_weight: bool = True
    use_quote_signal: bool = False  # ONLY for the leakage demonstration; never in a real model
    weight_fill_: float = field(default=np.nan, init=False)

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.weight_fill_ = float(df["weight"].median())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        X["distance"] = df["distance"].astype(float)
        X["log_distance"] = np.log(X["distance"])
        X["equipment"] = df["equipment"]
        if self.use_city_cats:
            for c in ["pickup", "delivery", "lane"]:
                X[c] = df[c]
        if self.use_coords:
            for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
                X[c] = df[c]
            X["dlat"] = df["delivery_lat"] - df["pickup_lat"]
            X["dlon"] = df["delivery_lon"] - df["pickup_lon"]
        if self.use_weight:
            X["weight"] = df["weight"].fillna(self.weight_fill_)
            for c in ["weight_capped", "weight_floored", "weight_was_negative", "weight_missing"]:
                X[c] = df[c]
        if self.use_time in ("trend", "both"):
            X["t_days"] = df["t_days"]
        if self.use_time in ("dow", "both"):
            for d in range(7):  # one-hot so linear models can use it; trees are fine with it too
                X[f"dow_{d}"] = (df["dow"] == d).astype(int)
        if self.use_mi != "none":
            day = self.mi_daily.reindex(df["date"]).set_index(df.index)
            if self.use_mi in ("raw", "both"):  # noqa
                # Row value; a missing row value is filled with that day's mean of other loads' inputs.
                X["market_index"] = df["market_index"].fillna(day["mi_day"]) if "market_index" in df else day["mi_day"]
            if self.use_mi == "dev":
                X["mi_dev"] = df["market_index"].fillna(day["mi_day"]) - day["mi_28d"]
            if self.use_mi in ("7d", "both"):
                X["mi_7d"] = day["mi_7d"]
        if self.use_quote_signal:
            X["quote_signal"] = df["quote_signal"]
            X["quote_x_distance"] = df["quote_signal"] * df["distance"]  # implied quote in $
        return X

    @staticmethod
    def cat_columns(X: pd.DataFrame) -> list[str]:
        return [c for c in CATS if c in X.columns]
