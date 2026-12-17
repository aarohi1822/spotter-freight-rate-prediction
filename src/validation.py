"""Time-based splits, the unseen-city view, and metrics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fold:
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray


def rolling_folds(df: pd.DataFrame, test_months: tuple[int, ...] = (7, 8, 9, 10)) -> list[Fold]:
    """Rolling-origin CV: train on all months before m, test on month m."""
    m = df["date"].dt.month.to_numpy()
    return [Fold(f"<= {t-1} -> {t}", np.where(m < t)[0], np.where(m == t)[0]) for t in test_months]


def horizon2_folds(df: pd.DataFrame, origins: tuple[int, ...] = (6, 7, 8)) -> list[Fold]:
    """Two-month-ahead folds shaped like the Nov-Dec task: train <= m, test m+1 and m+2."""
    m = df["date"].dt.month.to_numpy()
    return [Fold(f"<= {o} -> {o+1}-{o+2}", np.where(m <= o)[0], np.where((m > o) & (m <= o + 2))[0]) for o in origins]


def holdout_fold(df: pd.DataFrame) -> Fold:
    """Single time holdout: train Jan-Aug, test Sep-Oct."""
    m = df["date"].dt.month.to_numpy()
    return Fold("Jan-Aug -> Sep-Oct", np.where(m <= 8)[0], np.where(m >= 9)[0])


def unseen_city_folds(df: pd.DataFrame, n_cities: int = 8, seed: int = 42) -> list[Fold]:
    """Rolling folds where n_cities random cities are removed entirely from training.

    The test set keeps only rows touching a held-out city, mimicking the 8 new
    cities in validation.csv (different cities per fold, fixed seed).
    """
    rng = np.random.default_rng(seed)
    cities = np.array(sorted(set(df["pickup"]) | set(df["delivery"])))
    out = []
    for f in rolling_folds(df):
        held = set(rng.choice(cities, size=n_cities, replace=False))
        touch = (df["pickup"].isin(held) | df["delivery"].isin(held)).to_numpy()
        tr = f.train_idx[~touch[f.train_idx]]
        te = f.test_idx[touch[f.test_idx]]
        out.append(Fold(f"{f.name} (unseen cities)", tr, te))
    return out


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """MAE, RMSE and MAPE (%) on raw dollars."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e**2))),
            "MAPE": float(np.mean(np.abs(e) / y) * 100)}
