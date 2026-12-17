"""Loading and row-wise cleaning. Pure functions: no statistics are learned here."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def load_csv(path: Path) -> pd.DataFrame:
    """Read a CSV and parse the date column if present."""
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cleaning shared by train, validation and the December inputs.

    - weight: negative values are treated as sign flips (abs); flags for the
      47,500 cap, the 5,000 floor, sign flips and missing values. NaN is kept
      (imputation, if needed, is learned on training folds in features.py).
    - Adds the lane key and calendar fields.
    """
    out = df.copy()
    w = out["weight"].astype(float)
    out["weight_was_negative"] = (w < 0).astype(int)
    out["weight_missing"] = w.isna().astype(int)
    w = w.abs()
    out["weight_capped"] = np.isclose(w, config.WEIGHT_CAP).astype(int)
    out["weight_floored"] = np.isclose(w, config.WEIGHT_FLOOR).astype(int)
    out["weight"] = w
    out["lane"] = out["pickup"] + "->" + out["delivery"]
    out["month"] = out["date"].dt.month
    out["dow"] = out["date"].dt.dayofweek
    out["doy"] = out["date"].dt.dayofyear
    out["t_days"] = (out["date"] - pd.Timestamp(config.DATE_ORIGIN)).dt.days
    return out


def load_train() -> pd.DataFrame:
    """Cleaned training data with rate-per-mile added (for analysis only)."""
    df = clean(load_csv(config.TRAIN_PATH))
    df["rpm"] = df[config.TARGET] / df["distance"]
    return df


def load_validation() -> pd.DataFrame:
    return clean(load_csv(config.VALID_PATH))
