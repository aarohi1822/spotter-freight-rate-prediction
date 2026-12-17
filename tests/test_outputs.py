"""Format checks on the submission files and no-leakage checks on the splits/features.

Run: python -m pytest -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import load_train, load_validation
from src.features import FeatureBuilder
from src.predict import build_final_model
from src.validation import holdout_fold, horizon2_folds, rolling_folds, unseen_city_folds


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return load_train()


def test_validation_predictions_format():
    p = pd.read_csv(config.PREDICTIONS_OUT)
    t = pd.read_csv(config.TEMPLATE_PATH)
    assert list(p.columns) == ["load_id", "predicted_rate"]
    assert len(p) == 12_000 and p.load_id.is_unique
    assert (p.load_id.values == t.load_id.values).all()
    assert np.isfinite(p.predicted_rate).all() and (p.predicted_rate > 0).all()


def test_december_file_format():
    d = pd.read_csv(config.DECEMBER_PATH)
    assert list(d.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert len(d) == 31 and d.date.nunique() == 31
    assert (d.predicted_rate > 0).all()


def test_time_folds_never_train_on_the_future(train):
    for f in rolling_folds(train) + horizon2_folds(train) + [holdout_fold(train)]:
        assert train.date.iloc[f.train_idx].max() < train.date.iloc[f.test_idx].min(), f.name
        assert not set(f.train_idx) & set(f.test_idx)


def test_unseen_city_folds_hold_cities_out(train):
    for f in unseen_city_folds(train):
        tr, te = train.iloc[f.train_idx], train.iloc[f.test_idx]
        seen = set(tr.pickup) | set(tr.delivery)
        assert ((~te.pickup.isin(seen)) | (~te.delivery.isin(seen))).all()


def test_features_exclude_target_and_leaky_columns(train):
    X = FeatureBuilder(None, **config.FINAL_FEATURES).fit(train).transform(train)
    banned = {config.TARGET, "rpm", "quote_signal", "quote_x_distance", "load_id"}
    assert not banned & set(X.columns)


def test_predictions_do_not_depend_on_target_of_predicted_rows(train):
    """Changing the target of test rows must not change their predictions (fit happens on train rows only)."""
    f = holdout_fold(train)
    tr, te = train.iloc[f.train_idx], train.iloc[f.test_idx].copy()
    m = build_final_model().fit(tr)
    p1 = m.predict(te)
    te[config.TARGET] = te[config.TARGET] * 10
    assert np.allclose(p1, m.predict(te))


def test_validation_has_same_schema_minus_target():
    v = load_validation()
    assert config.TARGET not in v.columns and len(v) == 12_000
