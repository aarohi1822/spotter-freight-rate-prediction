"""Final fit on all development data (Jan-Oct) and both submission files.

Run: python -m src.predict
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.data import clean, load_csv, load_train, load_validation
from src.features import FeatureBuilder
from src.models import RidgeLog

COORDS = ["lat", "lon"]


def build_final_model() -> RidgeLog:
    return RidgeLog(FeatureBuilder(None, **config.FINAL_FEATURES), **config.FINAL_MODEL, name="final trimmed Ridge")


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) from input frames (coordinates are constant per city)."""
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            parts.append(f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def prepare_december(path=config.DECEMBER_PATH, coords: pd.DataFrame | None = None) -> pd.DataFrame:
    """December chart inputs with coordinates attached so they match the model's input schema."""
    dec = load_csv(path)
    for side in ("pickup", "delivery"):
        c = coords.reindex(dec[side])
        dec[f"{side}_lat"], dec[f"{side}_lon"] = c["lat"].to_numpy(), c["lon"].to_numpy()
    return clean(dec)


def write_validation_predictions(model: RidgeLog, valid: pd.DataFrame) -> pd.DataFrame:
    template = pd.read_csv(config.TEMPLATE_PATH)
    pred = pd.Series(model.predict(valid), index=valid["load_id"].to_numpy())
    out = pd.DataFrame({"load_id": template["load_id"], "predicted_rate": pred.reindex(template["load_id"]).round(2).to_numpy()})
    assert len(out) == 12_000 and out.load_id.is_unique and out.predicted_rate.notna().all() and (out.predicted_rate > 0).all()
    out.to_csv(config.PREDICTIONS_OUT, index=False)
    return out


def write_december(model: RidgeLog, coords: pd.DataFrame) -> pd.DataFrame:
    """Fill predicted_rate in data/december_chart_inputs.csv, keeping the 7 original columns and order."""
    raw = pd.read_csv(config.DECEMBER_PATH)
    cols = list(raw.columns)
    dec = prepare_december(coords=coords)
    raw["predicted_rate"] = np.round(model.predict(dec), 2)
    assert list(raw.columns) == cols and raw.predicted_rate.notna().all() and (raw.predicted_rate > 0).all()
    raw.to_csv(config.DECEMBER_PATH, index=False)
    return raw


def main() -> None:
    train, valid = load_train(), load_validation()
    model = build_final_model().fit(train)
    print(f"final model fitted on {len(train):,} rows ({model.n_trimmed_} trimmed as outliers in the second pass)")
    preds = write_validation_predictions(model, valid)
    print(f"wrote {config.PREDICTIONS_OUT.name}: {len(preds):,} rows, rate range {preds.predicted_rate.min():.2f}-{preds.predicted_rate.max():.2f}")
    dec = write_december(model, city_coordinates(train, valid))
    print(f"wrote {config.DECEMBER_PATH.relative_to(config.ROOT)}: {dec.predicted_rate.min():.2f}-{dec.predicted_rate.max():.2f}")


if __name__ == "__main__":
    main()
