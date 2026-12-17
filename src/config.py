"""Project-wide paths, constants and feature lists."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALID_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_OUT = ROOT / "validation_predictions.csv"

SEED = 42
TARGET = "posted_rate"
DATE_ORIGIN = "2025-01-01"  # time trend counted in days from here

WEIGHT_CAP = 47_500.0
WEIGHT_FLOOR = 5_000.0

# Dropped on purpose: quote_signal (leaky, meaning changes by month), load_id.
LEAKY_COLUMNS = ["quote_signal"]

# Final model (selected in Phase 4): trimmed Ridge on log(rate), no market_index, day-of-week dummies.
FINAL_MODEL = dict(alpha=1.0, trim=0.4)
FINAL_FEATURES = dict(use_mi="none", use_time="dow", use_coords=True, use_city_cats=True, use_weight=True)
