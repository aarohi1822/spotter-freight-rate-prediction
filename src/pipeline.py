"""Single entry point: reproduce everything from the raw files.

    python -m src.pipeline            # EDA notebook + model comparison + final predictions + scorer + report
    python -m src.pipeline --fast     # skip the (~15 min) model comparison; final predictions + scorer only
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from src import config

RAW_TO_DATA = {"train-test.csv": "train_test.csv", "validation.csv": "validation.csv",
               "validation-predictions-template.csv": "validation_predictions_template.csv",
               "december-chart-inputs.csv": "december_chart_inputs.csv"}


def place_data() -> None:
    """Copy the downloaded files (hyphenated, repo root) to the data/ names the readme expects, if missing."""
    config.DATA_DIR.mkdir(exist_ok=True)
    for src, dst in RAW_TO_DATA.items():
        s, d = config.ROOT / src, config.DATA_DIR / dst
        if not d.exists() and s.exists():
            shutil.copy(s, d)
        if dst != "december_chart_inputs.csv" and not d.exists():
            sys.exit(f"missing input: {d} (see README, 'Data placement')")
    if not config.DECEMBER_PATH.exists():
        sys.exit(f"missing input: {config.DECEMBER_PATH}")


def run(*cmd: str) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=config.ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip EDA notebook and model comparison")
    args = ap.parse_args()
    place_data()
    py = sys.executable
    if not args.fast:
        run(py, "tools/build_eda_notebook.py")
        run(py, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "notebooks/01_eda.ipynb",
            "--ExecutePreprocessor.timeout=900")
        run(py, "-m", "src.train")
    run(py, "-m", "src.predict")
    run(py, "score.py", "--predictions", "validation_predictions.csv", "--december-predictions", "data/december_chart_inputs.csv")
    if not args.fast:
        run(py, "tools/build_report.py")  # embeds the chart score.py just produced


if __name__ == "__main__":
    main()
