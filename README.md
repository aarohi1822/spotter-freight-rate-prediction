# Freight Rate Prediction — Spotter ML Engineer Assessment

Predicts `posted_rate` ($) for 12,000 freight loads in Nov–Dec 2025 from 48,000 labelled loads (Jan–Oct 2025).
The final model is a **trimmed Ridge regression on log(rate)**, chosen with **time-based validation only**. `quote_signal` is a disguised copy of the target, so the model doesn't use it.
Expected error is about **$100 MAE / 4.4% MAPE**, consistent across rolling-origin folds, a two-month-ahead holdout, and simulated unseen cities.

- Report: [reports/report.pdf](reports/report.pdf) (also [reports/report.docx](reports/report.docx))
- Short submission report (validation/split approach + December chart): [reports/submission_report.pdf](reports/submission_report.pdf)
- Loom walkthrough: https://www.loom.com/share/e9361f1c0716402585ce79b96a3d5cf2
- December chart (from the unmodified `score.py`): [scorer_results/candidate_december.png](scorer_results/candidate_december.png)

## Results

All numbers come from `python -m src.pipeline` (see `reports/results_*.csv`). Results are mean ± std across folds, in raw dollars.

| Model | 1-month folds MAE | 2-month folds MAE | Unseen-city MAE | 1m MAPE % | Holdout MAE (Jan–Aug → Sep–Oct) | Holdout MAPE % |
|---|---|---|---|---|---|---|
| B1 global median rpm × distance | 254.2 ± 7.8 | 255.8 ± 5.1 | 263.1 ± 21.6 | 11.4 | 257.0 | 11.63 |
| B2 lane+equipment rpm (fallback) | 134.5 ± 6.9 | 133.0 ± 2.9 | 126.2 ± 7.4 | 5.8 | 133.2 | 5.79 |
| B3 Ridge log(rate), plain | 105.2 ± 10.8 | 102.3 ± 4.3 | 102.8 ± 6.4 | 4.6 | 102.7 | 4.51 |
| **Ridge log(rate), trimmed (final)** | **101.6 ± 10.9** | **98.5 ± 4.3** | **100.4 ± 7.2** | **4.4** | **99.0** | **4.36** |
| CatBoost log(rate) | 111.1 ± 8.9 | 108.8 ± 4.1 | 155.9 ± 18.2 | 4.9 | 109.3 | 4.86 |
| LightGBM rate, Huber | 106.3 ± 10.4 | 103.8 ± 4.2 | 112.4 ± 10.7 | 4.6 | — | — |
| Ridge + LightGBM residual | 99.7 ± 11.4 | 96.4 ± 4.6 | 100.6 ± 8.3 | 4.3 | 96.5 | 4.24 |

RMSE is about $625 for every reasonable model. About 1.3% of targets are extreme noise (0.2–0.5× or 3–4.6× their lane's typical rate), and they dominate squared error. The full table, including the market_index and time-trend ablations, is in the report and in `reports/results_models.csv`.

## Setup

Python 3.12 (tested on 3.12.4).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data placement

The provided data files are not redistributed in this repo. Put the four files in the repo root, using either the downloaded names or the `data/` names:

| Downloaded name (repo root) | Expected path |
|---|---|
| `train-test.csv` | `data/train_test.csv` |
| `validation.csv` | `data/validation.csv` |
| `validation-predictions-template.csv` | `data/validation_predictions_template.csv` |
| `december-chart-inputs.csv` | `data/december_chart_inputs.csv` |

The pipeline copies root files into `data/` if they are missing there. The committed `data/december_chart_inputs.csv` is the filled deliverable. Keep it if you only want to run `score.py`, and replace it with the blank original if you want to regenerate it from scratch.

## Reproduce

```bash
python -m src.pipeline          # EDA notebook, model comparison (~15 min), final predictions, score.py, report
python -m src.pipeline --fast   # final fit + predictions + score.py only (~10 s)
python -m pytest -q             # output-format and no-leakage tests
```

Scorer command, exactly as in the challenge readme ([docs/challenge_readme.md](docs/challenge_readme.md)):

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Repo structure

```
README.md                      this file
requirements.txt               scorer requirements + pinned modeling deps
score.py                       provided scorer (unmodified)
validation_predictions.csv     final predictions (12,000 rows)
data/december_chart_inputs.csv filled December inputs
scorer_results/candidate_december.png
src/config.py                  paths, seed, final model settings
src/data.py                    loading + row-wise cleaning (pure functions)
src/features.py                leakage-safe feature builder (fit on training fold only)
src/validation.py              rolling-origin, 2-month, unseen-city and holdout splits; metrics
src/models.py                  baselines, Ridge, LightGBM, CatBoost, hybrid
src/train.py                   leakage demos, model comparison, tuning, holdout -> reports/results_*.csv
src/predict.py                 final fit on Jan-Oct, both output files
src/pipeline.py                single entry point
tests/test_outputs.py          format and no-leakage checks
notebooks/01_eda.ipynb         EDA (built by tools/build_eda_notebook.py)
tools/build_report.py          builds reports/report.docx + report.pdf from the results CSVs
reports/                       report, Loom script, figures, results CSVs
docs/challenge_readme.md       the provided challenge readme
```

## Key decisions

- **`quote_signal` dropped (leakage).** It equals `posted_rate / distance` in Jan, Feb, Mar, Jun and Sep, equals `4.15 − rpm` (a mirrored copy) in Apr, May, Jul and Oct, and is noise in Aug. On its own, `quote_signal × distance` scores 2.8–3.5% MAPE in the "copy" months and about 21% in the mirrored ones. Its Nov–Dec regime is unknowable, so the model doesn't use it.
- **Time-based validation, not random K-fold.** validation.csv is strictly after the training period. Random 5-fold makes a naive LightGBM look like $133 MAE, while time-based CV shows $183. A model built on the leak looks like $106 under random CV and $237 under time CV. Selection used rolling-origin folds, 2-month-ahead folds and an unseen-city view (8 cities removed from training per fold, like the 8 new cities in validation). The Jan–Aug → Sep–Oct holdout was used once, at the end.
- **`market_index` not used.** It tracks rates in-sample (daily correlation 0.64), but the relationship drifts over time, and every variant tested made out-of-sample error worse.
- **Cleaning.**
  - Negative weights are sign flips, so they're replaced with their absolute value and flagged.
  - Weights at 47,500 (cap) and 5,000 (floor) are flagged.
  - Missing weights are filled with the training-fold median and flagged.
  - Noisy targets stay in every evaluation fold. Training uses a two-pass fit that drops rows with a log residual above 0.4.
- **Simplest model within noise of the best.** The Ridge + GBM hybrid was $2 better on every fold (about 2%), with no gain on unseen cities. That wasn't enough to justify the extra complexity.

## Limitations

- There are no Nov/Dec labels, so December seasonality and holiday effects can't be learned, and none were invented. The December chart is flat apart from a learned day-of-week pattern (±1.1%). The market level is the main source of error, with historical per-month bias up to about ±2.5%.
- Coordinates look synthetic or shifted. For the 8 unseen cities, predictions rely on coordinates, distance and equipment.
- About 1.3% of targets are extreme noise, so RMSE is high for every model.
- The scoring metric is unknown. The log target gives median-like predictions, which suit MAE and MAPE.
