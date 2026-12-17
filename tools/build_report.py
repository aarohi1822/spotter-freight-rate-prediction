"""Builds reports/report.docx and reports/report.pdf from one content definition.

Tables are read from the results CSVs written by src.train / src.predict, so the report never
re-types a metric by hand. Run after the pipeline:  python tools/build_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

R, FIG = config.REPORTS_DIR, config.FIG_DIR


# ----------------------------------------------------------------------------- data for the report
def validation_scheme_figure(path: Path) -> None:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rows = [("Rolling 1m: test Jul", 6, [7]), ("Rolling 1m: test Aug", 7, [8]), ("Rolling 1m: test Sep", 8, [9]),
            ("Rolling 1m: test Oct", 9, [10]), ("2-month: test Jul-Aug", 6, [7, 8]), ("2-month: test Aug-Sep", 7, [8, 9]),
            ("2-month: test Sep-Oct", 8, [9, 10]), ("Holdout: Jan-Aug -> Sep-Oct", 8, [9, 10]),
            ("FINAL: fit Jan-Oct -> predict validation.csv", 10, [11, 12])]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    for i, (lab, last_train, test) in enumerate(rows[::-1]):
        ax.barh(i, last_train, left=0.5, color="#2b6f7d", height=0.6)
        for m in test:
            ax.barh(i, 1, left=m - 0.5, color="#e09f3e" if m <= 10 else "#b23a48", height=0.6)
        ax.text(-0.1, i, lab, ha="right", va="center", fontsize=8)
    ax.set_xticks(range(1, 13), months, fontsize=8)
    ax.set_yticks([])
    ax.set_xlim(0.5, 12.5)
    ax.axvline(10.5, color="k", lw=0.8, ls="--")
    ax.text(10.55, len(rows) - 0.4, "no labels after Oct", fontsize=7)
    ax.set_title("Time-based validation: train (teal) always precedes test (orange); red = validation.csv", fontsize=9, loc="left")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def tables() -> dict[str, pd.DataFrame]:
    m = pd.read_csv(R / "results_models.csv")
    models = m[["model", "1m MAE", "1m RMSE", "1m MAPE %", "2m MAE", "2m MAPE %", "unseen-city MAE"]]
    hold = pd.read_csv(R / "results_holdout.csv")[["model", "MAE", "RMSE", "MAPE %"]]
    rvt = pd.read_csv(R / "results_random_vs_time.csv")[["features", "split", "MAE", "MAPE"]]
    leak = pd.read_csv(R / "results_quote_leak_model.csv")[["model", "split", "MAE", "MAPE"]]
    q = pd.read_csv(R / "results_quote_rule_by_month.csv")
    q["month"] = q["month"].map(lambda i: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"][i - 1])
    quote = q[["month", "MAE", "MAPE"]].rename(columns={"MAE": "MAE of quote x distance ($)", "MAPE": "MAPE %"}).set_index("month").T.reset_index()
    pf = pd.read_csv(R / "results_per_fold.csv")
    piv = pf.pivot_table(index="fold", columns="model", values="MAE")
    pairs = [("Ridge log(rate), trimmed", "B3 Ridge log(rate), plain"), ("Ridge + LightGBM residual", "Ridge log(rate), trimmed"),
             ("Ridge log(rate), trimmed", "CatBoost log(rate)"), ("Ridge log(rate), trimmed", "LightGBM rate, Huber"),
             ("Ridge trimmed, recency weights (hl 120d)", "Ridge log(rate), trimmed")]
    paired = pd.DataFrame([{"comparison": f"{a}  vs  {b}", "mean MAE diff ($)": f"{(piv[a]-piv[b]).mean():+.2f}",
                            "range ($)": f"{(piv[a]-piv[b]).min():+.1f} to {(piv[a]-piv[b]).max():+.1f}",
                            "folds where first is better": f"{int(((piv[a]-piv[b]) < 0).sum())}/{len(piv)}"} for a, b in pairs])
    dec = pd.read_csv(config.DECEMBER_PATH)
    dec["dow"] = pd.to_datetime(dec.date).dt.day_name()
    decsum = dec.groupby("dow", sort=False).predicted_rate.first().reset_index().rename(columns={"dow": "day", "predicted_rate": "predicted $"})
    return {"models": models, "holdout": hold, "rvt": rvt, "leak": leak, "quote": quote, "paired": paired, "dec": decsum.head(7), "_dec": dec}


# ----------------------------------------------------------------------------- content
def content(T: dict[str, pd.DataFrame]) -> list[tuple]:
    dec = T["_dec"]
    lo, hi = dec.predicted_rate.min(), dec.predicted_rate.max()
    return [
        ("title", "Freight Rate Prediction - Assessment Report"),
        ("p", "Spotter ML Engineer take-home. Every number below was produced by the code in this repository "
              "(src/, notebooks/01_eda.ipynb); tables are read directly from reports/results_*.csv."),
        ("h1", "1. Problem overview"),
        ("p", "Goal: predict posted_rate ($) for 12,000 loads in validation.csv from 48,000 labelled loads "
              "(train_test.csv, 2025-01-01 to 2025-10-31). validation.csv covers 2025-11-01 to 2025-12-31, entirely after "
              "the labelled period, so this is a forward forecast of one to two months. No evaluation metric is specified; "
              "Spotter scores privately. I therefore report MAE, RMSE and MAPE on raw dollars and avoid tuning to one of them."),
        ("h1", "2. Data and EDA findings"),
        ("b", ["48,000 rows, all 304 days present, no duplicate IDs or rows. 64 cities, 4,014 lanes (median 10 loads per lane). "
               "Equipment: Dry Van 27,202, Reefer 12,045, Flatbed 8,753.",
               "Distance is the main driver (corr with rate 0.909). Rate per mile (rpm) falls with distance (median 2.75 under 250 mi, "
               "1.91 over 2,000 mi) and differs by equipment (Dry Van 2.05, Flatbed 2.22, Reefer 2.31).",
               "Seasonality: median rpm rises from 2.03 (Jan) to 2.25 (Jun), then eases to 2.16 (Sep-Oct). Day-of-week effect is "
               "small (2.13-2.17), peaking on Thursday.",
               "On clean rows the structure is close to multiplicative/log-linear: a Ridge model on log(rate) reaches about $48 MAE "
               "(under 2%) on rows with plausible rpm. This is why linear models beat tree ensembles here (Section 7).",
               "validation.csv: same schema minus the target. 8 cities never appear in training (Allentown, Charlotte, Chicago, "
               "Jackson, Knoxville, Laredo, Norfolk, San Diego), touching 1,447 rows (12.1%). Distance and equipment distributions "
               "match train closely."]),
        ("h1", "3. Data-quality issues and treatments"),
        ("table", pd.DataFrame([
            ["weight: negative values", "292 train / 145 val; |negative| mean 31,724 vs positive mean 31,415", "abs() + flag (sign flip)"],
            ["weight: exactly 47,500", "1,191 (+13 at -47,500) train / 301 val", "keep + capped flag"],
            ["weight: exactly 5,000", "31 (+1 at -5,000) train / 7 val", "keep + floor flag"],
            ["weight: missing", "300 train / 165 val", "training-fold median + missing flag"],
            ["market_index: missing", "374 train / 249 val", "not used by the final model (Section 5)"],
            ["implausible targets", "675 rows (1.41%) with rpm >4 or <1.2; 628 rows are 0.2-0.5x or 3-4.6x their lane median",
             "kept in every evaluation fold; robust two-pass (trimmed) fit in training"],
            ["coordinates", "constant per city but shifted (e.g. Philadelphia lon -72.97); corr(distance, haversine) 0.9995",
             "used as numeric features; they carry geography for unseen cities"],
        ], columns=["issue", "evidence", "treatment"])),
        ("p", "The implausible targets look like injected multiplicative noise: they are spread evenly over months, equipment and "
              "distance, and account for 95.5% of the squared error of a lane-median predictor. RMSE is therefore dominated by rows "
              "no model can predict, which is why all reasonable models sit near $625 RMSE and I rank on MAE/MAPE."),
        ("h1", "4. quote_signal leakage analysis"),
        ("p", "quote_signal is a disguised copy of the target. Fitting quote_signal = a + b x rpm per month on plausible rows gives "
              "b = +1.00, a = 0.00 (corr 0.99) in Jan, Feb, Mar, Jun and Sep; b = -1.00, a = 4.14-4.15 (corr -0.99, a mirrored copy) "
              "in Apr, May, Jul and Oct; and no relation in Aug (corr -0.02). Using quote_signal x distance as a price:"),
        ("table", T["quote"]),
        ("img", FIG / "04_quote_signal_leakage.png", 6.3),
        ("p", "A 3-feature LightGBM built on the leak looks competitive under a random split but collapses under a time split:"),
        ("table", T["leak"]),
        ("p", "The regime for Nov-Dec cannot be known (no labels), so the feature is dropped. I also deliberately did not try to infer "
              "the Nov/Dec regime from the inputs, which would be target leakage by another route."),
        ("h1", "5. Feature engineering"),
        ("b", ["Final features: log distance (+ squared, + equipment interactions), equipment, pickup and delivery (one-hot, unknown "
               "cities map to the average), pickup/delivery coordinates and their differences, cleaned weight with four flags, "
               "day-of-week dummies. All fitted statistics (weight median, one-hot levels) come from the training fold only.",
               "market_index was tested in five forms (row value, daily mean, trailing 7-day mean, deviation from trailing 28-day "
               "mean, with and without recency weights). It is a real signal in-sample (daily mean vs daily median rpm corr 0.642) but its "
               "relationship to rates drifts: in Aug-Sep it fell sharply while rates held. Every variant made out-of-sample "
               "error worse (e.g. Ridge 1-month MAE 101.6 -> 127.2), so the final model does not use it.",
               "A linear time trend and month features were rejected: a trend extrapolates badly (MAE 164.7) and month levels "
               "cannot be learned for unseen months.",
               "Lane one-hot and a distance spline added nothing beyond noise; coordinates are neutral on seen cities but improve "
               "unseen-city MAE from 107.0 to 100.4."]),
        ("h1", "6. Validation strategy and split rationale"),
        ("img", FIG / "08_validation_scheme.png", 6.3),
        ("b", ["Time-based only. validation.csv is strictly after the training period, so every fold trains on the past and tests "
               "on the future: four rolling 1-month folds (test Jul, Aug, Sep, Oct), three 2-month folds shaped like the Nov-Dec task, "
               "and a final Jan-Aug -> Sep-Oct holdout used once, after model selection. Tests assert that train dates always "
               "precede test dates.",
               "Unseen-city view: in each rolling fold, 8 random cities are removed entirely from training and the model is scored on "
               "test rows that touch them, mimicking the 8 new cities in validation.csv.",
               "Noisy rows stay in every test fold, because the hidden scoring set will contain them too.",
               "Why not random K-fold: it mixes future rows into training and hides month-to-month market risk. With a naive feature set "
               "(including date), LightGBM scores 133.5 +/- 2.7 under random 5-fold vs 183.3 +/- 30.5 under the time split. Combined with "
               "quote_signal the gap widens (106 vs 237, Section 4)."]),
        ("table", T["rvt"]),
        ("h1", "7. Model comparison"),
        ("p", "Mean +/- std across folds; 1m = rolling 1-month folds, 2m = 2-month folds, unseen-city = 8 held-out cities. "
              "No market_index or quote_signal unless stated."),
        ("table", T["models"], 7),
        ("p", "Paired differences on the same 7 folds (negative = first model better). Pairing removes the shared market-level "
              "noise that dominates the fold-to-fold spread:"),
        ("table", T["paired"]),
        ("p", "Small tuning, on the time-based folds only: Ridge alpha x trim threshold (15 settings) varied MAE by under $0.10; a "
              "12-configuration random search for the residual LightGBM gained a further $0.3. Final holdout (Jan-Aug -> Sep-Oct), used once:"),
        ("table", T["holdout"]),
        ("h1", "8. Final model and reasoning"),
        ("p", "Chosen: trimmed Ridge on log(rate) (alpha 1.0). It is fitted twice: the second fit drops training rows whose log residual "
              "exceeds 0.4 (677 of 48,000 in the final fit), which removes the injected noise without touching any evaluation row. "
              "Reasons: (1) within about $2 of the best model on every view (1m MAE 101.6, 2m MAE 98.5, holdout MAE 99.0, MAPE 4.4%) "
              "and tied on unseen cities (100.4); "
              "(2) it beats CatBoost and LightGBM on all 7 folds because the data is close to log-linear and trees approximate the "
              "smooth distance curve with steps; (3) it generalises to new cities through coordinates and a smooth distance curve; "
              "(4) it is transparent and fits in about a second. The Ridge + LightGBM residual hybrid was $2 better on every fold, a "
              "consistent but small gain (about 2%, well within the +/- $11 fold spread) with no gain on unseen cities, so the simpler "
              "model was preferred. Most of the remaining error is the unpredictable market level (per-fold bias -2.3% to +1.0%) and "
              "noisy targets."),
        ("h1", "9. December chart"),
        ("img", ROOT / "scorer_results" / "candidate_december.png", 6.3),
        ("p", f"Generated by the unmodified score.py. Fixed load: Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb. Predictions range "
              f"${lo:.2f}-${hi:.2f}: a flat level with the learned weekly pattern (low on Sunday, high on Thursday, about +/- 1.1%). "
              f"Note that the scorer auto-scales the y-axis, so an $18 range looks large."),
        ("table", T["dec"]),
        ("b", ["Sanity check: the 21 training Dry Van loads on this lane were $758-$934 (median $808).",
               "Only the date changes, and the model uses date only through day of week. There is no Nov/Dec labelled history, so "
               "December seasonality and holiday effects cannot be learned; none were invented. Christmas Day is predicted as an "
               "ordinary Thursday.",
               "The December level equals the model's Jan-Oct average level. If the market in December moves the way market_index "
               "moved in the past, the realised rates could differ by a few percent in either direction."]),
        ("h1", "10. Limitations"),
        ("b", ["No Nov/Dec labels: the market level for the forecast period is the main uncertainty (historical per-month bias up "
               "to about +/- 2.5%).",
               "market_index is excluded because it did not generalise over time in this data; with a longer history its relation "
               "to rates might be modelled reliably.",
               "Coordinates are synthetic/shifted; for the 8 unseen cities, predictions rely on them plus distance and equipment.",
               "About 1.3% of targets are extreme noise; any metric sensitive to them (RMSE) will be high for every model.",
               "The hidden metric is unknown; the model predicts something like a median (log target), which suits MAE/MAPE."]),
        ("h1", "11. Reproducibility"),
        ("code", "python3.12 -m venv .venv && source .venv/bin/activate\npip install -r requirements.txt\n"
                 "# place the four provided CSVs in the repo root or data/ (see README)\n"
                 "python -m src.pipeline          # EDA + comparison + final predictions + score.py (~15 min)\n"
                 "python -m src.pipeline --fast   # final predictions + score.py only\n"
                 "python -m pytest -q             # format and no-leakage tests\n"
                 "python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv"),
        ("p", "Seeds fixed (42), dependencies pinned in requirements.txt, Python 3.12.4."),
    ]


def focused_content(T: dict[str, pd.DataFrame]) -> list[tuple]:
    """Short submission report: (1) validation / split approach, (2) the fixed December chart from score.py."""
    dec = T["_dec"]
    lo, hi = dec.predicted_rate.min(), dec.predicted_rate.max()
    m = pd.read_csv(R / "results_models.csv").set_index("model")
    fin = m.loc["Ridge log(rate), trimmed"]
    h = pd.read_csv(R / "results_holdout.csv").set_index("model").loc["Ridge log(rate), trimmed"]
    summary = pd.DataFrame([
        ["Rolling 1-month folds (test Jul, Aug, Sep, Oct)", fin["1m MAE"], fin["1m RMSE"], fin["1m MAPE %"]],
        ["2-month-ahead folds (test Jul-Aug, Aug-Sep, Sep-Oct)", fin["2m MAE"], fin["2m RMSE"], fin["2m MAPE %"]],
        ["Unseen-city view (8 cities removed from training)", fin["unseen-city MAE"], "-", fin["unseen-city MAPE %"]],
        ["Final holdout Jan-Aug -> Sep-Oct (used once)", f"{h['MAE']:.1f}", f"{h['RMSE']:.1f}", f"{h['MAPE %']:.2f}"],
    ], columns=["validation view", "MAE ($)", "RMSE ($)", "MAPE %"])
    return [
        ("title", "Freight Rate Prediction - Validation Approach and December Chart"),
        ("p", "Spotter ML Engineer assessment. This short report covers the two required items: (1) how the train/test data was "
              "validated and split, and (2) the fixed December prediction chart produced by the provided score.py. The full report "
              "(reports/report.pdf) has the EDA, data-quality and model-comparison details. All numbers come from the code in the repository."),
        ("h1", "1. Approach to validating and splitting the train/test data"),
        ("p", "Context: the labelled data (train_test.csv, 48,000 loads) covers 2025-01-01 to 2025-10-31. The 12,000 loads to predict "
              "(validation.csv) cover 2025-11-01 to 2025-12-31, entirely after the labelled period. The task is therefore a one-to-two-month "
              "forward forecast, and the validation design copies that: every fold trains only on earlier dates and tests on later dates."),
        ("img", FIG / "08_validation_scheme.png", 6.3),
        ("b", ["Rolling-origin 1-month folds: train on all months before m, test on month m, for m = Jul, Aug, Sep, Oct. Reported as mean +/- std.",
               "2-month-ahead folds shaped like the real task: train up to month m, test on m+1 and m+2 (origins Jun, Jul, Aug).",
               "Unseen-city view: validation.csv contains 8 cities never seen in training (1,447 rows, 12.1%). In each rolling fold, 8 random "
               "cities are removed entirely from training and the model is scored on test rows touching them.",
               "Final holdout: train Jan-Aug, test Sep-Oct. Used once, after the model had been chosen, so it was never used for tuning.",
               "Final fit: the chosen model is retrained on all of Jan-Oct and predicts validation.csv."]),
        ("p", "Leakage controls:"),
        ("b", ["quote_signal was dropped: it equals the target's rate per mile in Jan, Feb, Mar, Jun and Sep and a mirrored copy (4.15 - rpm) "
               "in Apr, May, Jul and Oct, so it is the target in disguise and its Nov-Dec regime is unknowable.",
               "Every fitted step (weight imputation median, category levels, model) is fitted on the training fold only.",
               "Noisy target rows (about 1.3%) stay in every test fold, because the hidden scoring set will contain them too; they are only "
               "removed from the second pass of a two-pass (trimmed) training fit.",
               "Unit tests assert that train dates always precede test dates, that held-out cities never appear in training, and that "
               "predictions do not change if test targets change."]),
        ("p", "Why not a random K-fold split: it puts future rows into training and hides month-to-month market risk. With the same "
              "naive model, random 5-fold reports a much better score than time-based CV, and a model built on the leaky quote_signal looks "
              "competitive under random CV but fails under the time split:"),
        ("table", T["leak"]),
        ("table", T["rvt"]),
        ("p", "Metric: no metric is specified, so MAE, RMSE and MAPE on raw dollars are all reported. Results of the final model "
              "(trimmed Ridge on log rate) on each validation view:"),
        ("table", summary),
        ("p", "RMSE is about $625 for every reasonable model because a few extreme-noise rows dominate squared error; MAE and MAPE are the "
              "more informative measures here."),
        ("h1", "2. Fixed December prediction chart (produced by the provided score.py)"),
        ("p", "Generated by running the unmodified scorer: python score.py --predictions validation_predictions.csv "
              "--december-predictions data/december_chart_inputs.csv. It validated both files (12,000 predictions; 31 December rows) "
              "and wrote scorer_results/candidate_december.png:"),
        ("img", ROOT / "scorer_results" / "candidate_december.png", 6.5),
        ("p", f"Fixed inputs: Lexington -> Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. Predictions range "
              f"${lo:.2f}-${hi:.2f}."),
        ("table", T["dec"]),
        ("b", ["Shape: a flat level with a small learned day-of-week pattern (low Sunday, high Thursday, about +/- 1.1%). The scorer "
               "auto-scales the y-axis, so an $18 range looks larger than it is.",
               "Sanity check: the 21 training Dry Van loads on this lane were $758-$934 (median $808).",
               "There is no Nov/Dec labelled history, so December seasonality and holiday effects cannot be learned and none were "
               "invented; Christmas Day is predicted as an ordinary Thursday. The main uncertainty is the December market level "
               "(past per-month bias up to about +/- 2.5%)."]),
    ]


# ----------------------------------------------------------------------------- renderers
def to_docx(items: list[tuple], path: Path) -> None:
    from docx import Document
    from docx.shared import Inches, Pt

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10)
    for s in doc.sections:
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(0.8)
    for it in items:
        kind = it[0]
        if kind == "title":
            doc.add_heading(it[1], level=0)
        elif kind == "h1":
            doc.add_heading(it[1], level=1)
        elif kind == "p":
            doc.add_paragraph(it[1])
        elif kind == "b":
            for b in it[1]:
                doc.add_paragraph(b, style="List Bullet")
        elif kind == "code":
            p = doc.add_paragraph()
            r = p.add_run(it[1])
            r.font.name, r.font.size = "Courier New", Pt(8.5)
        elif kind == "img":
            doc.add_picture(str(it[1]), width=Inches(it[2]))
        elif kind == "table":
            df = it[1].astype(str)
            fs = Pt(it[2] if len(it) > 2 else 8)
            t = doc.add_table(rows=1, cols=len(df.columns))
            t.style = "Light Grid Accent 1"
            for j, c in enumerate(df.columns):
                t.rows[0].cells[j].text = str(c)
            for _, row in df.iterrows():
                cells = t.add_row().cells
                for j, v in enumerate(row):
                    cells[j].text = v
            for row in t.rows:
                for c in row.cells:
                    for p in c.paragraphs:
                        for r in p.runs:
                            r.font.size = fs
            doc.add_paragraph()
    doc.save(path)


def to_pdf(items: list[tuple], path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=11.5)
    cell = ParagraphStyle("c", parent=body, fontSize=7, leading=8.5)
    h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#064A56"))
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=0.7 * inch, rightMargin=0.7 * inch, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    W = A4[0] - 1.4 * inch
    flow = []
    for it in items:
        kind = it[0]
        if kind == "title":
            flow.append(Paragraph(esc(it[1]), ss["Title"]))
        elif kind == "h1":
            flow.append(Paragraph(esc(it[1]), h1))
        elif kind == "p":
            flow += [Paragraph(esc(it[1]), body), Spacer(1, 3)]
        elif kind == "b":
            flow.append(ListFlowable([ListItem(Paragraph(esc(b), body), leftIndent=10) for b in it[1]], bulletType="bullet", start="•", leftIndent=10))
        elif kind == "code":
            flow.append(Preformatted(it[1], ParagraphStyle("code", fontName="Courier", fontSize=7.5, leading=9, backColor=colors.HexColor("#F2F5F6"))))
        elif kind == "img":
            from PIL import Image as PILImage
            w, h = PILImage.open(it[1]).size
            iw = min(W, it[2] * inch)
            flow += [Image(str(it[1]), width=iw, height=iw * h / w), Spacer(1, 4)]
        elif kind == "table":
            df = it[1].astype(str)
            data = [[Paragraph(f"<b>{esc(c)}</b>", cell) for c in df.columns]] + [[Paragraph(esc(v), cell) for v in r] for r in df.values]
            t = Table(data, repeatRows=1, hAlign="LEFT", colWidths=None if len(df.columns) > 3 else [W * 0.22, W * 0.5, W * 0.28])
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9DAFB3")),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE8EA")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
            flow += [t, Spacer(1, 6)]
    doc.build(flow)


def main() -> None:
    validation_scheme_figure(FIG / "08_validation_scheme.png")
    items = content(tables())
    to_docx(items, R / "report.docx")
    to_pdf(items, R / "report.pdf")
    to_pdf(focused_content(T := tables()), R / "submission_report.pdf")
    print("wrote", R / "report.docx", R / "report.pdf", "and", R / "submission_report.pdf")


if __name__ == "__main__":
    main()
