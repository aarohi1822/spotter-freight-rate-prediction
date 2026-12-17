"""Model comparison: random-vs-time leakage demo, baselines, GBMs, ablations, tuning, holdout.

Run: python -m src.train   (writes reports/results_*.csv)
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, ParameterSampler

from src import config
from src.data import load_train, load_validation
from src.features import FeatureBuilder, daily_market_index
from src.models import CatBoost, GlobalRpm, LaneRpm, LGBM, RidgeLog, RidgeResidualGBM
from src.validation import Fold, holdout_fold, horizon2_folds, metrics, rolling_folds, unseen_city_folds

Factory = Callable[[], object]


def evaluate(make: Factory, df: pd.DataFrame, folds: list[Fold]) -> pd.DataFrame:
    """Fit a fresh model per fold; return per-fold metrics (all test rows, plus clean-row MAE and bias)."""
    rows = []
    for f in folds:
        tr, te = df.iloc[f.train_idx], df.iloc[f.test_idx]
        p = make().fit(tr).predict(te)
        assert np.isfinite(p).all() and (p > 0).all()
        y = te[config.TARGET].to_numpy()
        clean = te["rpm"].between(1.2, 4).to_numpy()
        rows.append({"fold": f.name, **metrics(y, p), "MAE_clean": metrics(y[clean], p[clean])["MAE"],
                     "bias_pct": float(np.median(np.log(p / y)) * 100)})
    return pd.DataFrame(rows)


def summarise(name: str, res: pd.DataFrame) -> dict:
    out = {"model": name}
    for c in ["MAE", "RMSE", "MAPE", "MAE_clean"]:
        out[c] = f"{res[c].mean():.1f} ± {res[c].std(ddof=0):.1f}"
        out[c + "_mean"] = res[c].mean()
    return out


def random_folds(df: pd.DataFrame, k: int = 5) -> list[Fold]:
    kf = KFold(k, shuffle=True, random_state=config.SEED)
    return [Fold(f"random {i}", a, b) for i, (a, b) in enumerate(kf.split(df))]


def run_demo(df: pd.DataFrame, FB) -> None:
    """Random vs time-based CV, with and without quote_signal (LightGBM, naive feature set incl. date)."""
    demo = []
    for qs in (False, True):
        for mi_mode in ("none", "raw"):
            # "Naive" setup: date features included, so a model can learn which quote_signal regime a month is in.
            mk = lambda qs=qs, m=mi_mode: LGBM(FB(use_mi=m, use_time="both", use_quote_signal=qs))  # noqa: E731
            for split, folds in (("random 5-fold", random_folds(df)), ("time rolling 1-month", rolling_folds(df))):
                r = evaluate(mk, df, folds)
                demo.append({"features": f"{'with' if qs else 'without'} quote_signal, MI={mi_mode}", "split": split,
                             "MAE": f"{r.MAE.mean():.1f} ± {r.MAE.std(ddof=0):.1f}", "MAPE": f"{r.MAPE.mean():.2f}",
                             "MAE_clean": f"{r.MAE_clean.mean():.1f}"})
                print(demo[-1])
    pd.DataFrame(demo).to_csv(config.REPORTS_DIR / "results_random_vs_time.csv", index=False)


def run_quote_rule_demo(df: pd.DataFrame) -> None:
    """Direct leak evidence: (1) the rule quote_signal x distance by month; (2) a 3-feature model on the leak,
    scored with random vs time CV."""
    from lightgbm import LGBMRegressor

    rows = [{"month": m, **{k: round(v, 2) for k, v in metrics(g[config.TARGET], g.quote_signal * g.distance).items()}}
            for m, g in df.groupby("month")]
    pd.DataFrame(rows).to_csv(config.REPORTS_DIR / "results_quote_rule_by_month.csv", index=False)
    X = pd.DataFrame({"quote_x_distance": df.quote_signal * df.distance, "distance": df.distance, "t_days": df.t_days})
    y = df[config.TARGET].to_numpy()
    out = []
    for name, folds in (("random 5-fold", random_folds(df)), ("time rolling 1-month", rolling_folds(df))):
        res = [metrics(y[f.test_idx], LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, objective="l1",
                                                    verbose=-1, random_state=config.SEED)
                       .fit(X.iloc[f.train_idx], y[f.train_idx]).predict(X.iloc[f.test_idx])) for f in folds]
        r = pd.DataFrame(res)
        out.append({"model": "LightGBM on [quote_x_distance, distance, t_days]", "split": name,
                    "MAE": f"{r.MAE.mean():.1f} ± {r.MAE.std(ddof=0):.1f}", "MAPE": f"{r.MAPE.mean():.2f}"})
    pd.DataFrame(out).to_csv(config.REPORTS_DIR / "results_quote_leak_model.csv", index=False)


def main() -> None:
    t0 = time.time()
    df = load_train()
    mi = daily_market_index(df, load_validation())
    F1, F2, FU = rolling_folds(df), horizon2_folds(df), unseen_city_folds(df)
    FB = lambda **k: FeatureBuilder(mi, **k)  # noqa: E731
    out = config.REPORTS_DIR
    out.mkdir(exist_ok=True)

    # ---- 1. Why not random K-fold
    run_quote_rule_demo(df)
    run_demo(df, FB)

    # ---- 2. Model comparison (no market_index, day-of-week dummies unless stated)
    ridge_kw = dict(trim=0.4)
    cands: dict[str, Factory] = {
        "B1 global median rpm x distance": GlobalRpm,
        "B2 lane+equipment rpm, hierarchical fallback": LaneRpm,
        "B3 Ridge log(rate), plain": lambda: RidgeLog(FB(), trim=None),
        "Ridge log(rate), trimmed": lambda: RidgeLog(FB(), **ridge_kw),
        "Ridge trimmed + market_index (raw)": lambda: RidgeLog(FB(use_mi="raw"), **ridge_kw),
        "Ridge trimmed + linear time trend": lambda: RidgeLog(FB(use_time="both"), **ridge_kw),
        "Ridge trimmed, recency weights (hl 120d)": lambda: RidgeLog(FB(), half_life=120, **ridge_kw),
        "Ridge trimmed + spline + lane one-hot": lambda: RidgeLog(FB(), spline=True, lane=True, **ridge_kw),
        "Ridge trimmed, no coordinates": lambda: RidgeLog(FB(use_coords=False), **ridge_kw),
        "LightGBM log(rate)": lambda: LGBM(FB(), target="log"),
        "LightGBM rpm target": lambda: LGBM(FB(), target="rpm"),
        "LightGBM rate, Huber": lambda: LGBM(FB(), target="rate", objective="huber", params={"alpha": 100.0}),
        "LightGBM log(rate) + market_index": lambda: LGBM(FB(use_mi="raw"), target="log"),
        "CatBoost log(rate)": lambda: CatBoost(FB(), target="log"),
        "CatBoost rpm target": lambda: CatBoost(FB(), target="rpm"),
        "Ridge + LightGBM residual": lambda: RidgeResidualGBM(FB(), ridge_kw),
    }
    table, perfold = [], []
    for name, mk in cands.items():
        t = time.time()
        r1, r2 = evaluate(mk, df, F1), evaluate(mk, df, F2)
        s1, s2 = summarise(name, r1), summarise(name, r2)
        row = {"model": name, "1m MAE": s1["MAE"], "1m RMSE": s1["RMSE"], "1m MAPE %": s1["MAPE"], "1m MAE clean": s1["MAE_clean"],
               "2m MAE": s2["MAE"], "2m RMSE": s2["RMSE"], "2m MAPE %": s2["MAPE"],
               "bias % per 1m fold": " ".join(f"{b:+.1f}" for b in r1.bias_pct),
               "_1m": s1["MAE_mean"], "_2m": s2["MAE_mean"]}
        table.append(row)
        perfold += [{"model": name, **d} for d in r1.to_dict("records") + r2.to_dict("records")]
        print(f"{name:48s} 1m {s1['MAE']:>14s} 2m {s2['MAE']:>14s}  ({time.time()-t:.0f}s)")
    res = pd.DataFrame(table)
    pd.DataFrame(perfold).to_csv(out / "results_per_fold.csv", index=False)

    # ---- 3. Unseen-city view for every candidate (8 cities removed from training per fold)
    unseen = {name: evaluate(mk, df, FU) for name, mk in cands.items()}
    res["unseen-city MAE"] = [f"{unseen[n].MAE.mean():.1f} ± {unseen[n].MAE.std(ddof=0):.1f}" for n in res.model]
    res["unseen-city MAPE %"] = [f"{unseen[n].MAPE.mean():.2f}" for n in res.model]
    res.drop(columns=["_1m", "_2m"]).to_csv(out / "results_models.csv", index=False)

    # ---- 4. Small time-boxed tuning of the Ridge (alpha, trim threshold) on the 1-month folds only
    tune = []
    for alpha in (0.1, 0.3, 1.0, 3.0, 10.0):
        for trim in (0.25, 0.4, 0.6):
            r = evaluate(lambda a=alpha, tr_=trim: RidgeLog(FB(), alpha=a, trim=tr_), df, F1)
            tune.append({"alpha": alpha, "trim": trim, "MAE": r.MAE.mean(), "MAE_sd": r.MAE.std(ddof=0), "RMSE": r.RMSE.mean(), "MAPE": r.MAPE.mean()})
    pd.DataFrame(tune).sort_values("MAE").to_csv(out / "results_tuning_ridge.csv", index=False)

    # ---- 5. Small random search for the LightGBM residual stage (12 configs, 1-month folds only)
    space = {"num_leaves": [7, 15, 31], "min_child_samples": [100, 200, 400], "n_estimators": [150, 300, 600],
             "learning_rate": [0.02, 0.05], "reg_lambda": [1.0, 10.0]}
    gtune = []
    for prm in ParameterSampler(space, n_iter=12, random_state=config.SEED):
        r = evaluate(lambda p=prm: RidgeResidualGBM(FB(), ridge_kw, params=p), df, F1)
        gtune.append({**prm, "MAE": r.MAE.mean(), "MAE_sd": r.MAE.std(ddof=0), "RMSE": r.RMSE.mean(), "MAPE": r.MAPE.mean()})
    pd.DataFrame(gtune).sort_values("MAE").to_csv(out / "results_tuning_hybrid.csv", index=False)

    # ---- 6. Final untouched holdout (Jan-Aug -> Sep-Oct) for the shortlisted models
    hold = []
    for name in ["B1 global median rpm x distance", "B2 lane+equipment rpm, hierarchical fallback", "B3 Ridge log(rate), plain",
                 "Ridge log(rate), trimmed", "CatBoost log(rate)", "Ridge + LightGBM residual"]:
        r = evaluate(cands[name], df, [holdout_fold(df)]).iloc[0]
        hold.append({"model": name, "MAE": round(r.MAE, 1), "RMSE": round(r.RMSE, 1), "MAPE %": round(r.MAPE, 2),
                     "MAE clean": round(r.MAE_clean, 1), "bias %": round(r.bias_pct, 2)})
    pd.DataFrame(hold).to_csv(out / "results_holdout.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
