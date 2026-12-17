"""Builds notebooks/01_eda.ipynb from the cells below (run, then execute with nbconvert)."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("# 01 — Exploratory data analysis: freight rate prediction\n"
   "Every number quoted in the report comes from the outputs of this notebook. Figures go to `reports/figures/`.")
code('''import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src import config
from src.data import load_csv, clean
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
FIG = config.FIG_DIR; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .3})
def save(fig, name): fig.tight_layout(); fig.savefig(FIG / name, dpi=150, bbox_inches="tight"); plt.show(); plt.close(fig)
raw = load_csv(config.TRAIN_PATH); val_raw = load_csv(config.VALID_PATH)
tr = clean(raw); tr["rpm"] = tr.posted_rate / tr.distance
va = clean(val_raw)
MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]''')

md("## 1. Basic structure")
code('''print("shape", raw.shape)
print("dates", raw.date.min().date(), "->", raw.date.max().date(), "| unique days", raw.date.nunique(),
      "| expected", (raw.date.max() - raw.date.min()).days + 1)
print("duplicate load_id", raw.load_id.duplicated().sum(), "| duplicate rows (excl. id)", raw.drop(columns="load_id").duplicated().sum())
print("missing:", raw.isna().sum()[lambda s: s > 0].to_dict())
print("pickup cities", raw.pickup.nunique(), "| delivery cities", raw.delivery.nunique(), "| union", len(set(raw.pickup) | set(raw.delivery)))
lane_n = tr.groupby("lane").size()
print("lanes", lane_n.size, "| loads/lane median", lane_n.median(), "min", lane_n.min(), "max", lane_n.max())
print("pickup == delivery rows", (raw.pickup == raw.delivery).sum())
print(raw.equipment.value_counts().to_dict())
print("distance range", raw.distance.min(), "-", raw.distance.max(), "| corr(distance, posted_rate) =", round(raw.distance.corr(raw.posted_rate), 3))
raw.describe().T.round(3)''')

md("## 2. Target and rate-per-mile distributions")
code('''print(tr.posted_rate.describe().round(2).to_dict())
print(tr.rpm.describe().round(3).to_dict())
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(tr.posted_rate, bins=100, color="#2b6f7d"); ax[0].set(title="posted_rate ($)", xlabel="$")
ax[1].hist(np.log(tr.posted_rate), bins=100, color="#2b6f7d"); ax[1].set(title="log(posted_rate)")
ax[2].hist(tr.rpm.clip(upper=6), bins=150, color="#2b6f7d"); ax[2].set(title="rate per mile (clipped at 6 for display)", xlabel="$/mile")
save(fig, "01_target_distributions.png")
s = tr.sample(6000, random_state=0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for eq, g in s.groupby("equipment"): ax[0].scatter(g.distance, g.posted_rate, s=3, alpha=.4, label=eq)
ax[0].set(title="posted_rate vs distance (6k sample)", xlabel="miles", ylabel="$"); ax[0].legend(markerscale=4)
ax[1].scatter(s.distance, s.rpm, s=3, alpha=.3, color="#2b6f7d"); ax[1].set(title="rpm vs distance", xlabel="miles", ylabel="$/mile", ylim=(0, 8))
save(fig, "02_rate_vs_distance.png")''')

md("## 3. rpm by month, equipment, distance band and day of week")
code('''by_month = tr.groupby("month").rpm.median().round(3); print("median rpm by month:", by_month.to_dict())
print("median rpm by equipment:", tr.groupby("equipment").rpm.median().round(3).to_dict())
print("median rpm by day of week (0=Mon):", tr.groupby("dow").rpm.median().round(3).to_dict())
tr["dist_band"] = pd.cut(tr.distance, [0, 250, 500, 1000, 1500, 2000, 4000])
print("median rpm by distance band:", tr.groupby("dist_band", observed=True).rpm.median().round(3).to_dict())
print(tr.pivot_table(index="month", columns="equipment", values="rpm", aggfunc="median").round(3))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
mq = tr.groupby("month").rpm.quantile([.25, .5, .75]).unstack()
ax[0].plot(mq.index, mq[.5], marker="o", color="#2b6f7d"); ax[0].fill_between(mq.index, mq[.25], mq[.75], alpha=.15, color="#2b6f7d")
ax[0].set(title="rpm by month (median, IQR)", xticks=range(1, 11), xticklabels=MONTHS[:10], ylabel="$/mile")
for eq, g in tr.groupby("equipment"): m = g.groupby("month").rpm.median(); ax[1].plot(m.index, m, marker="o", label=eq)
ax[1].set(title="median rpm by month and equipment", xticks=range(1, 11), xticklabels=MONTHS[:10]); ax[1].legend()
db = tr.groupby("dist_band", observed=True).rpm.median(); ax[2].bar(range(len(db)), db.values, color="#2b6f7d")
ax[2].set(title="median rpm by distance band", xticks=range(len(db)), xticklabels=[str(i) for i in db.index]); ax[2].tick_params(axis="x", rotation=30)
save(fig, "03_rpm_month_equipment_distance.png")''')

md("## 4. `quote_signal` leakage analysis\n"
   "If quote_signal were a genuine pre-booking quote it would relate to rpm the same way in every month. Instead, in some months it "
   "is almost exactly posted_rate/distance, and in others it is unrelated or negatively related.")
code('''tr["qs_match"] = (tr.quote_signal - tr.rpm).abs() < 0.1
rows = []
for m, g in tr.groupby("month"):
    mt = g[g.qs_match]
    rows.append({"month": MONTHS[m-1], "n": len(g), "share |qs-rpm|<0.1": round(g.qs_match.mean(), 3),
                 "corr(qs, rpm) all rows": round(g.quote_signal.corr(g.rpm), 3),
                 "corr on matching rows": round(mt.quote_signal.corr(mt.rpm), 3) if len(mt) > 10 else np.nan})
qs_tab = pd.DataFrame(rows); print(qs_tab.to_string(index=False))
leaky = [1, 2, 3, 6, 9]; nonleaky = [4, 5, 7, 10]
for name, ms in [("leaky months", leaky), ("other months (Apr,May,Jul,Oct)", nonleaky), ("Aug", [8])]:
    g = tr[tr.month.isin(ms)]; print(f"{name}: share match {g.qs_match.mean():.3f}, corr(qs,rpm) {g.quote_signal.corr(g.rpm):.3f}")
mt = tr[tr.month.isin(leaky) & tr.qs_match]; print("corr on matching rows of leaky months:", round(mt.quote_signal.corr(mt.rpm), 3))
print("validation quote_signal quantiles", va.quote_signal.quantile([.01, .5, .99]).round(3).to_dict(), "(no target available to check Nov/Dec)")
fig, axs = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
for m, a in zip(range(1, 11), axs.ravel()):
    g = tr[tr.month == m].sample(1500, random_state=m)
    a.scatter(g.rpm, g.quote_signal, s=3, alpha=.35, color="#b23a48" if m in leaky else "#2b6f7d")
    a.plot([1, 4], [1, 4], color="k", lw=.7, ls="--")
    a.set(title=f"{MONTHS[m-1]}  corr={g.quote_signal.corr(g.rpm):.2f}", xlim=(1, 4), ylim=(1, 4))
fig.supxlabel("actual rate per mile (posted_rate / distance)"); fig.supylabel("quote_signal")
fig.suptitle("quote_signal vs actual rpm by month: equals the target in Jan/Feb/Mar/Jun/Sep, anti-correlated in Apr/May/Jul/Oct")
save(fig, "04_quote_signal_leakage.png")''')

md("### 4b. The 'negative' months are a mirrored copy of the target\nOn rows with plausible rpm (1.2-4), check a linear fit qs = a + b*rpm per month.")
code('''cl = tr[tr.rpm.between(1.2, 4)]
rows = []
for m, g in cl.groupby("month"):
    b, a = np.polyfit(g.rpm, g.quote_signal, 1); r = g.quote_signal.corr(g.rpm)
    resid = g.quote_signal - (a + b * g.rpm)
    rows.append({"month": MONTHS[m-1], "corr (1.2<=rpm<=4)": round(r, 3), "slope": round(b, 3), "intercept": round(a, 3), "resid sd": round(resid.std(), 4)})
print(pd.DataFrame(rows).to_string(index=False))
print("in mirrored months, qs + rpm: mean", round((cl[cl.month.isin([4,5,7,10])].quote_signal + cl[cl.month.isin([4,5,7,10])].rpm).mean(), 3),
      "sd", round((cl[cl.month.isin([4,5,7,10])].quote_signal + cl[cl.month.isin([4,5,7,10])].rpm).std(), 3))''')
md("## 5. `market_index`")
code('''print("NaN:", tr.market_index.isna().sum(), "| by month:", tr.groupby("month").market_index.apply(lambda s: s.isna().sum()).to_dict())
print("monthly mean:", tr.groupby("month").market_index.mean().round(3).to_dict())
print("mean within-day sd:", round(tr.groupby("date").market_index.std().mean(), 4))
daily = tr.groupby("date").agg(mi=("market_index", "mean"), rpm_med=("rpm", "median"))
print("corr(daily mean MI, daily median rpm) =", round(daily.mi.corr(daily.rpm_med), 3))
tr["rpm_resid"] = tr.rpm - tr.groupby(["lane", "equipment"]).rpm.transform("mean")
ok = tr.market_index.notna()
print("corr(residual rpm after lane+equipment means, MI) =", round(tr.loc[ok, "rpm_resid"].corr(tr.loc[ok, "market_index"]), 3))
# Robust version: same but on rows with 1.2 <= rpm <= 4
ok2 = ok & tr.rpm.between(1.2, 4)
print("  same on rows with 1.2<=rpm<=4:", round(tr.loc[ok2, "rpm_resid"].corr(tr.loc[ok2, "market_index"]), 3))''')
md("### Does the weekly cycle in market_index carry into rates?\n"
   "Daily MI = 7-day centred mean (trend) + deviation (weekly part). Correlate daily median rpm, and the daily median residual rpm, with each part.")
code('''daily["resid_med"] = tr.groupby("date").rpm_resid.median()
daily["mi_trend"] = daily.mi.rolling(7, center=True).mean(); daily["mi_week"] = daily.mi - daily.mi_trend
d = daily.dropna()
print("MI by dow (train):", tr.groupby("dow").market_index.mean().round(3).to_dict())
print("median rpm by dow (train):", tr.groupby("dow").rpm.median().round(3).to_dict())
print("median residual rpm by dow:", tr.groupby("dow").rpm_resid.median().round(4).to_dict())
for y in ["rpm_med", "resid_med"]:
    print(f"{y}: corr with MI trend {d[y].corr(d.mi_trend):.3f} | with MI weekly deviation {d[y].corr(d.mi_week):.3f}")
# Row-level: within a calendar week, does higher MI mean higher residual rpm?
tr["week"] = tr.date.dt.isocalendar().week.astype(int)
w = tr[ok2].copy(); w["mi_dev"] = w.market_index - w.groupby("week").market_index.transform("mean"); w["res_dev"] = w.rpm_resid - w.groupby("week").rpm_resid.transform("mean")
print("row-level corr of within-week MI deviation vs within-week residual rpm deviation:", round(w.mi_dev.corr(w.res_dev), 3))
w["mi_dd"] = w.market_index - w.groupby("date").market_index.transform("mean"); w["res_dd"] = w.rpm_resid - w.groupby("date").rpm_resid.transform("mean")
print("row-level corr of within-DAY MI deviation vs within-day residual rpm:", round(w.mi_dd.corr(w.res_dd), 3))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
ax[0].plot(daily.index, daily.mi, lw=.8, color="#888", label="daily mean MI"); ax[0].plot(daily.index, daily.mi_trend, color="#2b6f7d", lw=2, label="7-day mean")
a2 = ax[0].twinx(); a2.plot(daily.index, daily.rpm_med.rolling(7, center=True).mean(), color="#b23a48", lw=2, label="7-day median rpm"); a2.set_ylabel("rpm", color="#b23a48")
ax[0].set(title="market_index vs rpm over time (train)"); ax[0].legend(loc="upper left", fontsize=8); ax[0].tick_params(axis="x", rotation=30)
ax[1].scatter(daily.mi, daily.rpm_med, s=8, color="#2b6f7d"); ax[1].set(title=f"daily: corr={daily.mi.corr(daily.rpm_med):.2f}", xlabel="daily mean MI", ylabel="daily median rpm")
vd = va.groupby("date").market_index.mean()
ax[2].plot(daily.index, daily.mi, lw=.8, color="#2b6f7d", label="train"); ax[2].plot(vd.index, vd, lw=.8, color="#e09f3e", label="validation (Nov-Dec)")
ax[2].set(title="daily mean market_index: train vs validation inputs"); ax[2].legend(); ax[2].tick_params(axis="x", rotation=30)
save(fig, "05_market_index.png")
print("validation MI monthly mean:", va.groupby(va.date.dt.month).market_index.mean().round(3).to_dict(), "| NaN", va.market_index.isna().sum())''')

md("## 6. Weight anomalies")
code('''w = raw.weight
print("NaN", w.isna().sum(), "| negative", (w < 0).sum(), "| ==47500", (w == 47500).sum(), "| ==-47500", (w == -47500).sum(),
      "| ==5000", (w == 5000).sum(), "| ==-5000", (w == -5000).sum())
print("mean |negative|", round(w[w < 0].abs().mean(), 1), "| mean positive", round(w[w > 0].mean(), 1),
      "| median |negative|", w[w < 0].abs().median(), "| median positive", w[w > 0].median())
print("max", w.max(), "| min positive", w[w > 0].min())
print("corr(weight raw, rate)", round(raw.weight.corr(raw.posted_rate), 3), "| corr(clean weight, rate)", round(tr.weight.corr(tr.posted_rate), 3),
      "| corr(clean weight, rpm)", round(tr.weight.corr(tr.rpm), 3))
print("median rpm capped vs not:", tr.groupby("weight_capped").rpm.median().round(3).to_dict())
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].hist(w.dropna(), bins=200, color="#2b6f7d"); ax[0].set(title="raw weight: negatives, spike at 47,500 cap", xlabel="lb")
ax[1].hist(w[w > 0], bins=80, alpha=.6, density=True, label="positive"); ax[1].hist(w[w < 0].abs(), bins=40, alpha=.6, density=True, label="|negative|")
ax[1].set(title="|negative| weights match the positive distribution"); ax[1].legend()
save(fig, "06_weight_anomalies.png")''')

md("## 7. Target outliers (implausible rate per mile)")
code('''o = (tr.rpm > 4) | (tr.rpm < 1.2)
print(f"rows with rpm>4 or <1.2: {o.sum()} ({o.mean():.2%}) | >4: {(tr.rpm > 4).sum()} | <1.2: {(tr.rpm < 1.2).sum()} | max {tr.rpm.max():.2f} min {tr.rpm.min():.2f}")
print("outlier share by month:", tr.groupby("month").apply(lambda g: ((g.rpm > 4) | (g.rpm < 1.2)).mean(), include_groups=False).round(4).to_dict())
print("outlier share by equipment:", o.groupby(tr.equipment).mean().round(4).to_dict())
print("outlier share by distance band:", o.groupby(tr.dist_band, observed=True).mean().round(4).to_dict())
# Ratio to own lane+equipment median: are they isolated spikes?
med = tr.groupby(["lane", "equipment"]).rpm.transform("median"); ratio = tr.rpm / med
print("ratio to lane+equipment median rpm, outliers: quantiles", ratio[o].quantile([.05, .25, .5, .75, .95]).round(2).to_dict())
print("share of total squared error of a lane-median predictor caused by outliers:",
      round((((tr.posted_rate - med * tr.distance) ** 2)[o].sum() / ((tr.posted_rate - med * tr.distance) ** 2).sum()), 3))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].scatter(tr.distance[~o], tr.rpm[~o], s=1, alpha=.15, color="#2b6f7d", label="normal"); ax[0].scatter(tr.distance[o], tr.rpm[o], s=4, color="#b23a48", label="rpm>4 or <1.2")
ax[0].set(yscale="log", title="outliers across distance", xlabel="miles", ylabel="rpm (log)"); ax[0].legend(markerscale=4)
ax[1].hist(np.log(ratio), bins=200, color="#2b6f7d"); ax[1].set(title="log(rpm / lane+equipment median rpm)", yscale="log")
save(fig, "07_outliers.png")''')

md("### 7b. Relative outlier definition\n"
   "rpm>4 also catches legitimately expensive short hauls. A load whose rate is <0.5x or >2x its own lane+equipment median is a cleaner definition of noise.")
code('''rel = (ratio < 0.5) | (ratio > 2)
print(f"relative outliers (<0.5x or >2x lane+equipment median): {rel.sum()} ({rel.mean():.2%}) | low {(ratio < 0.5).sum()} high {(ratio > 2).sum()}")
print("overlap with absolute rule:", (rel & o).sum(), "| absolute-rule rows within 0.8-1.25x of lane median:", (o & ratio.between(0.8, 1.25)).sum(),
      "| their median distance", tr.distance[o & ratio.between(0.8, 1.25)].median())
print("relative-outlier share by month:", rel.groupby(tr.month).mean().round(4).to_dict())
print("multiplier quantiles of relative outliers:", ratio[rel].quantile([.05, .25, .5, .75, .95]).round(2).to_dict())
lm = tr.groupby(["lane", "equipment"]).posted_rate.transform("size")
print("share of rows in lane+equipment groups with >=3 loads:", round((lm >= 3).mean(), 3))
# market_index vs residual rpm, excluding relative outliers
okc = tr.market_index.notna() & ~rel
print("corr(residual rpm, MI) excluding relative outliers:", round(tr.loc[okc, "rpm_resid"].corr(tr.loc[okc, "market_index"]), 3))
res_log = np.log(tr.rpm) - np.log(tr.rpm).groupby([tr.lane, tr.equipment]).transform("mean")
print("corr(residual log rpm, MI) excluding relative outliers:", round(res_log[okc].corr(tr.market_index[okc]), 3))''')
md("## 8. Coordinates and distance")
code('''def hav(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d)); h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))
tr["hav"] = hav(tr.pickup_lat, tr.pickup_lon, tr.delivery_lat, tr.delivery_lon); r = tr.distance / tr.hav
print("distance / haversine: median", round(r.median(), 3), "| rows ratio>1.5:", (r > 1.5).sum(), "| of those, distance<300:", ((r > 1.5) & (tr.distance < 300)).sum())
print("corr(distance, haversine)", round(tr.distance.corr(tr.hav), 4))
cv = tr.groupby("lane").distance.agg(lambda s: s.std() / s.mean()); print("within-lane distance coefficient of variation: median", round(cv.median(), 4))
cs = pd.concat([raw[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1), raw[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)])
print("coordinates constant per city:", (cs.groupby("c")[["lat", "lon"]].nunique() == 1).all().all())
print(cs.drop_duplicates("c").set_index("c").loc[["Philadelphia", "Baltimore", "Richmond", "Lexington", "Fort Wayne"]])''')

md("## 9. December chart lane sanity check: Lexington → Fort Wayne")
code('''lf = tr[(tr.pickup == "Lexington") & (tr.delivery == "Fort Wayne")]
print("rows", len(lf)); print(lf.groupby("equipment").agg(n=("posted_rate", "size"), min=("posted_rate", "min"), median=("posted_rate", "median"), max=("posted_rate", "max"), rpm_med=("rpm", "median")).round(2))
dv = lf[lf.equipment == "Dry Van"].sort_values("date"); print(dv[["date", "distance", "weight", "market_index", "posted_rate", "rpm"]].round(3).to_string(index=False))
rv = tr[(tr.pickup == "Fort Wayne") & (tr.delivery == "Lexington")]; print("reverse lane rows", len(rv))''')

md("## 10. Validation set vs train")
code('''tc = set(tr.pickup) | set(tr.delivery); new = sorted((set(va.pickup) | set(va.delivery)) - tc)
touch = va.pickup.isin(new) | va.delivery.isin(new)
print("validation dates", va.date.min().date(), "->", va.date.max().date(), "| new cities:", new, "| rows touching:", touch.sum(), f"({touch.mean():.1%})")
print("unseen lanes between known cities:", ((~va.lane.isin(set(tr.lane))) & ~touch).sum())
for c in ["distance", "weight", "market_index"]:
    print(c, "train", tr[c].quantile([.05, .5, .95]).round(3).tolist(), "| val", va[c].quantile([.05, .5, .95]).round(3).tolist())
print("val weight: negative", va.weight_was_negative.sum(), "capped", va.weight_capped.sum(), "floored", va.weight_floored.sum(), "missing", va.weight_missing.sum())''')

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
(Path(__file__).resolve().parents[1] / "notebooks/01_eda.ipynb").write_text(nbf.writes(nb))
print("written")
