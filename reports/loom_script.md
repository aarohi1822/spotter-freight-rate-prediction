# Loom script (2–3 min, camera on, about 350 words)

**0:00–0:20 | Problem.**
*Screen: README top.*
"Hi, I'm Aarohi. The task is to predict freight rates for 12,000 loads in November and December, using labelled loads from January to October. So it's a one-to-two-month forward forecast, and that framing drove every decision."

**0:20–0:55 | Key findings.**
*Screen: reports/figures/04_quote_signal_leakage.png, then 05_market_index.png.*
"The biggest finding is that `quote_signal` is the target in disguise. In five months it equals the rate per mile, and in four months it's a mirrored copy of it. Since I can't know which regime November and December are in, I dropped it.
Second, `market_index` tracks rates in-sample, but the relationship drifts over time. It made every out-of-sample test worse, so it isn't used.
Third, eight cities in the validation set never appear in training, about 12% of rows."

**0:55–1:20 | Data quality.**
*Screen: figures 06_weight_anomalies.png and 07_outliers.png.*
"Negative weights are sign flips, so I take the absolute value. Values at the 47,500 cap and the 5,000 floor are flagged, and missing weights get the training median.
About 1.3% of rates are extreme noise, at 0.2 to 4.6 times their lane's normal rate. I keep them in every test fold, but the model trains in two passes and drops them the second time."

**1:20–1:50 | Validation and split.**
*Screen: reports/figures/08_validation_scheme.png.*
"All my validation is time-based: rolling one-month folds, two-month-ahead folds shaped like the real task, and a simulation where eight cities are removed from training. Random K-fold is misleading here. A model built on the leak scores $106 under random CV but $237 under time-based CV."

**1:50–2:20 | Model choice.**
*Screen: README results table.*
"Gradient boosting lost to a simple Ridge on log rate. The data is close to multiplicative, and trees approximate the smooth distance curve with steps. A Ridge with trimmed outliers gets about $100 MAE and 4.4% MAPE. A boosted hybrid was only $2 better, so I kept the simpler model."

**2:20–2:40 | Code walkthrough.**
*Screen: src/features.py FeatureBuilder, src/validation.py rolling_folds, src/predict.py.*
"The feature builder is fitted on training folds only, the splits are tested so training always comes before test, and one command reproduces everything."

**2:40–3:00 | December chart and limitations.**
*Screen: scorer_results/candidate_december.png.*
"The December chart is flat at about $823, with a small weekly pattern. There's no November or December history, so I didn't invent any holiday effects. The main risk is the December market level. Thanks!"
