# Loom recording guide (about 2.5 minutes, camera on)

**Setup:** Loom → Screen + Camera. Open every file in the "Show" column ahead of time, as tabs in VS Code, in this order.
**Tip:** you don't have to read the script word for word. Glance at it and say it in your own words.

| # | Time | Say (about 330 words in total) | Show on screen |
|---|---|---|---|
| 1 | 0:00–0:15 | "Hi, I'm Aarohi. The task is to predict freight rates for 12,000 loads in November and December, using labelled loads from January to October. So it's a forward-looking forecast, and that shaped every decision." | `README.md`, the top 3 lines |
| 2 | 0:15–0:45 | "My biggest finding was that `quote_signal` is the answer in disguise. In five months it equals the rate per mile exactly, and in four months it's a mirror image of it. I can't know which pattern November and December follow, so I removed it." | `reports/figures/04_quote_signal_leakage.png`. Point to a red panel (Jan), then a blue one (Apr). |
| 3 | 0:45–1:00 | "`market_index` looks useful at first, but its link to prices drifts over time and it made every forward test worse, so I left it out. Also, 8 cities in the validation set never appear in training." | `reports/figures/05_market_index.png` |
| 4 | 1:00–1:20 | "On data quality: some weights were negative, which are clearly sign flips, so I took the absolute value. I flagged the weights stuck at the 47,500 cap. About 1.3% of prices are extreme noise. I keep them in testing but drop them in a second training pass." | `src/data.py`, lines 20–35 (`clean`, `w.abs()`, `weight_capped`), then `reports/figures/07_outliers.png` |
| 5 | 1:20–1:45 | "For validation, I only ever train on the past and test on the future: month-by-month folds, two-month-ahead folds, and a test where 8 cities are hidden from training. A random split would make a model look much better than it really is." | `reports/figures/08_validation_scheme.png`, then `src/validation.py` lines 17 (`rolling_folds`) and 35 (`unseen_city_folds`) |
| 6 | 1:45–2:10 | "I compared simple baselines, Ridge, LightGBM and CatBoost. Surprisingly, a simple Ridge model on log prices won, at about $100 average error, or 4.4%. Prices are close to multiplicative, which suits a linear model. A more complex hybrid was only $2 better, so I kept the simple one." | `README.md`, the Results table. Point to the bold row. |
| 7 | 2:10–2:30 | "In the code, the feature builder learns everything from training data only. The Ridge model refits after removing noisy rows. And tests check that no fold trains on the future." | `src/features.py` lines 26–39 (`FeatureBuilder.fit`), `src/models.py` lines 133–134 (trim step), `tests/test_outputs.py` line 39 |
| 8 | 2:30–2:45 | "Finally, the December chart is almost flat at about $823, with a small weekly pattern. There's no November or December history, so I didn't invent any holiday effects. Everything runs with one command. Thanks for watching!" | `scorer_results/candidate_december.png`, then `README.md`, "Reproduce" section |

## Checklist after recording
1. Check that the video is under 3:00 and that your camera bubble is visible.
2. Loom → Share → Copy link, set to "Anyone with the link can view".
3. Send the link back here, and it goes in place of `<LOOM_LINK_PLACEHOLDER>` in `README.md`.
