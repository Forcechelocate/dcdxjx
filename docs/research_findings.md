# Research findings

## Objective and sample

Can lagged-return regressions forecast next-session equity-index variance more accurately than an estimated GARCH filter or two predetermined historical filters? The test spans January 2020 through December 2025, after seven calendar years for initial estimation and two for model selection. Forecasts are evaluated against squared percentage log returns. Independent calendars contribute 1,508 S&P 500 and 1,486 NIFTY 50 sessions, for 2,994 market-days and 14,970 one-day model forecasts.

## Overall results

### S&P 500 · 1,508 sessions

| Model | QLIKE | MAE | RMSE |
|---|---:|---:|---:|
| GARCH | **1.0655** | **1.7500** | **5.9971** |
| Ridge | 1.0778 | 1.7769 | 6.1487 |
| EWMA | 1.1130 | 1.9203 | 6.4920 |
| Historical | 1.1549 | 1.9229 | 6.6857 |
| Gradient Boosting | 1.2142 | 1.9276 | 6.9554 |

### NIFTY 50 · 1,486 sessions

| Model | QLIKE | MAE | RMSE |
|---|---:|---:|---:|
| GARCH | **0.8213** | **1.4180** | **6.1341** |
| EWMA | 0.8357 | 1.4666 | 6.1655 |
| Historical | 0.8580 | 1.4991 | 6.2941 |
| Ridge | 0.8913 | 1.4603 | 6.2597 |
| Gradient Boosting | 1.0438 | 1.5832 | 6.5445 |


GARCH minimizes each reported loss for both markets. The S&P 500 QLIKE gap between Ridge and GARCH is about 0.0123 per session. For NIFTY 50 the QLIKE runner-up is EWMA, about 0.0144 above GARCH. The NIFTY ranking depends on the loss function. Ridge's MAE is lower than EWMA's, although its QLIKE and RMSE are higher.

## Regime results

| Model | NIFTY 50 Stable | NIFTY 50 Turbulent | S&P 500 Stable | S&P 500 Turbulent |
|---|---:|---:|---:|---:|
| EWMA | 0.5345 | 1.7677 | 0.5447 | 1.8610 |
| GARCH | **0.5243** | **1.7399** | 0.4945 | **1.8173** |
| Gradient Boosting | 0.6045 | 2.4028 | 0.4878 | 2.1704 |
| Historical | 0.5644 | 1.7662 | 0.6165 | 1.8637 |
| Ridge | 0.5880 | 1.8293 | **0.4711** | 1.8765 |

The pre-test turbulent thresholds are approximately 0.9142 squared percentage points in the S&P 500 and 1.1711 in NIFTY 50. The US stable subset has 857 observations, compared with 651 turbulent observations. In India the counts are 1,123 and 363. GARCH has the lowest turbulent QLIKE for both markets. In the US stable subset Ridge and boosting both improve on GARCH's QLIKE. Historical variance leads stable MAE in both markets. A model ranking thus depends on the market, regime and loss. [All regime-specific scores](../results/regime_performance.csv)

## Interpretation

An estimated shock response and a persistent variance state give GARCH a parsimonious way to accommodate volatility clustering. Ridge can average information across correlated windows, and strong shrinkage can stabilize those estimates. The selected boosting specification uses shallow trees and large leaves. Its higher turbulent QLIKE is consistent with difficulty adapting to abrupt changes. The experiment does not isolate the causal contribution of persistence, functional form, tuning limits or proxy noise.

## Reproduction and audit

The original notebook at the repository root retains its saved outputs. Its duplicated persistence calculation, exploratory constant-mean GARCH fit, preliminary untuned ML fits and full-sample descriptive heatmap are distinct from the final backtest. The curated notebook uses training-only diagnostics, the selected ML specifications and the original zero-mean final GARCH. Fixed fits score the 2018–2019 holdout. Monthly refits start in 2020. The lag shifts, forecast-before-update GARCH recursion, 0.01 variance floor, ML search spaces and per-market regime cutoff were preserved.

The numerical exports come from fresh forecasts. Both validation searches selected the original settings, and all 30 overall plus 60 regime metric values reproduce the original display to four decimal places. Direct package versions are pinned in [requirements.txt](../requirements.txt). Verification on Windows with CPython 3.14.2 included a fresh-kernel notebook execution, the standalone six-year experiment, 18 passing synthetic-data tests, and a package dependency check. All 72 monthly cutoffs per market preceded their target dates. Recomputing the losses from the exported daily panels recovered the result tables. A second download in the project environment produced identical source CSV bytes. The original notebook was checked against its pre-refactor SHA-256.

Source snapshot checksums below identify the local CSV byte streams used on Windows. File formatting can differ across platforms.

| Ticker | Closes | SHA-256 |
|---|---:|---|
| ^GSPC | 3,772 | 8465dd9808bfd522762db5af1d296100e1a2fcfd073429fb5f8785ead4919b20 |
| ^NSEI | 3,679 | 23bdefd6cdf02db195181ee5141f9ba69317868d79905eb5869616711a991d52 |

## Limitations and next experiments

Squared returns introduce measurement noise, while daily sampling conceals intraday dynamics. These two indices share only one forecast horizon. GARCH assumes Gaussian innovations, the benchmarks fix their memory parameters, and the ML models use seven predictors and a small grid. Selected grid endpoints motivate broader search using validation data. The data provider can revise past observations. No forecast comparison significance test was performed.

Student-t, EGARCH and GJR-GARCH specifications would test whether tail behavior or asymmetric responses affect the ranking. Intraday realized variance could support HAR-RV comparisons at several horizons. Hybrid models could add an econometric variance estimate to the supervised feature set. A dependence-aware paired loss comparison, with attention to estimation windows and multiple comparisons, would quantify uncertainty around the observed rankings.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
