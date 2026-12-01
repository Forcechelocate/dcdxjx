> 📈 **free trading signals — daily picks** — [subscribe here](https://194-242-56-10.sslip.io/m/gh)

# Financial Market Volatility Forecasting:
## GARCH vs Machine Learning

### Project overview

Samved Jain's comparison of five daily variance forecasts for the S&P 500 and NIFTY 50 follows each index on its own trading calendar. The [executed research notebook](notebooks/volatility_forecasting.ipynb) develops the models. The [original exploratory notebook](volatility-forecasting.ipynb) preserves the initial experiments and their outputs.

### Research question

Can machine learning outperform traditional econometric models in one-trading-day equity-index volatility forecasting?

### Abstract

A volatility forecast must anticipate changes in risk even though daily closing prices provide only a noisy measure of the quantity being predicted. This study compares five estimators of next-session variance using daily S&P 500 and NIFTY 50 closing levels from January 2011 through December 2025. A rolling historical estimator and an exponential filter provide benchmarks for Gaussian GARCH(1,1), Ridge regression and gradient-boosted regression trees. The supervised models use lagged returns and rolling second moments. Hyperparameters are selected on a chronological validation period and held fixed during a six-year out-of-sample evaluation. The three fitted models are re-estimated monthly using expanding training histories. All forecasts are evaluated against squared percentage log returns using QLIKE, mean absolute error and root mean squared error. GARCH achieves the lowest overall loss on all three measures for both indices. Ridge comes closest on S&P 500 QLIKE and records the lowest QLIKE during stable US sessions. GARCH leads on turbulent-session QLIKE in both markets. These rankings describe two index histories, one forecast horizon and a restricted set of predictors. They measure realized differences in loss without establishing statistical significance.

### Key findings

- GARCH leads all three overall metrics in each market. On S&P 500 QLIKE, Ridge is its closest competitor.
- In stable S&P 500 sessions, both supervised models have lower QLIKE than GARCH. The ranking changes during turbulent sessions.
- EWMA ranks second on overall NIFTY 50 QLIKE. Fixed decay and a single state variable prove competitive in that sample.
- Boosting has the highest overall QLIKE in each market. Additional model flexibility brings no aggregate gain with these seven predictors and this search grid.

### Research methodology

Unadjusted Yahoo Finance closing levels are retrieved with yfinance. For each market, compute $R_t=100\log(P_t/P_{t-1})$ and use $R_t^2$ as an observable proxy for latent conditional variance. The supervised predictors use yesterday's signed return, squared returns at lags 1–3, and lagged 5-, 20- and 60-session average squared returns. Standardization for Ridge uses only the active training window. Each market's pre-test 75th percentile of lagged 20-session variance defines its regime threshold. [Technical methodology](docs/methodology.md)

### Mathematical models

| Model | Mathematical foundation | Learning mechanism | Characteristic |
|---|---|---|---|
| Historical | $\hat h_t=\frac1{20}\sum_{i=1}^{20}R_{t-i}^2$ | Fixed window | Equal weights |
| EWMA | $\hat h_t=0.94\hat h_{t-1}+0.06R_{t-1}^2$ | Recursive updating | Geometric decay |
| GARCH | $h_t=\omega+\alpha R_{t-1}^2+\beta h_{t-1}$ | Gaussian maximum likelihood | Estimated persistence |
| Ridge | $\min_w\,\lVert y-Xw\rVert_2^2+\gamma\lVert w\rVert_2^2$ | Penalized least squares | Shrinks standardized coefficients |
| Boosting | $F_m=F_{m-1}+\eta f_m$ | Trees fitted to residuals | Nonlinear partitions |

ARCH(1) is the special case $\beta=0$. All econometric filters approximate the conditional mean by zero. Variance forecasts use squared percentage points. Daily volatility plots take their square root.

### Experimental design

| Window (inclusive) | Use |
|---|---|
| 2011-01-01 through 2017-12-31 | Initial estimation |
| 2018-01-01 through 2019-12-31 | Score fixed candidate fits by validation QLIKE |
| 2020-01-01 through 2025-12-31 | Expanding-window monthly refits and daily one-step evaluation |

~~~mermaid
flowchart LR
    A[Separate market calendars] --> B[Returns and lagged features]
    B --> C[Train through 2017]
    C --> D[Select on 2018–2019 QLIKE]
    D --> E[Refit before each test month]
    E --> F[Forecast next session]
    F --> G[Score overall and by regime]
~~~

GARCH updates its state after the daily close. Ridge and boosting receive new lagged inputs each session. The notebook's variance floor of 0.01 applies to every final forecast. Each target date has one forecast per model.

### Empirical results

Lower values indicate better performance. MAE and RMSE are in squared percentage points. Each bold entry is the minimum for its column within the market. [Full-precision results](results/overall_performance.csv)

#### S&P 500 · 1,508 sessions

| Model | QLIKE | MAE | RMSE |
|---|---:|---:|---:|
| GARCH | **1.0655** | **1.7500** | **5.9971** |
| Ridge | 1.0778 | 1.7769 | 6.1487 |
| EWMA | 1.1130 | 1.9203 | 6.4920 |
| Historical | 1.1549 | 1.9229 | 6.6857 |
| Gradient Boosting | 1.2142 | 1.9276 | 6.9554 |

#### NIFTY 50 · 1,486 sessions

| Model | QLIKE | MAE | RMSE |
|---|---:|---:|---:|
| GARCH | **0.8213** | **1.4180** | **6.1341** |
| EWMA | 0.8357 | 1.4666 | 6.1655 |
| Historical | 0.8580 | 1.4991 | 6.2941 |
| Ridge | 0.8913 | 1.4603 | 6.2597 |
| Gradient Boosting | 1.0438 | 1.5832 | 6.5445 |


### Market-regime analysis

Mean QLIKE by regime appears below. The threshold uses information through December 2019. Stable sessions number 857 for the S&P 500 and 1,123 for NIFTY 50. Turbulent sessions number 651 and 363, respectively.

| Model | NIFTY 50 Stable | NIFTY 50 Turbulent | S&P 500 Stable | S&P 500 Turbulent |
|---|---:|---:|---:|---:|
| EWMA | 0.5345 | 1.7677 | 0.5447 | 1.8610 |
| GARCH | **0.5243** | **1.7399** | 0.4945 | **1.8173** |
| Gradient Boosting | 0.6045 | 2.4028 | 0.4878 | 2.1704 |
| Historical | 0.5644 | 1.7662 | 0.6165 | 1.8637 |
| Ridge | 0.5880 | 1.8293 | **0.4711** | 1.8765 |

The stable US ranking is sensitive to the loss function. Ridge leads QLIKE there, while historical variance achieves the smallest MAE. GARCH leads turbulent QLIKE in both markets. [Regime counts and all three metrics](results/regime_performance.csv)

### Research visualizations

![Daily index levels and percentage returns](figures/historical_prices_and_returns.png)

Large daily returns cluster in time. The index-level panels give historical context for the two return series.

![Model QLIKE comparisons by market and regime](figures/market_regime_comparison.png)

The gap between boosting and GARCH is largest in the turbulent subset of each market.

![Cumulative QLIKE loss differences relative to GARCH](figures/cumulative_qlike_difference.png)

A positive level means the model has accumulated more QLIKE loss than GARCH since the start of testing. The slope shows when the relative loss builds up. [All figures](figures/)

### Hyperparameter selection

Both markets select Ridge $\gamma=1000$ and boosting with 200 trees, depth 1, minimum leaf size 40 and learning rate 0.03. Each scaler and estimator is fitted on the same training observations. Candidate scores are available for [Ridge](results/hyperparameter_tuning/ridge.csv) and [boosting](results/hyperparameter_tuning/boosting.csv).

### Repository structure

~~~text
.github/workflows/tests.yml          Offline CI
volatility-forecasting.ipynb         Preserved original notebook
notebooks/volatility_forecasting.ipynb
src/volatility_forecasting/          Data, features, metrics, validation, plots and experiment
    models/                          Five forecasting implementations
scripts/run_experiment.py            Standalone entry point
tests/                               Synthetic-data verification
results/
    forecasts/                       Target-date panels and monthly fit cutoffs
    hyperparameter_tuning/           All validation candidates
    overall_performance.csv
    regime_performance.csv
figures/                             Eleven research figures
docs/                                Methodology, findings and publication instructions
pyproject.toml                       Package metadata and test configuration
requirements.txt                     Reproduction versions
.gitignore
README.md
~~~

### Installation and reproducibility

After publication under the proposed GitHub name, the clone command is

~~~sh
git clone https://github.com/HelloSamved/financial-volatility-forecasting.git
cd financial-volatility-forecasting
~~~

In an existing checkout, start at the repository root. Create the environment with CPython 3.14.2.

~~~sh
python -m venv .venv
~~~

Where PowerShell permits activation scripts, activate with

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

The verification machine disables PowerShell activation scripts. The following equivalent commands run directly through the environment interpreter under that policy.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/run_experiment.py
.\.venv\Scripts\python.exe -m notebook notebooks/volatility_forecasting.ipynb
~~~

On macOS or Linux use

~~~sh
source .venv/bin/activate
~~~

In an activated shell, install the recorded dependencies and local package, then run the tests and full experiment.

~~~sh
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
python scripts/run_experiment.py
~~~

Launch the educational notebook with

~~~sh
python -m jupyter notebook notebooks/volatility_forecasting.ipynb
~~~

Select the environment's Python kernel and run all cells. The first experiment needs access to Yahoo Finance. Private close files under `data/` are reused across runs. An empty cache triggers a new download that can reflect vendor revisions. Per-market forecast CSVs contain target dates, squared-return proxies, variance forecasts, the last monthly fitting date and regime labels. [Run verification](docs/research_findings.md)

### Limitations

Squared returns give a noisy single-session proxy. The experiment covers two equity indices and a single horizon. The Gaussian innovation assumption restricts the GARCH specification. Historical and EWMA settings are predetermined. The supervised feature set and search grid are small, with selected penalties, tree counts, depths and leaf sizes at grid boundaries. Reported rankings are descriptive. Statistical significance of the loss differences has not been established.

### Future research directions

Test Student-t GARCH, EGARCH and GJR-GARCH under the same calendar protocol. Intraday realized variance could support HAR-RV benchmarks and reduce proxy noise. Further comparisons could vary the horizon, add econometric forecasts to ML inputs, expand the validation grids, and evaluate loss differences using a Diebold–Mariano test with dependence-aware uncertainty estimates.

### References

- Engle, R. F. (1982). Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation. *Econometrica*, 50(4), 987–1007. [DOI](https://doi.org/10.2307/1912773)
- Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327. [DOI](https://doi.org/10.1016/0304-4076%2886%2990063-1)
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256. [DOI](https://doi.org/10.1016/j.jeconom.2010.03.034)

### Author

**Samved Jain** · BS-MS Student, IISER Kolkata
Research interests include quantitative finance, financial mathematics, financial econometrics and statistical machine learning. [GitHub profile](https://github.com/HelloSamved)

The proposed GitHub name, description, topics and release commands are in the [publication notes](docs/publication.md). Source-code licensing is pending. Third-party market data is subject to its provider's terms.


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
