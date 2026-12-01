# GitHub publication

Proposed repository name is `financial-volatility-forecasting`.

**Description**

Comparative quantitative research on financial volatility forecasting using GARCH, EWMA, historical volatility, Ridge regression and Gradient Boosting. Evaluated on 15 years of S&P 500 and NIFTY 50 data through expanding-window walk-forward validation and market-regime analysis.

**Topics**

quantitative-finance, financial-econometrics, financial-mathematics, volatility-forecasting, garch, machine-learning, time-series, ridge-regression, gradient-boosting, python, walk-forward-validation, statistical-modeling

## Publish after approval

The prepared repository uses the local `main` branch. Source-code licensing is pending. An MIT License for the original source code is recommended, with any notice confirmed by the author. Third-party market data has separate terms.

If the GitHub CLI is missing on Windows, install it and open a new PowerShell session.

~~~powershell
winget install --id GitHub.cli -e
~~~

After approving public release, run these commands from the repository root while authenticated as HelloSamved. The create command creates the public repository, adds its origin and pushes the committed history.

~~~powershell
gh auth login
git status --short --branch
gh repo create HelloSamved/financial-volatility-forecasting --public --source=. --remote=origin --push --description "Comparative quantitative research on financial volatility forecasting using GARCH, EWMA, historical volatility, Ridge regression and Gradient Boosting. Evaluated on 15 years of S&P 500 and NIFTY 50 data through expanding-window walk-forward validation and market-regime analysis."
gh repo edit HelloSamved/financial-volatility-forecasting --add-topic "quantitative-finance,financial-econometrics,financial-mathematics,volatility-forecasting,garch,machine-learning,time-series,ridge-regression,gradient-boosting,python,walk-forward-validation,statistical-modeling"
~~~


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
