# Forecast construction and evaluation

## Information set and units

Let $P_t$ denote the unadjusted daily closing level on session $t$ of one index. The decimal log return is $r_t=\log(P_t/P_{t-1})$. All estimation uses $R_t=100r_t$, measured in percentage points. The latent target is $h_t=\operatorname{Var}(R_t\mid\mathcal F_{t-1})$, where $\mathcal F_{t-1}$ contains information available through the previous close. Under the zero conditional mean approximation, $E[R_t^2\mid\mathcal F_{t-1}]=h_t$. A single observation $y_t=R_t^2$ is a noisy variance proxy. Forecast files report squared percentage points. A daily volatility curve shows $\sqrt{\hat h_t}$ in percent.

Yahoo Finance supplies daily Close through yfinance with automatic adjustment disabled. The start date is inclusive and 2026-01-01 is exclusive. Each ticker retains its own trading dates. The loader rejects empty series, duplicate or unordered dates, and invalid closes. The first close supplies the denominator for the first return. A gap between available dates yields a return between the two observed closes. The analysis has no independent exchange-calendar reconciliation. Local CSV caches preserve observations between runs and remain outside version control.

## Equal and exponential weighting

$$
\hat h_t^{H}=\frac1{20}\sum_{i=1}^{20}R_{t-i}^2,\qquad
\hat h_t^{E}=0.94\hat h_{t-1}^{E}+0.06R_{t-1}^2.
$$

Historical variance assigns each recent shock weight 0.05, which drops to zero after 20 updates. EWMA seeds its second forecast with the first squared return. Subsequent shock weights decay geometrically. A rolling or exponentially weighted estimate ending on day $t$ is shifted one session to label the forecast for $t+1$.

## ARCH and GARCH

Write $R_t=\epsilon_t=\sqrt{h_t}z_t$ with independent standard Gaussian $z_t$. ARCH(1) uses $h_t=\omega+\alpha\epsilon_{t-1}^2$. GARCH(1,1) adds one lag of the conditional variance,

$$
h_t=\omega+\alpha\epsilon_{t-1}^2+\beta h_{t-1}.
$$

With $\omega>0$ and $\alpha,\beta\ge0$, the recursion preserves positivity. The conditional density of an observation is $(2\pi h_t)^{-1/2}\exp[-R_t^2/(2h_t)]$. Multiplying these densities and taking logs gives

$$
\ell(\omega,\alpha,\beta)=-\tfrac12\sum_t[\log(2\pi)+\log h_t+R_t^2/h_t].
$$

The arch package initializes the variance with its training-sample backcast and numerically maximizes this objective subject to its parameter bounds and constraints. Each fit uses percentage returns, zero mean, normal innovations and no automatic rescaling. A failed convergence check stops the run. ARCH is included as a training diagnostic.

Taking expectations in the GARCH recursion gives $\bar h=\omega+(\alpha+\beta)\bar h$. A finite stationary second moment requires $p=\alpha+\beta<1$ under the stated assumptions, yielding $\bar h=\omega/(1-p)$. Following an isolated shock, the expected excess conditional variance after $k$ further updates is $p^k$ times its initial excess. For $0<p<1$ the half-life is $\log(0.5)/\log p$ trading sessions. This describes expected shock decay with fixed parameters. Monthly refitting can change the estimated persistence.

## Supervised forecasts

The seven inputs for target day $t$ are $R_{t-1}$, the preceding three squared returns, and the mean squared returns over 5, 20 and 60 sessions ending at $t-1$. The first 60 return rows supply warmup history. Target-day returns enter only the outcome column.

For centered responses and centered, standardized predictors, Ridge minimizes

$$
\lVert y-Xw\rVert_2^2+\gamma\lVert w\rVert_2^2.
$$

Setting the gradient to zero gives $(X^\top X+\gamma I)w=X^\top y$ and hence $w=(X^\top X+\gamma I)^{-1}X^\top y$. Correlated lag and rolling predictors can make eigenvalues of $X^\top X$ small. Regularization shifts each eigenvalue by $\gamma$, shrinking unstable coefficient estimates. Standardization makes the penalty comparable across predictors. Each fit learns the scaler from the same training rows as the coefficients. The intercept is unpenalized.

Boosting starts at the training mean. For half squared-error loss the negative gradient on observation $i$ is $y_i-F_{m-1}(x_i)$. A regression tree partitions the predictor space and fits these residuals, yielding

$$
F_m(x)=F_{m-1}(x)+\eta f_m(x).
$$

Depth controls the complexity of each partition, minimum leaf size limits its sample support, and learning rate $\eta$ scales each correction. Adding trees can reduce training error while increasing sensitivity to noisy targets. The random seed is 42.

## Chronology and model selection

1. Fit each candidate on available feature rows from January 2011 through December 2017. Ridge penalties are 0.1, 1, 10, 100 and 1000. Boosting searches 50, 100 and 200 trees, depths 1 and 2, and leaf sizes 20 and 40, with learning rate 0.03.
2. Score each candidate on January 2018 through December 2019. Keep the minimum validation QLIKE separately for each market and family, taking the first evaluated candidate on a tie. These fits stay fixed throughout the validation holdout.
3. At the first observed session of each test month from January 2020 through December 2025, refit Ridge, its scaler, boosting and GARCH on all eligible prior observations. Keep the validation-selected settings fixed. GARCH uses all prior returns, including the ML warmup period.
4. Take the first GARCH forecast directly from the fitted filter. Within the month, record each forecast before updating the variance state with that session's realized return. ML parameters remain fixed and lagged inputs update each day. Historical and EWMA filters continue across calendar boundaries.
5. Apply the original 0.01 squared-percentage-point lower bound to supervised validation forecasts and to all five test forecasts before scoring. This bounds the penalty for near-zero predictions. It corresponds to daily volatility of 0.1%. Each market's models must cover the same target dates.

## Losses and regimes

For $n$ common target dates, define $e_t=y_t-\hat h_t$. Lower scores indicate better sample performance.

$$
\operatorname{QLIKE}=\frac1n\sum_t\left[\log\hat h_t+\frac{y_t}{\hat h_t}\right],\qquad
\operatorname{MAE}=\frac1n\sum_t|e_t|,\qquad
\operatorname{RMSE}=\sqrt{\frac1n\sum_t e_t^2}.
$$

The implemented QLIKE remains finite at $y_t=0$ for strictly positive forecasts. It depends on the variance units by an additive log-scale constant when target and forecast are scaled together. MAE and RMSE share the target's units. RMSE gives large errors greater weight.

For each market, estimate the 75th percentile of available lagged 20-day historical variance through December 2019, before flooring. A test observation at or above this cutoff is turbulent. All other test observations are stable. These labels describe recent market conditions known before the target return. Regime scores use only target dates with the corresponding label.

The cumulative comparison sums each model's daily QLIKE minus GARCH's daily QLIKE in chronological order. Positive values indicate greater cumulative loss than GARCH. A falling curve indicates a relative improvement over that interval even when its level remains positive.

See the [executable notebook](../notebooks/volatility_forecasting.ipynb) for training diagnostics and the [result tables](../results/) for the experiment outputs.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
