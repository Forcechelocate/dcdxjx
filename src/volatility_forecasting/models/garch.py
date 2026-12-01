# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Zero-mean Gaussian ARCH-family filters in percent-return units."""

import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModelResult


def fit_garch(returns: pd.Series, arch_only: bool = False) -> ARCHModelResult:
    """Estimate training parameters by constrained numerical likelihood."""
    fit = arch_model(
        returns,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=int(not arch_only),
        dist="normal",
        rescale=False,
    ).fit(disp="off")
    if fit.convergence_flag:
        raise RuntimeError(f"Variance fit failed through {returns.index[-1]}")
    return fit


def filter_block(fit: ARCHModelResult, returns: pd.Series) -> pd.Series:
    """Issue each forecast before incorporating that day's observation."""
    omega, alpha, beta = fit.params[["omega", "alpha[1]", "beta[1]"]]
    variance = float(fit.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
    forecasts = []
    for observation in returns:
        forecasts.append(variance)
        variance = omega + alpha * observation**2 + beta * variance
    return pd.Series(forecasts, index=returns.index)
