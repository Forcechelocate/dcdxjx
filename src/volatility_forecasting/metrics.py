"""Variance loss functions on common target dates."""

import numpy as np
import pandas as pd


def daily_qlike(observed: pd.Series, forecast: pd.Series) -> pd.Series:
    """Daily Gaussian quasi-likelihood loss, omitting additive constants."""
    if observed.empty or not observed.index.equals(forecast.index):
        raise ValueError("Expected matching nonempty target dates")
    if not (
        np.isfinite(observed).all()
        and np.isfinite(forecast).all()
        and (observed >= 0).all()
        and (forecast > 0).all()
    ):
        raise ValueError("Invalid target or variance forecast")
    return np.log(forecast) + observed / forecast


def evaluate(observed: pd.Series, forecast: pd.Series) -> dict[str, float]:
    """Compute sample means over the same forecast dates for each metric."""
    loss = daily_qlike(observed, forecast)
    error = observed - forecast
    return {
        "QLIKE": loss.mean(),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt(error.pow(2).mean()),
    }
