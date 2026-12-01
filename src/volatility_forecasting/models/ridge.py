# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Standardized L2-penalized linear regression."""

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def ridge_model(alpha: float) -> Pipeline:
    """Fit scaling statistics anew within each training window."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
