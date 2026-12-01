"""RiskMetrics-style exponential variance filter."""

import pandas as pd

from ..config import DECAY


def ewma_variance(squared: pd.Series, decay: float = DECAY) -> pd.Series:
    """Seed the second forecast with the first observed squared return."""
    return squared.ewm(alpha=1 - decay, adjust=False).mean().shift(1)
