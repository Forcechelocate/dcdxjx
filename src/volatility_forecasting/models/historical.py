"""Equal-weight historical variance."""

import pandas as pd

from ..config import WINDOW


def historical_variance(squared: pd.Series, window: int = WINDOW) -> pd.Series:
    """Average the window ending on the previous observed trading day."""
    return squared.rolling(window).mean().shift(1)
