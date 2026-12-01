# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Download unadjusted index closes independently on each market calendar."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import yfinance as yf

from .config import END_EXCLUSIVE, START


def returns_from_prices(close: pd.Series) -> pd.DataFrame:
    """Validate closes and compute close-to-close percentage log returns."""
    if not isinstance(close.index, pd.DatetimeIndex) or close.index.hasnans:
        raise ValueError("Expected dated closing prices")
    if not close.index.is_monotonic_increasing or not close.index.is_unique:
        raise ValueError("Closing dates must be sorted and unique")
    if len(close) < 2 or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("At least two finite, positive closes are required")
    frame = close.rename("Close").to_frame()
    frame["Log_Return"] = np.log(close / close.shift(1))
    frame["Return_Pct"] = 100 * frame["Log_Return"]
    frame["Squared_Return"] = frame["Return_Pct"] ** 2
    return frame.iloc[1:].copy()


def load_market(ticker: str, cache: Path) -> pd.DataFrame:
    """Cache source closes locally for repeat runs from the same snapshot."""
    path = cache / f"{ticker.lstrip('^')}_{START}_{END_EXCLUSIVE}.csv"
    if not path.exists():
        raw = yf.download(
            ticker,
            start=START,
            end=END_EXCLUSIVE,
            interval="1d",
            auto_adjust=False,
            multi_level_index=False,
            progress=False,
        )
        if raw.empty:
            raise RuntimeError(f"Yahoo Finance returned no prices for {ticker}")
        close = raw["Close"].rename_axis("Date")
        returns_from_prices(close)
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            close.to_csv(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    close = pd.read_csv(path, index_col="Date", parse_dates=["Date"])["Close"]
    return returns_from_prices(close)
