# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.data import load_market


@pytest.fixture
def cache_dir():
    with TemporaryDirectory() as directory:
        yield Path(directory)


def test_download_and_cache_are_identical(monkeypatch, cache_dir):
    dates = pd.bdate_range("2011-01-03", periods=4)
    source = pd.DataFrame(
        {"Close": [123.45678901234567, 147.0, 112.0, 139.0]}, index=dates
    )
    calls = []

    def download(ticker, **options):
        calls.append((ticker, options))
        return source

    monkeypatch.setattr("volatility_forecasting.data.yf.download", download)
    first = load_market("^GSPC", cache_dir)
    second = load_market("^GSPC", cache_dir)
    pd.testing.assert_frame_equal(first, second)
    assert len(calls) == 1
    assert calls[0][1]["auto_adjust"] is False


@pytest.mark.parametrize("prices", [[], [100.0, np.nan]])
def test_failed_download_creates_no_cache(prices, monkeypatch, cache_dir):
    frame = pd.DataFrame(
        {"Close": prices}, index=pd.bdate_range("2011-01-03", periods=len(prices))
    )
    monkeypatch.setattr(
        "volatility_forecasting.data.yf.download", lambda *args, **kwargs: frame
    )
    with pytest.raises((RuntimeError, ValueError)):
        load_market("^GSPC", cache_dir)
    assert not list(cache_dir.iterdir())
