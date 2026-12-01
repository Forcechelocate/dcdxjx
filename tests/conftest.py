# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.data import returns_from_prices


@pytest.fixture
def frame():
    dates = pd.bdate_range("2019-01-01", "2020-02-28")
    rng = np.random.default_rng(104)
    prices = 100 * np.exp(rng.normal(0, 0.01, len(dates)).cumsum())
    return returns_from_prices(pd.Series(prices, index=dates))
