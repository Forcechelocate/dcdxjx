# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd

from volatility_forecasting.models.ewma import ewma_variance
from volatility_forecasting.models.garch import filter_block, fit_garch
from volatility_forecasting.models.historical import historical_variance


def test_benchmark_recursions():
    squared = pd.Series([1.0, 9.0, 4.0, 16.0])
    np.testing.assert_allclose(
        historical_variance(squared, 2), [np.nan, np.nan, 5.0, 6.5], equal_nan=True
    )
    expected = [np.nan, 1.0, 0.94 + 0.06 * 9]
    expected.append(0.94 * expected[-1] + 0.06 * 4)
    np.testing.assert_allclose(ewma_variance(squared), expected, equal_nan=True)
    pd.testing.assert_series_equal(
        ewma_variance(squared), squared.ewm(alpha=0.06, adjust=False).mean().shift()
    )


def test_garch_forecast_then_update(frame):
    fit = fit_garch(frame.Return_Pct.iloc[:-5])
    block = frame.Return_Pct.iloc[-5:]
    forecast = filter_block(fit, block)
    assert (forecast > 0).all()
    shock = block.copy()
    shock.iloc[2] += 10
    pd.testing.assert_series_equal(forecast.iloc[:3], filter_block(fit, shock).iloc[:3])
