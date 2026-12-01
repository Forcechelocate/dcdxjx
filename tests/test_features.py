# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.data import returns_from_prices
from volatility_forecasting.features import create_features


def test_log_returns_preserve_observed_calendar():
    dates = pd.to_datetime(["2018-01-02", "2018-01-04", "2018-01-05"])
    frame = returns_from_prices(pd.Series([100.0, 110.0, 99.0], index=dates))
    expected = np.log([1.1, 0.9])
    assert frame.index.equals(dates[1:])
    np.testing.assert_allclose(frame.Log_Return, expected)
    np.testing.assert_allclose(frame.Squared_Return, (100 * expected) ** 2)


@pytest.mark.parametrize(
    "values,offsets",
    [
        ([1, np.nan], [0, 1]),
        ([0, 1], [0, 1]),
        ([1, 1], [0, 0]),
        ([1, 1], [1, 0]),
        ([], []),
        ([1, np.inf], [0, 1]),
    ],
)
def test_reject_invalid_closes(values, offsets):
    dates = pd.Timestamp("2017-01-01") + pd.to_timedelta(offsets, unit="D")
    with pytest.raises(ValueError):
        returns_from_prices(pd.Series(values, index=dates))


def test_feature_values_before_target(frame):
    features = create_features(frame)
    i = 80
    past = frame.iloc[:i]
    expected = [
        past.Return_Pct.iloc[-1],
        *past.Squared_Return.iloc[-3:][::-1],
        *(past.Squared_Return.tail(n).mean() for n in (5, 20, 60)),
    ]
    row = features.loc[frame.index[i]]
    np.testing.assert_allclose(row.drop("Target"), expected)
    assert row.Target == frame.Squared_Return.iloc[i]
