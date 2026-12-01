# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.metrics import evaluate


def test_losses_include_zero_returns():
    metrics = evaluate(pd.Series([0.0, 4.0]), pd.Series([1.0, 2.0]))
    assert metrics == pytest.approx(
        {"QLIKE": (np.log(2) + 2) / 2, "MAE": 1.5, "RMSE": np.sqrt(2.5)}
    )


def test_misalignment_and_nonpositive_forecast():
    observed = pd.Series([0.0, 4.0])
    for forecast in (pd.Series([1.0, 2.0], index=[1, 2]), pd.Series([0.0, 1.0])):
        with pytest.raises(ValueError):
            evaluate(observed, forecast)
