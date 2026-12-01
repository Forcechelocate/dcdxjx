# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd

from volatility_forecasting.models.ridge import ridge_model
from volatility_forecasting.validation import tune


def test_selection_uses_only_training_fit_and_validation_score():
    dates = pd.bdate_range("2017-01-02", "2020-03-03")
    x = np.linspace(0, 1, len(dates))
    features = pd.DataFrame({"x": x, "Target": 1 + x**2}, index=dates)
    grid = {"alpha": [1.0, 100.0]}
    best, scores = tune(features, ridge_model, grid)
    train = features.loc[:"2017"]
    valid = features.loc["2018":"2019"]
    expected = []
    for alpha in grid["alpha"]:
        predictor = ridge_model(alpha).fit(train[["x"]], train.Target)
        variance = predictor.predict(valid[["x"]]).clip(min=0.01)
        expected.append(np.mean(np.log(variance) + valid.Target / variance))
    np.testing.assert_allclose(scores.QLIKE, expected)
    assert best["alpha"] == grid["alpha"][np.argmin(expected)]
    features.loc["2020":, "Target"] = 9999
    _, changed = tune(features, ridge_model, grid)
    pd.testing.assert_frame_equal(scores, changed)
