# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.config import MODELS
from volatility_forecasting.features import create_features
from volatility_forecasting.validation import performance, walk_forward


def test_walk_forward_alignment_and_timing(frame):
    def forecast(data):
        return walk_forward(
            data,
            create_features(data),
            {"alpha": 10},
            {"n_estimators": 5, "max_depth": 1},
        )

    panel = forecast(frame)
    assert panel.index.equals(frame.loc["2020"].index)
    assert (panel.Fit_through < panel.index).all()
    for _, block in panel.groupby(panel.index.to_period("M")):
        cutoff = frame.index[frame.index < block.index[0]][-1]
        assert (block.Fit_through == cutoff).all()
    assert (panel[MODELS] > 0).all().all()
    assert performance({"synthetic": panel}).Observations.eq(len(panel)).all()
    threshold = (
        frame.Squared_Return.rolling(20).mean().shift().loc[:"2019"].quantile(0.75)
    )
    np.testing.assert_array_equal(
        panel.Regime == "Turbulent", panel.Historical >= threshold
    )
    changed = frame.copy()
    date = panel.index[8]
    changed.loc[date:, "Return_Pct"] *= 3
    changed["Squared_Return"] = changed.Return_Pct**2
    pd.testing.assert_frame_equal(
        panel.loc[:date, MODELS], forecast(changed).loc[:date, MODELS]
    )


def test_missing_test_date_rejected(frame):
    features = create_features(frame).drop(frame.index[-2])
    with pytest.raises(ValueError, match="calendar"):
        walk_forward(frame, features, {}, {})
