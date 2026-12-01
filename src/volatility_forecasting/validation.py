# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Validation-only grid search and monthly expanding-window forecasting."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.model_selection import ParameterGrid

from . import config as cfg
from .metrics import daily_qlike, evaluate
from .models.ewma import ewma_variance
from .models.garch import filter_block, fit_garch
from .models.gradient_boosting import boosting_model
from .models.historical import historical_variance
from .models.ridge import ridge_model


def tune(
    features: pd.DataFrame, factory: Callable[..., RegressorMixin], grid: dict
) -> tuple[dict, pd.DataFrame]:
    """Fit each candidate through 2017 and rank on the 2018-19 holdout."""
    train = features.loc[: cfg.TRAIN_END]
    valid = features.loc[cfg.VALID_START : cfg.VALID_END]
    records = []
    best_score = np.inf
    best = {}
    for params in ParameterGrid(grid):
        model = factory(**params).fit(train.drop(columns="Target"), train["Target"])
        raw = model.predict(valid.drop(columns="Target"))
        forecast = pd.Series(raw, index=valid.index).clip(lower=cfg.FLOOR)
        score = daily_qlike(valid["Target"], forecast).mean()
        records.append({**params, "QLIKE": score})
        if score < best_score:
            best_score, best = score, params
    return best, pd.DataFrame(records)


def walk_forward(
    frame: pd.DataFrame, features: pd.DataFrame, ridge: dict, boost: dict
) -> pd.DataFrame:
    """Refit three models before each test month and update daily inputs."""
    test = features.loc[cfg.TEST_START : cfg.TEST_END]
    expected = frame.loc[cfg.TEST_START : cfg.TEST_END].index
    if test.empty or not test.index.equals(expected):
        raise ValueError("All models require the complete market test calendar")
    historical = historical_variance(frame["Squared_Return"])
    result = test[["Target"]].copy()
    result["Historical"] = historical
    result["EWMA"] = ewma_variance(frame["Squared_Return"])
    for _, block in test.groupby(test.index.to_period("M")):
        first = block.index[0]
        train = features.loc[features.index < first]
        returns = frame.loc[frame.index < first, "Return_Pct"]
        for label, model in [
            ("Ridge", ridge_model(**ridge)),
            ("Gradient Boosting", boosting_model(**boost)),
        ]:
            model.fit(train.drop(columns="Target"), train["Target"])
            result.loc[block.index, label] = model.predict(block.drop(columns="Target"))
        result.loc[block.index, "GARCH"] = filter_block(
            fit_garch(returns), frame.loc[block.index, "Return_Pct"]
        )
        result.loc[block.index, "Fit_through"] = returns.index[-1]
    if not np.isfinite(result[cfg.MODELS + ["Target"]]).all().all():
        raise ValueError("Incomplete forecast panel")
    result[cfg.MODELS] = result[cfg.MODELS].clip(lower=cfg.FLOOR)
    cutoff = historical.loc[: cfg.VALID_END].quantile(0.75)
    result["Regime"] = np.where(
        historical.loc[test.index] >= cutoff, "Turbulent", "Stable"
    )
    return result


def performance(
    panels: dict[str, pd.DataFrame], by_regime: bool = False
) -> pd.DataFrame:
    """Score every model on identical rows within a market or market regime."""
    records = []
    for name, panel in panels.items():
        groups = panel.groupby("Regime") if by_regime else [(None, panel)]
        for regime, group in groups:
            for model in cfg.MODELS:
                row = {"Market": name, "Model": model, "Observations": len(group)}
                if by_regime:
                    row["Regime"] = regime
                records.append({**row, **evaluate(group["Target"], group[model])})
    keys = ["Market", "Regime", "QLIKE"] if by_regime else ["Market", "QLIKE"]
    return pd.DataFrame(records).sort_values(keys, ignore_index=True)
