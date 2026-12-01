# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Run the preserved two-market experiment and export its numerical results."""

from pathlib import Path

import pandas as pd

from . import config as cfg
from .data import load_market
from .features import create_features
from .models.gradient_boosting import boosting_model
from .models.ridge import ridge_model
from .validation import performance, tune, walk_forward


def run(root: Path) -> tuple[dict, dict, dict]:
    """Return market frames, forecast panels and selected parameters."""
    frames, panels, selected = {}, {}, {}
    grids = {"ridge": [], "boosting": []}
    for market, ticker in cfg.MARKETS.items():
        print(f"Processing {market}", flush=True)
        frame = load_market(ticker, root / "data")
        features = create_features(frame)
        ridge, ridge_scores = tune(features, ridge_model, cfg.RIDGE_GRID)
        boost, boost_scores = tune(features, boosting_model, cfg.BOOST_GRID)
        grids["ridge"].append(ridge_scores.assign(Market=market))
        grids["boosting"].append(boost_scores.assign(Market=market))
        frames[market] = frame
        panels[market] = walk_forward(frame, features, ridge, boost)
        selected[market] = (ridge, boost)

    directory = root / "results"
    forecasts = directory / "forecasts"
    tuning = directory / "hyperparameter_tuning"
    for folder in (forecasts, tuning):
        folder.mkdir(exist_ok=True, parents=True)
    for market, panel in panels.items():
        panel.to_csv(forecasts / f"{cfg.MARKETS[market][1:]}.csv", index_label="Date")
    for label, scores in grids.items():
        pd.concat(scores).to_csv(tuning / f"{label}.csv", index=False)
    performance(panels).to_csv(directory / "overall_performance.csv", index=False)
    performance(panels, by_regime=True).to_csv(
        directory / "regime_performance.csv", index=False
    )
    return frames, panels, selected
