# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Construct the original seven previsible regression inputs."""

import pandas as pd

from .models.historical import historical_variance


def create_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Label features by forecast target date and remove the 60-day warmup."""
    squared = frame["Squared_Return"]
    features = pd.DataFrame({"Return_Lag1": frame["Return_Pct"].shift(1)})
    for lag in (1, 2, 3):
        features[f"Squared_Lag{lag}"] = squared.shift(lag)
    for window in (5, 20, 60):
        features[f"Variance{window}"] = historical_variance(squared, window)
    features["Target"] = squared
    return features.iloc[60:].copy()
