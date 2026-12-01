# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Deterministic squared-error tree boosting."""

from sklearn.ensemble import GradientBoostingRegressor

from ..config import SEED


def boosting_model(**parameters: float) -> GradientBoostingRegressor:
    """Construct an unfitted candidate with the notebook's random seed."""
    return GradientBoostingRegressor(
        loss="squared_error", random_state=SEED, **parameters
    )
