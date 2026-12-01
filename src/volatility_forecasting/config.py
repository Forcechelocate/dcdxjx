# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Specifications shared by the notebook and command-line experiment."""

MARKETS = {"S&P 500": "^GSPC", "NIFTY 50": "^NSEI"}
START = "2011-01-01"
END_EXCLUSIVE = "2026-01-01"
TRAIN_END = "2017-12-31"
VALID_START = "2018-01-01"
VALID_END = "2019-12-31"
TEST_START = "2020-01-01"
TEST_END = "2025-12-31"
WINDOW = 20
DECAY = 0.94
FLOOR = 0.01
SEED = 42
RIDGE_GRID = {"alpha": [0.1, 1, 10, 100, 1000]}
BOOST_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [1, 2],
    "min_samples_leaf": [20, 40],
    "learning_rate": [0.03],
}
MODELS = ["Historical", "EWMA", "GARCH", "Ridge", "Gradient Boosting"]
