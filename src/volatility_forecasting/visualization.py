# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Research figures from observed closes, fitted models and daily forecasts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config as cfg
from .features import create_features
from .metrics import daily_qlike
from .models.ewma import ewma_variance
from .models.garch import fit_garch
from .models.gradient_boosting import boosting_model
from .models.historical import historical_variance
from .models.ridge import ridge_model
from .validation import performance


def export_figures(root: Path, frames: dict, panels: dict, selected: dict) -> None:
    """Write 240-dpi PNGs. Model diagnostics use initial training fits."""
    directory = root / "figures"
    directory.mkdir(exist_ok=True)
    sns.set_theme(
        style="whitegrid", palette="colorblind", context="paper", font_scale=1.15
    )

    def save(fig, name):
        fig.savefig(directory / f"{name}.png", dpi=240, bbox_inches="tight")
        plt.close(fig)

    def pair(title):
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
        fig.suptitle(title, fontweight="bold")
        for ax, market in zip(axes, frames):
            ax.set_title(market, loc="left")
        return fig, axes

    fig, axes = plt.subplots(2, 2, figsize=(12, 6), layout="constrained")
    fig.suptitle("Index levels and clustering in daily log returns", fontweight="bold")
    for (market, frame), (left, right) in zip(frames.items(), axes):
        left.plot(frame["Close"], lw=0.8)
        right.plot(frame["Return_Pct"], lw=0.55, color="tab:orange")
        left.set(title=market, ylabel="Index points", xlabel="Trading date")
        right.set(title=market, ylabel="Log return (%)", xlabel="Trading date")
    save(fig, "historical_prices_and_returns")

    for filename, title, models in [
        ("historical_volatility", "Equal-weight 20-day forecasts", ["Historical"]),
        ("ewma_comparison", "Equal and exponential weighting", ["Historical", "EWMA"]),
        (
            "garch_comparison",
            "Out-of-sample volatility forecasts",
            ["Historical", "EWMA", "GARCH"],
        ),
    ]:
        fig, axes = pair(title)
        for ax, (market, frame) in zip(axes, frames.items()):
            variances = pd.DataFrame(
                {
                    "Historical": historical_variance(frame.Squared_Return),
                    "EWMA": ewma_variance(frame.Squared_Return),
                }
            )
            if "GARCH" in models:
                variances = panels[market]
            np.sqrt(variances[models]).plot(ax=ax, lw=0.9)
            ax.set(ylabel="Daily volatility (%)", xlabel="Target date")
        save(fig, filename)

    correlations = {}
    coefficients = {}
    importances = {}
    persistence = {}
    for market, frame in frames.items():
        train = create_features(frame).loc[: cfg.TRAIN_END]
        x, y = train.drop(columns="Target"), train.Target
        ridge, boost = selected[market]
        coefficients[market] = pd.Series(
            ridge_model(**ridge).fit(x, y).named_steps["ridge"].coef_, index=x.columns
        )
        importances[market] = pd.Series(
            boosting_model(**boost).fit(x, y).feature_importances_, index=x.columns
        )
        correlations[market] = x.corr()
        params = fit_garch(frame.loc[: cfg.TRAIN_END, "Return_Pct"]).params
        persistence[market] = params["alpha[1]"] + params["beta[1]"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    fig.suptitle("Predictor correlations in training observations through 2017")
    for ax, (market, corr) in zip(axes, correlations.items()):
        sns.heatmap(
            corr,
            ax=ax,
            vmin=-1,
            vmax=1,
            center=0,
            cmap="vlag",
            annot=True,
            fmt=".2f",
            annot_kws={"size": 8},
            square=True,
            cbar=False,
        )
        ax.set_title(market)
        ax.tick_params(axis="x", rotation=55)
    save(fig, "feature_correlation")
    for name, values, title, units in [
        (
            "ridge_coefficients",
            coefficients,
            "Ridge coefficients through 2017",
            "Variance change per predictor SD (%²)",
        ),
        (
            "gradient_boosting_importance",
            importances,
            "Boosting importance through 2017",
            "Fraction of total impurity reduction",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        pd.DataFrame(values).plot.barh(ax=ax, legend=False)
        ax.set(title=title, xlabel=units, ylabel="Predictor")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        save(fig, name)
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    bars = ax.barh(list(persistence), list(persistence.values()))
    ax.bar_label(bars, fmt="%.4f", label_type="center")
    ax.set(
        xlim=(0, 1),
        xlabel="Persistence (alpha + beta)",
        title="Training GARCH persistence",
    )
    save(fig, "garch_persistence")

    overall = performance(panels)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True, layout="constrained")
    fig.suptitle("One-day variance forecast errors, 2020–2025")
    for ax, metric in zip(axes, ("QLIKE", "MAE", "RMSE")):
        table = overall.pivot(index="Model", columns="Market", values=metric)
        table.loc[cfg.MODELS].plot.barh(ax=ax, legend=False)
        ax.set(xlabel=metric if metric == "QLIKE" else f"{metric} (%²)", ylabel="")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    save(fig, "overall_model_comparison")

    regimes = performance(panels, by_regime=True)
    fig, axes = pair("Forecast loss by lagged volatility regime")
    for ax, market in zip(axes, frames):
        table = regimes.loc[regimes.Market == market].pivot(
            index="Model", columns="Regime", values="QLIKE"
        )
        table.loc[cfg.MODELS].plot.bar(ax=ax, rot=0, legend=False)
        ax.set(ylabel="Mean QLIKE", xlabel="")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    save(fig, "market_regime_comparison")

    fig, axes = pair("Cumulative QLIKE relative to GARCH")
    for ax, panel in zip(axes, panels.values()):
        baseline = daily_qlike(panel.Target, panel.GARCH)
        for model in cfg.MODELS:
            if model != "GARCH":
                difference = daily_qlike(panel.Target, panel[model]) - baseline
                ax.plot(difference.cumsum(), label=model, lw=1)
        ax.axhline(0, color="black", lw=0.7)
        ax.set(xlabel="Target date", ylabel="Cumulative loss difference")
        ax.legend(ncol=2)
    save(fig, "cumulative_qlike_difference")
