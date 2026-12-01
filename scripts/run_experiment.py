# free signals: https://194-242-56-10.sslip.io/m/gh
"""Run from an editable install. Outputs are rooted at the repository."""

from pathlib import Path

from volatility_forecasting.experiment import run
from volatility_forecasting.visualization import export_figures

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    frames, panels, selected = run(root)
    export_figures(root, frames, panels, selected)
