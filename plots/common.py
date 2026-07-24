"""Shared, publication-oriented plotting utilities."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "plots" / "outputs"
RESULTS = ROOT / "experiments" / "normalization_completion" / "outputs"

# Okabe--Ito-inspired colors, kept consistent across every paper figure.
INK = "#202124"
MUTED = "#74777C"
GRID = "#D9DCE1"
BASELINE = "#8A8F98"
PROPOSED = "#0072B2"
LINEAR = "#0072B2"
EXTRA_TREES = "#D55E00"
CONTROL = "#CC79A7"
SUCCESS = "#009E73"
CAUTION = "#E69F00"
NEGATIVE = "#D55E00"
DOMAIN_COLORS = {
    "CTDG": "#0072B2",
    "MTPP": "#009E73",
    "TKG": "#CC79A7",
    "RAG": "#E69F00",
    "STPP": "#56B4E9",
}
MODEL_COLORS = {
    "CRAFT": "#0072B2",
    "TGAT": "#E69F00",
    "DyGFormer": "#009E73",
    "GraphMixer": "#CC79A7",
}
MODEL_ORDER = ["CRAFT", "TGAT", "DyGFormer", "GraphMixer"]

STAT_LABELS = {
    "pair_frequency": "Pair frequency",
    "preferential_attachment": "Preferential attachment",
    "density": "Density",
    "recency": "Recency",
    "persistence": "Persistence",
    "periodicity": "Periodicity",
    "temporal_granularity": "Temporal granularity",
    "homophily": "Homophily",
}
STAT_ORDER = list(STAT_LABELS)


def setup_style() -> None:
    """Set a compact vector-friendly style suitable for two-column papers."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.25,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def bootstrap_ci(values, confidence: float = 0.95, seed: int = 20260720) -> tuple[float, float]:
    """Deterministic percentile bootstrap interval for a sample mean."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) < 2:
        value = float(array[0]) if len(array) else np.nan
        return value, value
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(10_000, len(array)), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return tuple(np.quantile(samples, [alpha, 1.0 - alpha]))


def model_legend(ax, *, ncol: int = 4, anchor=(0.5, -0.23)) -> None:
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.8,
               markerfacecolor=MODEL_COLORS[name], markeredgecolor="white", label=name)
        for name in MODEL_ORDER
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=anchor,
              ncol=ncol, frameon=False, handletextpad=0.35, columnspacing=1.0)


def clean_axis(ax, *, grid: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.55, alpha=0.75)


def zero_line(ax, *, orientation: str = "horizontal") -> None:
    if orientation == "horizontal":
        ax.axhline(0.0, color=INK, linewidth=0.8, zorder=1)
    else:
        ax.axvline(0.0, color=INK, linewidth=0.8, zorder=1)


def save_figure(fig, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(OUTPUT / f"{stem}.png", dpi=320, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
