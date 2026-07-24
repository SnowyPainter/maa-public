#!/usr/bin/env python3
"""Primary effects over 12 seed-averaged model--dataset cells."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import (
    MODEL_COLORS, PROPOSED, RESULTS, clean_axis, model_legend,
    save_figure, setup_style, zero_line,
)
from experiments.normalization_completion.analyze_clustered_inference import (
    add_statistic_endpoint, crossed_bootstrap,
)


def main() -> None:
    setup_style()
    seed_data = add_statistic_endpoint(
        pd.read_csv(RESULTS / "fixed_1p1_full" / "fixed_1p1_effects.csv"),
        pd.read_csv(RESULTS / "fixed_1p1_full" / "fixed_1p1_probe_effects.csv"),
        statistic="preferential_attachment",
        column="delta_pa_linear",
    )
    metrics = [
        ("delta_auc", r"$\Delta$ AUC", "+0.00350"),
        ("delta_pa_linear", "Preferential attachment\n" + r"$\Delta R^2$ (linear)", "+0.09108"),
        ("delta_shared_linear", r"$\Delta R^2_{\mathrm{shared}}$ (linear)", "+0.01799"),
        ("delta_margin", r"$\Delta$ context margin", "+0.03150"),
    ]
    columns = [metric[0] for metric in metrics]
    data = seed_data.groupby(["model", "dataset"], as_index=False)[columns].mean()
    intervals = crossed_bootstrap(seed_data, columns, replicates=20_000, seed=20_260_721)
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.15))
    rng = np.random.default_rng(11)
    for index, (ax, (column, label, display)) in enumerate(zip(axes, metrics)):
        values = data[column].to_numpy(float)
        jitter = rng.uniform(-0.17, 0.17, size=len(data))
        for model, group in data.assign(_jitter=jitter).groupby("model"):
            ax.scatter(group._jitter, group[column], s=18, color=MODEL_COLORS[model],
                       alpha=0.78, edgecolor="white", linewidth=0.35, zorder=3)
        mean = float(values.mean())
        low, high = np.quantile(intervals[column], [0.025, 0.975])
        ax.errorbar(0.0, mean, yerr=[[mean - low], [high - mean]], fmt="D",
                    markersize=4.4, color=PROPOSED, markeredgecolor="white",
                    markeredgewidth=0.5, capsize=3.0, linewidth=1.5, zorder=5)
        zero_line(ax)
        clean_axis(ax)
        ax.set_xlim(-0.31, 0.31)
        ax.set_xticks([])
        ax.set_ylabel(label, labelpad=3)
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + 0.10 * (top - bottom))
        ax.text(0.96, 0.96, rf"mean $={display}$", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.1,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.88})
    model_legend(axes[1], anchor=(1.05, -0.20))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.25, top=0.98, wspace=0.50)
    save_figure(fig, "main_results")


if __name__ == "__main__":
    main()
