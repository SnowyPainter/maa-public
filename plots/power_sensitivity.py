#!/usr/bin/env python3
"""Sensitivity of prediction and representation metrics to fixed power."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import PROPOSED, RESULTS, bootstrap_ci, clean_axis, save_figure, setup_style, zero_line


POWERS = [1.0, 1.02, 1.05, 1.1, 1.2, 2.0]
VARIANTS = ["fixed_1", "fixed_1p02", "fixed_1p05", "fixed_1p1", "fixed_1p2", "fixed_2"]


def paired_matrix(data: pd.DataFrame, metric: str) -> np.ndarray:
    keys = ["model", "dataset", "seed"]
    table = data.pivot(index=keys, columns="variant", values=metric)[VARIANTS]
    return table.to_numpy(float) - table["fixed_1"].to_numpy(float)[:, None]


def main() -> None:
    setup_style()
    data = pd.read_csv(RESULTS / "power_sensitivity" / "power_summary.csv")
    data = data[data.variant.isin(VARIANTS) & ~data.output_l2_normalize.astype(bool)]
    metrics = [
        ("auc", r"$\Delta$ AUC"),
        ("shared_ridge", r"$\Delta R^2_{\mathrm{shared}}$ (linear)"),
        ("context_margin", r"$\Delta$ context margin"),
    ]
    x = np.arange(len(POWERS))
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35))
    for panel, (ax, (metric, ylabel)) in enumerate(zip(axes, metrics)):
        matrix = paired_matrix(data, metric)
        for row in matrix:
            ax.plot(x, row, color="#AEB3BA", alpha=0.32, linewidth=0.65, zorder=1)
        means = matrix.mean(axis=0)
        lows, highs = [], []
        for index in range(matrix.shape[1]):
            low, high = bootstrap_ci(matrix[:, index], seed=500 + panel * 20 + index)
            lows.append(low); highs.append(high)
        ax.fill_between(x, lows, highs, color=PROPOSED, alpha=0.14, linewidth=0)
        ax.plot(x, means, color=PROPOSED, marker="o", markersize=4.3,
                markeredgecolor="white", markeredgewidth=0.45, linewidth=1.55, zorder=4)
        ax.scatter([3], [means[3]], s=48, facecolor="white", edgecolor=PROPOSED,
                   linewidth=1.4, zorder=5)
        zero_line(ax)
        clean_axis(ax)
        ax.set_xticks(x, ["1", "1.02", "1.05", "1.1", "1.2", "2"])
        ax.set_xlabel(r"Fixed power $p$")
        ax.set_ylabel(ylabel)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.22, top=0.98, wspace=0.38)
    save_figure(fig, "power_sensitivity")


if __name__ == "__main__":
    main()
