#!/usr/bin/env python3
"""Statistic-wise aggregate effects and model-specific linear heterogeneity."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import (
    EXTRA_TREES, LINEAR, MODEL_ORDER, RESULTS, STAT_LABELS, STAT_ORDER,
    clean_axis, save_figure, setup_style, zero_line,
)
from experiments.normalization_completion.analyze_clustered_inference import crossed_bootstrap
from experiments.normalization_completion.analyze_schedule_ablation import holm_adjust


def main() -> None:
    setup_style()
    data = pd.read_csv(RESULTS / "fixed_1p1_full" / "fixed_1p1_probe_effects.csv")
    data = data[data.cell.eq("r")]
    wide = data.pivot_table(
        index=["model", "dataset", "seed"], columns=["probe", "statistic"], values="delta_r2"
    )
    wide.columns = [f"{probe}__{statistic}" for probe, statistic in wide.columns]
    wide = wide.reset_index()
    effect_columns = [column for column in wide if "__" in column]
    intervals = crossed_bootstrap(wide, effect_columns, replicates=20_000, seed=20_260_722)
    tests = {}
    for probe in ["ridge", "extra_trees"]:
        raw = []
        for statistic in STAT_ORDER:
            column = f"{probe}__{statistic}"
            cells = wide.groupby(["model", "dataset"])[column].mean()
            raw.append(1.0 if np.allclose(cells, 0) else float(wilcoxon(cells).pvalue))
        for statistic, adjusted in zip(STAT_ORDER, holm_adjust(raw)):
            tests[(probe, statistic)] = adjusted
    y = np.arange(len(STAT_ORDER))[::-1]
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(7.15, 3.35),
                                   gridspec_kw={"width_ratios": [1.18, 1.0]})
    for offset, probe, color, label in [
        (0.12, "ridge", LINEAR, "Linear"),
        (-0.12, "extra_trees", EXTRA_TREES, "ExtraTrees"),
    ]:
        for index, statistic in enumerate(STAT_ORDER):
            column = f"{probe}__{statistic}"
            values = wide.groupby(["model", "dataset"])[column].mean().to_numpy(float)
            mean = float(values.mean())
            low, high = np.quantile(intervals[column], [0.025, 0.975])
            ypos = y[index] + offset
            ax.plot([low, high], [ypos, ypos], color=color, linewidth=1.35, zorder=2)
            ax.scatter(mean, ypos, s=24, color=color, edgecolor="white", linewidth=0.45,
                       zorder=3, label=label if index == 0 else None)
            if tests[(probe, statistic)] < 0.05:
                ax.text(high + 0.004, ypos, "*", color=color, va="center", ha="left", fontsize=8.5)
    zero_line(ax, orientation="vertical")
    clean_axis(ax, grid="x")
    ax.set_yticks(y, [STAT_LABELS[name] for name in STAT_ORDER])
    ax.set_xlabel(r"Change in held-out $R^2$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)

    linear = data[data.probe.eq("ridge")].groupby(["statistic", "model"]).delta_r2.mean().unstack()
    matrix = linear.reindex(index=STAT_ORDER, columns=MODEL_ORDER).to_numpy(float)
    limit = float(np.nanmax(np.abs(matrix)))
    image = heat.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                        aspect="auto", interpolation="nearest")
    heat.set_xticks(np.arange(len(MODEL_ORDER)), MODEL_ORDER, rotation=28, ha="right")
    heat.set_yticks(np.arange(len(STAT_ORDER)), [])
    heat.tick_params(axis="both", length=0)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            text_color = "white" if abs(value) > 0.58 * limit else "#202124"
            heat.text(column, row, f"{value:+.02f}", ha="center", va="center",
                      fontsize=6.4, color=text_color)
    for spine in heat.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=heat, fraction=0.047, pad=0.035)
    bar.set_label(r"Linear $\Delta R^2$", labelpad=3)
    bar.outline.set_linewidth(0.6)
    fig.subplots_adjust(left=0.20, right=0.96, bottom=0.20, top=0.985, wspace=0.38)
    save_figure(fig, "statistic_effects")


if __name__ == "__main__":
    main()
