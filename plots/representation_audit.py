#!/usr/bin/env python3
"""Four-cell matrix separating learned representation changes from exposure."""
from __future__ import annotations

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd

from common import BASELINE, PROPOSED, RESULTS, save_figure, setup_style


def main() -> None:
    setup_style()
    data = pd.read_csv(RESULTS / "fixed_1p1_full" / "fixed_1p1_probe_effects.csv")
    data = data[(data.probe == "ridge")]
    means = data.groupby("cell")[["r2_baseline", "r2_fixed"]].mean()
    values = {
        (0, 0): float(means.loc["r", "r2_baseline"]),
        (0, 1): float(means.loc["rq", "r2_baseline"]),
        (1, 0): float(means.loc["r", "r2_fixed"]),
        (1, 1): float(means.loc["rq", "r2_fixed"]),
    }
    deltas = {
        0: values[(1, 0)] - values[(0, 0)],
        1: values[(1, 1)] - values[(0, 1)],
    }

    fig, ax = plt.subplots(figsize=(6.55, 2.95))
    ax.set_xlim(-1.15, 3.30)
    ax.set_ylim(-0.78, 2.18)
    ax.axis("off")

    x_positions = [0.0, 1.72]
    y_positions = [1.18, 0.0]
    width, height = 1.34, 0.68
    row_colors = ["#ECEFF3", "#D9EDF7"]
    edge_colors = [BASELINE, PROPOSED]

    headers = [r"Probe input: hidden $Z$ only", r"Control: hidden $Z$ + normalizer values $c$"]
    for x, header in zip(x_positions, headers):
        ax.text(x + width / 2, 2.02, header, ha="center", va="bottom",
                fontsize=9.2, fontweight="semibold")

    row_labels = ["Standard softmax\n" + r"$p=1$", "Fixed power\n" + r"$p=1.1$"]
    for row, (y, label) in enumerate(zip(y_positions, row_labels)):
        ax.text(-0.18, y + height / 2, label, ha="right", va="center",
                fontsize=8.7, color=edge_colors[row])
        for column, x in enumerate(x_positions):
            box = patches.FancyBboxPatch(
                (x, y), width, height,
                boxstyle="round,pad=0.018,rounding_size=0.035",
                facecolor=row_colors[row], edgecolor=edge_colors[row],
                linewidth=1.35 if row else 1.0,
            )
            ax.add_patch(box)
            ax.text(x + width / 2, y + height * 0.60, f"{values[(row, column)]:.3f}",
                    ha="center", va="center", fontsize=15.5, fontweight="bold")
            ax.text(x + width / 2, y + height * 0.23, r"held-out linear $R^2$",
                    ha="center", va="center", fontsize=6.9, color="#61656B")

    for column, x in enumerate(x_positions):
        center = x + width / 2
        ax.annotate(
            "", xy=(center, y_positions[1] + height + 0.035),
            xytext=(center, y_positions[0] - 0.035),
            arrowprops={"arrowstyle": "-|>", "color": PROPOSED, "lw": 1.4,
                        "mutation_scale": 10},
        )
        label = r"gain inside hidden $Z$" if column == 0 else "gain after equal exposure"
        ax.text(center + 0.09, 0.93, f"{deltas[column]:+.3f}\n{label}",
                ha="left", va="center", fontsize=8.0, color=PROPOSED,
                fontweight="semibold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1, "alpha": 0.96})

    footer_center = (ax.get_xlim()[0] + ax.get_xlim()[1]) / 2
    ax.text(
        footer_center, -0.39,
        r"$c$ is provided only to the control probe; it is never appended to the model representation.",
        ha="center", va="center", fontsize=6.7, color="#61656B",
    )
    ax.text(
        footer_center, -0.61,
        "Cells show descriptive means; inferential tests use the 12 model–dataset effects.",
        ha="center", va="center", fontsize=6.7, color="#7A7E84",
    )
    fig.subplots_adjust(left=0.01, right=0.995, bottom=0.025, top=0.99)
    save_figure(fig, "representation_audit")


if __name__ == "__main__":
    main()
