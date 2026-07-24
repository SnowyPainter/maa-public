#!/usr/bin/env python3
"""Show what the amplitude-removal control cancels and what effects remain."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import CONTROL, INK, PROPOSED, RESULTS, clean_axis, save_figure, setup_style


def effects(data: pd.DataFrame, baseline: str, proposed: str, metrics: list[str]) -> pd.Series:
    keys = ["model", "dataset", "seed"]
    left = data[data.variant.eq(baseline)].set_index(keys)
    right = data[data.variant.eq(proposed)].set_index(keys)
    return (right[metrics] - left[metrics]).mean()


def main() -> None:
    setup_style()
    data = pd.read_csv(RESULTS / "power_sensitivity" / "power_summary.csv")
    metrics = ["auc", "shared_ridge", "context_margin"]
    ordinary = effects(data, "fixed_1", "fixed_1p1", metrics)
    normalized = effects(data, "fixed_1_l2", "fixed_1p1_l2", metrics)
    retained = 100.0 * normalized / ordinary

    fig, (formula, ax) = plt.subplots(
        1, 2, figsize=(7.0, 2.65), gridspec_kw={"width_ratios": [0.92, 1.55]}
    )
    formula.axis("off")
    formula.set_xlim(0, 1)
    formula.set_ylim(0, 1)
    formula.text(0.50, 0.79, r"$A_p(X)=g_p(\alpha)\,A_1(X)$", ha="center", va="center",
                 fontsize=13.0, color=INK)
    formula.text(0.50, 0.61, r"$g_p(\alpha)=1/\Vert\alpha\Vert_p$",
                 ha="center", va="center", fontsize=9.0, color=PROPOSED)
    formula.annotate(
        r"sample-wise $L_2$ normalization", xy=(0.50, 0.34), xytext=(0.50, 0.49),
        ha="center", va="center", fontsize=7.6, color="#61656B",
        arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": CONTROL},
    )
    formula.text(
        0.50, 0.22,
        r"$\dfrac{A_p(X)}{\Vert A_p(X)\Vert_2}$"
        r"$=\dfrac{A_1(X)}{\Vert A_1(X)\Vert_2}$",
        ha="center", va="center", fontsize=11.2, color=INK,
    )
    formula.text(0.50, 0.055, r"concentration-dependent scale $g_p(\alpha)$ is removed",
                 ha="center", va="center", fontsize=7.3, color=CONTROL)

    labels = ["AUC", "Linear recovery", "Context sensitivity"]
    y = np.arange(len(labels))[::-1]
    ax.axvline(100, color=PROPOSED, linestyle=(0, (3, 2)), linewidth=1.0, alpha=0.8)
    for index, (metric, ypos) in enumerate(zip(metrics, y)):
        value = float(retained[metric])
        ax.plot([100, value], [ypos, ypos], color="#B9BDC4", linewidth=2.1, zorder=1)
        ax.scatter(100, ypos, s=42, facecolor="white", edgecolor=PROPOSED,
                   linewidth=1.4, zorder=3)
        ax.scatter(value, ypos, s=46, color=CONTROL, edgecolor="white",
                   linewidth=0.55, zorder=4)
        change = value - 100
        raw = f"{ordinary[metric]:+.5f} → {normalized[metric]:+.5f}"
        direction = f"{change:+.0f}%"
        text_x = max(100, value) + 4
        ax.text(text_x, ypos, f"{raw}  ({direction})", ha="left", va="center",
                fontsize=7.1, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(35, 166)
    ax.set_ylim(-0.58, 2.55)
    ax.set_xlabel(r"Effect retained after output $L_2$ normalization (%)")
    clean_axis(ax, grid="x")
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white",
                   markeredgecolor=PROPOSED, markeredgewidth=1.3, label="Amplitude available"),
        plt.Line2D([0], [0], marker="o", linestyle="none", color=CONTROL,
                   label="Amplitude removed"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=2, frameon=False, columnspacing=1.1)
    fig.subplots_adjust(left=0.015, right=0.995, bottom=0.27, top=0.98, wspace=0.22)
    save_figure(fig, "mechanism_validation")


if __name__ == "__main__":
    main()
