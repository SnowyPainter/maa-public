#!/usr/bin/env python3
"""Representation improvement and companion task utility across domains."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "plots") not in sys.path:
    sys.path.insert(0, str(ROOT / "plots"))

from common import CAUTION, DOMAIN_COLORS, GRID, INK, MUTED, clean_axis, save_figure, setup_style, zero_line


DOMAINS = ["CTDG", "MTPP", "TKG", "RAG", "STPP"]
RECOVERY = [4.49, 25.05, 9.09, 35.03, 9.46]
RECOVERY_LABELS = ["+4.49%", "+25.05%", "+9.09%", "+35.03%", "+9.46%¹"]
TASK = [0.41, 2.59, 1.07, -0.73, 4.46]
TASK_LABELS = ["AUC +0.41%", "NLL 2.59% better", "Hits@10 +1.07%",
               "Diagnostic AUC\n−0.73% (n.s.)", "NELBO 4.46% better¹"]


def horizontal_lollipops(ax, values, labels, title, xlim):
    y = np.arange(len(DOMAINS))[::-1]
    zero_line(ax, orientation="vertical")
    for yi, domain, value, label in zip(y, DOMAINS, values, labels):
        color = DOMAIN_COLORS[domain] if value >= 0 else CAUTION
        ax.plot([0, value], [yi, yi], color=color, alpha=0.42, linewidth=3.0,
                solid_capstyle="round")
        ax.scatter(value, yi, s=46, color=color, edgecolor="white",
                   linewidth=0.7, zorder=3)
        offset = 0.65 if value >= 0 else -0.38
        ax.text(value + offset, yi, label,
                ha="left" if value >= 0 else "right", va="center",
                color=color, fontsize=7.4, fontweight="bold")
    ax.set_yticks(y, DOMAINS)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Relative change (%)")
    ax.text(0.0, 1.05, title, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.0, fontweight="bold", color=INK)
    clean_axis(ax, grid="x")


def main() -> None:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65),
                             gridspec_kw={"width_ratios": [1.0, 1.12]})
    horizontal_lollipops(
        axes[0], RECOVERY, RECOVERY_LABELS,
        "Representation recovery", (-2, 46),
    )
    horizontal_lollipops(
        axes[1], TASK, TASK_LABELS,
        "Task utility", (-4.0, 7.2),
    )
    axes[1].set_yticklabels([])
    axes[1].tick_params(axis="y", length=0)
    fig.text(0.085, 0.025,
             "¹ STPP compares MAA with standard attention in the same pre-norm architecture.",
             ha="left", va="bottom", fontsize=6.5, color=MUTED)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.22, top=0.88, wspace=0.28)
    save_figure(fig, "cross_domain_outcomes")


if __name__ == "__main__":
    main()
