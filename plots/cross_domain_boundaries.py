#!/usr/bin/env python3
"""Where MAA information is retained, removed, or left unused."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "plots") not in sys.path:
    sys.path.insert(0, str(ROOT / "plots"))

from common import CAUTION, GRID, INK, MUTED, PROPOSED, SUCCESS, save_figure, setup_style


def box(ax, x, y, w, h, title, detail, edge, fill="#FFFFFF", detail_size=6.7):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.012,rounding_size=0.025",
                           linewidth=1.0, edgecolor=edge, facecolor=fill)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
            fontsize=7.6, color=INK, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.29, detail, ha="center", va="center",
            fontsize=detail_size, color=edge, linespacing=1.18)
    return patch


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops={"arrowstyle": "-|>", "lw": 1.15,
                            "color": color, "mutation_scale": 8})


def rag_panel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.98, "RAG: recovery ↑, task preserved",
            ha="left", va="top", fontsize=9.0, fontweight="bold")
    box(ax, 0.12, 0.65, 0.76, 0.21, "MAA representation",
        "retained-passage recovery AUC\n+35.03%",
        PROPOSED, "#EEF7FC", detail_size=6.5)
    box(ax, 0.12, 0.34, 0.76, 0.21, "Task head",
        "diagnostic task AUC\n−0.73% (n.s.)",
        CAUTION, "#FFF8E8", detail_size=6.5)
    arrow(ax, 0.50, 0.65, 0.50, 0.55)
    ax.text(0.54, 0.60, "available to", ha="left", va="center",
            fontsize=6.4, color=MUTED)
    ax.plot([0.16, 0.84], [0.245, 0.245], color=GRID, lw=1.0)
    ax.text(0.50, 0.125,
            "Task-aware power selection retains the information gain\n"
            "without a significant change in diagnostic utility.",
            ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.35)


def stpp_panel(ax):
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.35, 1.05)
    ax.axis("off")
    ax.text(0.0, 1.02, "STPP: LayerNorm can erase the signal",
            ha="left", va="top", fontsize=9.0, fontweight="bold")

    labels = ["Attention\noutput", "After\nLayerNorm", "Encoder\noutput", "Predictor\nZ"]
    values = [0.03165, -0.00349, -0.00211, -0.01467]
    xs = np.linspace(0.08, 0.92, len(labels))
    y = 0.69
    for idx, (x, label, value) in enumerate(zip(xs, labels, values)):
        color = SUCCESS if value > 0 else CAUTION
        ax.scatter(x, y, s=58, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(x, y + 0.13, label, ha="center", va="bottom", fontsize=6.8)
        ax.text(x, y - 0.11, f"{value:+.5f}", ha="center", va="top",
                fontsize=7.0, color=color, fontweight="bold")
        if idx < len(xs) - 1:
            arrow(ax, x + 0.035, y, xs[idx + 1] - 0.035, y)
    ax.text((xs[0] + xs[1]) / 2, 0.42, "LayerNorm removes\nthe amplitude difference",
            ha="center", va="center", fontsize=6.7, color=CAUTION)

    box(ax, 0.12, 0.035, 0.76, 0.235, "Move LayerNorm before attention",
        "local-count recovery +9.46%\nNELBO 4.46% better",
        PROPOSED, "#EEF7FC", detail_size=6.5)
    arrow(ax, 0.50, 0.38, 0.50, 0.27, PROPOSED)
    ax.text(0.50, -0.07,
            "Improvement is relative to the matched pre-norm baseline;\n"
            "the original DeepSTPP still has better absolute NELBO.",
            ha="center", va="top", fontsize=6.4, color=MUTED)


def main() -> None:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85),
                             gridspec_kw={"width_ratios": [0.92, 1.25]})
    rag_panel(axes[0])
    stpp_panel(axes[1])
    fig.subplots_adjust(left=0.015, right=0.995, bottom=0.05, top=0.95, wspace=0.14)
    save_figure(fig, "cross_domain_boundaries")


if __name__ == "__main__":
    main()
