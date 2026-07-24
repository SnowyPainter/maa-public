#!/usr/bin/env python3
"""Native-scale recovery changes across all evaluated domains."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "plots") not in sys.path:
    sys.path.insert(0, str(ROOT / "plots"))

from common import BASELINE, DOMAIN_COLORS, GRID, INK, MUTED, PROPOSED, clean_axis, save_figure, setup_style


# Aggregate values reported in docs/claim TPAMI.md. Each panel retains its native
# metric because RAG uses classification AUC while the other domains use R^2.
PANELS = [
    ("CTDG", [("Graph statistics", 0.40020, 0.41818, "+4.49%")], r"Recovery $R^2$"),
    ("MTPP", [("Mark occurrence", 0.10792, 0.13495, "+25.05%")], r"Recovery $R^2$"),
    ("TKG", [("Pair recurrence", 0.17610, 0.19212, "+9.09%")], r"Recovery $R^2$"),
    ("RAG", [("Retained passages", 0.58482, 0.78967, "+35.03%")], "Recovery AUC"),
    ("STPP", [("Local events", 0.32441, 0.35508, "+9.46%")], r"Recovery $R^2$"),
]


def draw_panel(ax, domain, rows, xlabel):
    color = DOMAIN_COLORS[domain]
    ys = list(range(len(rows) - 1, -1, -1))
    values = [v for _, base, maa, _ in rows for v in (base, maa)]
    span = max(values) - min(values)
    pad = max(span * 0.45, max(abs(v) for v in values) * 0.035, 0.008)
    ax.set_xlim(min(values) - pad, max(values) + pad)
    xmin, xmax = ax.get_xlim()
    for y, (label, base, maa, percent) in zip(ys, rows):
        ax.plot([base, maa], [y, y], color=GRID, linewidth=3.2,
                solid_capstyle="round", zorder=1)
        ax.annotate("", xy=(maa, y), xytext=(base, y),
                    arrowprops={"arrowstyle": "-|>", "color": color,
                                "lw": 1.45, "mutation_scale": 8}, zorder=2)
        ax.scatter(base, y, s=32, color=BASELINE, edgecolor="white",
                   linewidth=0.6, zorder=3)
        ax.scatter(maa, y, s=39, color=color, edgecolor="white",
                   linewidth=0.6, zorder=4)
        ax.text(xmax, y + 0.10, percent, ha="right", va="bottom",
                color=color, fontsize=8.0, fontweight="bold")
        ax.text((base + maa) / 2, y - 0.21,
                f"{base:.3f}  →  {maa:.3f}", ha="center", va="top",
                color=INK, fontsize=6.7)
        ax.text(xmin, y + 0.34, label, ha="left", va="bottom", fontsize=6.9,
                color=INK)
    ax.set_yticks([])
    ax.set_xlabel(xlabel, labelpad=4)
    ax.text(0.0, 1.10, domain, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.2, fontweight="bold", color=INK)
    ax.set_ylim(-0.48, max(ys) + 0.58)
    clean_axis(ax, grid="x")


def main() -> None:
    setup_style()
    widths = [1.0, 1.0, 1.0, 1.05, 1.15]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.12),
                             gridspec_kw={"width_ratios": widths})
    for ax, panel in zip(axes, PANELS):
        draw_panel(ax, *panel)
    fig.text(0.5, 0.025, "●  Standard attention     ", color=BASELINE,
             ha="right", va="bottom", fontsize=6.8)
    fig.text(0.5, 0.025, "     ●  MAA", color=PROPOSED,
             ha="left", va="bottom", fontsize=6.8, fontweight="bold")
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.31, top=0.84, wspace=0.62)
    save_figure(fig, "cross_domain_recovery")


if __name__ == "__main__":
    main()
