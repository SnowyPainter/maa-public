"""Minimal method overview for Mass-Aware Attention."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from common import BASELINE, GRID, INK, MUTED, PROPOSED, save_figure, setup_style


BLUE, ORANGE, GREEN = "#56B4E9", "#E69F00", "#009E73"
RED = "#C44E3F"


def arrow(ax, a, b, *, color=INK, lw=1.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10,
                                color=color, linewidth=lw, shrinkA=2, shrinkB=2))


def evidence_token(ax, x, y, color, height):
    ax.add_patch(FancyBboxPatch((x-.011, y-.019), .022, .038,
        boxstyle="round,pad=.001,rounding_size=.004", facecolor=color,
        edgecolor="white", linewidth=.7, alpha=.92, zorder=3))
    ax.plot([x, x], [y+.027, y+.027+height*.72], color=color,
            linewidth=2.5, solid_capstyle="round", zorder=2)


def evidence_set(ax, y, repeats, label):
    ax.text(.015, y+.02, label, ha="left", va="center", fontsize=8.8, weight="bold")
    x = .095
    colors, heights = (BLUE, ORANGE, GREEN), (.050, .082, .064)
    for rep in range(repeats):
        for color, height in zip(colors, heights):
            evidence_token(ax, x, y, color, height); x += .023
        x += .008


def aggregate(ax, x, y, radius, color, label):
    ax.scatter(x, y, s=300_000*radius**2, facecolor=color,
               edgecolor="white", linewidth=1.0, zorder=4)
    ax.text(x, y-radius-.045, label, ha="center", va="top", fontsize=7.8, color=color, weight="bold")


def main():
    setup_style()
    fig = plt.figure(figsize=(10.5, 3.25))
    ax = fig.add_axes((.025, .055, .95, .90))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")

    # Input evidence: algebraic replication, not a temporal timeline.
    ax.text(.02, .93, "Attended evidence", fontsize=7.4, weight="bold", color=MUTED)
    ax.text(.02, .865, "One weighted-value motif, replicated", fontsize=9.4, weight="bold")
    evidence_set(ax, .63, 1, r"$X$")
    evidence_set(ax, .34, 3, r"$X^{(3)}$")
    ax.text(.02, .12, r"$X^{(3)}=\mathrm{replicate}(X,3)$", fontsize=8.0, color=MUTED)

    # Quiet separator and two aligned comparison lanes.
    ax.plot([.345, .345], [.12, .90], color=GRID, lw=.8)
    lane_x, lane_w = .365, .615
    ax.add_patch(FancyBboxPatch((lane_x, .535), lane_w, .385,
        boxstyle="round,pad=.010,rounding_size=.018", facecolor="#F6F7F8",
        edgecolor="none", zorder=-4))
    ax.add_patch(FancyBboxPatch((lane_x, .075), lane_w, .385,
        boxstyle="round,pad=.010,rounding_size=.018", facecolor="#F2F7FB",
        edgecolor="none", zorder=-4))
    ax.plot([lane_x+.006]*2, [.555, .90], color=BASELINE, lw=2.2, solid_capstyle="round")
    ax.plot([lane_x+.006]*2, [.095, .44], color=PROPOSED, lw=2.2, solid_capstyle="round")
    # Join the two inputs first, then fork from one precisely aligned origin.
    join_x, fork_y = .318, .485
    ax.plot([.165, join_x], [.63, .63], color=GRID, lw=.85)
    ax.plot([.305, join_x], [.34, .34], color=GRID, lw=.85)
    ax.plot([join_x, join_x], [.34, .63], color=GRID, lw=.85)
    ax.scatter(join_x, fork_y, s=9, color=INK, zorder=4)
    arrow(ax, (join_x, fork_y), (.372, .70), color=BASELINE, lw=.9)
    arrow(ax, (join_x, fork_y), (.372, .275), color=PROPOSED, lw=.9)

    # Standard lane.
    ax.text(.39, .875, r"Standard attention  ·  $p=1$", fontsize=9.1, weight="bold")
    ax.text(.39, .79, "Exact unit-sum invariance", fontsize=7.3, color=MUTED)
    ax.text(.39, .665, r"$A_1(X)=\dfrac{\sum_i m_i v_i}{\Vert m\Vert_1}$", fontsize=9.2)
    ax.text(.39, .575, r"$A_1(X^{(3)})=A_1(X)$", fontsize=8.6, weight="bold")
    arrow(ax, (.65, .70), (.745, .70), color=BASELINE)
    aggregate(ax, .79, .70, .032, BASELINE, r"same aggregate")
    ax.scatter(.79, .70, s=28, marker="x", color=INK, lw=1.1, zorder=5)
    ax.text(.875, .70, "collision", ha="left", va="center", fontsize=7.8,
            color=RED, weight="bold")

    # Mass-Aware Attention lane.
    ax.text(.39, .415, r"Mass-Aware Attention  ·  $p>1$", fontsize=9.1, weight="bold")
    ax.text(.39, .33, "Coefficient mass becomes input-dependent", fontsize=7.3, color=PROPOSED)
    ax.text(.39, .205, r"$A_p(X)=\dfrac{\sum_i m_i v_i}{\Vert m\Vert_p}=g_p(\alpha)A_1(X)$",
            fontsize=8.7)
    ax.text(.39, .115, r"$A_p(X^{(3)})=3^{\,1-1/p}A_p(X)$", fontsize=8.2,
            weight="bold", color=PROPOSED)
    arrow(ax, (.72, .25), (.775, .25), color=PROPOSED)
    aggregate(ax, .81, .25, .021, PROPOSED, r"$A_p(X)$")
    ax.plot([.835, .905], [.25, .25], color=GRID, lw=1.1)
    aggregate(ax, .93, .25, .034, ORANGE, r"$A_p(X^{(3)})$")
    ax.text(.87, .088, "same direction  ·  different amplitude", ha="center",
            fontsize=6.4, color=PROPOSED, weight="bold")
    save_figure(fig, "method_overview")


if __name__ == "__main__":
    main()
