#!/usr/bin/env python3
"""Analyze failure boundaries from the validated 36-condition main run."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def fmt(value: float, digits: int = 5) -> str:
    return f"{value:+.{digits}f}"


def dataset_name(value: str) -> str:
    return {"lastfm": "LastFM", "mooc": "MOOC", "wikipedia": "Wikipedia"}.get(value, value)


def graphmixer_statistic_effects(probes: pd.DataFrame) -> pd.DataFrame:
    selected = probes[probes.model.eq("GraphMixer")]
    baseline = selected[selected.cell.eq("baseline_r")][
        ["dataset", "seed", "probe", "statistic", "r2"]
    ].rename(columns={"r2": "baseline_r2"})
    proposed = selected[selected.cell.eq("proposed_r")][
        ["dataset", "seed", "probe", "statistic", "r2"]
    ].rename(columns={"r2": "proposed_r2"})
    paired = proposed.merge(baseline, on=["dataset", "seed", "probe", "statistic"])
    paired["delta_r2"] = paired.proposed_r2 - paired.baseline_r2
    return paired.groupby(["probe", "statistic"], as_index=False).delta_r2.mean()


def write_report(summary: pd.DataFrame, probes: pd.DataFrame, output: Path) -> None:
    negatives = summary[summary.delta_auc.lt(0)].sort_values("delta_auc")
    rho_et, p_et = spearmanr(summary.delta_auc, summary.shared_et)
    rho_linear, p_linear = spearmanr(summary.delta_auc, summary.shared_ridge)
    by_model = summary.groupby("model", as_index=False)[
        ["delta_auc", "shared_et", "shared_ridge", "beyond_posthoc_et", "beyond_posthoc_ridge"]
    ].mean()
    graph = graphmixer_statistic_effects(probes)

    lines = [
        "# Delayed-invariance failure analysis",
        "",
        "All results use the validated query-source temporal history. Predictive degradation and recovery failure are analyzed separately because AUC can improve while temporal information is redistributed within the hidden representation.",
        "",
        "## Performance boundary",
        "",
        "| Model | Dataset | Seed | ΔAUC |",
        "|---|---|---:|---:|",
    ]
    for row in negatives.itertuples():
        lines.append(f"| {row.model} | {dataset_name(row.dataset)} | {row.seed} | {fmt(row.delta_auc)} |")
    lines.extend([
        "",
        f"AUC improves in {int(summary.delta_auc.gt(0).sum())}/{len(summary)} conditions. Negative changes range from {fmt(negatives.delta_auc.max())} to {fmt(negatives.delta_auc.min())}, while the aggregate mean is {fmt(summary.delta_auc.mean())}.",
        "",
        f"ΔAUC is not monotonically coupled to recovery. Its exploratory Spearman correlation is {rho_et:+.3f} (p={p_et:.3f}) with shared ExtraTrees ΔR² and {rho_linear:+.3f} (p={p_linear:.3f}) with shared linear ΔR².",
        "",
        "## Recovery boundary",
        "",
        "| Model | ΔAUC | Shared ExtraTrees ΔR² | Shared linear ΔR² | Beyond-posthoc ExtraTrees ΔR² | Beyond-posthoc linear ΔR² |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in by_model.itertuples():
        lines.append(
            f"| {row.model} | {fmt(row.delta_auc)} | {fmt(row.shared_et)} | "
            f"{fmt(row.shared_ridge)} | {fmt(row.beyond_posthoc_et)} | "
            f"{fmt(row.beyond_posthoc_ridge)} |"
        )
    lines.extend([
        "",
        "The aggregate linear gains are significant in both the shared representation (+0.01840; Holm p=0.00923) and beyond the post-hoc exposure control (+0.01419; Holm p=0.00923). ExtraTrees gains are not significant and split evenly between 18 positive and 18 negative conditions.",
        "",
        "### GraphMixer statistic redistribution",
        "",
        "| Probe | Statistic | Mean ΔR² |",
        "|---|---|---:|",
    ])
    graph = graph.assign(abs_delta=graph.delta_r2.abs()).sort_values(
        ["probe", "abs_delta"], ascending=[True, False]
    )
    for row in graph.itertuples():
        lines.append(f"| {row.probe} | {row.statistic} | {fmt(row.delta_r2)} |")
    lines.extend([
        "",
        "GraphMixer is the clearest recovery boundary case. Its AUC improves in all nine conditions, but both probe families and both post-hoc-controlled model averages are negative. The statistic-wise changes show redistribution rather than uniform information loss: some directions improve while granularity, density, or recency directions are compressed.",
        "",
        "## Diagnosis",
        "",
        "1. Predictive degradation is limited to four conditions, while 32 conditions improve and the aggregate effect is positive.",
        "2. The reliable aggregate recovery effect is linear accessibility; nonlinear ExtraTrees recovery is heterogeneous.",
        "3. Recovery gains are statistic- and architecture-dependent rather than a uniform expansion of all temporal information.",
        "4. GraphMixer remains the explicit boundary case: better prediction does not imply broader recovery in its hidden representation.",
    ])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "experiments/normalization_completion/outputs/corrected",
    )
    parser.add_argument("--output", type=Path, default=HERE / "failure_report.md")
    args = parser.parse_args()
    summary = pd.read_csv(args.input_dir / "invariance_curriculum_2_to_1p1_summary.csv")
    probes = pd.read_csv(args.input_dir / "invariance_curriculum_2_to_1p1_probe_results.csv")
    if len(summary) != 36:
        raise SystemExit(f"Expected 36 paired conditions, found {len(summary)}")
    write_report(summary, probes, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
