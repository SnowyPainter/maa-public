#!/usr/bin/env python3
"""Aggregate delayed-invariance 2x2 results and write a paper-facing report."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


HERE = Path(__file__).resolve().parent


def load_results(output: Path) -> pd.DataFrame:
    canonical = output / "invariance_curriculum_2_to_1p1_summary.csv"
    if canonical.exists():
        return pd.read_csv(canonical)
    main = pd.read_csv(output / "power_curriculum_2_to_1p1_summary.csv")
    graph = pd.read_csv(output / "power_curriculum_2_to_1p1_final_boundary_summary.csv")
    combined = pd.concat((main[main["model"] != "GraphMixer"], graph), ignore_index=True)
    combined.to_csv(canonical, index=False)
    return combined


def load_probe_results(output: Path) -> pd.DataFrame:
    canonical = output / "invariance_curriculum_2_to_1p1_probe_results.csv"
    if canonical.exists():
        return pd.read_csv(canonical)
    main = pd.read_csv(output / "power_curriculum_2_to_1p1_probe_results.csv")
    graph = pd.read_csv(output / "power_curriculum_2_to_1p1_final_boundary_probe_results.csv")
    combined = pd.concat((main[main["model"] != "GraphMixer"], graph), ignore_index=True)
    combined.to_csv(canonical, index=False)
    return combined


def signed_test(values: pd.Series) -> float:
    if np.allclose(values.to_numpy(), 0.0):
        return 1.0
    return float(wilcoxon(values, alternative="two-sided").pvalue)


def holm_adjust(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    total = len(pvalues)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (total - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def markdown_table(frame: pd.DataFrame, digits: int = 6) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{value:.{digits}f}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else Path.cwd() / args.output_dir
    frame = load_results(output)
    probe_frame = load_probe_results(output)
    frame["delta_context_win"] = frame["proposed_context_win"] - frame["baseline_context_win"]
    frame["delta_context_margin"] = frame["proposed_context_margin"] - frame["baseline_context_margin"]
    metrics = [
        ("AUC", "baseline_auc", "proposed_auc", "delta_auc"),
        ("Shared recovery (ExtraTrees)", None, None, "shared_et"),
        ("Beyond post-hoc (ExtraTrees)", None, None, "beyond_posthoc_et"),
        ("Shared recovery (linear)", None, None, "shared_ridge"),
        ("Beyond post-hoc (linear)", None, None, "beyond_posthoc_ridge"),
        ("History margin", "baseline_context_margin", "proposed_context_margin", "delta_context_margin"),
    ]
    probe_means = probe_frame.groupby(["probe", "cell"])["r2"].mean()
    recovery_means = {
        "Shared recovery (ExtraTrees)": (
            probe_means["extra_trees", "baseline_r"], probe_means["extra_trees", "proposed_r"]
        ),
        "Beyond post-hoc (ExtraTrees)": (
            probe_means["extra_trees", "baseline_rq"], probe_means["extra_trees", "proposed_rq"]
        ),
        "Shared recovery (linear)": (
            probe_means["ridge", "baseline_r"], probe_means["ridge", "proposed_r"]
        ),
        "Beyond post-hoc (linear)": (
            probe_means["ridge", "baseline_rq"], probe_means["ridge", "proposed_rq"]
        ),
    }
    rows = []
    raw_pvalues = []
    for label, baseline_column, proposed_column, column in metrics:
        values = frame[column]
        if baseline_column is None:
            baseline, proposed = recovery_means[label]
        else:
            baseline, proposed = frame[baseline_column].mean(), frame[proposed_column].mean()
        raw_pvalues.append(signed_test(values))
        rows.append(
            {
                "Metric": label,
                "Baseline": baseline,
                "Proposed": proposed,
                "Mean delta": values.mean(),
                "Relative change (%)": 100.0 * values.mean() / abs(baseline),
                "Median delta": values.median(),
                "Positive": f"{int((values > 0).sum())}/{len(values)} ({100.0 * (values > 0).mean():.1f}%)",
                "Wilcoxon p": raw_pvalues[-1],
            }
        )
    for row, adjusted in zip(rows, holm_adjust(raw_pvalues)):
        row["Holm p"] = adjusted
    aggregate = pd.DataFrame(rows)
    condition = frame.groupby(["model", "dataset"], sort=True)[
        ["baseline_auc", "delta_auc", "shared_et", "beyond_posthoc_et", "shared_ridge", "beyond_posthoc_ridge"]
    ].mean().reset_index()
    condition["relative_auc_pct"] = 100.0 * condition.delta_auc / condition.baseline_auc.abs()
    recovery_condition = []
    for (model, dataset), rows_for_condition in probe_frame.groupby(["model", "dataset"], sort=True):
        record = {"model": model, "dataset": dataset}
        for probe, suffix in (("extra_trees", "et"), ("ridge", "ridge")):
            values = rows_for_condition[rows_for_condition.probe.eq(probe)].groupby("cell").r2.mean()
            for effect, baseline_cell, proposed_cell in (
                ("shared", "baseline_r", "proposed_r"),
                ("beyond_posthoc", "baseline_rq", "proposed_rq"),
            ):
                baseline = float(values[baseline_cell])
                delta = float(values[proposed_cell] - baseline)
                record[f"baseline_{effect}_{suffix}"] = baseline
                record[f"relative_{effect}_{suffix}_pct"] = 100.0 * delta / abs(baseline)
        recovery_condition.append(record)
    condition = condition.merge(pd.DataFrame(recovery_condition), on=["model", "dataset"], how="left")
    probe_wide = probe_frame.pivot_table(
        index=["dataset", "model", "seed", "probe", "statistic"], columns="cell", values="r2"
    ).reset_index()
    probe_wide["delta_shared"] = probe_wide["proposed_r"] - probe_wide["baseline_r"]
    statistic_rows = []
    for probe, probe_rows in probe_wide.groupby("probe", sort=True):
        family = []
        for statistic, statistic_frame in probe_rows.groupby("statistic", sort=True):
            values = statistic_frame["delta_shared"]
            family.append(
                {
                    "probe": probe,
                    "statistic": statistic,
                    "mean_delta": values.mean(),
                    "median_delta": values.median(),
                    "positive": int((values > 0).sum()),
                    "conditions": len(values),
                    "wilcoxon_p": signed_test(values),
                }
            )
        adjusted = holm_adjust([row["wilcoxon_p"] for row in family])
        for row, pvalue in zip(family, adjusted):
            row["holm_within_probe"] = pvalue
        statistic_rows.extend(family)
    statistic = pd.DataFrame(statistic_rows)
    aggregate.to_csv(output / "invariance_curriculum_aggregate.csv", index=False)
    condition.to_csv(output / "invariance_curriculum_by_condition.csv", index=False)
    statistic.to_csv(output / "invariance_curriculum_by_statistic.csv", index=False)

    report = [
        "# Delayed-invariance training: aggregate results",
        "",
        "The final setting uses p=2 for the first third of training, linearly anneals to p=1.1 during the middle third, and keeps p=1.1 for the final third and inference. GraphMixer's internal token mixers remain unchanged; only its final temporal aggregation boundary is modified.",
        "",
        "## Overall paired effects (4 models x 3 datasets x 3 seeds)",
        "",
        markdown_table(aggregate),
        "",
        "## Mean paired effects by model and dataset",
        "",
        markdown_table(condition, digits=5),
        "",
        "## Shared-representation recovery by statistic",
        "",
        "Holm correction is applied across the eight statistics within each probe family.",
        "",
        markdown_table(statistic, digits=6),
        "",
        "## Explicit performance failures",
        "",
    ]
    failures = frame[frame["delta_auc"] < -0.02][["model", "dataset", "seed", "delta_auc"]]
    report.append(markdown_table(failures, digits=5) if len(failures) else "None.")
    report.extend(
        [
            "",
            "Shared recovery compares the same-dimensional hidden representation Z. Beyond-post-hoc compares (Z_P, c_P) against (Z_B, c_B), so a positive value cannot be explained by exposing the discarded normalization coordinates alone.",
            "",
        ]
    )
    (output / "invariance_curriculum_report.md").write_text("\n".join(report), encoding="utf-8")
    print(aggregate.to_string(index=False))
    print(condition.to_string(index=False))


if __name__ == "__main__":
    main()
