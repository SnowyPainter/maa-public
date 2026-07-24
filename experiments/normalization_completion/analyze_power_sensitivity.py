#!/usr/bin/env python3
"""Analyze fixed-power sensitivity and the history-amplitude control."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.normalization_completion.analyze_schedule_ablation import bootstrap_main, holm_adjust


def test(values: pd.Series) -> float:
    values = values.dropna().to_numpy(float)
    return 1.0 if not len(values) or np.allclose(values, 0) else float(wilcoxon(values).pvalue)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-dir", type=Path, default=Path("experiments/normalization_completion/outputs/corrected"))
    parser.add_argument("--base-runs", type=Path, required=True)
    parser.add_argument("--sensitivity-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--control-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/normalization_completion/outputs/power_sensitivity"))
    args = parser.parse_args()
    resolve = lambda path: path if path.is_absolute() else ROOT / path
    summary, probes = bootstrap_main(resolve(args.main_dir))
    for directory in [args.base_runs, *args.sensitivity_runs, *args.control_runs]:
        directory = resolve(directory)
        summary = pd.concat([summary, pd.read_csv(directory / "summary.csv")], ignore_index=True)
        probes = pd.concat([probes, pd.read_csv(directory / "probe_results.csv")], ignore_index=True)
    if "output_l2_normalize" not in summary:
        summary["output_l2_normalize"] = False
    summary.output_l2_normalize = summary.output_l2_normalize.astype("boolean").fillna(False).astype(bool)
    if "output_l2_normalize" not in probes:
        probes["output_l2_normalize"] = False
    probes.output_l2_normalize = probes.output_l2_normalize.astype("boolean").fillna(False).astype(bool)
    summary["variant"] = summary.schedule
    summary.loc[summary.output_l2_normalize, "variant"] += "_l2"
    probes["variant"] = probes.schedule
    probes.loc[probes.output_l2_normalize, "variant"] += "_l2"
    summary = summary.drop_duplicates(["model", "dataset", "seed", "variant", "evaluation_power"])
    probes = probes.drop_duplicates(["model", "dataset", "seed", "variant", "evaluation_power", "cell", "probe", "statistic"])

    keep = ["fixed_1", "fixed_1_l2", "fixed_1p02", "fixed_1p05", "fixed_1p1", "fixed_1p2", "fixed_2", "fixed_1p1_l2"]
    summary = summary[summary.variant.isin(keep)]
    probes = probes[probes.variant.isin(keep)]
    output = resolve(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "power_summary.csv", index=False)
    probes.to_csv(output / "power_probe_results.csv", index=False)

    aggregate = summary.groupby("variant", as_index=False).agg(
        auc=("auc", "mean"), auc_std=("auc", "std"),
        shared_linear=("shared_ridge", "mean"), shared_linear_std=("shared_ridge", "std"),
        shared_et=("shared_et", "mean"), shared_et_std=("shared_et", "std"),
        coordinate_linear=("with_coordinate_ridge", "mean"),
        history_margin=("context_margin", "mean"), history_margin_std=("context_margin", "std"),
    )
    baseline = aggregate[aggregate.variant.eq("fixed_1")].iloc[0]
    for metric in ("auc", "shared_linear", "shared_et", "coordinate_linear", "history_margin"):
        aggregate[f"delta_{metric}"] = aggregate[metric] - baseline[metric]
    aggregate.to_csv(output / "power_aggregate.csv", index=False)

    indexed = summary.set_index(["model", "dataset", "seed", "variant"])
    sensitivity_rows = []
    sensitivity_metrics = ["auc", "shared_ridge", "with_coordinate_ridge", "shared_et", "context_margin"]
    for variant in ("fixed_1p02", "fixed_1p05", "fixed_1p1", "fixed_1p2", "fixed_2"):
        family = []
        for metric in sensitivity_metrics:
            delta = indexed.xs(variant, level="variant")[metric] - indexed.xs("fixed_1", level="variant")[metric]
            family.append({"variant": variant, "metric": metric, "mean_delta": delta.mean(),
                           "positive": int((delta > 0).sum()), "conditions": len(delta), "wilcoxon_p": test(delta)})
        adjusted = holm_adjust([row["wilcoxon_p"] for row in family])
        for row, pvalue in zip(family, adjusted):
            row["holm_within_power"] = pvalue
        sensitivity_rows.extend(family)
    pd.DataFrame(sensitivity_rows).to_csv(output / "power_paired_tests.csv", index=False)

    comparisons = []
    metrics = ["auc", "shared_ridge", "with_coordinate_ridge", "shared_et", "context_margin"]
    for left, right, label in (
        ("fixed_1p1", "fixed_1", "p1p1_minus_p1"),
        ("fixed_1_l2", "fixed_1", "p1_l2_minus_p1"),
        ("fixed_1p1_l2", "fixed_1_l2", "p1p1_l2_minus_p1_l2"),
        ("fixed_1p1_l2", "fixed_1p1", "l2_minus_uncontrolled_p1p1"),
    ):
        for metric in metrics:
            delta = indexed.xs(left, level="variant")[metric] - indexed.xs(right, level="variant")[metric]
            comparisons.append({"comparison": label, "metric": metric, "mean_delta": delta.mean(),
                                "positive": int((delta > 0).sum()), "conditions": len(delta), "wilcoxon_p": test(delta)})
    comparison = pd.DataFrame(comparisons)
    comparison["holm_within_comparison"] = 1.0
    for _, indices in comparison.groupby("comparison").groups.items():
        comparison.loc[indices, "holm_within_comparison"] = holm_adjust(comparison.loc[indices, "wilcoxon_p"].tolist())
    comparison.to_csv(output / "amplitude_control_comparisons.csv", index=False)

    wide = probes[probes.cell.eq("r")].pivot_table(
        index=["model", "dataset", "seed", "probe", "statistic"], columns="variant", values="r2"
    ).reset_index()
    rows = []
    for probe, family in wide.groupby("probe"):
        for statistic, values in family.groupby("statistic"):
            for variant, baseline_variant in (("fixed_1p1", "fixed_1"), ("fixed_1p1_l2", "fixed_1_l2")):
                delta = values[variant] - values[baseline_variant]
                rows.append({"variant": variant, "probe": probe, "statistic": statistic,
                             "mean_delta": delta.mean(), "positive": int((delta > 0).sum()),
                             "conditions": len(delta), "wilcoxon_p": test(delta)})
    statistic = pd.DataFrame(rows)
    statistic["holm_within_probe_variant"] = 1.0
    for _, indices in statistic.groupby(["variant", "probe"]).groups.items():
        statistic.loc[indices, "holm_within_probe_variant"] = holm_adjust(statistic.loc[indices, "wilcoxon_p"].tolist())
    statistic.to_csv(output / "amplitude_control_by_statistic.csv", index=False)
    print(aggregate.to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
