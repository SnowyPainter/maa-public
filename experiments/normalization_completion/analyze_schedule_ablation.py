#!/usr/bin/env python3
"""Combine reused main cells and pilot schedule runs into the core ablation."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[2]
PILOT = {
    ("CRAFT", "lastfm"), ("CRAFT", "wikipedia"),
    ("TGAT", "mooc"), ("GraphMixer", "lastfm"),
}


def signed_test(values: pd.Series) -> float:
    values = values.dropna().to_numpy(float)
    if not len(values) or np.allclose(values, 0):
        return 1.0
    return float(wilcoxon(values, alternative="two-sided").pvalue)


def holm_adjust(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def bootstrap_main(main_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(main_dir / "invariance_curriculum_2_to_1p1_summary.csv")
    probes = pd.read_csv(main_dir / "invariance_curriculum_2_to_1p1_probe_results.csv")
    summary = summary[[ (model, dataset) in PILOT for model, dataset in zip(summary.model, summary.dataset) ]]
    probes = probes[[ (model, dataset) in PILOT for model, dataset in zip(probes.model, probes.dataset) ]]
    rows = []
    for row in summary.itertuples():
        common = {"model": row.model, "dataset": row.dataset, "seed": row.seed}
        rows.extend([
            {**common, "schedule": "fixed_1", "evaluation_power": 1.0,
             "auc": row.baseline_auc, "context_margin": row.baseline_context_margin},
            {**common, "schedule": "forward", "evaluation_power": 1.1,
             "auc": row.proposed_auc, "context_margin": row.proposed_context_margin},
        ])
    result = pd.DataFrame(rows)
    probe_rows = []
    mapping = {
        "baseline_r": ("fixed_1", 1.0, "r"), "baseline_rq": ("fixed_1", 1.0, "rq"),
        "proposed_r": ("forward", 1.1, "r"), "proposed_rq": ("forward", 1.1, "rq"),
    }
    for row in probes.itertuples(index=False):
        schedule, power, cell = mapping[row.cell]
        record = row._asdict()
        record.update(schedule=schedule, evaluation_power=power, cell=cell)
        probe_rows.append(record)
    probe_result = pd.DataFrame(probe_rows)
    means = probe_result.groupby(
        ["model", "dataset", "seed", "schedule", "evaluation_power", "cell", "probe"]
    ).r2.mean().unstack(["cell", "probe"])
    for cell, probe, name in (
        ("r", "extra_trees", "shared_et"), ("r", "ridge", "shared_ridge"),
        ("rq", "extra_trees", "with_coordinate_et"), ("rq", "ridge", "with_coordinate_ridge"),
    ):
        result = result.merge(means[cell, probe].rename(name).reset_index(),
                              on=["model", "dataset", "seed", "schedule", "evaluation_power"])
    return result, probe_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-dir", type=Path, default=Path("experiments/normalization_completion/outputs/corrected"))
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/normalization_completion/outputs/schedule_ablation"))
    args = parser.parse_args()
    main_dir = args.main_dir if args.main_dir.is_absolute() else ROOT / args.main_dir
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    summary, probes = bootstrap_main(main_dir)
    for directory in args.runs:
        directory = directory if directory.is_absolute() else ROOT / directory
        summary = pd.concat([summary, pd.read_csv(directory / "summary.csv")], ignore_index=True)
        probes = pd.concat([probes, pd.read_csv(directory / "probe_results.csv")], ignore_index=True)
    summary = summary.drop_duplicates(["model", "dataset", "seed", "schedule", "evaluation_power"])
    probes = probes.drop_duplicates([
        "model", "dataset", "seed", "schedule", "evaluation_power", "cell", "probe", "statistic"
    ])
    summary["variant"] = summary.schedule
    summary.loc[summary.schedule.eq("reverse") & summary.evaluation_power.eq(1.1), "variant"] = "reverse_at_1p1"
    summary.loc[summary.schedule.eq("reverse") & summary.evaluation_power.eq(2.0), "variant"] = "reverse_native"
    probes["variant"] = probes.schedule
    probes.loc[probes.schedule.eq("reverse") & probes.evaluation_power.eq(1.1), "variant"] = "reverse_at_1p1"
    probes.loc[probes.schedule.eq("reverse") & probes.evaluation_power.eq(2.0), "variant"] = "reverse_native"

    baseline = summary[summary.variant.eq("fixed_1")][
        ["model", "dataset", "seed", "auc", "shared_et", "shared_ridge", "with_coordinate_et",
         "with_coordinate_ridge", "context_margin"]
    ].rename(columns=lambda value: value if value in {"model", "dataset", "seed"} else f"baseline_{value}")
    effects = summary.merge(baseline, on=["model", "dataset", "seed"])
    metrics = ["auc", "shared_et", "shared_ridge", "with_coordinate_et", "with_coordinate_ridge", "context_margin"]
    for metric in metrics:
        effects[f"delta_{metric}"] = effects[metric] - effects[f"baseline_{metric}"]
    effects.to_csv(output / "schedule_effects.csv", index=False)
    probes.to_csv(output / "schedule_probe_results.csv", index=False)

    condition = effects.groupby(["model", "dataset", "variant"], as_index=False)[
        [f"delta_{metric}" for metric in metrics]
    ].mean()
    condition.to_csv(output / "schedule_by_condition.csv", index=False)

    comparisons = []
    indexed = summary.set_index(["model", "dataset", "seed", "variant"])
    for left, right, label in (
        ("forward", "fixed_1p1", "forward_minus_fixed_1p1"),
        ("forward", "reverse_at_1p1", "forward_minus_reverse_at_1p1"),
        ("forward", "reverse_native", "forward_minus_reverse_native"),
    ):
        for metric in metrics:
            values = indexed.xs(left, level="variant")[metric] - indexed.xs(right, level="variant")[metric]
            comparisons.append({
                "comparison": label, "metric": metric, "mean_delta": values.mean(),
                "median_delta": values.median(), "positive": int((values > 0).sum()),
                "conditions": len(values), "wilcoxon_p": signed_test(values),
            })
    comparison_frame = pd.DataFrame(comparisons)
    comparison_frame["holm_within_comparison"] = 1.0
    for comparison, indices in comparison_frame.groupby("comparison").groups.items():
        comparison_frame.loc[indices, "holm_within_comparison"] = holm_adjust(
            comparison_frame.loc[indices, "wilcoxon_p"].tolist()
        )
    comparison_frame.to_csv(output / "schedule_comparisons.csv", index=False)

    probe_wide = probes.pivot_table(
        index=["model", "dataset", "seed", "probe", "statistic"], columns="variant", values="r2"
    ).reset_index()
    statistic_rows = []
    for probe, rows in probe_wide.groupby("probe"):
        for statistic, values in rows.groupby("statistic"):
            for right, label in (("fixed_1p1", "forward_minus_fixed_1p1"),
                                 ("reverse_at_1p1", "forward_minus_reverse_at_1p1")):
                delta = values.forward - values[right]
                statistic_rows.append({
                    "comparison": label, "probe": probe, "statistic": statistic,
                    "mean_delta": delta.mean(), "positive": int((delta > 0).sum()),
                    "conditions": len(delta), "wilcoxon_p": signed_test(delta),
                })
    statistic_frame = pd.DataFrame(statistic_rows)
    statistic_frame["holm_within_probe_comparison"] = 1.0
    for _, indices in statistic_frame.groupby(["comparison", "probe"]).groups.items():
        statistic_frame.loc[indices, "holm_within_probe_comparison"] = holm_adjust(
            statistic_frame.loc[indices, "wilcoxon_p"].tolist()
        )
    statistic_frame.to_csv(output / "schedule_by_statistic.csv", index=False)
    print(condition.to_string(index=False))
    print(comparison_frame.to_string(index=False))


if __name__ == "__main__":
    main()
