#!/usr/bin/env python3
"""Evaluate fixed p=1.1 against the validated p=1 baseline over 36 conditions."""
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
from experiments.normalization_completion.analyze_schedule_ablation import holm_adjust  # noqa: E402


def test(values: pd.Series) -> float:
    values = values.dropna().to_numpy(float)
    return 1.0 if np.allclose(values, 0) else float(wilcoxon(values).pvalue)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-dir", type=Path, default=Path("experiments/normalization_completion/outputs/corrected"))
    parser.add_argument("--fixed-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/normalization_completion/outputs/fixed_1p1_full"))
    args = parser.parse_args()
    resolve = lambda path: path if path.is_absolute() else ROOT / path
    main_dir = resolve(args.main_dir)
    main_summary = pd.read_csv(main_dir / "invariance_curriculum_2_to_1p1_summary.csv")
    main_probes = pd.read_csv(main_dir / "invariance_curriculum_2_to_1p1_probe_results.csv")
    fixed_summary = []; fixed_probes = []
    for directory in args.fixed_runs:
        directory = resolve(directory)
        fixed_summary.append(pd.read_csv(directory / "summary.csv"))
        fixed_probes.append(pd.read_csv(directory / "probe_results.csv"))
    fixed_summary = pd.concat(fixed_summary, ignore_index=True)
    if "output_l2_normalize" in fixed_summary:
        control = fixed_summary.output_l2_normalize.astype("boolean").fillna(False).astype(bool)
        fixed_summary = fixed_summary[~control]
    fixed_summary = fixed_summary[fixed_summary.schedule.eq("fixed_1p1")]
    fixed_summary = fixed_summary.drop_duplicates(["model", "dataset", "seed"])
    fixed_probes = pd.concat(fixed_probes, ignore_index=True)
    if "output_l2_normalize" in fixed_probes:
        control = fixed_probes.output_l2_normalize.astype("boolean").fillna(False).astype(bool)
        fixed_probes = fixed_probes[~control]
    fixed_probes = fixed_probes[fixed_probes.schedule.eq("fixed_1p1")].drop_duplicates(
        ["model", "dataset", "seed", "cell", "probe", "statistic"]
    )
    if len(fixed_summary) != 36:
        raise SystemExit(f"expected 36 fixed-power conditions, found {len(fixed_summary)}")

    base_probe = main_probes[main_probes.cell.isin(["baseline_r", "baseline_rq"])].copy()
    mapping = {"baseline_r": "r", "baseline_rq": "rq"}; base_probe["cell"] = base_probe.cell.map(mapping)
    keys = ["model", "dataset", "seed", "cell", "probe", "statistic"]
    paired_probe = fixed_probes[keys + ["r2"]].merge(
        base_probe[keys + ["r2"]], on=keys, suffixes=("_fixed", "_baseline")
    )
    paired_probe["delta_r2"] = paired_probe.r2_fixed - paired_probe.r2_baseline

    means = paired_probe.groupby(["model", "dataset", "seed", "cell", "probe"])[
        ["r2_fixed", "r2_baseline", "delta_r2"]
    ].mean().reset_index()
    wide = means.pivot(index=["model", "dataset", "seed"], columns=["cell", "probe"])
    records = []
    baseline_summary = main_summary.set_index(["model", "dataset", "seed"])
    for row in fixed_summary.itertuples():
        key = (row.model, row.dataset, int(row.seed))
        base = baseline_summary.xs(key); probe = wide.xs(key)
        records.append({
            "model": row.model, "dataset": row.dataset, "seed": row.seed,
            "baseline_auc": base.baseline_auc, "fixed_auc": row.auc, "delta_auc": row.auc - base.baseline_auc,
            "baseline_margin": base.baseline_context_margin, "fixed_margin": row.context_margin,
            "delta_margin": row.context_margin - base.baseline_context_margin,
            "baseline_shared_et": probe["r2_baseline", "r", "extra_trees"],
            "fixed_shared_et": probe["r2_fixed", "r", "extra_trees"],
            "delta_shared_et": probe["delta_r2", "r", "extra_trees"],
            "baseline_shared_linear": probe["r2_baseline", "r", "ridge"],
            "fixed_shared_linear": probe["r2_fixed", "r", "ridge"],
            "delta_shared_linear": probe["delta_r2", "r", "ridge"],
            "baseline_coordinate_et": probe["r2_baseline", "rq", "extra_trees"],
            "fixed_coordinate_et": probe["r2_fixed", "rq", "extra_trees"],
            "delta_coordinate_et": probe["delta_r2", "rq", "extra_trees"],
            "baseline_coordinate_linear": probe["r2_baseline", "rq", "ridge"],
            "fixed_coordinate_linear": probe["r2_fixed", "rq", "ridge"],
            "delta_coordinate_linear": probe["delta_r2", "rq", "ridge"],
        })
    effects = pd.DataFrame(records)
    output = resolve(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    effects.to_csv(output / "fixed_1p1_effects.csv", index=False)
    paired_probe.to_csv(output / "fixed_1p1_probe_effects.csv", index=False)

    metric_specs = [
        ("AUC", "baseline_auc", "fixed_auc", "delta_auc"),
        ("Shared ExtraTrees", "baseline_shared_et", "fixed_shared_et", "delta_shared_et"),
        ("Shared linear", "baseline_shared_linear", "fixed_shared_linear", "delta_shared_linear"),
        ("Coordinate ExtraTrees", "baseline_coordinate_et", "fixed_coordinate_et", "delta_coordinate_et"),
        ("Coordinate linear", "baseline_coordinate_linear", "fixed_coordinate_linear", "delta_coordinate_linear"),
        ("History margin", "baseline_margin", "fixed_margin", "delta_margin"),
    ]
    aggregate = []
    for label, baseline, fixed, delta in metric_specs:
        values = effects[delta]
        aggregate.append({"metric": label, "baseline": effects[baseline].mean(), "fixed": effects[fixed].mean(),
                          "mean_delta": values.mean(), "relative_pct": 100 * values.mean() / abs(effects[baseline].mean()),
                          "positive": int((values > 0).sum()), "conditions": len(values), "wilcoxon_p": test(values)})
    adjusted = holm_adjust([row["wilcoxon_p"] for row in aggregate])
    for row, pvalue in zip(aggregate, adjusted): row["holm_p"] = pvalue
    pd.DataFrame(aggregate).to_csv(output / "fixed_1p1_aggregate.csv", index=False)

    condition = effects.groupby(["model", "dataset"], as_index=False)[[spec[3] for spec in metric_specs]].mean()
    condition.to_csv(output / "fixed_1p1_by_condition.csv", index=False)
    statistics = []
    shared = paired_probe[paired_probe.cell.eq("r")]
    for probe, family in shared.groupby("probe"):
        for statistic, values in family.groupby("statistic"):
            delta = values.delta_r2
            statistics.append({"probe": probe, "statistic": statistic, "mean_delta": delta.mean(),
                               "positive": int((delta > 0).sum()), "conditions": len(delta), "wilcoxon_p": test(delta)})
    stats = pd.DataFrame(statistics); stats["holm_within_probe"] = 1.0
    for _, indices in stats.groupby("probe").groups.items():
        stats.loc[indices, "holm_within_probe"] = holm_adjust(stats.loc[indices, "wilcoxon_p"].tolist())
    stats.to_csv(output / "fixed_1p1_by_statistic.csv", index=False)
    print(pd.DataFrame(aggregate).to_string(index=False)); print(condition.to_string(index=False))


if __name__ == "__main__":
    main()
