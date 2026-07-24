#!/usr/bin/env python3
"""Cluster-aware inference for fixed-p MAA effects.

The primary unit is a model--dataset cell after averaging its three seeds.
A crossed hierarchical bootstrap resamples models and datasets independently,
then resamples seeds within every selected model--dataset cell.
"""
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


METRICS = {
    "AUC": "delta_auc",
    "Shared ExtraTrees": "delta_shared_et",
    "Beyond-posthoc ExtraTrees": "delta_coordinate_et",
    "Shared linear": "delta_shared_linear",
    "Beyond-posthoc linear": "delta_coordinate_linear",
    "Context margin": "delta_margin",
}

def add_statistic_endpoint(
    effects: pd.DataFrame,
    probe_effects: pd.DataFrame,
    *,
    statistic: str,
    column: str,
) -> pd.DataFrame:
    selected = probe_effects[
        probe_effects["cell"].eq("r")
        & probe_effects["probe"].eq("ridge")
        & probe_effects["statistic"].eq(statistic)
    ]
    endpoint = selected.groupby(["model", "dataset", "seed"], as_index=False)["delta_r2"].mean()
    endpoint = endpoint.rename(columns={"delta_r2": column})
    return effects.merge(endpoint, on=["model", "dataset", "seed"], validate="one_to_one")


def crossed_bootstrap(
    effects: pd.DataFrame, columns: list[str], *, replicates: int, seed: int
) -> dict[str, np.ndarray]:
    models = effects["model"].drop_duplicates().to_numpy()
    datasets = effects["dataset"].drop_duplicates().to_numpy()
    lookup = {(model, dataset): rows for (model, dataset), rows in effects.groupby(["model", "dataset"])}
    rng = np.random.default_rng(seed)
    draws = {column: np.empty(replicates, dtype=float) for column in columns}
    for index in range(replicates):
        sampled_models = rng.choice(models, len(models), replace=True)
        sampled_datasets = rng.choice(datasets, len(datasets), replace=True)
        values = {column: [] for column in columns}
        for model in sampled_models:
            for dataset in sampled_datasets:
                cell = lookup[(model, dataset)]
                sampled = rng.integers(0, len(cell), len(cell))
                for column in columns:
                    values[column].append(cell[column].to_numpy(float)[sampled].mean())
        for column in columns:
            draws[column][index] = np.mean(values[column])
    return draws


def two_sided_bootstrap_p(draws: np.ndarray) -> float:
    denominator = len(draws) + 1
    lower = (np.count_nonzero(draws <= 0) + 1) / denominator
    upper = (np.count_nonzero(draws >= 0) + 1) / denominator
    return float(min(1.0, 2 * min(lower, upper)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--effects",
        type=Path,
        default=Path("experiments/normalization_completion/outputs/fixed_1p1_full/fixed_1p1_effects.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/normalization_completion/outputs/clustered_inference"),
    )
    parser.add_argument(
        "--probe-effects",
        type=Path,
        default=Path("experiments/normalization_completion/outputs/fixed_1p1_full/fixed_1p1_probe_effects.csv"),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_721)
    args = parser.parse_args()

    effects = pd.read_csv(args.effects)
    probe_effects = pd.read_csv(args.probe_effects)
    columns = list(METRICS.values())
    cells = effects.groupby(["model", "dataset"], as_index=False)[columns].mean()
    draws = crossed_bootstrap(effects, columns, replicates=args.bootstrap_replicates, seed=args.seed)

    rows = []
    for label, column in METRICS.items():
        values = cells[column].to_numpy(float)
        raw_p = float(wilcoxon(values, alternative="two-sided").pvalue)
        low, high = np.quantile(draws[column], [0.025, 0.975])
        rows.append({
            "metric": label,
            "column": column,
            "mean_delta": float(values.mean()),
            "positive_cells": int(np.count_nonzero(values > 0)),
            "cells": len(values),
            "cell_wilcoxon_p": raw_p,
            "hierarchical_bootstrap_low": float(low),
            "hierarchical_bootstrap_high": float(high),
            "hierarchical_bootstrap_p": two_sided_bootstrap_p(draws[column]),
            "bootstrap_replicates": args.bootstrap_replicates,
        })
    adjusted = holm_adjust([row["cell_wilcoxon_p"] for row in rows])
    for row, value in zip(rows, adjusted):
        row["cell_wilcoxon_holm_p"] = value

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    cells.to_csv(args.output_dir / "model_dataset_cell_effects.csv", index=False)
    result.to_csv(args.output_dir / "clustered_inference.csv", index=False)
    print(result.to_string(index=False))

    shared = probe_effects[probe_effects["cell"].eq("r")]
    statistic_wide = shared.pivot_table(
        index=["model", "dataset", "seed"],
        columns=["probe", "statistic"],
        values="delta_r2",
    )
    statistic_wide.columns = [f"{probe}__{statistic}" for probe, statistic in statistic_wide.columns]
    statistic_wide = statistic_wide.reset_index()
    statistic_columns = [column for column in statistic_wide if "__" in column]
    statistic_draws = crossed_bootstrap(
        statistic_wide, statistic_columns, replicates=args.bootstrap_replicates, seed=args.seed + 1
    )
    statistic_rows = []
    for probe in sorted(shared["probe"].unique()):
        family = []
        for statistic in sorted(shared["statistic"].unique()):
            column = f"{probe}__{statistic}"
            values = statistic_wide.groupby(["model", "dataset"])[column].mean().to_numpy(float)
            raw_p = 1.0 if np.allclose(values, 0) else float(wilcoxon(values).pvalue)
            low, high = np.quantile(statistic_draws[column], [0.025, 0.975])
            family.append({
                "probe": probe,
                "statistic": statistic,
                "mean_delta": float(values.mean()),
                "positive_cells": int(np.count_nonzero(values > 0)),
                "cells": len(values),
                "cell_wilcoxon_p": raw_p,
                "hierarchical_bootstrap_low": float(low),
                "hierarchical_bootstrap_high": float(high),
                "hierarchical_bootstrap_p": two_sided_bootstrap_p(statistic_draws[column]),
            })
        for row, value in zip(family, holm_adjust([row["cell_wilcoxon_p"] for row in family])):
            row["cell_wilcoxon_holm_p"] = value
        statistic_rows.extend(family)
    statistic_result = pd.DataFrame(statistic_rows)
    statistic_result.to_csv(args.output_dir / "statistic_inference.csv", index=False)
    print("\nStatistic-wise inference\n", statistic_result.to_string(index=False))


if __name__ == "__main__":
    main()
