#!/usr/bin/env python3
"""Select MAA power on non-held-out tasks and evaluate on held-out tasks.

We report an AUC-only control and the paper-aligned rule that maximizes linear
recovery subject to non-decreasing selection-fold AUC.  No metric from the
held-out task participates in either selection rule.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[2]
POWER_BY_VARIANT = {
    "fixed_1": 1.0,
    "fixed_1p02": 1.02,
    "fixed_1p05": 1.05,
    "fixed_1p1": 1.1,
    "fixed_1p2": 1.2,
    "fixed_2": 2.0,
}
CANDIDATES = [1.02, 1.05, 1.1, 1.2, 2.0]
KEYS = ["model", "dataset", "seed"]
METRICS = ["auc", "shared_ridge", "with_coordinate_ridge", "shared_et", "context_margin"]


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def safe_wilcoxon(values: pd.Series) -> float:
    array = values.dropna().to_numpy(float)
    if not len(array) or np.allclose(array, 0.0):
        return 1.0
    return float(wilcoxon(array, alternative="two-sided").pvalue)


def base_grid(effects_path: Path) -> pd.DataFrame:
    effects = pd.read_csv(effects_path)
    baseline = effects[KEYS].copy()
    baseline["power"] = 1.0
    baseline["auc"] = effects.baseline_auc
    baseline["shared_ridge"] = effects.baseline_shared_linear
    baseline["with_coordinate_ridge"] = effects.baseline_coordinate_linear
    baseline["shared_et"] = effects.baseline_shared_et
    baseline["context_margin"] = effects.baseline_margin

    fixed = effects[KEYS].copy()
    fixed["power"] = 1.1
    fixed["auc"] = effects.fixed_auc
    fixed["shared_ridge"] = effects.fixed_shared_linear
    fixed["with_coordinate_ridge"] = effects.fixed_coordinate_linear
    fixed["shared_et"] = effects.fixed_shared_et
    fixed["context_margin"] = effects.fixed_margin
    return pd.concat([baseline, fixed], ignore_index=True)


def load_sweeps(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path / "summary.csv")
        if "output_l2_normalize" in frame:
            is_control = frame.output_l2_normalize.astype("boolean").fillna(False).astype(bool)
            frame = frame[~is_control]
        frame = frame[frame.schedule.isin(POWER_BY_VARIANT)]
        frame = frame.assign(power=frame.schedule.map(POWER_BY_VARIANT))
        frames.append(frame[KEYS + ["power"] + METRICS])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def choose_power(selection: pd.DataFrame, policy: str) -> tuple[float, pd.DataFrame]:
    candidates = selection[selection.power.isin(CANDIDATES)]
    trace = candidates.groupby("power", as_index=False)[["auc", "shared_ridge"]].mean()
    baseline_auc = float(selection[selection.power.eq(1.0)].auc.mean())
    trace["auc_feasible"] = trace.auc.ge(baseline_auc)
    if policy == "auc":
        trace = trace.sort_values(["auc", "power"], ascending=[False, True])
    elif policy == "recovery_subject_to_auc":
        feasible = trace[trace.auc_feasible]
        if feasible.empty:
            feasible = trace
        order = feasible.sort_values(["shared_ridge", "auc", "power"], ascending=[False, False, True]).index
        trace = pd.concat([trace.loc[order], trace.drop(order)]).drop_duplicates("power")
    else:
        raise ValueError(f"unknown selection policy: {policy}")
    return float(trace.iloc[0].power), trace


def evaluate_scheme(grid: pd.DataFrame, held_column: str, policy: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = grid[grid.power.eq(1.0)].set_index(KEYS)
    traces, effects = [], []
    for held_value in sorted(grid[held_column].unique()):
        selection = grid[grid[held_column].ne(held_value)]
        selected_power, trace = choose_power(selection, policy)
        trace = trace.assign(scheme=f"leave-one-{held_column}-out", policy=policy, held_out=held_value,
                             selected_power=selected_power)
        traces.append(trace)

        held = grid[grid[held_column].eq(held_value) & grid.power.eq(selected_power)].copy()
        held = held.set_index(KEYS)
        for key, row in held.iterrows():
            record = dict(zip(KEYS, key))
            record.update(scheme=f"leave-one-{held_column}-out", policy=policy, held_out=held_value,
                          selected_power=selected_power)
            for metric in METRICS:
                record[f"baseline_{metric}"] = float(baseline.loc[key, metric])
                record[f"selected_{metric}"] = float(row[metric])
                record[f"delta_{metric}"] = float(row[metric] - baseline.loc[key, metric])
            effects.append(record)
    return pd.concat(traces, ignore_index=True), pd.DataFrame(effects)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--effects",
        type=Path,
        default=Path("experiments/normalization_completion/outputs/fixed_1p1_full/fixed_1p1_effects.csv"),
    )
    parser.add_argument("--sweep-runs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/normalization_completion/outputs/leave_one_out_power"),
    )
    args = parser.parse_args()

    grid = pd.concat(
        [base_grid(resolve(args.effects)), load_sweeps([resolve(path) for path in args.sweep_runs])],
        ignore_index=True,
    ).drop_duplicates(KEYS + ["power"], keep="last")
    expected = len(grid[KEYS].drop_duplicates())
    counts = grid.groupby("power").size()
    missing = {power: expected - int(counts.get(power, 0)) for power in [1.0, *CANDIDATES]}
    if expected != 36 or any(missing.values()):
        raise SystemExit(f"incomplete power grid: conditions={expected}, missing={missing}")

    traces, effect_frames = [], []
    for policy in ("auc", "recovery_subject_to_auc"):
        for held_column in ("dataset", "model"):
            trace, effects = evaluate_scheme(grid, held_column, policy)
            traces.append(trace); effect_frames.append(effects)
    trace = pd.concat(traces, ignore_index=True)
    effects = pd.concat(effect_frames, ignore_index=True)

    rows = []
    for (scheme, policy), family in effects.groupby(["scheme", "policy"]):
        for metric in METRICS:
            delta = family[f"delta_{metric}"]
            rows.append({
                "scheme": scheme,
                "policy": policy,
                "metric": metric,
                "mean_baseline": family[f"baseline_{metric}"].mean(),
                "mean_selected": family[f"selected_{metric}"].mean(),
                "mean_delta": delta.mean(),
                "relative_pct": 100.0 * delta.mean() / abs(family[f"baseline_{metric}"].mean()),
                "positive": int((delta > 0).sum()),
                "conditions": len(delta),
                "wilcoxon_p": safe_wilcoxon(delta),
            })
    aggregate = pd.DataFrame(rows)

    heldout = effects.groupby(["scheme", "policy", "held_out", "selected_power"], as_index=False).agg(
        conditions=("seed", "size"),
        delta_auc=("delta_auc", "mean"),
        delta_shared_linear=("delta_shared_ridge", "mean"),
        delta_beyond_linear=("delta_with_coordinate_ridge", "mean"),
        delta_context_margin=("delta_context_margin", "mean"),
    )

    output = resolve(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grid.sort_values(KEYS + ["power"]).to_csv(output / "complete_power_grid.csv", index=False)
    trace.to_csv(output / "selection_trace.csv", index=False)
    effects.to_csv(output / "heldout_effects.csv", index=False)
    aggregate.to_csv(output / "heldout_aggregate.csv", index=False)
    heldout.to_csv(output / "heldout_by_group.csv", index=False)
    print(heldout.to_string(index=False))
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
