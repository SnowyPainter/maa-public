#!/usr/bin/env python3
"""Run the minimal normalization-schedule ablation on selected conditions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import (  # noqa: E402
    CTDGRunner, HistoryStatistics, build_model_for_run, device_from_config,
    fit_recovery_probes, set_seed,
)
from experiments.normalization_completion.run import extract, mean_recovery  # noqa: E402
from experiments.normalization_completion.run_delayed_invariance import (  # noqa: E402
    context_margin, prior_matched_contexts, set_normalization_power, train_curriculum,
)
from experiments.normalization_completion.utils import combine_chronologically, evaluate_auc  # noqa: E402


PILOT_CONDITIONS = {
    ("CRAFT", "lastfm"),
    ("CRAFT", "wikipedia"),
    ("TGAT", "mooc"),
    ("GraphMixer", "lastfm"),
}
SCHEDULES = {
    "fixed_1": (1.0, 1.0),
    "fixed_1p1": (1.1, 1.1),
    "fixed_2": (2.0, 2.0),
    "forward": (2.0, 1.1),
    "reverse": (1.1, 2.0),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--condition", action="append", help="MODEL:dataset; repeatable")
    parser.add_argument("--schedules", default=",".join(SCHEDULES))
    parser.add_argument("--powers", help="Additional fixed powers, comma-separated.")
    parser.add_argument("--output-l2-normalize", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-root", type=Path, default=Path("experiments/normalization_completion/outputs/schedule_ablation"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["training"]["negative_sampling"] = "destination_only"
    device = device_from_config(cfg)
    conditions = PILOT_CONDITIONS
    if args.condition:
        conditions = {tuple(value.split(":", 1)) for value in args.condition}
    schedules = dict(SCHEDULES)
    power_schedules = []
    if args.powers:
        for value in args.powers.split(","):
            power = float(value)
            tag = format(power, "g").replace(".", "p")
            name = f"fixed_{tag}"
            schedules[name] = (power, power)
            power_schedules.append(name)
    requested = [value.strip() for value in args.schedules.split(",") if value.strip()] + power_schedules
    unknown = sorted(set(requested) - set(schedules))
    if unknown:
        raise ValueError(f"unknown schedules: {unknown}")
    seeds = [args.seed] if args.seed is not None else [int(value) for value in cfg["experiment"]["seeds"]]
    output = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output.mkdir(parents=True, exist_ok=True)
    summary_path, probe_path = output / "summary.csv", output / "probe_results.csv"
    if args.resume and summary_path.exists():
        summaries = pd.read_csv(summary_path).to_dict("records")
        probes = pd.read_csv(probe_path).to_dict("records") if probe_path.exists() else []
    else:
        summaries, probes = [], []
    done = {
        (str(row["model"]), str(row["dataset"]), int(row["seed"]), str(row["schedule"]), float(row["evaluation_power"]))
        for row in summaries
    }

    for run in cfg["runs"]:
        condition = (str(run["model"]), str(run["dataset"]))
        if condition not in conditions:
            continue
        for seed in seeds:
            for schedule in requested:
                start_power, final_power = schedules[schedule]
                evaluation_powers = [final_power]
                if schedule == "reverse":
                    evaluation_powers.append(1.1)
                keys = [(condition[0], condition[1], seed, schedule, power) for power in evaluation_powers]
                if all(key in done for key in keys):
                    continue
                set_seed(seed)
                runner = CTDGRunner(run, cfg, device, ROOT)
                frame = runner.prepare()
                contexts = prior_matched_contexts(frame)
                statistics = HistoryStatistics(frame, runner.num_nodes)
                model_cfg = json.loads(json.dumps(cfg))
                model_cfg["models"][run["model"]]["attention_norm_power"] = start_power
                model_cfg["models"][run["model"]]["attention_output_l2_normalize"] = bool(args.output_l2_normalize)
                if run["model"] == "GraphMixer":
                    model_cfg["models"][run["model"]]["mixer_attention_norm_power"] = 1.0
                set_seed(seed)
                model = build_model_for_run(run, model_cfg, runner.num_nodes, device, frame)
                train_curriculum(runner, model, cfg, seed, start_power, final_power)

                for evaluation_power in evaluation_powers:
                    key = (condition[0], condition[1], seed, schedule, evaluation_power)
                    if key in done:
                        continue
                    set_normalization_power(model, evaluation_power)
                    sample_seed = seed + 100
                    positive = extract(runner, model, statistics, runner.eval_idx, negative=False, seed=sample_seed)
                    negative = extract(runner, model, statistics, runner.eval_idx, negative=True, seed=sample_seed)
                    targets = combine_chronologically(positive, negative, "statistics")
                    representation = combine_chronologically(positive, negative, "representation")
                    normalizer = combine_chronologically(positive, negative, "normalizer")
                    recovery = {}
                    for cell, features in {
                        "r": representation,
                        "rq": np.concatenate((representation, normalizer), axis=1),
                    }.items():
                        rows = fit_recovery_probes(features, targets, cfg["probe"], seed)
                        recovery[cell] = {
                            probe: mean_recovery(rows, probe) for probe in ("extra_trees", "ridge")
                        }
                        probes.extend({
                            "dataset": run["dataset"], "model": run["model"], "seed": seed,
                            "schedule": schedule, "start_power": start_power,
                            "training_final_power": final_power, "evaluation_power": evaluation_power,
                            "output_l2_normalize": bool(args.output_l2_normalize),
                            "cell": cell, **row,
                        } for row in rows)
                    win, margin = context_margin(runner, model, runner.eval_idx, contexts)
                    summary = {
                        "dataset": run["dataset"], "model": run["model"], "seed": seed,
                        "schedule": schedule, "start_power": start_power,
                        "training_final_power": final_power, "evaluation_power": evaluation_power,
                        "output_l2_normalize": bool(args.output_l2_normalize),
                        "auc": evaluate_auc(positive["logit"], negative["logit"]),
                        "context_win": win, "context_margin": margin,
                        "shared_et": recovery["r"]["extra_trees"],
                        "shared_ridge": recovery["r"]["ridge"],
                        "with_coordinate_et": recovery["rq"]["extra_trees"],
                        "with_coordinate_ridge": recovery["rq"]["ridge"],
                    }
                    summaries.append(summary)
                    pd.DataFrame(summaries).to_csv(summary_path, index=False)
                    pd.DataFrame(probes).to_csv(probe_path, index=False)
                    print(json.dumps(summary), flush=True)
                del model
                torch.cuda.empty_cache()

    (output / "result.json").write_text(
        json.dumps({"summary": summaries, "probe": probes}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
