#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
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
    context_margin, prior_matched_contexts, train,
)
from experiments.normalization_completion.utils import combine_chronologically, evaluate_auc  # noqa: E402


VARIANTS = {
    "baseline": {"attention_norm_power": 1.0, "cpa_mode": "none"},
    "cpa_scaled": {"attention_norm_power": 1.0, "cpa_mode": "scaled"},
    "cpa_additive": {"attention_norm_power": 1.0, "cpa_mode": "additive"},
    "maa": {"attention_norm_power": 1.1, "cpa_mode": "none"},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/normalization_completion/config.yaml")
    parser.add_argument("--condition", action="append", default=["CRAFT:lastfm"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments/cpa_ctdg_pilot/outputs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    unknown = sorted(set(args.variants) - set(VARIANTS))
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")

    cfg = yaml.safe_load(args.config.read_text())
    cfg["training"]["negative_sampling"] = "destination_only"
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.max_examples is not None:
        cfg["training"]["max_examples"] = args.max_examples
    seeds = args.seeds or [int(x) for x in cfg["experiment"]["seeds"]]
    conditions = {tuple(x.split(":", 1)) for x in args.condition}
    device = device_from_config(cfg)
    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)
    summary_path, probe_path = output / "summary.csv", output / "probe_results.csv"
    summaries = pd.read_csv(summary_path).to_dict("records") if args.resume and summary_path.exists() else []
    probes = pd.read_csv(probe_path).to_dict("records") if args.resume and probe_path.exists() else []
    done = {(x["model"], x["dataset"], int(x["seed"]), x["variant"]) for x in summaries}

    for run in cfg["runs"]:
        if (run["model"], run["dataset"]) not in conditions:
            continue
        for seed in seeds:
            runner = CTDGRunner(run, cfg, device, ROOT)
            frame = runner.prepare()
            statistics = HistoryStatistics(frame, runner.num_nodes)
            contexts = prior_matched_contexts(frame)
            for variant in args.variants:
                key = (run["model"], run["dataset"], seed, variant)
                if key in done:
                    continue
                local = copy.deepcopy(cfg)
                local["models"][run["model"]].update(VARIANTS[variant])
                if run["model"] == "GraphMixer":
                    local["models"][run["model"]]["mixer_attention_norm_power"] = 1.0
                set_seed(seed)
                model = build_model_for_run(run, local, runner.num_nodes, device, frame)
                train(runner, model, local, seed)
                sample_seed = seed + 100
                positive = extract(runner, model, statistics, runner.eval_idx, negative=False, seed=sample_seed)
                negative = extract(runner, model, statistics, runner.eval_idx, negative=True, seed=sample_seed)
                representation = combine_chronologically(positive, negative, "representation")
                targets = combine_chronologically(positive, negative, "statistics")
                probe_rows = fit_recovery_probes(representation, targets, cfg["probe"], seed)
                probes.extend({
                    "dataset": run["dataset"], "model": run["model"], "seed": seed,
                    "variant": variant, **row,
                } for row in probe_rows)
                win, margin = context_margin(runner, model, runner.eval_idx, contexts)
                row = {
                    "dataset": run["dataset"], "model": run["model"], "seed": seed,
                    "variant": variant,
                    "auc": evaluate_auc(positive["logit"], negative["logit"]),
                    "shared_linear_recovery": mean_recovery(probe_rows, "ridge"),
                    "shared_extratrees_recovery": mean_recovery(probe_rows, "extra_trees"),
                    "context_win": win, "context_margin": margin,
                }
                summaries.append(row)
                pd.DataFrame(summaries).to_csv(summary_path, index=False)
                pd.DataFrame(probes).to_csv(probe_path, index=False)
                print(json.dumps(row), flush=True)
                del model
                torch.cuda.empty_cache()

    (output / "result.json").write_text(json.dumps({"summary": summaries, "probe": probes}, indent=2))


if __name__ == "__main__":
    main()
