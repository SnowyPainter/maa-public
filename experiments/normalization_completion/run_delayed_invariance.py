#!/usr/bin/env python3
"""Evaluate delayed-invariance training with the representation 2x2 audit."""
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
    fit_recovery_probes, iter_batches, set_seed,
)
from experiments.normalization_completion.run import extract, mean_recovery  # noqa: E402
from experiments.normalization_completion.utils import combine_chronologically, evaluate_auc  # noqa: E402


def train(runner: CTDGRunner, model: torch.nn.Module, cfg: dict, seed: int) -> None:
    set_seed(seed + 10_000)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        runner.train_epoch(model, optimizer, epoch)


def set_normalization_power(
    model: torch.nn.Module,
    power: float,
) -> None:
    for module in model.modules():
        # GraphMixer's token mixers are internal preprocessing blocks. The
        # intervention is restricted to the representation-facing temporal
        # aggregation boundary.
        if module.__class__.__name__ == "MixerBlock":
            continue
        if hasattr(module, "normalization_power"):
            module.normalization_power = float(power)
        if hasattr(module, "attention_norm_power"):
            module.attention_norm_power = float(power)


def train_curriculum(
    runner: CTDGRunner,
    model: torch.nn.Module,
    cfg: dict,
    seed: int,
    start_power: float,
    final_power: float,
) -> None:
    set_seed(seed + 10_000)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = int(cfg["training"]["epochs"])
    for epoch in range(1, epochs + 1):
        progress = (epoch - 1) / max(1, epochs - 1)
        if progress <= 1.0 / 3.0:
            power = start_power
        elif progress >= 2.0 / 3.0:
            power = final_power
        else:
            fraction = 3.0 * progress - 1.0
            power = start_power + fraction * (final_power - start_power)
        set_normalization_power(model, power)
        runner.train_epoch(model, optimizer, epoch)
    set_normalization_power(model, final_power)


def prior_matched_contexts(frame: pd.DataFrame) -> np.ndarray:
    contexts = np.full(len(frame), -1, dtype=np.int64)
    latest_by_destination: dict[int, dict[int, int]] = {}
    for row, event in enumerate(frame.itertuples()):
        source, destination = int(event.src), int(event.dst)
        latest = latest_by_destination.setdefault(source, {})
        contexts[row] = max(
            (prior for other, prior in latest.items() if other != destination),
            default=-1,
        )
        latest[destination] = row
    return contexts


@torch.no_grad()
def context_margin(runner, model, rows: np.ndarray, contexts: np.ndarray) -> tuple[float, float]:
    model.eval()
    margins = []
    valid_rows = rows[contexts[rows] >= 0]
    for batch_rows in iter_batches(valid_rows, runner.batch_size):
        factual = model(*runner.make_batch(batch_rows, negative=False)).logits
        counterfactual = model(
            *runner.make_batch(
                batch_rows,
                negative=False,
                history_rows=contexts[batch_rows],
            )
        ).logits
        margins.append((factual - counterfactual).cpu().numpy())
    values = np.concatenate(margins) if margins else np.empty(0)
    return (
        float(np.mean(values > 0.0)) if len(values) else float("nan"),
        float(np.mean(values)) if len(values) else float("nan"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dataset")
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--final-power", type=float, default=1.1)
    parser.add_argument("--start-power", type=float, default=2.0)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["training"]["negative_sampling"] = "destination_only"
    device = device_from_config(cfg)
    seeds = [args.seed] if args.seed is not None else [int(x) for x in cfg["experiment"]["seeds"]]
    final_tag = format(float(args.final_power), "g").replace(".", "p")
    start_tag = format(float(args.start_power), "g").replace(".", "p")
    output = args.output_root if args.output_root is not None else ROOT / cfg["experiment"]["output_root"]
    if not output.is_absolute():
        output = ROOT / output
    prefix = f"invariance_curriculum_{start_tag}_to_{final_tag}"
    summary_path = output / f"{prefix}_summary.csv"
    probe_path = output / f"{prefix}_probe_results.csv"
    if args.resume and summary_path.exists():
        summaries = pd.read_csv(summary_path).to_dict("records")
        probes = pd.read_csv(probe_path).to_dict("records") if probe_path.exists() else []
    else:
        summaries, probes = [], []
    done = {(str(x["dataset"]), str(x["model"]), int(x["seed"])) for x in summaries}

    for run in cfg["runs"]:
        if args.dataset and run["dataset"] not in args.dataset.split(","):
            continue
        if args.model and run["model"] not in args.model.split(","):
            continue
        for seed in seeds:
            key = (str(run["dataset"]), str(run["model"]), int(seed))
            if key in done:
                continue
            set_seed(int(seed)); runner = CTDGRunner(run, cfg, device, ROOT); frame = runner.prepare()
            contexts = prior_matched_contexts(frame)
            statistics = HistoryStatistics(frame, runner.num_nodes)
            set_seed(int(seed)); baseline = build_model_for_run(run, cfg, runner.num_nodes, device, frame)
            proposed_cfg = copy.deepcopy(cfg)
            proposed_cfg["models"][run["model"]]["attention_norm_power"] = float(args.final_power)
            if run["model"] == "GraphMixer":
                proposed_cfg["models"][run["model"]]["mixer_attention_norm_power"] = 1.0
            set_seed(int(seed)); proposed = build_model_for_run(run, proposed_cfg, runner.num_nodes, device, frame)
            train(runner, baseline, cfg, int(seed))
            train_curriculum(
                runner,
                proposed,
                cfg,
                int(seed),
                float(args.start_power),
                float(args.final_power),
            )
            sample_seed = int(seed) + 100
            bp = extract(runner, baseline, statistics, runner.eval_idx, negative=False, seed=sample_seed)
            bn = extract(runner, baseline, statistics, runner.eval_idx, negative=True, seed=sample_seed)
            pp = extract(runner, proposed, statistics, runner.eval_idx, negative=False, seed=sample_seed)
            pn = extract(runner, proposed, statistics, runner.eval_idx, negative=True, seed=sample_seed)
            targets = combine_chronologically(bp, bn, "statistics")
            br = combine_chronologically(bp, bn, "representation")
            pr = combine_chronologically(pp, pn, "representation")
            bq = combine_chronologically(bp, bn, "normalizer")
            pq = combine_chronologically(pp, pn, "normalizer")
            views = {"baseline_r": br, "baseline_rq": np.concatenate((br, bq), 1),
                     "proposed_r": pr, "proposed_rq": np.concatenate((pr, pq), 1)}
            recovery = {}
            for cell, features in views.items():
                rows = fit_recovery_probes(features, targets, cfg["probe"], int(seed))
                recovery[cell] = {probe: mean_recovery(rows, probe) for probe in ("extra_trees", "ridge")}
                probes.extend({"dataset": run["dataset"], "model": run["model"], "seed": int(seed),
                               "start_power": float(args.start_power), "final_power": float(args.final_power),
                               "cell": cell, **row} for row in rows)
            base_auc = evaluate_auc(bp["logit"], bn["logit"]); prop_auc = evaluate_auc(pp["logit"], pn["logit"])
            base_win, base_margin = context_margin(runner, baseline, runner.eval_idx, contexts)
            prop_win, prop_margin = context_margin(runner, proposed, runner.eval_idx, contexts)
            summary = {"dataset": run["dataset"], "model": run["model"], "seed": int(seed),
                       "start_power": float(args.start_power), "final_power": float(args.final_power),
                       "context_coverage": float(np.mean(contexts[runner.eval_idx] >= 0)),
                       "baseline_context_win": base_win, "proposed_context_win": prop_win,
                       "baseline_context_margin": base_margin, "proposed_context_margin": prop_margin,
                       "baseline_auc": base_auc, "proposed_auc": prop_auc,
                       "delta_auc": prop_auc - base_auc}
            for probe in ("extra_trees", "ridge"):
                suffix = "et" if probe == "extra_trees" else "ridge"
                summary[f"shared_{suffix}"] = recovery["proposed_r"][probe] - recovery["baseline_r"][probe]
                summary[f"beyond_posthoc_{suffix}"] = recovery["proposed_rq"][probe] - recovery["baseline_rq"][probe]
                summary[f"total_{suffix}"] = recovery["proposed_rq"][probe] - recovery["baseline_r"][probe]
            summaries.append(summary); output.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(summaries).to_csv(summary_path, index=False); pd.DataFrame(probes).to_csv(probe_path, index=False)
            print(json.dumps(summary), flush=True)
            del baseline, proposed; torch.cuda.empty_cache()
    (output / f"{prefix}_result.json").write_text(json.dumps({"summary": summaries, "probe": probes}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
