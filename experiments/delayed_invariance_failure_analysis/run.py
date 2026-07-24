#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import (  # noqa: E402
    CTDGRunner,
    HistoryStatistics,
    build_model_for_run,
    device_from_config,
    fit_recovery_probes,
    iter_batches,
    set_seed,
)
from experiments.normalization_completion.run import extract  # noqa: E402
from experiments.normalization_completion.utils import combine_chronologically, evaluate_auc  # noqa: E402


VARIANTS = (
    "baseline",
    "fixed_1p1",
    "curriculum_2_to_1p1",
    "curriculum_2_to_1",
    "short_2_to_1p1",
    "curriculum_1p5_to_1p1",
)
HISTORY_BINS = ((0, 9), (10, 24), (25, 49), (50, 50))


def set_final_power(model: torch.nn.Module, power: float) -> None:
    for module in model.modules():
        if module.__class__.__name__ == "MixerBlock":
            continue
        if hasattr(module, "normalization_power"):
            module.normalization_power = float(power)
        if hasattr(module, "attention_norm_power"):
            module.attention_norm_power = float(power)


def route_source_history(runner: CTDGRunner, frame: pd.DataFrame, width: int) -> None:
    """Correct the legacy source/destination overwrite inside this diagnostic only."""
    nodes = np.zeros((len(frame), width), dtype=np.int64)
    times = np.zeros((len(frame), width), dtype=np.float32)
    masks = np.zeros((len(frame), width), dtype=bool)
    histories = [deque(maxlen=width) for _ in range(runner.num_nodes)]
    for row, event in enumerate(frame.itertuples()):
        src, dst = int(event.src), int(event.dst)
        history = list(histories[src])[-width:]
        if history:
            nodes[row, -len(history):] = [item[0] for item in history]
            times[row, -len(history):] = [item[1] for item in history]
            masks[row, -len(history):] = True
        histories[src].append((dst, float(event.timestamp)))
        if src != dst:
            histories[dst].append((src, float(event.timestamp)))
    runner.history_nodes, runner.history_times, runner.history_masks = nodes, times, masks


def route_legacy_overwrite(runner: CTDGRunner, frame: pd.DataFrame, width: int) -> None:
    """Reconstruct the archived overwrite bug only for the causal diagnostic."""
    nodes = np.zeros((len(frame), width), dtype=np.int64)
    times = np.zeros((len(frame), width), dtype=np.float32)
    masks = np.zeros((len(frame), width), dtype=bool)
    histories = [deque(maxlen=width) for _ in range(runner.num_nodes)]
    for row, event in enumerate(frame.itertuples()):
        src, dst, timestamp = int(event.src), int(event.dst), float(event.timestamp)
        for center, other in ((src, dst), (dst, src)):
            history = list(histories[center])[-width:]
            if history:
                nodes[row, -len(history):] = [item[0] for item in history]
                times[row, -len(history):] = [item[1] for item in history]
                masks[row, -len(history):] = True
            if center == src or src != dst:
                histories[center].append((other, timestamp))
    runner.history_nodes, runner.history_times, runner.history_masks = nodes, times, masks


def power_for_epoch(variant: str, epoch: int, epochs: int) -> float:
    if variant == "baseline":
        return 1.0
    if variant == "fixed_1p1":
        return 1.1
    if variant == "short_2_to_1p1":
        if epoch <= 2:
            return 2.0
        if epoch <= 5:
            return 2.0 + (epoch - 2) / 3.0 * (1.1 - 2.0)
        return 1.1
    start = 1.5 if variant == "curriculum_1p5_to_1p1" else 2.0
    final = 1.0 if variant == "curriculum_2_to_1" else 1.1
    progress = (epoch - 1) / max(1, epochs - 1)
    if progress <= 1.0 / 3.0:
        return start
    if progress >= 2.0 / 3.0:
        return final
    return start + (3.0 * progress - 1.0) * (final - start)


def _attention_diagnostics(result) -> tuple[np.ndarray, np.ndarray]:
    weights = result.aux["attention_weights"].detach().float()
    weights = weights.reshape(weights.shape[0], -1, weights.shape[-1])
    mass = weights.clamp_min(0.0)
    total = mass.sum(dim=-1)
    effective = total.square() / mass.square().sum(dim=-1).clamp_min(1e-12)
    return total.mean(dim=1).cpu().numpy(), effective.mean(dim=1).cpu().numpy()


@torch.no_grad()
def evaluate_detailed(
    runner: CTDGRunner,
    model: torch.nn.Module,
    rows: np.ndarray,
    *,
    negative_seed: int,
) -> list[dict]:
    model.eval()
    positive_logits, negative_logits = [], []
    history_count, attention_gain, effective_count = [], [], []
    context_norm, representation_norm = [], []
    for batch_rows in iter_batches(rows, runner.batch_size):
        positive_batch = runner.make_batch(batch_rows, negative=False, seed=negative_seed)
        negative_batch = runner.make_batch(batch_rows, negative=True, seed=negative_seed)
        positive = model(*positive_batch)
        negative = model(*negative_batch)
        positive_logits.append(positive.logits.cpu().numpy())
        negative_logits.append(negative.logits.cpu().numpy())
        history_count.append(positive_batch[6].sum(dim=1).cpu().numpy())
        gain, effective = _attention_diagnostics(positive)
        attention_gain.append(gain)
        effective_count.append(effective)
        state = positive.aux.get("context", positive.aux.get("edge_representation"))
        context_norm.append(state.detach().float().norm(dim=-1).cpu().numpy())
        representation_norm.append(
            positive.aux["training_representation"].detach().float().norm(dim=-1).cpu().numpy()
        )
    positive_array = np.concatenate(positive_logits)
    negative_array = np.concatenate(negative_logits)
    histories = np.concatenate(history_count)
    gains = np.concatenate(attention_gain)
    effective = np.concatenate(effective_count)
    contexts = np.concatenate(context_norm)
    representations = np.concatenate(representation_norm)
    margins = positive_array - negative_array

    records = []
    strata = [("all", np.ones(len(histories), dtype=bool))]
    strata.extend(
        (f"history_{low}_{high}", (histories >= low) & (histories <= high))
        for low, high in HISTORY_BINS
    )
    for stratum, mask in strata:
        count = int(mask.sum())
        if count < 2:
            continue
        records.append(
            {
                "stratum": stratum,
                "n": count,
                "auc": evaluate_auc(positive_array[mask], negative_array[mask]),
                "margin_mean": float(margins[mask].mean()),
                "margin_std": float(margins[mask].std()),
                "margin_positive_rate": float((margins[mask] > 0).mean()),
                "history_count_mean": float(histories[mask].mean()),
                "attention_gain_mean": float(gains[mask].mean()),
                "effective_count_mean": float(effective[mask].mean()),
                "context_norm_mean": float(contexts[mask].mean()),
                "representation_norm_mean": float(representations[mask].mean()),
                "gain_margin_correlation": float(np.corrcoef(gains[mask], margins[mask])[0, 1])
                if np.std(gains[mask]) > 0 and np.std(margins[mask]) > 0
                else float("nan"),
            }
        )
    return records


def final_recovery(
    runner: CTDGRunner,
    model: torch.nn.Module,
    statistics: HistoryStatistics,
    cfg: dict,
    seed: int,
    power: float,
) -> list[dict]:
    set_final_power(model, power)
    sample_seed = seed + 100
    positive = extract(runner, model, statistics, runner.eval_idx, negative=False, seed=sample_seed)
    negative = extract(runner, model, statistics, runner.eval_idx, negative=True, seed=sample_seed)
    representation = combine_chronologically(positive, negative, "representation")
    targets = combine_chronologically(positive, negative, "statistics")
    return fit_recovery_probes(representation, targets, cfg["probe"], seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--history-routing", choices=("legacy", "source"), default="source")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    analysis_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_path = ROOT / analysis_cfg["base_config"]
    cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    cfg["training"]["negative_sampling"] = "destination_only"
    run = next(
        item for item in cfg["runs"]
        if item["dataset"] == args.dataset and item["model"] == args.model
    )
    output = Path(__file__).with_name("outputs")
    output.mkdir(parents=True, exist_ok=True)
    routing_suffix = "" if args.history_routing == "legacy" else "__source_history"
    stem = f"{args.model}__{args.dataset}__seed{args.seed}__{args.variant}{routing_suffix}"
    dynamics_path = output / f"{stem}__dynamics.csv"
    recovery_path = output / f"{stem}__recovery.csv"
    metadata_path = output / f"{stem}__metadata.json"
    if args.resume and dynamics_path.exists() and recovery_path.exists():
        print(json.dumps({"status": "skipped", "stem": stem}))
        return

    device = device_from_config(cfg)
    set_seed(args.seed)
    runner = CTDGRunner(run, cfg, device, ROOT)
    frame = runner.prepare()
    if args.history_routing == "source":
        route_source_history(runner, frame, int(cfg["training"]["history_len"]))
    else:
        route_legacy_overwrite(runner, frame, int(cfg["training"]["history_len"]))
    statistics = HistoryStatistics(frame, runner.num_nodes)
    model_cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    model_cfg["training"]["negative_sampling"] = "destination_only"
    model_cfg["models"][args.model]["attention_norm_power"] = 1.0
    if args.model == "GraphMixer":
        model_cfg["models"][args.model]["mixer_attention_norm_power"] = 1.0
    set_seed(args.seed)
    model = build_model_for_run(run, model_cfg, runner.num_nodes, device, frame)
    set_seed(args.seed + 10_000)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    dynamics = []
    epochs = int(cfg["training"]["epochs"])
    for epoch in range(1, epochs + 1):
        native_power = power_for_epoch(args.variant, epoch, epochs)
        set_final_power(model, native_power)
        train_loss = runner.train_epoch(model, optimizer, epoch)
        evaluations = [("native", native_power)]
        if epoch == epochs:
            evaluations.extend((("p1", 1.0), ("p1p1", 1.1)))
        for label, evaluation_power in evaluations:
            set_final_power(model, evaluation_power)
            records = evaluate_detailed(
                runner,
                model,
                runner.eval_idx,
                negative_seed=args.seed + 100,
            )
            dynamics.extend(
                {
                    "dataset": args.dataset,
                    "model": args.model,
                    "seed": args.seed,
                    "variant": args.variant,
                    "history_routing": args.history_routing,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "native_power": native_power,
                    "evaluation": label,
                    "evaluation_power": evaluation_power,
                    **record,
                }
                for record in records
            )
        set_final_power(model, native_power)
        pd.DataFrame(dynamics).to_csv(dynamics_path, index=False)
        current = [x for x in dynamics if x["epoch"] == epoch and x["evaluation"] == "native" and x["stratum"] == "all"][0]
        print(json.dumps({"stem": stem, "epoch": epoch, "power": native_power, "auc": current["auc"], "loss": train_loss}), flush=True)

    final_power = power_for_epoch(args.variant, epochs, epochs)
    recovery = []
    for label, evaluation_power in (("native", final_power), ("p1", 1.0), ("p1p1", 1.1)):
        rows = final_recovery(runner, model, statistics, cfg, args.seed, evaluation_power)
        recovery.extend(
            {
                "dataset": args.dataset,
                "model": args.model,
                "seed": args.seed,
                "variant": args.variant,
                "history_routing": args.history_routing,
                "evaluation": label,
                "evaluation_power": evaluation_power,
                **row,
            }
            for row in rows
        )
    pd.DataFrame(recovery).to_csv(recovery_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "model": args.model,
                "seed": args.seed,
                "variant": args.variant,
                "history_routing": args.history_routing,
                "epochs": epochs,
                "final_power": final_power,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
