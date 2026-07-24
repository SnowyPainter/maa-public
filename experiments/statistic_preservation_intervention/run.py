#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score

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


def training_targets(runner: CTDGRunner, statistics: HistoryStatistics) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = runner.train_idx
    events = runner.frame.iloc[rows]
    targets = statistics.compute(
        rows,
        events.src.to_numpy(np.int64),
        events.dst.to_numpy(np.int64),
        events.timestamp.to_numpy(np.float32),
    )
    mean = targets.mean(axis=0)
    scale = targets.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return ((targets - mean) / scale).astype(np.float32), mean, scale


def train_epoch(runner, model, auxiliary_head, optimizer, standardized_targets, weight, epoch):
    model.train(); auxiliary_head.train(); link_losses, auxiliary_losses = [], []
    for rows in iter_batches(runner.train_idx, runner.batch_size, shuffle=True):
        positive = model(*runner.make_batch(rows, negative=False, seed=epoch))
        negative = model(*runner.make_batch(rows, negative=True, seed=epoch))
        link_loss = -F.logsigmoid(positive.logits - negative.logits).mean()
        target = torch.as_tensor(standardized_targets[rows], device=runner.device)
        auxiliary_loss = F.mse_loss(auxiliary_head(positive.aux["training_representation"]), target)
        loss = link_loss + float(weight) * auxiliary_loss
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        link_losses.append(float(link_loss.detach())); auxiliary_losses.append(float(auxiliary_loss.detach()))
    return float(np.mean(link_losses)), float(np.mean(auxiliary_losses))


@torch.no_grad()
def extract(runner, model, statistics, seed):
    model.eval(); output = defaultdict(list)
    for rows in iter_batches(runner.eval_idx, runner.batch_size):
        for label, negative in ((1, False), (0, True)):
            batch = runner.make_batch(rows, negative=negative, seed=seed)
            result = model(*batch)
            output["row"].append(rows); output["label"].append(np.full(len(rows), label, dtype=np.int64))
            output["logit"].append(result.logits.cpu().numpy())
            output["representation"].append(result.aux["training_representation"].cpu().numpy())
            output["src"].append(batch[0].cpu().numpy()); output["dst"].append(batch[1].cpu().numpy()); output["timestamp"].append(batch[2].cpu().numpy())
    data = {key: np.concatenate(parts) for key, parts in output.items()}
    order = np.lexsort((-data["label"], data["row"]))
    data = {key: value[order] for key, value in data.items()}
    data["stats"] = statistics.compute(data["row"], data["src"], data["dst"], data["timestamp"])
    return data


def paired_effects(summary: pd.DataFrame) -> pd.DataFrame:
    baseline = summary[summary.auxiliary_weight == 0][["dataset", "model", "seed", "auc", "mean_recovery_r2"]].rename(columns={"auc": "baseline_auc", "mean_recovery_r2": "baseline_recovery_r2"})
    effects = summary.merge(baseline, on=["dataset", "model", "seed"], how="left")
    effects["delta_auc"] = effects.auc - effects.baseline_auc
    effects["delta_recovery_r2"] = effects.mean_recovery_r2 - effects.baseline_recovery_r2
    return effects


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dataset")
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--auxiliary-weight", type=float)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--resume", action="store_true", help="Keep completed conditions in the output directory.")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")); device = device_from_config(cfg)
    seeds = [args.seed] if args.seed is not None else [int(value) for value in cfg["experiment"]["seeds"]]
    weights = [args.auxiliary_weight] if args.auxiliary_weight is not None else [float(value) for value in cfg["experiment"]["auxiliary_weights"]]
    out = args.output_root if args.output_root is not None else ROOT / cfg["experiment"]["output_root"]
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    summary_path, probe_path = out / "summary.csv", out / "probe_results.csv"
    if args.resume and summary_path.exists() and probe_path.exists():
        summary_rows = pd.read_csv(summary_path).to_dict("records")
        probe_rows = pd.read_csv(probe_path).to_dict("records")
    else:
        summary_rows, probe_rows = [], []
    completed = {(str(row["dataset"]), str(row["model"]), int(row["seed"]), float(row["auxiliary_weight"])) for row in summary_rows}
    for run in cfg["runs"]:
        if args.dataset and run["dataset"] not in args.dataset.split(","): continue
        if args.model and run["model"] not in args.model.split(","): continue
        for seed in seeds:
            for weight in weights:
                condition = (str(run["dataset"]), str(run["model"]), int(seed), float(weight))
                if condition in completed:
                    continue
                set_seed(seed)
                runner = CTDGRunner(run, cfg, device, ROOT); frame = runner.prepare(); statistics = HistoryStatistics(frame, runner.num_nodes)
                standardized, _, _ = training_targets(runner, statistics)
                model = build_model_for_run(run, cfg, runner.num_nodes, device, frame)
                width = model.predictor.layers[0].in_features if str(run["model"]).startswith("CRAFT") else 4 * int(model.hidden_dim)
                auxiliary_head = torch.nn.Linear(width, 8).to(device)
                optimizer = torch.optim.AdamW(list(model.parameters()) + list(auxiliary_head.parameters()), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"]["weight_decay"]))
                link_loss = auxiliary_loss = float("nan")
                for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
                    link_loss, auxiliary_loss = train_epoch(runner, model, auxiliary_head, optimizer, standardized, weight, epoch)
                data = extract(runner, model, statistics, seed + 100)
                probes = fit_recovery_probes(data["representation"], data["stats"], cfg["probe"], seed)
                nonlinear = [row["r2"] for row in probes if row["probe"] == "extra_trees"]
                summary = {"dataset": run["dataset"], "model": run["model"], "seed": seed, "auxiliary_weight": weight, "n": len(data["label"]), "auc": float(roc_auc_score(data["label"], data["logit"])), "mean_recovery_r2": float(np.mean(nonlinear)), "final_link_loss": link_loss, "final_auxiliary_loss": auxiliary_loss}
                summary_rows.append(summary)
                probe_rows.extend({"dataset": run["dataset"], "model": run["model"], "seed": seed, "auxiliary_weight": weight, **row} for row in probes)
                print(json.dumps(summary), flush=True)
                pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
                pd.DataFrame(probe_rows).to_csv(probe_path, index=False)
                del model, auxiliary_head, optimizer, data
                torch.cuda.empty_cache()
    summary_frame = pd.DataFrame(summary_rows); probe_frame = pd.DataFrame(probe_rows); effects = paired_effects(summary_frame)
    summary_frame.to_csv(summary_path, index=False); probe_frame.to_csv(probe_path, index=False); effects.to_csv(out / "paired_effects.csv", index=False)
    (out / "result.json").write_text(json.dumps({"summary": summary_rows, "paired_effects": effects.to_dict("records"), "probe": probe_rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
