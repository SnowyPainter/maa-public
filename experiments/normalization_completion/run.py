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
from experiments.normalization_completion.utils import combine_chronologically, evaluate_auc  # noqa: E402


@torch.no_grad()
def extract(runner, model, statistics, rows: np.ndarray, *, negative: bool, seed: int) -> dict[str, np.ndarray]:
    model.eval()
    output: dict[str, list[np.ndarray]] = defaultdict(list)
    for batch_rows in iter_batches(rows, runner.batch_size):
        batch = runner.make_batch(batch_rows, negative=negative, seed=seed)
        result = model(*batch)
        output["row"].append(batch_rows)
        output["logit"].append(result.logits.detach().cpu().numpy())
        output["representation"].append(result.aux["training_representation"].detach().cpu().numpy())
        output["normalizer"].append(
            result.aux["attention_log_normalizer"].detach().cpu().numpy().reshape(len(batch_rows), -1)
        )
        output["src"].append(batch[0].cpu().numpy())
        output["dst"].append(batch[1].cpu().numpy())
        output["timestamp"].append(batch[2].cpu().numpy())
    data = {key: np.concatenate(parts) for key, parts in output.items()}
    data["statistics"] = statistics.compute(data["row"], data["src"], data["dst"], data["timestamp"])
    return data


def mean_recovery(rows: list[dict], probe: str = "extra_trees") -> float:
    return float(np.mean([row["r2"] for row in rows if row["probe"] == probe]))


def subset_auc(mask: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    return evaluate_auc(positive[mask], negative[mask]) if int(mask.sum()) >= 2 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dataset")
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = device_from_config(cfg)
    seeds = [args.seed] if args.seed is not None else [int(seed) for seed in cfg["experiment"]["seeds"]]
    output = ROOT / cfg["experiment"]["output_root"]
    output.mkdir(parents=True, exist_ok=True)
    summary_path, probe_path = output / "summary.csv", output / "probe_results.csv"
    if args.resume and summary_path.exists():
        summaries = pd.read_csv(summary_path).to_dict("records")
        probes = pd.read_csv(probe_path).to_dict("records") if probe_path.exists() else []
    else:
        summaries, probes = [], []
    completed_conditions = {(str(row["dataset"]), str(row["model"]), int(row["seed"])) for row in summaries}

    for run in cfg["runs"]:
        if args.dataset and run["dataset"] not in args.dataset.split(","):
            continue
        if args.model and run["model"] not in args.model.split(","):
            continue
        for seed in seeds:
            condition = (str(run["dataset"]), str(run["model"]), int(seed))
            if condition in completed_conditions:
                continue
            set_seed(int(seed))
            runner = CTDGRunner(run, cfg, device, ROOT)
            frame = runner.prepare()
            statistics = HistoryStatistics(frame, runner.num_nodes)
            model = build_model_for_run(run, cfg, runner.num_nodes, device, frame)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(cfg["training"]["learning_rate"]),
                weight_decay=float(cfg["training"]["weight_decay"]),
            )
            for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
                runner.train_epoch(model, optimizer, epoch)

            sample_seed = int(seed) + 100
            positive = extract(runner, model, statistics, runner.eval_idx, negative=False, seed=sample_seed)
            negative = extract(runner, model, statistics, runner.eval_idx, negative=True, seed=sample_seed)
            representation = combine_chronologically(positive, negative, "representation")
            targets = combine_chronologically(positive, negative, "statistics")
            probe_rows = fit_recovery_probes(representation, targets, cfg["probe"], int(seed))
            probes.extend(
                {"dataset": run["dataset"], "model": run["model"], "seed": int(seed), "representation": "baseline", **row}
                for row in probe_rows
            )
            unseen = positive["statistics"][:, 0] == 0.0
            seen = ~unseen
            summary = {
                "dataset": run["dataset"],
                "model": run["model"],
                "seed": int(seed),
                "baseline_auc": evaluate_auc(positive["logit"], negative["logit"]),
                "baseline_recovery": mean_recovery(probe_rows),
                "baseline_auc_unseen": subset_auc(unseen, positive["logit"], negative["logit"]),
                "baseline_auc_seen": subset_auc(seen, positive["logit"], negative["logit"]),
            }
            summaries.append(summary)
            pd.DataFrame(summaries).to_csv(summary_path, index=False)
            pd.DataFrame(probes).to_csv(probe_path, index=False)
            print(json.dumps(summary), flush=True)
            del model, optimizer
            torch.cuda.empty_cache()

    (output / "result.json").write_text(
        json.dumps({"summary": summaries, "probe": probes}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
