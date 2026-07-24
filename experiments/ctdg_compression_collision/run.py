#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from experiments.common import CTDGRunner, HistoryStatistics, build_model_for_run, chronological_split, device_from_config, fit_recovery_probes, iter_batches, set_seed

REPRESENTATIONS = ("context", "src_state", "decoder_state")


@torch.no_grad()
def extract(runner, model, statistics, seed):
    model.eval(); output = defaultdict(list)
    for rows in iter_batches(runner.eval_idx, runner.batch_size):
        for label, negative in ((1, False), (0, True)):
            batch = runner.make_batch(rows, negative=negative, seed=seed); result = model(*batch)
            output["row"].append(rows); output["label"].append(np.full(len(rows), label)); output["logit"].append(result.logits.cpu().numpy())
            output["src"].append(batch[0].cpu().numpy()); output["dst"].append(batch[1].cpu().numpy()); output["timestamp"].append(batch[2].cpu().numpy())
            for name in REPRESENTATIONS: output[name].append(result.aux[name].cpu().numpy())
    data = {key: np.concatenate(value) for key, value in output.items()}; order = np.lexsort((-data["label"], data["row"])); data = {key: value[order] for key, value in data.items()}
    data["stats"] = statistics.compute(data["row"], data["src"], data["dst"], data["timestamp"]); return data


def collision_metrics(features, targets, cfg):
    train, test = chronological_split(len(features), float(cfg["train_ratio"])); xs, ys = StandardScaler().fit(features[train]), StandardScaler().fit(targets[train])
    xtr, xte = xs.transform(features[train]), xs.transform(features[test]); ytr, yte = ys.transform(targets[train]), ys.transform(targets[test])
    distance, index = NearestNeighbors(n_neighbors=1, metric="cosine", n_jobs=-1).fit(xtr).kneighbors(xte); similarity = 1 - distance[:, 0]; stat_distance = np.linalg.norm(yte - ytr[index[:, 0]], axis=1)
    threshold = np.quantile(similarity, float(cfg["collision_quantile"])); high = similarity >= threshold; contradiction = stat_distance >= np.median(stat_distance)
    return {"similarity_threshold": float(threshold), "mean_high_similarity": float(similarity[high].mean()), "mean_stat_distance_high_similarity": float(stat_distance[high].mean()), "collision_rate_within_high_similarity": float(contradiction[high].mean()), "n_high_similarity": int(high.sum())}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml")); parser.add_argument("--dataset"); parser.add_argument("--model"); parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(); cfg = yaml.safe_load(args.config.read_text()); seed = int(cfg["experiment"]["seed"]); device = device_from_config(cfg)
    out = args.output_root if args.output_root is not None else ROOT / cfg["experiment"]["output_root"]
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    summaries, probes, collisions = [], [], []
    for run in cfg["runs"]:
        if args.dataset and run["dataset"] not in args.dataset.split(","): continue
        if args.model and run["model"] not in args.model.split(","): continue
        set_seed(seed); runner = CTDGRunner(run, cfg, device, ROOT); frame = runner.prepare(); statistics = HistoryStatistics(frame, runner.num_nodes); model = build_model_for_run(run, cfg, runner.num_nodes, device, frame)
        random_data = extract(runner, model, statistics, seed + 100); optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"]["weight_decay"]))
        for epoch in range(1, int(cfg["training"]["epochs"]) + 1): runner.train_epoch(model, optimizer, epoch)
        trained_data = extract(runner, model, statistics, seed + 100); summary = {"dataset": run["dataset"], "model": run["model"], "n": len(trained_data["label"]), "trained_auc": float(roc_auc_score(trained_data["label"], trained_data["logit"]))}; summaries.append(summary)
        for state, data in (("random", random_data), ("trained", trained_data)):
            for representation in REPRESENTATIONS:
                probes.extend({"dataset": run["dataset"], "model": run["model"], "encoder_state": state, "representation": representation, **row} for row in fit_recovery_probes(data[representation], data["stats"], cfg["probe"], seed))
                collisions.append({"dataset": run["dataset"], "model": run["model"], "encoder_state": state, "representation": representation, **collision_metrics(data[representation], data["stats"], cfg["probe"])})
        print(json.dumps(summary))
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False); pd.DataFrame(probes).to_csv(out / "probe_results.csv", index=False); pd.DataFrame(collisions).to_csv(out / "collision_results.csv", index=False)
    (out / "result.json").write_text(json.dumps({"summary": summaries, "probe": probes, "collision": collisions}, indent=2))


if __name__ == "__main__": main()
