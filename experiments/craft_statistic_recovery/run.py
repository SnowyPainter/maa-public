#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from experiments.common import CTDGRunner, HistoryStatistics, build_model_for_run, chronological_split, device_from_config, fit_recovery_probes, iter_batches, set_seed

REPRESENTATIONS = ("candidate_identity", "pair_representation", "predictor_input")


@torch.no_grad()
def extract(runner, model, statistics, seed):
    model.eval(); output = defaultdict(list); predictor_inputs = []
    handle = model.predictor.register_forward_pre_hook(lambda _module, args: predictor_inputs.append(args[0].detach()))
    try:
        for rows in iter_batches(runner.eval_idx, runner.batch_size):
            for label, negative in ((1, False), (0, True)):
                batch = runner.make_batch(rows, negative=negative, seed=seed); predictor_inputs.clear()
                result = model(*batch); dst = batch[1]
                output["row"].append(rows); output["label"].append(np.full(len(rows), label)); output["logit"].append(result.logits.cpu().numpy())
                output["src"].append(batch[0].cpu().numpy()); output["dst"].append(dst.cpu().numpy()); output["timestamp"].append(batch[2].cpu().numpy())
                candidate = model.embedding_norm(model.node_embedding(model._node_ids(dst)))
                output["candidate_identity"].append(candidate.cpu().numpy())
                output["pair_representation"].append(result.aux["edge_representation"].cpu().numpy())
                output["predictor_input"].append(predictor_inputs[-1].cpu().numpy())
    finally: handle.remove()
    data = {key: np.concatenate(value) for key, value in output.items()}
    order = np.lexsort((-data["label"], data["row"]))
    data = {key: value[order] for key, value in data.items()}
    data["stats"] = statistics.compute(data["row"], data["src"], data["dst"], data["timestamp"])
    return data


def utility(data, cfg):
    train, test = chronological_split(len(data["label"]), float(cfg["probe"]["train_ratio"])); rows = []
    for name, features in (("logit", data["logit"][:, None]), ("logit_plus_statistics", np.column_stack([data["logit"], data["stats"]]))):
        scaler = StandardScaler().fit(features[train]); classifier = LogisticRegression(max_iter=3000).fit(scaler.transform(features[train]), data["label"][train])
        probability = classifier.predict_proba(scaler.transform(features[test]))[:, 1]
        rows.append({"features": name, "auc": float(roc_auc_score(data["label"][test], probability)), "logloss": float(log_loss(data["label"][test], probability))})
    return rows


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml")); parser.add_argument("--dataset"); parser.add_argument("--model"); parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(); cfg = yaml.safe_load(args.config.read_text()); seed = int(cfg["experiment"]["seed"]); device = device_from_config(cfg)
    out = args.output_root if args.output_root is not None else ROOT / cfg["experiment"]["output_root"]
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True); summaries, probes, utilities = [], [], []
    for run in cfg["runs"]:
        if args.dataset and run["dataset"] not in args.dataset.split(","): continue
        if args.model and run["model"] not in args.model.split(","): continue
        set_seed(seed); runner = CTDGRunner(run, cfg, device, ROOT); frame = runner.prepare(); stats = HistoryStatistics(frame, runner.num_nodes); model = build_model_for_run(run, cfg, runner.num_nodes, device, frame)
        random_data = extract(runner, model, stats, seed + 100); optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"]["weight_decay"]))
        for epoch in range(1, int(cfg["training"]["epochs"]) + 1): runner.train_epoch(model, optimizer, epoch)
        trained_data = extract(runner, model, stats, seed + 100); auc = roc_auc_score(trained_data["label"], trained_data["logit"]); summary = {"dataset": run["dataset"], "model": run["model"], "n": len(trained_data["label"]), "trained_auc": float(auc)}; summaries.append(summary)
        for state, data in (("random", random_data), ("trained", trained_data)):
            for representation in REPRESENTATIONS:
                probes.extend({"dataset": run["dataset"], "model": run["model"], "encoder_state": state, "representation": representation, **row} for row in fit_recovery_probes(data[representation], data["stats"], cfg["probe"], seed))
        utilities.extend({"dataset": run["dataset"], "model": run["model"], **row} for row in utility(trained_data, cfg)); print(json.dumps(summary))
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False); pd.DataFrame(probes).to_csv(out / "probe_results.csv", index=False); pd.DataFrame(utilities).to_csv(out / "utility_results.csv", index=False)
    (out / "result.json").write_text(json.dumps({"summary": summaries, "probe": probes, "utility": utilities}, indent=2))


if __name__ == "__main__": main()
