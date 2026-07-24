from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cross_domain_model_validation.run_rag import (
    batch_arrays,
    load,
    pretrained_fid,
    representations,
    seed_all,
    train,
)

OUT = Path(__file__).parent / "outputs"


def mask_exact_duplicate_passages(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Remove exact duplicate passages after the first occurrence.

    This is a diagnostic upper bound for content-aware grouping, not the MAA
    method itself.  It tests whether MAA becomes meaningful once repeated tokens
    correspond to distinct evidence units rather than literal copies.
    """
    result = mask.clone()
    for batch in range(len(x)):
        seen: set[bytes] = set()
        for passage in range(x.shape[1]):
            key = x[batch, passage].cpu().numpy().tobytes()
            if key in seen:
                result[batch, passage] = False
            else:
                seen.add(key)
    return result


@torch.no_grad()
def condition_outputs(model, items, condition, device, batch_size, label_ids, deduplicate=False):
    model.eval(); zs = []; scores = []
    for start in range(0, len(items), batch_size):
        indices = np.arange(start, min(start + batch_size, len(items)))
        x, mask = batch_arrays(items, condition, indices)
        if deduplicate:
            mask = mask_exact_duplicate_passages(x, mask)
        x, mask = x.to(device), mask.to(device)
        label = label_ids[1] if condition == "complete" else label_ids[0]
        labels = torch.full((len(x), 1), label, dtype=torch.long, device=device)
        model(input_ids=x, attention_mask=mask, labels=labels)
        z = model.representation[:, 0]
        logits = model.backbone.lm_head(z)[:, label_ids]
        zs.append(z.cpu().numpy())
        scores.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(zs), np.concatenate(scores)


def fit_linear(train_a, train_b, test_a, test_b):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    model.fit(np.r_[train_a, train_b], np.r_[np.ones(len(train_a)), np.zeros(len(train_b))])
    truth = np.r_[np.ones(len(test_a)), np.zeros(len(test_b))]
    return float(roc_auc_score(truth, model.predict_proba(np.r_[test_a, test_b])[:, 1]))


def evaluate_boundary(model, probe, test, device, batch_size, label_ids):
    result = {}
    cache = {}
    for dedup_name, dedup in (("raw", False), ("deduplicated", True)):
        for split_name, items in (("probe", probe), ("test", test)):
            for condition in ("complete", "partial", "duplicate", "zero"):
                cache[(dedup_name, split_name, condition)] = condition_outputs(
                    model, items, condition, device, batch_size, label_ids, dedup
                )
        complete_z, complete_s = cache[(dedup_name, "test", "complete")]
        partial_z, partial_s = cache[(dedup_name, "test", "partial")]
        duplicate_z, duplicate_s = cache[(dedup_name, "test", "duplicate")]
        probe_complete = cache[(dedup_name, "probe", "complete")][0]
        probe_partial = cache[(dedup_name, "probe", "partial")][0]
        probe_duplicate = cache[(dedup_name, "probe", "duplicate")][0]
        result[f"{dedup_name}_task_complete_partial_auc"] = float(
            roc_auc_score(np.r_[np.ones(len(complete_s)), np.zeros(len(partial_s))], np.r_[complete_s, partial_s])
        )
        result[f"{dedup_name}_linear_complete_partial_auc"] = fit_linear(
            probe_complete, probe_partial, complete_z, partial_z
        )
        result[f"{dedup_name}_linear_complete_duplicate_auc"] = fit_linear(
            probe_complete, probe_duplicate, complete_z, duplicate_z
        )
        result[f"{dedup_name}_independence_margin"] = float(np.mean(complete_s - duplicate_s))
        result[f"{dedup_name}_complete_partial_margin"] = float(np.mean(complete_s - partial_s))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--powers", nargs="+", type=float, default=[1.0, 1.02, 1.1])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29])
    parser.add_argument("--limit", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--passages", type=int, default=4)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--pretrained", default="google-t5/t5-small")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in args.seeds:
        tokenizer = AutoTokenizer.from_pretrained(args.pretrained)
        label_ids = [tokenizer.encode(x, add_special_tokens=False)[0] for x in ("partial", "complete")]
        seed_all(seed)
        items = load(args.limit, seed, args.passages, args.length, tokenizer)
        first, second = int(len(items) * .7), int(len(items) * .85)
        fit, probe, test = items[:first], items[first:second], items[second:]
        for power in args.powers:
            seed_all(seed)
            model = pretrained_fid(args.pretrained, power, device)
            train(model, fit, device, args.epochs, args.batch_size, seed, label_ids)
            row = {"domain": "RAG", "seed": seed, "power": power, **evaluate_boundary(
                model, probe, test, device, args.batch_size, label_ids
            )}
            rows.append(row)
            print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "rag_boundary.csv", index=False)
    (OUT / "rag_boundary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
