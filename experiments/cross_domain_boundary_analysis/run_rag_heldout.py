from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cross_domain_boundary_analysis.run_rag import evaluate_boundary
from experiments.cross_domain_model_validation.run_rag import load, pretrained_fid, seed_all, train

OUT = Path(__file__).parent / "outputs"


def split_items(items):
    """Return disjoint fit, probe-fit, validation, and untouched-test splits."""
    n = len(items)
    a, b, c = int(n * .60), int(n * .75), int(n * .85)
    return items[:a], items[a:b], items[b:c], items[c:]


def train_and_evaluate(power, seed, fit, probe, evaluation, args, tokenizer, label_ids, device):
    seed_all(seed)
    model = pretrained_fid(args.pretrained, power, device)
    train(model, fit, device, args.epochs, args.batch_size, seed, label_ids)
    result = evaluate_boundary(model, probe, evaluation, device, args.batch_size, label_ids)
    del model
    torch.cuda.empty_cache()
    return result


def paired_test(values):
    values = np.asarray(values, dtype=float)
    if np.allclose(values, 0):
        return 1.0
    return float(wilcoxon(values, alternative="greater", zero_method="wilcox").pvalue)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-powers", nargs="+", type=float, default=[1.02, 1.05, 1.1, 1.2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29, 41, 53])
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--passages", type=int, default=4)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--pretrained", default="google-t5/t5-small")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prepared = {}
    validation_rows = []
    for seed in args.seeds:
        tokenizer = AutoTokenizer.from_pretrained(args.pretrained)
        label_ids = [tokenizer.encode(x, add_special_tokens=False)[0] for x in ("partial", "complete")]
        seed_all(seed)
        items = load(args.limit, seed, args.passages, args.length, tokenizer)
        prepared[seed] = (tokenizer, label_ids, *split_items(items))
        _, _, fit, probe, validation, _ = prepared[seed]
        for power in args.candidate_powers:
            metrics = train_and_evaluate(
                power, seed, fit, probe, validation, args, tokenizer, label_ids, device
            )
            row = {"phase": "validation", "seed": seed, "power": power, **metrics}
            validation_rows.append(row)
            print(json.dumps(row), flush=True)

    validation = pd.DataFrame(validation_rows)
    primary = "raw_linear_complete_partial_auc"
    means = validation.groupby("power")[primary].mean()
    selected_power = float(means.idxmax())

    test_rows = []
    for seed in args.seeds:
        tokenizer, label_ids, fit, probe, _, test = prepared[seed]
        for power in (1.0, selected_power):
            metrics = train_and_evaluate(
                power, seed, fit, probe, test, args, tokenizer, label_ids, device
            )
            row = {"phase": "test", "seed": seed, "power": power, **metrics}
            test_rows.append(row)
            print(json.dumps(row), flush=True)

    test = pd.DataFrame(test_rows)
    summary = {
        "selection_metric": primary,
        "candidate_powers": args.candidate_powers,
        "validation_mean_by_power": {str(k): float(v) for k, v in means.items()},
        "selected_power": selected_power,
        "test": {},
    }
    metrics = [column for column in test if column not in {"phase", "seed", "power"}]
    for metric in metrics:
        pivot = test.pivot(index="seed", columns="power", values=metric)
        delta = pivot[selected_power] - pivot[1.0]
        summary["test"][metric] = {
            "baseline_mean": float(pivot[1.0].mean()),
            "selected_mean": float(pivot[selected_power].mean()),
            "mean_delta": float(delta.mean()),
            "relative_percent": float(delta.mean() / abs(pivot[1.0].mean()) * 100),
            "positive_seeds": int((delta > 0).sum()),
            "n_seeds": int(len(delta)),
            "paired_one_sided_wilcoxon_p": paired_test(delta),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([validation, test], ignore_index=True).to_csv(OUT / "rag_heldout.csv", index=False)
    (OUT / "rag_heldout_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
