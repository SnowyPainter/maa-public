"""Select RAG MAA power under a validation task-preservation constraint.

The original held-out experiment selected the power that maximized a recovery
endpoint alone.  This companion experiment makes the intended representation--
task trade-off explicit: among powers whose validation task AUC is no worse
than standard attention, select the one with the strongest duplicate-masked
representation recovery.  The untouched test split remains unopened until the
single power has been selected.
"""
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
from experiments.cross_domain_boundary_analysis.run_rag_heldout import split_items
from experiments.cross_domain_model_validation.run_rag import (
    load,
    pretrained_fid,
    seed_all,
    train,
)

OUT = Path(__file__).parent / "outputs"


def train_and_evaluate(power, seed, fit, probe, evaluation, args, label_ids, device):
    seed_all(seed)
    model = pretrained_fid(args.pretrained, power, device)
    train(model, fit, device, args.epochs, args.batch_size, seed, label_ids)
    metrics = evaluate_boundary(
        model, probe, evaluation, device, args.batch_size, label_ids
    )
    del model
    torch.cuda.empty_cache()
    return metrics


def paired_pvalue(delta, alternative):
    values = np.asarray(delta, dtype=float)
    if np.allclose(values, 0):
        return 1.0
    return float(wilcoxon(values, alternative=alternative, zero_method="wilcox").pvalue)


def summarize(test, selected_power):
    result = {}
    metric_columns = [
        column for column in test
        if column not in {"phase", "seed", "power"}
    ]
    for metric in metric_columns:
        pivot = test.pivot(index="seed", columns="power", values=metric)
        delta = pivot[selected_power] - pivot[1.0]
        result[metric] = {
            "baseline_mean": float(pivot[1.0].mean()),
            "selected_mean": float(pivot[selected_power].mean()),
            "mean_delta": float(delta.mean()),
            "relative_percent": float(
                delta.mean() / max(abs(pivot[1.0].mean()), np.finfo(float).eps) * 100
            ),
            "positive_seeds": int((delta > 0).sum()),
            "n_seeds": int(len(delta)),
            "paired_two_sided_wilcoxon_p": paired_pvalue(delta, "two-sided"),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-powers", nargs="+", type=float, default=[1.02, 1.05, 1.1, 1.2]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29, 41, 53])
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--passages", type=int, default=4)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--pretrained", default="google-t5/t5-small")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    existing_path = OUT / "rag_heldout.csv"
    if not existing_path.exists():
        raise FileNotFoundError(
            "Run run_rag_heldout.py first; its candidate validation rows are reused."
        )
    existing = pd.read_csv(existing_path)
    candidate_validation = existing[
        (existing.phase == "validation")
        & existing.power.isin(args.candidate_powers)
        & existing.seed.isin(args.seeds)
    ].copy()
    if len(candidate_validation) != len(args.candidate_powers) * len(args.seeds):
        raise RuntimeError("Existing validation sweep does not match candidates/seeds.")

    prepared = {}
    baseline_validation_rows = []
    for seed in args.seeds:
        tokenizer = AutoTokenizer.from_pretrained(args.pretrained)
        label_ids = [
            tokenizer.encode(text, add_special_tokens=False)[0]
            for text in ("partial", "complete")
        ]
        seed_all(seed)
        items = load(args.limit, seed, args.passages, args.length, tokenizer)
        fit, probe, validation, test = split_items(items)
        prepared[seed] = (label_ids, fit, probe, test)
        metrics = train_and_evaluate(
            1.0, seed, fit, probe, validation, args, label_ids, device
        )
        row = {"phase": "validation", "seed": seed, "power": 1.0, **metrics}
        baseline_validation_rows.append(row)
        print(json.dumps(row), flush=True)

    validation = pd.concat(
        [pd.DataFrame(baseline_validation_rows), candidate_validation],
        ignore_index=True,
    )
    task_metric = "raw_task_complete_partial_auc"
    recovery_metric = "deduplicated_linear_complete_partial_auc"
    means = validation.groupby("power")[[task_metric, recovery_metric]].mean()
    baseline_task = float(means.loc[1.0, task_metric])
    feasible = means.loc[
        [power for power in args.candidate_powers if means.loc[power, task_metric] >= baseline_task]
    ]
    if feasible.empty:
        raise RuntimeError(
            "No candidate preserves validation task AUC; do not open the test split."
        )
    selected_power = float(feasible[recovery_metric].idxmax())

    # Reuse the deterministic p=1 untouched-test rows from the original held-out
    # experiment and train only the single validation-selected MAA condition.
    baseline_test = existing[
        (existing.phase == "test")
        & np.isclose(existing.power, 1.0)
        & existing.seed.isin(args.seeds)
    ].copy()
    if len(baseline_test) != len(args.seeds):
        raise RuntimeError("Missing baseline untouched-test rows.")

    selected_test_rows = []
    for seed in args.seeds:
        label_ids, fit, probe, test = prepared[seed]
        metrics = train_and_evaluate(
            selected_power, seed, fit, probe, test, args, label_ids, device
        )
        row = {
            "phase": "test", "seed": seed, "power": selected_power, **metrics
        }
        selected_test_rows.append(row)
        print(json.dumps(row), flush=True)

    test = pd.concat([baseline_test, pd.DataFrame(selected_test_rows)], ignore_index=True)
    summary = {
        "selection_rule": (
            "maximize duplicate-masked linear recovery among powers whose mean "
            "validation raw task AUC is at least the p=1 mean"
        ),
        "task_metric": task_metric,
        "recovery_metric": recovery_metric,
        "validation_means": {
            str(power): {
                task_metric: float(row[task_metric]),
                recovery_metric: float(row[recovery_metric]),
            }
            for power, row in means.iterrows()
        },
        "feasible_powers": [float(power) for power in feasible.index],
        "selected_power": selected_power,
        "test": summarize(test, selected_power),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([validation, test], ignore_index=True).to_csv(
        OUT / "rag_task_preserving.csv", index=False
    )
    (OUT / "rag_task_preserving_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
