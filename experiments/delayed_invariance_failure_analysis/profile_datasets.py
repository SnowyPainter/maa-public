#!/usr/bin/env python3
"""Profile dataset properties that can turn scale adaptation into overfitting."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def jensen_shannon(left: Counter, right: Counter) -> float:
    keys = sorted(set(left) | set(right))
    p = np.asarray([left[key] for key in keys], dtype=np.float64)
    q = np.asarray([right[key] for key in keys], dtype=np.float64)
    p /= p.sum()
    q /= q.sum()
    m = (p + q) / 2.0
    positive_p, positive_q = p > 0, q > 0
    kl_p = np.sum(p[positive_p] * np.log2(p[positive_p] / m[positive_p]))
    kl_q = np.sum(q[positive_q] * np.log2(q[positive_q] / m[positive_q]))
    return float((kl_p + kl_q) / 2.0)


def history_saturation(frame: pd.DataFrame, split: int, width: int, endpoint: str) -> float:
    counts: Counter[int] = Counter()
    saturated: list[bool] = []
    for index, event in enumerate(frame.itertuples()):
        if index >= split:
            center = event.src if endpoint == "source" else event.dst
            saturated.append(counts[int(center)] >= width)
        counts[int(event.src)] += 1
        if event.src != event.dst:
            counts[int(event.dst)] += 1
    return float(np.mean(saturated))


def profile(dataset: str, path: Path, maximum: int, eval_ratio: float, history_len: int) -> dict:
    frame = pd.read_csv(path).sort_values("timestamp", kind="stable").iloc[-maximum:].reset_index(drop=True)
    split = min(max(1, int(len(frame) * (1 - eval_ratio))), len(frame) - 1)
    train, heldout = frame.iloc[:split], frame.iloc[split:]
    train_pairs = Counter(zip(train.src.astype(int), train.dst.astype(int)))
    heldout_pairs = list(zip(heldout.src.astype(int), heldout.dst.astype(int)))
    prior_pair_counts = np.asarray([train_pairs[pair] for pair in heldout_pairs])
    destination_share = frame.dst.value_counts(normalize=True)
    return {
        "dataset": dataset,
        "events": len(frame),
        "sources": int(frame.src.nunique()),
        "destinations": int(frame.dst.nunique()),
        "unique_pairs": int(frame.groupby(["src", "dst"]).ngroups),
        "repeated_event_fraction": float(1 - frame.groupby(["src", "dst"]).ngroups / len(frame)),
        "heldout_unseen_pair_fraction": float(np.mean(prior_pair_counts == 0)),
        "heldout_prior_pair_count_mean": float(prior_pair_counts.mean()),
        "heldout_unseen_source_fraction": float((~heldout.src.isin(set(train.src))).mean()),
        "heldout_unseen_destination_fraction": float((~heldout.dst.isin(set(train.dst))).mean()),
        "destination_top1_share": float(destination_share.iloc[0]),
        "destination_hhi": float(np.square(destination_share.to_numpy()).sum()),
        "destination_train_heldout_js": jensen_shannon(Counter(train.dst), Counter(heldout.dst)),
        "heldout_source_history_saturated_fraction": history_saturation(
            frame, split, history_len, "source"
        ),
        "heldout_destination_history_saturated_fraction": history_saturation(
            frame, split, history_len, "destination"
        ),
    }


def main() -> None:
    analysis_cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / analysis_cfg["base_config"]).read_text(encoding="utf-8"))
    records = []
    for run in cfg["runs"]:
        if run["model"] != "GraphMixer":
            continue
        records.append(profile(
            run["dataset"], ROOT / run["path"], int(cfg["training"]["max_examples"]),
            float(cfg["training"]["eval_ratio"]), int(cfg["training"]["history_len"]),
        ))
    result = pd.DataFrame(records).sort_values("dataset")
    result.to_csv(HERE / "dataset_profile.csv", index=False)
    columns = [
        "dataset", "sources", "destinations", "unique_pairs", "repeated_event_fraction",
        "heldout_unseen_pair_fraction", "destination_top1_share",
        "destination_train_heldout_js", "heldout_source_history_saturated_fraction",
        "heldout_destination_history_saturated_fraction",
    ]
    labels = {
        "dataset": "Dataset", "sources": "#src", "destinations": "#dst",
        "unique_pairs": "#pairs", "repeated_event_fraction": "repeat events",
        "heldout_unseen_pair_fraction": "unseen held-out pairs",
        "destination_top1_share": "top-1 dst share", "destination_train_heldout_js": "dst JS",
        "heldout_source_history_saturated_fraction": "history=50",
        "heldout_destination_history_saturated_fraction": "dst history=50",
    }
    display = result[columns].rename(columns=labels).copy()
    for column in ("repeat events", "unseen held-out pairs", "top-1 dst share", "history=50", "dst history=50"):
        display[column] = display[column].map(lambda value: f"{100 * value:.1f}%")
    display["dst JS"] = display["dst JS"].map(lambda value: f"{value:.3f}")
    header = "| " + " | ".join(display.columns) + " |"
    divider = "|" + "|".join("---" for _ in display.columns) + "|"
    table_rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in display.itertuples(index=False, name=None)
    ]
    lines = [
        "# Dataset failure profile", "",
        "The profile uses the exact final 32,768-event chronological window and 70/30 split used by the experiment.",
        "",
        header, divider, *table_rows, "",
        "`unseen held-out pairs` is the fraction of evaluation edges whose ordered source–destination pair never occurs in train. "
        "`dst JS` is Jensen–Shannon divergence between train and held-out destination distributions. "
        "These descriptors diagnose generalization pressure; they do not by themselves establish causality.",
    ]
    (HERE / "dataset_profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()
