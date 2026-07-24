#!/usr/bin/env python3
"""Audit whether the common runtime routes source or destination history."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import CTDGRunner  # noqa: E402


def expected_histories(frame: pd.DataFrame, num_nodes: int, width: int) -> tuple[np.ndarray, ...]:
    source = np.zeros((len(frame), width), dtype=np.int64)
    destination = np.zeros((len(frame), width), dtype=np.int64)
    source_mask = np.zeros((len(frame), width), dtype=bool)
    destination_mask = np.zeros((len(frame), width), dtype=bool)
    histories = [deque(maxlen=width) for _ in range(num_nodes)]
    for row, event in enumerate(frame.itertuples()):
        src, dst = int(event.src), int(event.dst)
        for output, mask, center in (
            (source, source_mask, src), (destination, destination_mask, dst)
        ):
            history = list(histories[center])[-width:]
            if history:
                output[row, -len(history):] = [item[0] for item in history]
                mask[row, -len(history):] = True
        histories[src].append((dst, float(event.timestamp)))
        if src != dst:
            histories[dst].append((src, float(event.timestamp)))
    return source, destination, source_mask, destination_mask


def main() -> None:
    analysis_cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / analysis_cfg["base_config"]).read_text(encoding="utf-8"))
    records = []
    for run in cfg["runs"]:
        if run["model"] != "GraphMixer":
            continue
        runner = CTDGRunner(run, cfg, torch.device("cpu"), ROOT)
        frame = runner.prepare()
        expected_source, expected_destination, source_mask, destination_mask = expected_histories(
            frame, runner.num_nodes, int(cfg["training"]["history_len"])
        )
        # This is the exact consequence of writing source first and destination
        # second without clearing the row: the destination overwrites only its
        # valid suffix and any longer source prefix remains.
        expected_hybrid = expected_source.copy()
        expected_hybrid[destination_mask] = expected_destination[destination_mask]
        expected_hybrid_mask = source_mask | destination_mask
        actual = runner.history_nodes
        informative = np.any(expected_source != expected_destination, axis=1)
        heldout = np.zeros(len(frame), dtype=bool)
        heldout[runner.eval_idx] = True
        comparison = informative & heldout
        records.append({
            "dataset": run["dataset"],
            "informative_heldout_rows": int(comparison.sum()),
            "actual_equals_source": float(np.all(actual[comparison] == expected_source[comparison], axis=1).mean()),
            "source_mask_exact": float(np.all(runner.history_masks[comparison] == source_mask[comparison], axis=1).mean()),
            "actual_equals_destination": float(np.all(actual[comparison] == expected_destination[comparison], axis=1).mean()),
            "actual_equals_hybrid": float(np.all(actual[comparison] == expected_hybrid[comparison], axis=1).mean()),
            "hybrid_mask_exact": float(np.all(runner.history_masks[comparison] == expected_hybrid_mask[comparison], axis=1).mean()),
            "source_prefix_contamination": float(
                (source_mask[runner.eval_idx].sum(axis=1) > destination_mask[runner.eval_idx].sum(axis=1)).mean()
            ),
            "actual_full_history": float((runner.history_masks[runner.eval_idx].sum(axis=1) == actual.shape[1]).mean()),
        })
    result = pd.DataFrame(records).sort_values("dataset")
    result.to_csv(HERE / "history_routing_audit_corrected.csv", index=False)
    print(result.to_string(index=False))
    if not np.allclose(result.actual_equals_source, 1.0) or not np.allclose(result.source_mask_exact, 1.0):
        raise SystemExit("Runtime does not route the exact source history")


if __name__ == "__main__":
    main()
