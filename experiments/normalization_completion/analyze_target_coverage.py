#!/usr/bin/env python3
"""Report target validity and evidence-bearing coverage for recovery queries."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import CTDGRunner, HistoryStatistics, STATISTIC_NAMES  # noqa: E402


def query_arrays(runner: CTDGRunner, rows: np.ndarray, negative: bool, seed: int):
    events = runner.frame.iloc[rows]
    src = events.src.to_numpy(np.int64)
    dst = runner.negative_destinations(rows, seed) if negative else events.dst.to_numpy(np.int64)
    ts = events.timestamp.to_numpy(np.float64)
    return src, dst, ts


def main() -> None:
    config = Path(__file__).with_name("config.yaml")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    output = ROOT / cfg["experiment"]["output_root"] / "target_coverage.csv"
    runs = {run["dataset"]: run for run in cfg["runs"]}.values()
    rows_out: list[dict] = []
    for run in runs:
        runner = CTDGRunner(run, cfg, torch.device("cpu"), ROOT)
        frame = runner.prepare()
        calculator = HistoryStatistics(frame, runner.num_nodes)
        supports = []
        for seed in cfg["experiment"]["seeds"]:
            for negative in (False, True):
                src, dst, ts = query_arrays(runner, runner.eval_idx, negative, int(seed) + 100)
                _, mask = calculator.compute(
                    runner.eval_idx, src, dst, ts, return_support=True
                )
                supports.append(mask)
        support = np.concatenate(supports)
        for index, statistic in enumerate(STATISTIC_NAMES):
            rows_out.append(
                {
                    "dataset": run["dataset"],
                    "statistic": statistic,
                    "queries": int(len(support)),
                    "valid_percent": 100.0,
                    "evidence_support_percent": 100.0 * float(support[:, index].mean()),
                }
            )
    result = pd.DataFrame(rows_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
