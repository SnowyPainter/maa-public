#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "outputs"
VARIANTS = ["baseline", "cpa_scaled", "cpa_additive", "maa"]


def paired_table(frame, keys, metrics, lower=()):
    means = frame.groupby(keys + ["variant"])[metrics].mean()
    rows = []
    for key, group in frame.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        baseline = means.loc[key + ("baseline",)]
        for variant in VARIANTS:
            values = means.loc[key + (variant,)]
            row = {name: value for name, value in zip(keys, key)} | {"variant": variant}
            pivot = group.pivot(index="seed", columns="variant", values=metrics)
            for metric in metrics:
                delta = float(values[metric] - baseline[metric])
                oriented = -delta if metric in lower else delta
                seed_delta = pivot[metric][variant] - pivot[metric]["baseline"]
                if metric in lower:
                    seed_delta = -seed_delta
                row[metric] = float(values[metric]); row[f"delta_{metric}"] = delta
                row[f"wins_{metric}"] = int((seed_delta > 0).sum())
                row[f"oriented_delta_{metric}"] = oriented
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ctdg = pd.read_csv(ROOT / "experiments/cpa_ctdg_pilot/outputs/summary.csv")
    ctdg_report = paired_table(
        ctdg, ["model", "dataset"],
        ["auc", "shared_linear_recovery", "shared_extratrees_recovery", "context_margin"],
    )
    mtpp = pd.read_csv(OUT / "mtpp.csv")
    mtpp_report = paired_table(
        mtpp, ["model", "dataset"],
        ["point_process_nll", "next_mark_nll", "next_time_rmse", "recovery_whole_history_count", "recovery_mean"],
        lower={"point_process_nll", "next_mark_nll", "next_time_rmse"},
    )
    tkg_parts = [pd.read_csv(path) for path in sorted(OUT.glob("tkg*_seed*.csv"))]
    tkg = pd.concat(tkg_parts, ignore_index=True)
    tkg_report = paired_table(
        tkg, ["model", "dataset"],
        ["visited_mrr", "visited_hits10", "recovery_pair_recurrence", "recovery_mean"],
    )
    ctdg_report.to_csv(OUT / "ctdg_comparison.csv", index=False)
    mtpp_report.to_csv(OUT / "mtpp_comparison.csv", index=False)
    tkg_report.to_csv(OUT / "tkg_comparison.csv", index=False)
    print("\nCTDG\n", ctdg_report.to_string(index=False))
    print("\nMTPP\n", mtpp_report.to_string(index=False))
    print("\nTKG\n", tkg_report.to_string(index=False))


if __name__ == "__main__":
    main()
