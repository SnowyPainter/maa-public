#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "outputs"
rows = []

# CTDG: compare the matched CPA run against the earlier fixed-power sweep.
new = pd.read_csv(ROOT / "experiments/cpa_ctdg_pilot/outputs/summary.csv")
old = pd.read_csv(ROOT / "experiments/normalization_completion/outputs/power_sensitivity/power_summary.csv")
for variant, old_variant in {"baseline": "fixed_1", "maa": "fixed_1p1"}.items():
    joined = new[new.variant == variant].merge(
        old[old.variant == old_variant], on=["model", "dataset", "seed"], suffixes=("_new", "_old")
    )
    for metric, current, previous in [
        ("auc", "auc_new", "auc_old"), ("linear_recovery", "shared_linear_recovery", "shared_ridge"),
        ("extratrees_recovery", "shared_extratrees_recovery", "shared_et"),
        ("context_margin", "context_margin_new", "context_margin_old"),
    ]:
        error = (joined[current] - joined[previous]).abs()
        rows.append({"domain": "CTDG", "variant": variant, "metric": metric,
                     "n": len(error), "mean_absolute_repeat_error": error.mean(), "max_absolute_repeat_error": error.max()})

# MTPP: exact independent rerun under the same evaluation settings.
new = pd.read_csv(OUT / "mtpp.csv"); repeat = pd.read_csv(OUT / "mtpp_replicate.csv")
joined = new[new.variant.isin(["baseline", "maa"])].merge(
    repeat, on=["model", "dataset", "variant", "seed"], suffixes=("_new", "_repeat")
)
for metric in ["point_process_nll", "next_mark_nll", "next_time_rmse", "recovery_whole_history_count", "recovery_mean"]:
    error = (joined[f"{metric}_new"] - joined[f"{metric}_repeat"]).abs()
    rows.append({"domain": "MTPP", "variant": "baseline+maa", "metric": metric,
                 "n": len(error), "mean_absolute_repeat_error": error.mean(), "max_absolute_repeat_error": error.max()})

report = pd.DataFrame(rows)
report.to_csv(OUT / "reproducibility_audit.csv", index=False)
print(report.to_string(index=False))
