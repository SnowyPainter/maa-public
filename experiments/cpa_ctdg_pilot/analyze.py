#!/usr/bin/env python3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent
summary = pd.read_csv(ROOT / "outputs/summary.csv")
metrics = ["auc", "shared_linear_recovery", "shared_extratrees_recovery", "context_margin"]
means = summary.groupby(["model", "dataset", "variant"])[metrics].mean().reset_index()
base = means[means.variant == "baseline"].set_index(["model", "dataset"])
rows = []
for row in means.itertuples(index=False):
    key = (row.model, row.dataset)
    out = {"model": row.model, "dataset": row.dataset, "variant": row.variant}
    raw = summary[(summary.model == row.model) & (summary.dataset == row.dataset)]
    for metric in metrics:
        out[metric] = getattr(row, metric)
        out[f"delta_{metric}"] = getattr(row, metric) - base.loc[key, metric]
        pivot = raw.pivot(index="seed", columns="variant", values=metric)
        out[f"wins_{metric}"] = int((pivot[row.variant] > pivot["baseline"]).sum()) if row.variant in pivot else 0
    rows.append(out)
report = pd.DataFrame(rows)
report.to_csv(ROOT / "outputs/comparison.csv", index=False)
print(report.to_string(index=False))
