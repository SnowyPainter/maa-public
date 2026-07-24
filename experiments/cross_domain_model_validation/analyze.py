from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).parent
OUT = ROOT / "outputs"


def paired(frame, baseline, proposed, keys, metrics):
    left = frame[np.isclose(frame.power, baseline)].set_index(keys)
    right = frame[np.isclose(frame.power, proposed)].set_index(keys)
    joined = left.join(right, lsuffix="_base", rsuffix="_maa", how="inner")
    rows = []
    for metric, direction in metrics:
        delta = joined[f"{metric}_maa"] - joined[f"{metric}_base"]
        oriented = -delta if direction == "lower" else delta
        row = {
            "metric": metric, "baseline_power": baseline, "maa_power": proposed,
            "n_pairs": len(delta), "baseline_mean": float(joined[f"{metric}_base"].mean()),
            "maa_mean": float(joined[f"{metric}_maa"].mean()), "mean_delta": float(delta.mean()),
            "wins": int((oriented > 0).sum()),
            "one_sided_wilcoxon_p": float(wilcoxon(oriented, alternative="greater").pvalue) if len(delta) >= 5 and np.any(delta) else np.nan,
        }
        rows.append(row)
    return rows


def main():
    summaries = {}
    mtpp = pd.read_csv(OUT / "mtpp_results.csv")
    summaries["MTPP"] = paired(mtpp, 1.0, 1.3, ["model", "dataset", "seed"], [
        ("next_mark_nll", "lower"), ("next_mark_accuracy", "higher"),
        ("recovery_accumulated_support", "higher"), ("recovery_mean", "higher"),
        ("behavior_add_support_margin", "higher"), ("behavior_remove_support_margin", "higher"),
    ])
    if (OUT / "tkg_results.csv").exists():
        tkg = pd.read_csv(OUT / "tkg_results.csv")
        # ICEWS18 uses a validation-selected p=1.02 and is stored separately so
        # that the selection and untouched test runs cannot be mixed.
        icews18_test = []
        for path in sorted(OUT.glob("tkg_icews18_test_seed*.json")):
            for row in json.loads(path.read_text()):
                recovery = row.pop("recovery", {})
                icews18_test.append({
                    **row,
                    **{f"recovery_{key}": value for key, value in recovery.items()},
                })
        if icews18_test:
            tkg = pd.concat([
                tkg[tkg.dataset.str.lower() != "icews18"],
                pd.DataFrame(icews18_test),
            ], ignore_index=True)
        summaries["TKG"] = []
        selected_power = {"icews14": 1.2, "icews18": 1.02}
        for dataset, power in selected_power.items():
            subset = tkg[tkg.dataset.str.lower() == dataset].copy()
            if "split" in subset.columns and dataset == "icews18":
                subset = subset[subset["split"] == "test"]
            values = paired(subset, 1.0, power, ["model", "dataset", "seed"], [
                ("visited_mrr", "higher"), ("visited_hits10", "higher"),
                ("recovery_pair_recurrence", "higher"), ("recovery_mean", "higher"),
            ])
            for value in values:
                value["dataset"] = dataset
            summaries["TKG"].extend(values)
    if (OUT / "stpp_results.csv").exists():
        stpp = pd.read_csv(OUT / "stpp_results.csv")
        summaries["STPP"] = paired(stpp, 1.0, 1.1, ["model", "dataset", "seed"], [
            ("nelbo", "lower"), ("recovery_mean", "higher"),
            ("behavior_ordered_density_rate", "higher"),
        ])
    if (OUT / "rag_results.csv").exists():
        rag = pd.read_csv(OUT / "rag_results.csv")
        powers = sorted(set(rag.power) - {1.0})
        if powers:
            summaries["RAG"] = paired(rag, 1.0, powers[0], ["model", "dataset", "seed"], [
                ("complete_partial_auc", "higher"),
                ("recovery_complete_support_linear_auc", "higher"),
                ("behavior_independence_gap", "higher"),
            ])
    rows = [{"domain": domain, **row} for domain, values in summaries.items() for row in values]
    pd.DataFrame(rows).to_csv(OUT / "paired_summary.csv", index=False)
    (OUT / "paired_summary.json").write_text(json.dumps(summaries, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
