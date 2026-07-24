#!/usr/bin/env python3
"""Check baseline containment and parameter-count equality for all models."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import CRAFT, DyGFormer, GraphMixer, TGAT


def inputs(batch: int = 4, length: int = 6) -> tuple[torch.Tensor, ...]:
    return (
        torch.arange(batch) % 20,
        torch.arange(batch, 2 * batch) % 20,
        torch.arange(batch).float() + 10,
        torch.arange(batch * length).reshape(batch, length) % 20,
        torch.arange(batch * length).reshape(batch, length).float(),
        torch.ones(batch, length, 1),
        torch.ones(batch, length, dtype=torch.bool),
    )


def check(name: str, model_class, kwargs: dict) -> dict[str, float | int | bool | str]:
    torch.manual_seed(7)
    baseline = model_class(**kwargs)
    torch.manual_seed(7)
    explicit_p1 = model_class(**kwargs, attention_norm_power=1.0)
    modified_kwargs = dict(kwargs, attention_norm_power=1.1)
    if name == "GraphMixer":
        modified_kwargs["mixer_attention_norm_power"] = 1.0
    torch.manual_seed(7)
    modified = model_class(**modified_kwargs)
    baseline.eval(); explicit_p1.eval(); modified.eval()
    with torch.no_grad():
        baseline_result = baseline(*inputs())
        p1_result = explicit_p1(*inputs())
        modified_result = modified(*inputs())
    return {
        "model": name,
        "parameter_count_equal": sum(x.numel() for x in baseline.parameters()) == sum(x.numel() for x in modified.parameters()),
        "representation_width_equal": baseline_result.aux["training_representation"].shape[1] == modified_result.aux["training_representation"].shape[1],
        "explicit_p1_logit_max_error": float((baseline_result.logits - p1_result.logits).abs().max()),
        "p1_to_p1p1_logit_difference": float((baseline_result.logits - modified_result.logits).abs().max()),
    }


def main() -> None:
    checks = [
        check("CRAFT", CRAFT, {"num_nodes": 20, "hidden_dim": 16, "num_heads": 2, "num_layers": 2, "max_neighbors": 6, "hidden_dropout": 0.0, "attention_dropout": 0.0, "embedding_dropout": 0.0}),
        check("TGAT", TGAT, {"num_nodes": 20, "hidden_dim": 16, "time_dim": 8, "dropout": 0.0}),
        check("DyGFormer", DyGFormer, {"num_nodes": 20, "hidden_dim": 16, "time_dim": 8, "dropout": 0.0, "num_layers": 1, "num_heads": 2, "patch_size": 2}),
        check("GraphMixer", GraphMixer, {"num_nodes": 20, "hidden_dim": 16, "time_dim": 8, "dropout": 0.0, "mixer_layers": 2}),
    ]
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
