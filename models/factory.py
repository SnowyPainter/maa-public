from __future__ import annotations

from typing import Any

from .craft import CRAFT, CRAFTR
from .ctdg import DyGFormer, GraphMixer, TGAT

MODEL_REGISTRY = {"TGAT": TGAT, "DyGFormer": DyGFormer, "GraphMixer": GraphMixer, "CRAFT": CRAFT, "CRAFT-R": CRAFTR}


def build_model(name: str, **kwargs: Any):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)


__all__ = ["MODEL_REGISTRY", "build_model"]
