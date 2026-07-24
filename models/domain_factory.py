from __future__ import annotations

from typing import Any

from .mtpp import AttNHP, THP
from .rag import FiD, LEDEvidenceSelector
from .stpp import DeepSTPP, NeuralSTPP
from .tkg import RENet, XERTE


DOMAIN_MODEL_REGISTRY = {
    "AttNHP": AttNHP,
    "THP": THP,
    "FiD": FiD,
    "LED": LEDEvidenceSelector,
    "xERTE": XERTE,
    "RE-NET": RENet,
    "NeuralSTPP": NeuralSTPP,
    "DeepSTPP": DeepSTPP,
}


def build_domain_model(name: str, **kwargs: Any):
    try:
        model = DOMAIN_MODEL_REGISTRY[name]
    except KeyError as error:
        choices = ", ".join(DOMAIN_MODEL_REGISTRY)
        raise ValueError(f"unknown domain model {name!r}; choose from {choices}") from error
    return model(**kwargs)


__all__ = ["DOMAIN_MODEL_REGISTRY", "build_domain_model"]
