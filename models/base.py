from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class ModelResult:
    logits: torch.Tensor
    aux: dict[str, torch.Tensor] = field(default_factory=dict)


class TemporalLinkModel(nn.Module):
    """Marker base class for chronological future-link models."""

    model_name = "temporal_link_model"
