from __future__ import annotations

import math

import torch
from torch import nn

from .cardinality_preserved import cardinality_preserved_aggregate, validate_cpa_mode


class TemporalAttention(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        dropout: float = 0.0,
        normalization_power: float = 1.0,
        output_l2_normalize: bool = False,
        cpa_mode: str = "none",
    ) -> None:
        super().__init__()
        if normalization_power < 1.0:
            raise ValueError("normalization_power must be at least one")
        self.query_proj = nn.Linear(input_dim, hidden_dim)
        self.key_proj = nn.Linear(input_dim, hidden_dim)
        self.value_proj = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.normalization_power = float(normalization_power)
        self.output_l2_normalize = bool(output_l2_normalize)
        self.cpa_mode = validate_cpa_mode(cpa_mode)

    def forward(self, query, memory, *, mask=None):
        squeeze = query.ndim == 2
        query = query.unsqueeze(1) if squeeze else query
        q, k, v = self.query_proj(query), self.key_proj(memory), self.value_proj(memory)
        logits = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(float(k.shape[-1]))
        if mask is not None:
            pair_mask = mask.unsqueeze(1) if mask.ndim == 2 else mask
            valid_logits = logits.masked_fill(~pair_mask, -torch.inf)
            has_history = pair_mask.any(-1, keepdim=True)
            valid_logits = torch.where(has_history, valid_logits, torch.zeros_like(valid_logits))
            log_normalizer = torch.where(
                has_history,
                torch.logsumexp(valid_logits, dim=-1, keepdim=True),
                torch.zeros_like(logits[..., :1]),
            )
            logits = logits.masked_fill(~pair_mask, torch.finfo(logits.dtype).min)
            logits = torch.where(~pair_mask.any(-1, keepdim=True), torch.zeros_like(logits), logits)
        else:
            log_normalizer = torch.logsumexp(logits, dim=-1, keepdim=True)
        standard_weights = torch.softmax(logits, dim=-1)
        if mask is not None:
            standard_weights = standard_weights * pair_mask.to(standard_weights.dtype)
        if self.normalization_power == 1.0:
            weights = standard_weights
        else:
            maximum = logits.amax(dim=-1, keepdim=True)
            mass = torch.exp(logits - maximum)
            if mask is not None:
                mass = mass * pair_mask.to(mass.dtype)
            denominator = mass.pow(self.normalization_power).sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(mass.dtype).tiny
            ).pow(1.0 / self.normalization_power)
            weights = mass / denominator
        output = torch.matmul(self.dropout(weights), v)
        output = cardinality_preserved_aggregate(
            output, v, pair_mask.squeeze(1) if mask is not None else None,
            mode=self.cpa_mode,
        )
        if self.output_l2_normalize:
            output = torch.nn.functional.normalize(output, p=2.0, dim=-1)
        if squeeze:
            output, weights = output.squeeze(1), weights.squeeze(1)
            log_normalizer = log_normalizer.squeeze(1).squeeze(-1)
        return output, {"attention": weights, "log_normalizer": log_normalizer}


class SinusoidalTimeEncoding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.register_buffer("frequencies", torch.exp(torch.linspace(0.0, 6.0, max(1, dim // 2))), persistent=False)
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        scaled = torch.log1p(t.float().clamp_min(0.0)).unsqueeze(-1) / self.frequencies
        encoded = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        return encoded[..., :self.dim] if encoded.shape[-1] >= self.dim else torch.nn.functional.pad(encoded, (0, self.dim - encoded.shape[-1]))
