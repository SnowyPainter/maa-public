from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def validate_power(normalization_power: float) -> float:
    power = float(normalization_power)
    if power < 1.0:
        raise ValueError("normalization_power must be at least one")
    return power


def mass_aware_softmax(
    logits: torch.Tensor,
    *,
    normalization_power: float,
    dim: int = -1,
    dtype: torch.dtype | None = None,
    original_softmax: Callable[..., torch.Tensor] = F.softmax,
    **kwargs: Any,
) -> torch.Tensor:
    """Return Lp-normalized exponential weights.

    If alpha=softmax(logits), the returned weights are alpha/||alpha||_p.
    Calling the original operator at p=1 makes the reference path bit-for-bit
    identical, including its dtype behavior.
    """
    power = validate_power(normalization_power)
    weights = original_softmax(logits, dim=dim, dtype=dtype, **kwargs)
    if power == 1.0:
        return weights
    stable = weights.float() if weights.dtype in (torch.float16, torch.bfloat16) else weights
    denominator = stable.pow(power).sum(dim=dim, keepdim=True).clamp_min(
        torch.finfo(stable.dtype).tiny
    ).pow(1.0 / power)
    return weights / denominator.to(weights.dtype)


@contextmanager
def patched_torch_softmax(normalization_power: float) -> Iterator[None]:
    """Scope MAA to one upstream attention forward call."""
    power = validate_power(normalization_power)
    if power == 1.0:
        yield
        return
    original = F.softmax
    original_torch = torch.softmax

    @functools.wraps(original)
    def replacement(input: torch.Tensor, dim: int | None = None, _stacklevel: int = 3,
                    dtype: torch.dtype | None = None):
        del _stacklevel
        return mass_aware_softmax(
            input,
            normalization_power=power,
            dim=-1 if dim is None else dim,
            dtype=dtype,
            original_softmax=original,
        )

    F.softmax = replacement
    def torch_replacement(input: torch.Tensor, dim: int, dtype: torch.dtype | None = None, *, out=None):
        result = mass_aware_softmax(
            input, normalization_power=power, dim=dim, dtype=dtype,
            original_softmax=original_torch,
        )
        if out is not None:
            out.copy_(result)
            return out
        return result
    torch.softmax = torch_replacement
    try:
        yield
    finally:
        F.softmax = original
        torch.softmax = original_torch


def patch_module_softmax(module: nn.Module, normalization_power: float) -> None:
    """Apply MAA only while ``module.forward`` executes."""
    power = validate_power(normalization_power)
    if hasattr(module, "_maa_original_forward"):
        module._maa_normalization_power = power
        return
    original = module.forward
    module._maa_original_forward = original
    module._maa_normalization_power = power

    @functools.wraps(original)
    def forward(*args: Any, **kwargs: Any):
        with patched_torch_softmax(module._maa_normalization_power):
            return module._maa_original_forward(*args, **kwargs)

    module.forward = forward


def patch_multihead_attention(module: nn.MultiheadAttention, normalization_power: float) -> None:
    """Exact MAA path for PyTorch MHA, whose fused kernel hides its softmax."""
    power = validate_power(normalization_power)
    if power == 1.0:
        return
    if hasattr(module, "_maa_original_forward"):
        module._maa_normalization_power = power
        return
    original = module.forward
    module._maa_original_forward = original
    module._maa_normalization_power = power

    def forward(
        query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
        average_attn_weights=True, is_causal=False,
    ):
        del is_causal
        unbatched = query.ndim == 2
        if unbatched:
            query, key, value = query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1)
        if module.batch_first:
            query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)
        target_len, batch, embed_dim = query.shape
        source_len = key.shape[0]
        q, k, v = F._in_projection_packed(
            query, key, value, module.in_proj_weight, module.in_proj_bias
        )
        head_dim = embed_dim // module.num_heads
        q = q.contiguous().view(target_len, batch, module.num_heads, head_dim).permute(1, 2, 0, 3)
        k = k.contiguous().view(source_len, batch, module.num_heads, head_dim).permute(1, 2, 0, 3)
        v = v.contiguous().view(source_len, batch, module.num_heads, head_dim).permute(1, 2, 0, 3)
        scores = torch.matmul(q * head_dim ** -0.5, k.transpose(-2, -1))
        if attn_mask is not None:
            mask = attn_mask
            if mask.ndim == 2:
                mask = mask[None, None]
            elif mask.ndim == 3:
                mask = mask.view(batch, module.num_heads, target_len, source_len)
            scores = scores.masked_fill(mask, -torch.inf) if mask.dtype == torch.bool else scores + mask
        if key_padding_mask is not None:
            padding = key_padding_mask[:, None, None, :]
            scores = scores.masked_fill(padding, -torch.inf) if padding.dtype == torch.bool else scores + padding
        weights = mass_aware_softmax(
            scores, normalization_power=module._maa_normalization_power, dim=-1
        )
        if getattr(module, "_maa_capture_gate", False):
            # Retain the same-dimensional scale for boundary diagnostics.  It
            # is neither exposed to probes nor appended to the representation.
            module._maa_last_gate = weights.sum(dim=-1)
        weights = F.dropout(weights, p=module.dropout, training=module.training)
        output = torch.matmul(weights, v).permute(2, 0, 1, 3).contiguous().view(target_len, batch, embed_dim)
        output = F.linear(output, module.out_proj.weight, module.out_proj.bias)
        if module.batch_first:
            output = output.transpose(0, 1)
        if unbatched:
            output = output.squeeze(0 if module.batch_first else 1)
            weights = weights.squeeze(0)
        if not need_weights:
            return output, None
        if average_attn_weights:
            weights = weights.mean(dim=0 if unbatched else 1)
        return output, weights

    module.forward = forward


def make_reference_attention(
    original_attention: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    normalization_power: float,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Build the Annotated-Transformer attention function used by AttNHP/THP."""
    power = validate_power(normalization_power)
    if power == 1.0:
        return original_attention

    def attention(query, key, value, mask=None, dropout=None):
        scores = torch.matmul(query, key.transpose(-2, -1)) / query.size(-1) ** 0.5
        if mask is not None:
            scores = scores.masked_fill(mask > 0, -1e9)
        weights = mass_aware_softmax(scores, normalization_power=power, dim=-1)
        if dropout is not None:
            weights = dropout(weights)
        return torch.matmul(weights, value), weights

    return attention


def make_segment_softmax(
    original: Callable[..., torch.Tensor], normalization_power: float
) -> Callable[..., torch.Tensor]:
    """Build an Lp-normalized equivalent of xERTE's segment softmax."""
    power = validate_power(normalization_power)
    if power == 1.0:
        return original

    def segment_softmax(logits: torch.Tensor, segment_ids: np.ndarray, tc=None):
        del tc
        ids = torch.as_tensor(segment_ids, dtype=torch.long, device=logits.device)
        count = int(ids.max().item()) + 1
        maxima = torch.full((count,), -torch.inf, dtype=logits.dtype, device=logits.device)
        maxima.scatter_reduce_(0, ids, logits, reduce="amax", include_self=True)
        mass = torch.exp(logits - maxima[ids])
        powered = torch.zeros(count, dtype=mass.dtype, device=mass.device)
        powered.scatter_add_(0, ids, mass.pow(power))
        denominator = powered.clamp_min(torch.finfo(mass.dtype).tiny).pow(1.0 / power)
        return mass / denominator[ids]

    return segment_softmax


def attention_gate(weights: torch.Tensor, normalization_power: float, dim: int = -1) -> torch.Tensor:
    """Expose the deterministic scale for diagnostics, not as a model feature."""
    power = validate_power(normalization_power)
    return weights.float().pow(power).sum(dim=dim).clamp_min(
        torch.finfo(torch.float32).tiny
    ).pow(-1.0 / power)


__all__ = [
    "attention_gate", "make_reference_attention", "make_segment_softmax",
    "mass_aware_softmax", "patch_module_softmax", "patch_multihead_attention", "validate_power",
]
