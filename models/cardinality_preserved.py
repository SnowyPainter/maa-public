from __future__ import annotations

import torch
from torch import nn
from contextlib import contextmanager
import functools
from typing import Any, Iterator
import numpy as np


CPA_MODES = {"none", "scaled", "additive"}


def validate_cpa_mode(mode: str) -> str:
    value = str(mode).lower()
    if value not in CPA_MODES:
        raise ValueError(f"unknown CPA mode {mode!r}; choose from {sorted(CPA_MODES)}")
    return value


def cardinality_preserved_aggregate(
    weighted: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    mode: str,
    sequence_dim: int = -2,
) -> torch.Tensor:
    """Apply the fixed CPA variants from Zhang and Xie (IJCAI 2020).

    ``scaled`` is f-Scaled CPA: |X| times the attention-weighted aggregate.
    ``additive`` is f-Additive CPA: the weighted aggregate plus the unweighted
    value sum.  These variants have no learned auxiliary MLP, making their
    additional cardinality input explicit and the CTDG comparison reproducible.
    """
    mode = validate_cpa_mode(mode)
    if mode == "none":
        return weighted
    if mask is None:
        valid = torch.ones(values.shape[:-1], dtype=values.dtype, device=values.device)
    else:
        valid = mask.to(dtype=values.dtype, device=values.device)
        while valid.ndim < values.ndim - 1:
            valid = valid.unsqueeze(1)
    count = valid.sum(dim=-1, keepdim=False).clamp_min(1.0)
    if mode == "scaled":
        while count.ndim < weighted.ndim:
            count = count.unsqueeze(-1)
        return weighted * count
    unweighted = (values * valid.unsqueeze(-1)).sum(dim=sequence_dim)
    while unweighted.ndim < weighted.ndim:
        unweighted = unweighted.unsqueeze(-2)
    return weighted + unweighted


__all__ = ["CPA_MODES", "cardinality_preserved_aggregate", "validate_cpa_mode"]


@contextmanager
def patched_cardinality_softmax(mode: str) -> Iterator[None]:
    """Patch one reference attention call with fixed CPA coefficients."""
    import torch.nn.functional as F

    mode = validate_cpa_mode(mode)
    if mode == "none":
        yield
        return
    original_f, original_torch = F.softmax, torch.softmax

    def transform(input: torch.Tensor, weights: torch.Tensor, dim: int) -> torch.Tensor:
        # Reference attention implementations use either -inf or a large
        # negative sentinel for masked logits.
        valid = torch.isfinite(input) & (input > -1e8)
        count = valid.sum(dim=dim, keepdim=True).clamp_min(1).to(weights.dtype)
        return weights * count if mode == "scaled" else weights + valid.to(weights.dtype)

    @functools.wraps(original_f)
    def f_replacement(input: torch.Tensor, dim: int | None = None, _stacklevel: int = 3,
                      dtype: torch.dtype | None = None):
        del _stacklevel
        axis = -1 if dim is None else dim
        return transform(input, original_f(input, dim=axis, dtype=dtype), axis)

    def torch_replacement(input: torch.Tensor, dim: int, dtype: torch.dtype | None = None, *, out=None):
        result = transform(input, original_torch(input, dim=dim, dtype=dtype), dim)
        if out is not None:
            out.copy_(result)
            return out
        return result

    F.softmax, torch.softmax = f_replacement, torch_replacement
    try:
        yield
    finally:
        F.softmax, torch.softmax = original_f, original_torch


def patch_module_cpa(module: nn.Module, mode: str) -> None:
    mode = validate_cpa_mode(mode)
    if mode == "none":
        return
    if hasattr(module, "_cpa_original_forward"):
        module._cpa_mode = mode
        return
    module._cpa_original_forward = module.forward
    module._cpa_mode = mode

    @functools.wraps(module.forward)
    def forward(*args: Any, **kwargs: Any):
        with patched_cardinality_softmax(module._cpa_mode):
            return module._cpa_original_forward(*args, **kwargs)

    module.forward = forward


def make_segment_cpa(original, mode: str):
    mode = validate_cpa_mode(mode)
    if mode == "none":
        return original

    def segment(logits: torch.Tensor, segment_ids: np.ndarray, tc=None):
        weights = original(logits, segment_ids, tc)
        ids = torch.as_tensor(segment_ids, dtype=torch.long, device=weights.device)
        counts = torch.bincount(ids, minlength=int(ids.max().item()) + 1).to(weights.dtype)
        return weights * counts[ids] if mode == "scaled" else weights + torch.ones_like(weights)

    return segment


__all__ += ["make_segment_cpa", "patch_module_cpa", "patched_cardinality_softmax"]
