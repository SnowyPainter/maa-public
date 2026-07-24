from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .attention import SinusoidalTimeEncoding, TemporalAttention
from .base import ModelResult, TemporalLinkModel


class PairScorer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.scale = math.sqrt(float(hidden_dim))

    def forward(self, src_state, dst_state, query, context):
        return (src_state * dst_state).sum(-1) / self.scale + self.mlp(torch.cat([src_state, dst_state, query, context], -1)).squeeze(-1)


class CTDGBase(TemporalLinkModel):
    def __init__(self, *, num_nodes: int, edge_feat_dim: int = 1, hidden_dim: int = 128, time_dim: int = 32, dropout: float = 0.1, attention_norm_power: float = 1.0, attention_output_l2_normalize: bool = False, cpa_mode: str = "none", **_: object) -> None:
        super().__init__(); self.num_nodes, self.hidden_dim = int(num_nodes), int(hidden_dim)
        self.node_embedding = nn.Embedding(num_nodes, hidden_dim)
        self.time_encoder = SinusoidalTimeEncoding(time_dim)
        self.edge_encoder = nn.Linear(edge_feat_dim, hidden_dim)
        self.memory_proj = nn.Sequential(nn.Linear(2 * hidden_dim + time_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.query_proj = nn.Sequential(nn.Linear(2 * hidden_dim + time_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.attn = TemporalAttention(
            hidden_dim,
            hidden_dim,
            dropout=dropout,
            normalization_power=attention_norm_power,
            output_l2_normalize=attention_output_l2_normalize,
            cpa_mode=cpa_mode,
        )
        self.output_norm = nn.LayerNorm(hidden_dim); self.scorer = PairScorer(hidden_dim, dropout)

    def raw_history(self, nodes, times, edge_features, query_time):
        node_h = self.node_embedding(nodes.long().clamp(0, self.num_nodes - 1)); edge_h = self.edge_encoder(edge_features.float())
        time_h = self.time_encoder((query_time[:, None] - times.float()).clamp_min(0))
        return self.memory_proj(torch.cat([node_h, edge_h, time_h], -1))

    def encode_memory(self, nodes, times, edge_features, query_time, mask):
        return self.raw_history(nodes, times, edge_features, query_time), mask, []

    def forward(self, src, dst, timestamp, history_nodes, history_times, history_edge_feats, history_mask=None, *_destination_history):
        src_h = self.node_embedding(src.long().clamp(0, self.num_nodes - 1)); dst_h = self.node_embedding(dst.long().clamp(0, self.num_nodes - 1))
        query = self.query_proj(torch.cat([src_h, dst_h, self.time_encoder(timestamp.float())], -1))
        memory, mask, internal_normalizers = self.encode_memory(history_nodes, history_times, history_edge_feats, timestamp, history_mask)
        context, info = self.attn(query, memory, mask=mask)
        pre_normalized_state = src_h + context
        state_mean = pre_normalized_state.mean(dim=-1)
        state_scale = torch.sqrt(pre_normalized_state.var(dim=-1, unbiased=False) + self.output_norm.eps)
        src_state = self.output_norm(pre_normalized_state)
        normalizers = torch.stack(
            (*internal_normalizers, info["log_normalizer"], state_mean, torch.log(state_scale)), dim=-1
        )
        decoder_state = torch.cat([src_state, dst_h, query, context], -1)
        logits = self.scorer(src_state, dst_h, query, context)
        training_representation = decoder_state
        return ModelResult(logits, {"context": context.detach(), "src_state": src_state.detach(), "decoder_state": decoder_state.detach(), "training_representation": training_representation, "attention_weights": info["attention"].detach(), "attention_log_normalizer": normalizers.detach()})


class TGAT(CTDGBase):
    """Reference TGAT-style temporal-neighbor attention."""
    model_name = "TGAT"


class DyGFormer(CTDGBase):
    """Reference DyGFormer-style patch encoder."""
    model_name = "DyGFormer"

    def __init__(self, *args, num_layers: int = 2, num_heads: int = 4, patch_size: int = 2, **kwargs) -> None:
        super().__init__(*args, **kwargs); self.patch_size = max(1, int(patch_size))
        self.patch_proj = nn.Sequential(nn.Linear(self.patch_size * self.hidden_dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU())
        layer = nn.TransformerEncoderLayer(self.hidden_dim, num_heads, 4 * self.hidden_dim, kwargs.get("dropout", 0.1), batch_first=True, activation="gelu", norm_first=True)
        self.patch_transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def encode_memory(self, nodes, times, edge_features, query_time, mask):
        memory = self.raw_history(nodes, times, edge_features, query_time); batch, length, hidden = memory.shape; pad = (-length) % self.patch_size
        if pad:
            memory = F.pad(memory, (0, 0, pad, 0)); mask = None if mask is None else F.pad(mask, (pad, 0), value=False)
        memory = self.patch_proj(memory.reshape(batch, -1, self.patch_size * hidden))
        patch_mask = None if mask is None else mask.reshape(batch, -1, self.patch_size).any(-1)
        if patch_mask is not None:
            empty = ~patch_mask.any(1)
            if empty.any(): patch_mask = patch_mask.clone(); patch_mask[empty, 0] = True; memory = memory.clone(); memory[empty, 0] = 0
        return self.patch_transformer(memory, src_key_padding_mask=None if patch_mask is None else ~patch_mask), patch_mask, []


class MixerBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float, normalization_power: float = 1.0) -> None:
        super().__init__(); self.channel = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * hidden_dim, hidden_dim)); self.gate = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.normalization_power = float(normalization_power)

    def forward(self, values, mask):
        values = values + self.channel(values); scores = self.gate(values).squeeze(-1)
        if mask is not None:
            valid_scores = scores.masked_fill(~mask, -torch.inf)
            has_history = mask.any(-1, keepdim=True)
            valid_scores = torch.where(has_history, valid_scores, torch.zeros_like(valid_scores))
            log_normalizer = torch.where(has_history, torch.logsumexp(valid_scores, -1, keepdim=True), torch.zeros_like(scores[:, :1])).squeeze(-1)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min); scores = torch.where(~has_history, torch.zeros_like(scores), scores)
        else:
            log_normalizer = torch.logsumexp(scores, -1)
        standard_weights = torch.softmax(scores, -1)
        if self.normalization_power == 1.0:
            weights = standard_weights
        else:
            maximum = scores.amax(dim=-1, keepdim=True)
            mass = torch.exp(scores - maximum)
            if mask is not None:
                mass = mass * mask.to(mass.dtype)
            denominator = mass.pow(self.normalization_power).sum(-1, keepdim=True).clamp_min(
                torch.finfo(mass.dtype).tiny
            ).pow(1.0 / self.normalization_power)
            weights = mass / denominator
        return values + (weights[..., None] * values).sum(1, keepdim=True), log_normalizer


class GraphMixer(CTDGBase):
    """Reference GraphMixer-style temporal token mixer."""
    model_name = "GraphMixer"

    def __init__(self, *args, mixer_layers: int = 2, mixer_attention_norm_power: float | None = None, **kwargs) -> None:
        internal_power = kwargs.get("attention_norm_power", 1.0) if mixer_attention_norm_power is None else float(mixer_attention_norm_power)
        super().__init__(*args, **kwargs); self.mixers = nn.ModuleList([MixerBlock(self.hidden_dim, kwargs.get("dropout", 0.1), internal_power) for _ in range(mixer_layers)])

    def encode_memory(self, nodes, times, edge_features, query_time, mask):
        memory = self.raw_history(nodes, times, edge_features, query_time)
        normalizers = []
        for mixer in self.mixers:
            memory, log_normalizer = mixer(memory, mask)
            normalizers.append(log_normalizer)
        return memory, mask, normalizers
