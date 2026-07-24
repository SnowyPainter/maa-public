from __future__ import annotations

from typing import Any

import importlib

from .mass_aware import patch_module_softmax, patch_multihead_attention, validate_power
from .reference import EXTERNAL, HookedReferenceModel, ReferenceSpec, external_import_path, import_external_package


class NeuralSTPP(HookedReferenceModel):
    spec = ReferenceSpec(
        "stpp", "neural_stpp", "models.spatial.attncnf", "SelfAttentiveCNF",
        "models/spatial/attention.py: self-attention inside the attentive CNF",
    )

    def __init__(self, normalization_power: float = 1.0, **kwargs: Any) -> None:
        self.normalization_power = validate_power(normalization_power)
        import_external_package(
            "_neural_stpp_reference_spatial", "neural_stpp/models/spatial", "neural_stpp"
        )
        module = importlib.import_module("_neural_stpp_reference_spatial.attncnf")
        backbone = module.SelfAttentiveCNF(**kwargs)
        for attention in backbone.odefunc.self_attns:
            patch_module_softmax(attention, self.normalization_power)
        # The ODE function's last projection consumes the learned spatial state.
        super().__init__(backbone, backbone.odefunc.output_proj)


class DeepSTPP(HookedReferenceModel):
    spec = ReferenceSpec(
        "stpp", "DeepSTPP", "src.model", "DeepSTPP",
        "src/model.py: TransformerEncoder attention in the variational event encoder",
    )

    def __init__(self, config: Any, device: Any, normalization_power: float = 1.0) -> None:
        self.normalization_power = validate_power(normalization_power)
        with external_import_path(EXTERNAL / "DeepSTPP"):
            from src.model import DeepSTPP as ReferenceDeepSTPP

            backbone = ReferenceDeepSTPP(config, device)
        # Upstream selects CUDA solely from availability inside PositionalEncoding,
        # ignoring the explicit model device. Keep the reference computation but
        # honor the caller's device so CPU smoke tests and multi-device runs work.
        backbone.enc.pos_encoder.device = device
        for layer in backbone.enc.transformer_encoder.layers:
            patch_multihead_attention(layer.self_attn, self.normalization_power)
        # All intensity decoders consume the same latent z; w_dec is sufficient
        # to capture it without introducing a probe-only coordinate.
        super().__init__(backbone, backbone.w_dec.net[0])


__all__ = ["NeuralSTPP", "DeepSTPP"]
