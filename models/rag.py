from __future__ import annotations

import types
from typing import Any

from torch import nn

from .mass_aware import patch_module_softmax, validate_power
from .reference import EXTERNAL, HookedReferenceModel, ReferenceSpec, external_import_path


class FiD(HookedReferenceModel):
    spec = ReferenceSpec(
        "rag", "FiD", "src.model", "FiDT5",
        "src/model.py: decoder cross-attention over concatenated passage encodings",
    )

    def __init__(self, config: Any, normalization_power: float = 1.0) -> None:
        self.normalization_power = validate_power(normalization_power)
        with external_import_path(EXTERNAL / "FiD"):
            from src.model import FiDT5

            backbone = FiDT5(config)
        # The upstream no-checkpoint wrapper targets an older positional T5 API.
        # Removing it is semantics-preserving when checkpointing is disabled and
        # lets the reference encoder follow the installed Transformers API.
        backbone.encoder.encoder.block = nn.ModuleList(
            [getattr(block, "module", block) for block in backbone.encoder.encoder.block]
        )
        def modern_encoder_forward(wrapper, input_ids=None, attention_mask=None, **forward_kwargs):
            batch, total_length = input_ids.shape
            passage_length = total_length // wrapper.n_passages
            outputs = wrapper.encoder(
                input_ids.view(batch * wrapper.n_passages, passage_length),
                attention_mask.view(batch * wrapper.n_passages, passage_length),
                **forward_kwargs,
            )
            outputs.last_hidden_state = outputs.last_hidden_state.view(
                batch, wrapper.n_passages * passage_length, -1
            )
            return outputs
        backbone.encoder.forward = types.MethodType(modern_encoder_forward, backbone.encoder)
        for block in backbone.decoder.block:
            patch_module_softmax(block.layer[1].EncDecAttention, self.normalization_power)
        # T5's lm_head consumes the decoder representation used for generation.
        super().__init__(backbone, backbone.lm_head)


class LEDEvidenceSelector(HookedReferenceModel):
    spec = ReferenceSpec(
        "rag", "huggingface-transformers", "transformers", "LEDForQuestionAnswering",
        "LED encoder self-attention followed by the supporting-span evidence head",
    )

    def __init__(self, config: Any, normalization_power: float = 1.0) -> None:
        self.normalization_power = validate_power(normalization_power)
        from transformers import LEDForQuestionAnswering

        backbone = LEDForQuestionAnswering(config)
        for layer in backbone.led.encoder.layers:
            patch_module_softmax(layer.self_attn.longformer_self_attn, self.normalization_power)
        predictor: nn.Module = backbone.qa_outputs
        super().__init__(backbone, predictor)


__all__ = ["FiD", "LEDEvidenceSelector"]
