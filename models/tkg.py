from __future__ import annotations

from typing import Any

from .mass_aware import make_segment_softmax, validate_power
from .cardinality_preserved import make_segment_cpa, validate_cpa_mode
from .reference import EXTERNAL, HookedReferenceModel, OutputHookReferenceModel, ReferenceSpec, external_import_path


class XERTE(OutputHookReferenceModel):
    spec = ReferenceSpec(
        "tkg", "xERTE", "tKGR.model", "xERTE",
        "tKGR/segment.py: segment-wise softmax propagation over historical edges",
    )

    def __init__(self, normalization_power: float = 1.0, cpa_mode: str = "none", **kwargs: Any) -> None:
        self.normalization_power = validate_power(normalization_power)
        self.cpa_mode = validate_cpa_mode(cpa_mode)
        if self.normalization_power != 1.0 and self.cpa_mode != "none":
            raise ValueError("MAA and CPA are mutually exclusive controls")
        with external_import_path(EXTERNAL / "xERTE", EXTERNAL / "xERTE" / "tKGR"):
            import tKGR.model as reference_module
            import tKGR.segment as segment_module
            from tKGR.model import xERTE

            backbone = xERTE(**kwargs)
            if not hasattr(segment_module, "_maa_reference_segment_softmax"):
                segment_module._maa_reference_segment_softmax = segment_module.segment_softmax_op_v2
            self._reference_module = reference_module
            original = segment_module._maa_reference_segment_softmax
            self._segment_softmax = (
                make_segment_cpa(original, self.cpa_mode)
                if self.cpa_mode != "none"
                else make_segment_softmax(original, self.normalization_power)
            )
        # AttentionFlow returns (node score, node representation, ...). The final
        # layer's second output is the state used by subsequent score propagation.
        super().__init__(backbone, backbone.att_flow_list[-1], lambda output: output[1])

    def forward(self, *args: Any, **kwargs: Any):
        previous = self._reference_module.segment_softmax_op_v2
        self._reference_module.segment_softmax_op_v2 = self._segment_softmax
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._reference_module.segment_softmax_op_v2 = previous


class RENet(HookedReferenceModel):
    spec = ReferenceSpec(
        "tkg", "RE-Net", "model", "RENet",
        "Aggregator.py: attention-weighted temporal-neighborhood aggregation",
    )

    def __init__(self, normalization_power: float = 1.0, **kwargs: Any) -> None:
        self.normalization_power = validate_power(normalization_power)
        if self.normalization_power != 1.0:
            raise ValueError(
                "RE-NET's reference predictor uses RGCN aggregation followed by a GRU, "
                "not an attention-weighted value sum; MAA is therefore not applicable."
            )
        with external_import_path(EXTERNAL / "RE-Net"):
            from model import RENet as ReferenceRENet

            backbone = ReferenceRENet(**kwargs)
        super().__init__(backbone, backbone.linear)


__all__ = ["XERTE", "RENet"]
