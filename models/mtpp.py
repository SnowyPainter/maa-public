from __future__ import annotations

from typing import Any

from torch import nn

from .mass_aware import patch_module_softmax, validate_power
from .cardinality_preserved import patch_module_cpa, validate_cpa_mode
from .reference import EXTERNAL, HookedReferenceModel, ReferenceSpec, external_import_path


class AttNHP(HookedReferenceModel):
    spec = ReferenceSpec(
        "mtpp", "anhp-andtt", "anhp.model.xfmr_nhp_fast", "XFMRNHPFast",
        "anhp/model/xfmr.py: scaled dot-product history self-attention",
    )

    def __init__(self, dataset: Any, normalization_power: float = 1.0, cpa_mode: str = "none", **kwargs: Any) -> None:
        self.normalization_power = validate_power(normalization_power)
        self.cpa_mode = validate_cpa_mode(cpa_mode)
        if self.normalization_power != 1.0 and self.cpa_mode != "none":
            raise ValueError("MAA and CPA are mutually exclusive controls")
        with external_import_path(EXTERNAL / "anhp-andtt"):
            from anhp.model.xfmr_nhp_fast import XFMRNHPFast

            backbone = XFMRNHPFast(dataset=dataset, **kwargs)
        for module in backbone.modules():
            if module.__class__.__name__ == "MultiHeadAttention":
                if self.cpa_mode == "none": patch_module_softmax(module, self.normalization_power)
                else: patch_module_cpa(module, self.cpa_mode)
        super().__init__(backbone, backbone.inten_linear)

    def forward(self, *args: Any, **kwargs: Any):
        output = self.backbone(*args, **kwargs)
        return self._remember(output)


class THP(HookedReferenceModel):
    spec = ReferenceSpec(
        "mtpp", "anhp-andtt", "thp.thp_testing.model.xfmr_nhp_fast", "XFMRNHPFast",
        "thp/thp_testing/model/xfmr.py: scaled dot-product history self-attention",
    )

    def __init__(self, dataset: Any, normalization_power: float = 1.0, cpa_mode: str = "none", **kwargs: Any) -> None:
        self.normalization_power = validate_power(normalization_power)
        self.cpa_mode = validate_cpa_mode(cpa_mode)
        if self.normalization_power != 1.0 and self.cpa_mode != "none":
            raise ValueError("MAA and CPA are mutually exclusive controls")
        with external_import_path(EXTERNAL / "anhp-andtt"):
            from thp.thp_testing.model.xfmr_nhp_fast import XFMRNHPFast

            backbone = XFMRNHPFast(dataset=dataset, **kwargs)
        for module in backbone.modules():
            if module.__class__.__name__ == "MultiHeadAttention":
                if self.cpa_mode == "none": patch_module_softmax(module, self.normalization_power)
                else: patch_module_cpa(module, self.cpa_mode)
        super().__init__(backbone, backbone.inten_linear)

    def forward(self, *args: Any, **kwargs: Any):
        output = self.backbone(*args, **kwargs)
        return self._remember(output)


__all__ = ["AttNHP", "THP"]
