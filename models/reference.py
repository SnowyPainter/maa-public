from __future__ import annotations

import importlib
import importlib.util
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "external"


@dataclass(frozen=True)
class ReferenceSpec:
    domain: str
    repository: str
    module: str
    symbol: str
    attention_boundary: str


@contextmanager
def external_import_path(*paths: Path) -> Iterator[None]:
    """Temporarily expose an upstream checkout without permanently mutating sys.path."""
    resolved = [str(path.resolve()) for path in paths]
    old = list(sys.path)
    sys.path[:0] = resolved
    try:
        yield
    finally:
        sys.path[:] = old


def import_external(module: str, *roots: str):
    with external_import_path(*(EXTERNAL / root for root in roots)):
        return importlib.import_module(module)


def import_external_file(name: str, relative_path: str, *roots: str):
    path = EXTERNAL / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load reference module from {path}")
    module = importlib.util.module_from_spec(spec)
    with external_import_path(*(EXTERNAL / root for root in roots), path.parent):
        spec.loader.exec_module(module)
    return module


def import_external_package(alias: str, relative_path: str, *roots: str):
    """Load an upstream package under a collision-free local alias."""
    package_dir = EXTERNAL / relative_path
    cached = sys.modules.get(alias)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(
        alias,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load reference package from {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    try:
        with external_import_path(*(EXTERNAL / root for root in roots)):
            spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(alias, None)
        raise
    return module


class ReferenceModel(nn.Module):
    """Thin owner for an upstream model and its metric-facing representation.

    The wrapper deliberately does not append audit coordinates. ``representation``
    must be a tensor already produced by the predictor path of the reference model.
    """

    spec: ReferenceSpec

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self._last_representation: torch.Tensor | None = None

    @property
    def representation(self) -> torch.Tensor:
        if self._last_representation is None:
            raise RuntimeError("no representation is available before a forward pass")
        return self._last_representation

    def _remember(self, representation: torch.Tensor) -> torch.Tensor:
        self._last_representation = representation
        return representation


class HookedReferenceModel(ReferenceModel):
    """Adapter for references whose predictor input is exposed by a module hook."""

    def __init__(self, backbone: nn.Module, predictor: nn.Module, *, input_index: int = 0) -> None:
        super().__init__(backbone)
        self._input_index = int(input_index)
        self._hook = predictor.register_forward_pre_hook(self._capture)

    def _capture(self, _module: nn.Module, inputs: tuple[Any, ...]) -> None:
        value = inputs[self._input_index]
        if not isinstance(value, torch.Tensor):
            raise TypeError("the configured predictor input is not a tensor")
        self._remember(value)

    def forward(self, *args: Any, **kwargs: Any):
        self._last_representation = None
        return self.backbone(*args, **kwargs)


class OutputHookReferenceModel(ReferenceModel):
    """Adapter for an internal module that returns the metric-facing state."""

    def __init__(
        self,
        backbone: nn.Module,
        module: nn.Module,
        getter: Callable[[Any], torch.Tensor],
    ) -> None:
        super().__init__(backbone)
        self._getter = getter
        self._hook = module.register_forward_hook(self._capture)

    def _capture(self, _module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        value = self._getter(output)
        if not isinstance(value, torch.Tensor):
            raise TypeError("the configured module output is not a tensor")
        self._remember(value)

    def forward(self, *args: Any, **kwargs: Any):
        self._last_representation = None
        return self.backbone(*args, **kwargs)
