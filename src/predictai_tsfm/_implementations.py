"""Registry of network implementations supported by this package."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from predictai_tsfm.errors import IncompatibleCheckpointError
from predictai_tsfm.series import TimeSeries

if TYPE_CHECKING:
    import torch

__all__ = [
    "Implementation",
    "available_implementations",
    "get_implementation",
    "register_implementation",
]


class Implementation(Protocol):
    """Protocol implemented by model backends loaded via :func:`predictai_tsfm.load_model`."""

    def build(self, config: Mapping[str, Any]) -> torch.nn.Module:
        """Construct the network described by ``config.json``."""
        ...

    def predict(
        self,
        module: torch.nn.Module,
        contexts: Sequence[TimeSeries],
        horizon: int,
        quantile_levels: tuple[float, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forecast one batch of validated univariate histories."""
        ...


def _load_tsfm1_dhf_v1() -> Implementation:
    from predictai_tsfm._architecture import TSFM1Implementation

    return TSFM1Implementation()


_IMPLEMENTATIONS: dict[str, Implementation] = {}
_LAZY_IMPLEMENTATIONS: dict[str, Callable[[], Implementation]] = {
    "tsfm1_dhf_v1": _load_tsfm1_dhf_v1,
}


def register_implementation(name: str, implementation: Implementation) -> None:
    """Register an implementation under ``name``."""
    if name in _IMPLEMENTATIONS or name in _LAZY_IMPLEMENTATIONS:
        raise ValueError(f"Implementation {name!r} is already registered.")
    _IMPLEMENTATIONS[name] = implementation


def available_implementations() -> tuple[str, ...]:
    """Identifiers of implementations available in this package."""
    return tuple(sorted({*_IMPLEMENTATIONS, *_LAZY_IMPLEMENTATIONS}))


def get_implementation(name: str) -> Implementation:
    """Return the implementation registered under ``name``."""
    if name in _IMPLEMENTATIONS:
        return _IMPLEMENTATIONS[name]
    if name in _LAZY_IMPLEMENTATIONS:
        impl = _LAZY_IMPLEMENTATIONS[name]()
        _IMPLEMENTATIONS[name] = impl
        return impl
    available = list(available_implementations())
    raise IncompatibleCheckpointError(
        f"The checkpoint needs the implementation {name!r}, which this version of "
        f"predictai-tsfm does not contain (available: {available})."
    )
