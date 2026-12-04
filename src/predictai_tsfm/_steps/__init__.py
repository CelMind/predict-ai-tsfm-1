"""Default model-free forecast pipeline for TSFM-1."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from predictai_tsfm._steps.counters import CounterForecaster
from predictai_tsfm._steps.dates import SpecialDatesForecaster
from predictai_tsfm._steps.transforms import (
    BOUND_STEPS,
    ChunkForecaster,
    CovChunkForecaster,
    StepsForecaster,
    TrendDifferenceForecaster,
    target_encode,
)

DEFAULT_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass
class StepSeries:
    """Internal representation of one item passing through the forecast pipeline."""

    item_id: str
    target: np.ndarray
    past_cov: np.ndarray | None = None
    known_cov: np.ndarray | None = None
    seasonal_period: int = 1
    freq: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    interval_s: float | None = None


class StepForecaster(Protocol):
    """Protocol implemented by each stage in the forecast pipeline."""

    name: str

    def forecast(
        self,
        series: Sequence[StepSeries],
        horizon: int,
        levels: tuple[float, ...] = DEFAULT_LEVELS,
    ) -> list[np.ndarray]:
        """Forecast each item, returning ``(V, horizon, Q)`` quantile arrays."""
        ...


def wrap_with_steps(inner: StepForecaster) -> StepForecaster:
    """Wrap a base forecaster with the default zero-shot TSFM-1 pipeline."""
    fc: StepForecaster = ChunkForecaster(inner)
    fc = CovChunkForecaster(fc)
    fc = TrendDifferenceForecaster(fc, bound=BOUND_STEPS)
    fc = SpecialDatesForecaster(fc, holidays=True)
    fc = CounterForecaster(fc)
    return StepsForecaster(fc, round_integers=True)


__all__ = ["DEFAULT_LEVELS", "StepForecaster", "StepSeries", "target_encode", "wrap_with_steps"]
