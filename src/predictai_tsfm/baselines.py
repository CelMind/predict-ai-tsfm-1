"""Reference baselines: naive and seasonal-naive forecasts with Gaussian prediction intervals.

These are the textbook benchmark methods (Hyndman & Athanasopoulos, *Forecasting: Principles
and Practice*, 3rd ed., sections 5.2 and 5.5). They exist to put model accuracy in context and
to exercise the data, CSV and evaluation workflow without model weights. They are not TSFM-1
and their output must never be reported as a TSFM-1 forecast.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist

import numpy as np

from predictai_tsfm._validation import positive_int
from predictai_tsfm.base import DEFAULT_QUANTILE_LEVELS, Capabilities, Forecaster
from predictai_tsfm.errors import ContextLengthError, InputValidationError
from predictai_tsfm.frequency import default_season_length
from predictai_tsfm.series import TimeSeries

__all__ = ["Naive", "SeasonalNaive"]

_STANDARD_NORMAL = NormalDist()


class SeasonalNaive(Forecaster):
    """Repeat the last observed seasonal cycle.

    For a history ``y[0..T-1]`` and seasonal period ``m``:

    * point forecast at step ``h`` (1-based): ``y[T - m + ((h - 1) mod m)]``;
    * residual scale ``sigma``: the root mean square of the in-sample seasonal differences
      ``y[t] - y[t - m]``;
    * quantile ``q`` at step ``h``: ``point + z_q * sigma * sqrt(k)``, where ``z_q`` is the
      standard normal quantile and ``k = floor((h - 1) / m) + 1`` counts the seasonal cycles
      ahead.

    The point forecast is the median (and mean) of that Gaussian. Quantiles are increasing in
    the level by construction. Histories must not contain missing values.

    Args:
        season_length: Seasonal period ``m`` in steps. When omitted it is taken per series
            from the sampling frequency (:func:`predictai_tsfm.default_season_length`); a
            series without a known frequency then raises.
    """

    def __init__(self, season_length: int | None = None) -> None:
        self.season_length = (
            None if season_length is None else positive_int(season_length, "season_length")
        )

    @property
    def name(self) -> str:
        """``"seasonal-naive(m=<period>)"``, or ``"seasonal-naive"`` when inferred per series."""
        if self.season_length is None:
            return "seasonal-naive"
        return f"seasonal-naive(m={self.season_length})"

    @property
    def capabilities(self) -> Capabilities:
        """Any horizon and any quantile level; at least ``m + 1`` observations per series."""
        return Capabilities(
            min_context=2 if self.season_length is None else self.season_length + 1,
            max_context=None,
            max_horizon=None,
            quantile_levels=None,
            default_quantile_levels=DEFAULT_QUANTILE_LEVELS,
            point_statistic="median",
            accepts_missing_values=False,
        )

    def _season_length_for(self, context: TimeSeries) -> int:
        if self.season_length is not None:
            return self.season_length
        inferred = default_season_length(context.freq)
        if inferred is None:
            known = "is unknown" if context.freq is None else f"{context.freq!r} has no default"
            raise InputValidationError(
                f"series {context.id!r}: cannot choose a seasonal period because the sampling "
                f"frequency {known}. Pass season_length=... to the baseline (or freq=... to "
                "forecast)."
            )
        return inferred

    def _predict(
        self, contexts: Sequence[TimeSeries], horizon: int, quantile_levels: tuple[float, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        z = np.array([_STANDARD_NORMAL.inv_cdf(level) for level in quantile_levels])
        steps = np.arange(horizon)
        point = np.empty((len(contexts), horizon), dtype=np.float64)
        quantiles = np.empty((len(contexts), horizon, len(quantile_levels)), dtype=np.float64)
        for i, context in enumerate(contexts):
            m = self._season_length_for(context)
            y = context.values
            if y.shape[0] <= m:
                raise ContextLengthError(
                    f"series {context.id!r}: {y.shape[0]} observations are not enough for a "
                    f"seasonal period of {m}; at least {m + 1} are needed."
                )
            point[i] = y[y.shape[0] - m + steps % m]
            sigma = float(np.sqrt(np.mean((y[m:] - y[:-m]) ** 2)))
            spread = sigma * np.sqrt(steps // m + 1)
            quantiles[i] = point[i][:, None] + spread[:, None] * z[None, :]
        return point, quantiles


class Naive(SeasonalNaive):
    """Repeat the last observation (the seasonal-naive forecast with period 1).

    Quantile ``q`` at step ``h`` is ``last + z_q * sigma * sqrt(h)``, where ``sigma`` is the
    root mean square of the in-sample one-step differences.
    """

    def __init__(self) -> None:
        super().__init__(season_length=1)

    @property
    def name(self) -> str:
        """``"naive"``."""
        return "naive"
