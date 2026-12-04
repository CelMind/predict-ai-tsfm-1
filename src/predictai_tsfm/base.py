"""The interface shared by TSFM-1 and the reference baselines.

:meth:`Forecaster.forecast` owns every check of the data contract, so a forecaster only ever
sees validated input and its output is checked before it reaches the caller. Subclasses
implement :meth:`Forecaster._predict` and declare their limits through
:class:`Capabilities`.
"""

from __future__ import annotations

import abc
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from predictai_tsfm._validation import as_positive_int, positive_int
from predictai_tsfm.errors import (
    ContextLengthError,
    HorizonError,
    InferenceError,
    InputValidationError,
    MissingValuesError,
)
from predictai_tsfm.forecast import Forecast
from predictai_tsfm.series import SeriesCollection, TimeSeries

__all__ = ["DEFAULT_QUANTILE_LEVELS", "Capabilities", "Forecaster"]

#: Quantile levels returned by the baselines when none are requested.
DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

_LEVEL_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Capabilities:
    """What a forecaster accepts and returns. Requests outside these limits raise.

    Attributes:
        min_context: Smallest number of observations a series must have.
        max_context: Largest number of observations used per series, or ``None`` for no limit.
        max_horizon: Largest horizon that can be requested, or ``None`` for no limit.
        quantile_levels: The quantile levels the forecaster can return, or ``None`` when any
            level strictly between 0 and 1 can be requested.
        default_quantile_levels: The levels returned when none are requested.
        point_statistic: What the point forecast estimates (``"median"``, ``"mean"``, ...).
        accepts_missing_values: Whether a history may contain missing (NaN) observations.
    """

    min_context: int
    max_context: int | None
    max_horizon: int | None
    quantile_levels: tuple[float, ...] | None
    default_quantile_levels: tuple[float, ...]
    point_statistic: str
    accepts_missing_values: bool


def _validate_horizon(horizon: object, max_horizon: int | None) -> int:
    value = positive_int(horizon, "horizon", error=HorizonError)
    if max_horizon is not None and value > max_horizon:
        raise HorizonError(
            f"horizon={value} exceeds the maximum of {max_horizon} steps. Forecasts are not "
            "extended beyond it; request a shorter horizon or aggregate the series to a "
            "coarser frequency."
        )
    return value


def _validate_levels(
    requested: Sequence[float] | None, capabilities: Capabilities
) -> tuple[float, ...]:
    if requested is None:
        return capabilities.default_quantile_levels
    try:
        levels = tuple(float(level) for level in requested)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(
            f"quantile_levels must be a sequence of numbers, got {requested!r}."
        ) from exc
    if not levels:
        raise InputValidationError("quantile_levels must not be empty.")
    if any(not math.isfinite(level) or not 0.0 < level < 1.0 for level in levels):
        raise InputValidationError(
            f"quantile_levels must lie strictly between 0 and 1, got {list(levels)}."
        )
    if any(b <= a for a, b in itertools.pairwise(levels)):
        raise InputValidationError(
            f"quantile_levels must be strictly increasing, got {list(levels)}."
        )
    available = capabilities.quantile_levels
    if available is None:
        return levels
    resolved = []
    for level in levels:
        match = [known for known in available if abs(known - level) < _LEVEL_TOLERANCE]
        if not match:
            raise InputValidationError(
                f"Quantile level {level:g} is not produced by this forecaster. Available "
                f"levels: {list(available)}. Other levels are not interpolated."
            )
        resolved.append(match[0])
    return tuple(resolved)


def _validate_context_length(context_length: object, capabilities: Capabilities) -> int | None:
    """Return the number of most recent observations to keep, or ``None`` to keep them all."""
    if context_length is None:
        return None
    if context_length == "max":
        return capabilities.max_context
    value = as_positive_int(context_length)
    if value is None:
        raise ContextLengthError(
            f"context_length must be a positive integer, 'max' or None, got {context_length!r}."
        )
    if value < capabilities.min_context:
        raise ContextLengthError(
            f"context_length={value} is below the minimum history of "
            f"{capabilities.min_context} observations."
        )
    if capabilities.max_context is not None and value > capabilities.max_context:
        raise ContextLengthError(
            f"context_length={value} exceeds the maximum context of "
            f"{capabilities.max_context} observations."
        )
    return value


def _ids_preview(ids: Sequence[Any], limit: int = 5) -> str:
    shown = ", ".join(repr(i) for i in ids[:limit])
    return shown if len(ids) <= limit else f"{shown} and {len(ids) - limit} more"


class Forecaster(abc.ABC):
    """A model that turns histories into point and quantile forecasts.

    TSFM-1 (:class:`predictai_tsfm.TSFMModel`) and the baselines
    (:class:`predictai_tsfm.Naive`, :class:`predictai_tsfm.SeasonalNaive`) share this
    interface, so the same data, CSV, plotting and backtesting code runs with either.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Label recorded in :attr:`Forecast.model` and in result files."""

    @property
    @abc.abstractmethod
    def capabilities(self) -> Capabilities:
        """The limits this forecaster enforces."""

    @abc.abstractmethod
    def _predict(
        self, contexts: Sequence[TimeSeries], horizon: int, quantile_levels: tuple[float, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forecast validated contexts.

        Args:
            contexts: One validated history per series, already cut to the context that may
                be used. Values are in original units.
            horizon: Number of steps to forecast, within the forecaster's limit.
            quantile_levels: Levels to return, strictly increasing.

        Returns:
            ``(point, quantiles)`` in original units with shapes ``(n_series, horizon)`` and
            ``(n_series, horizon, n_quantiles)``, rows in the order of ``contexts``.
        """

    def forecast(
        self,
        series: Any,
        horizon: int,
        *,
        quantile_levels: Sequence[float] | None = None,
        context_length: int | Literal["max"] | None = None,
        freq: str | pd.offsets.BaseOffset | None = None,
    ) -> Forecast:
        """Forecast the next ``horizon`` steps of every series.

        Each series is forecast independently from its own history; the result keeps the
        order and the identities of the input.

        Args:
            series: One series or several independent series; see
                :meth:`SeriesCollection.coerce` for the accepted types.
            horizon: Number of steps to forecast after the last observation of each series.
            quantile_levels: Quantile levels to return, strictly increasing and strictly
                between 0 and 1. Defaults to ``capabilities.default_quantile_levels``.
            context_length: How much history to use. ``None`` (default) uses every
                observation and raises if a series is longer than the forecaster's maximum
                context. An integer uses only the most recent ``context_length``
                observations of each series. ``"max"`` uses as many of the most recent
                observations as the forecaster allows.
            freq: Sampling frequency as a pandas offset alias, for inputs that do not carry
                one. Used to generate forecast timestamps and default seasonal periods.

        Returns:
            A :class:`Forecast` in the original units of each series.

        Raises:
            InputValidationError: If the input breaks the data contract. Subclasses raised
                for specific causes are :class:`TimestampError`, :class:`MissingValuesError`,
                :class:`ContextLengthError` and :class:`HorizonError`.
            InferenceError: If the forecaster returns values of the wrong shape or non-finite
                values. No substitute forecast is returned.
        """
        capabilities = self.capabilities
        collection = SeriesCollection.coerce(series, freq=freq)
        steps = _validate_horizon(horizon, capabilities.max_horizon)
        levels = _validate_levels(quantile_levels, capabilities)
        keep = _validate_context_length(context_length, capabilities)

        contexts = [item if keep is None else item.tail(keep) for item in collection]
        self._check_contexts(contexts, capabilities, truncated=keep is not None)

        point, quantiles = self._predict(contexts, steps, levels)
        point, quantiles = self._check_output(point, quantiles, len(contexts), steps, len(levels))
        return Forecast(
            ids=collection.ids,
            point=point,
            point_statistic=capabilities.point_statistic,
            quantiles=quantiles,
            quantile_levels=levels,
            timestamps=tuple(item.future_timestamps(steps) for item in collection),
            model=self.name,
        )

    # ------------------------------------------------------------------ checks
    def _check_contexts(
        self, contexts: Sequence[TimeSeries], capabilities: Capabilities, *, truncated: bool
    ) -> None:
        maximum = capabilities.max_context
        if maximum is not None and not truncated:
            too_long = [c.id for c in contexts if len(c) > maximum]
            if too_long:
                raise ContextLengthError(
                    f"{len(too_long)} series exceed the maximum context of {maximum} "
                    f"observations ({_ids_preview(too_long)}). History is never cut "
                    f"implicitly: pass context_length='max' (or an integer up to {maximum}) "
                    "to use only the most recent observations."
                )
        too_short = [c.id for c in contexts if len(c) < capabilities.min_context]
        if too_short:
            raise ContextLengthError(
                f"{len(too_short)} series have fewer than the {capabilities.min_context} "
                f"observations {self.name} needs ({_ids_preview(too_short)})."
            )
        for context in contexts:
            missing = context.n_missing
            if missing == 0:
                continue
            if missing == len(context):
                raise MissingValuesError(
                    f"series {context.id!r}: every observation in the context is missing."
                )
            if not capabilities.accepts_missing_values:
                first = int(np.flatnonzero(np.isnan(context.values))[0])
                raise MissingValuesError(
                    f"series {context.id!r}: {missing} missing value(s) in the context, the "
                    f"first at position {first}. {self.name} does not accept missing values "
                    "and nothing is imputed for you; fill or remove the gaps explicitly."
                )

    def _check_output(
        self, point: Any, quantiles: Any, n_series: int, horizon: int, n_levels: int
    ) -> tuple[np.ndarray, np.ndarray]:
        point = np.asarray(point)
        quantiles = np.asarray(quantiles)
        if point.shape != (n_series, horizon) or quantiles.shape != (n_series, horizon, n_levels):
            raise InferenceError(
                f"{self.name} returned point {point.shape} and quantiles {quantiles.shape}; "
                f"expected {(n_series, horizon)} and {(n_series, horizon, n_levels)}."
            )
        if not (np.isfinite(point).all() and np.isfinite(quantiles).all()):
            raise InferenceError(
                f"{self.name} returned non-finite values. No substitute forecast is produced."
            )
        return point, quantiles
