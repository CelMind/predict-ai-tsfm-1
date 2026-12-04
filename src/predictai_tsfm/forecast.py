"""The output side of the data contract: the :class:`Forecast` container."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from predictai_tsfm.errors import InputValidationError

__all__ = ["Forecast", "quantile_column"]


def quantile_column(level: float) -> str:
    """Name of the column that holds the quantile at ``level`` (``0.1`` -> ``"q0.1"``)."""
    return f"q{level:g}"


@dataclass(frozen=True, eq=False)
class Forecast:
    """Forecasts for one or more series, in the original units of each series.

    Axes are always ``(series, horizon step)`` for the point forecast and
    ``(series, horizon step, quantile level)`` for the quantiles, also when a single series
    was forecast. Series appear in the order in which they were given.

    Attributes:
        ids: Identity of each series, in input order.
        point: Point forecast, shape ``(n_series, horizon)``.
        point_statistic: What ``point`` estimates, for example ``"median"`` or ``"mean"``.
            It is a property of the forecaster, reported so that it is never guessed.
        quantiles: Quantile forecasts, shape ``(n_series, horizon, n_quantiles)``. Entry
            ``[i, h, k]`` estimates the ``quantile_levels[k]`` quantile of series ``i`` at
            ``h + 1`` steps after its last observation.
        quantile_levels: The levels of the last axis of ``quantiles``, strictly increasing,
            each strictly between 0 and 1.
        timestamps: For each series, the timestamps of its horizon steps, or ``None`` when
            the series was given without timestamps.
        model: Label of the forecaster that produced the values, for example
            ``"seasonal-naive(m=24)"`` or ``"tsfm-1@<revision>"``.
    """

    ids: tuple[Hashable, ...]
    point: np.ndarray
    point_statistic: str
    quantiles: np.ndarray
    quantile_levels: tuple[float, ...]
    timestamps: tuple[pd.DatetimeIndex | None, ...]
    model: str

    def __post_init__(self) -> None:
        n, h = self.point.shape
        expected = (n, h, len(self.quantile_levels))
        if self.quantiles.shape != expected:
            raise ValueError(f"quantiles has shape {self.quantiles.shape}, expected {expected}.")
        if len(self.ids) != n or len(self.timestamps) != n:
            raise ValueError("ids and timestamps must have one entry per series.")

    def __repr__(self) -> str:
        return (
            f"Forecast(model={self.model!r}, n_series={self.n_series}, horizon={self.horizon}, "
            f"quantile_levels={self.quantile_levels}, point_statistic={self.point_statistic!r})"
        )

    @property
    def n_series(self) -> int:
        """Number of series."""
        return int(self.point.shape[0])

    @property
    def horizon(self) -> int:
        """Number of forecast steps."""
        return int(self.point.shape[1])

    def _level_index(self, level: float) -> int:
        for k, known in enumerate(self.quantile_levels):
            if abs(known - level) < 1e-9:
                return k
        raise InputValidationError(
            f"Quantile level {level:g} was not forecast. Available levels: "
            f"{list(self.quantile_levels)}. Request it with quantile_levels=... when "
            "forecasting; levels are never interpolated afterwards."
        )

    def quantile(self, level: float) -> np.ndarray:
        """Return the forecast of one quantile level, shape ``(n_series, horizon)``.

        Raises:
            InputValidationError: If ``level`` is not one of ``quantile_levels``.
        """
        result: np.ndarray = self.quantiles[:, :, self._level_index(level)]
        return result

    def interval(self, coverage: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
        """Return the central prediction interval with the given nominal coverage.

        The interval runs from the ``(1 - coverage) / 2`` quantile to the
        ``(1 + coverage) / 2`` quantile, so ``coverage=0.8`` needs the levels 0.1 and 0.9.
        Nominal coverage is what the forecaster aims for; how often the interval contains the
        outcome on your data has to be measured (see ``docs/USAGE.md``).

        Returns:
            ``(lower, upper)``, each of shape ``(n_series, horizon)``.

        Raises:
            InputValidationError: If ``coverage`` is not strictly between 0 and 1, or one of
                the two levels was not forecast.
        """
        if not 0.0 < coverage < 1.0:
            raise InputValidationError(
                f"coverage must lie strictly between 0 and 1, got {coverage}."
            )
        lower = round((1.0 - coverage) / 2.0, 9)
        upper = round((1.0 + coverage) / 2.0, 9)
        return self.quantile(lower), self.quantile(upper)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the forecast as a long table, one row per series and horizon step.

        Columns: ``series_id``; ``step`` (1 for the first step after the last observation);
        ``timestamp`` (only when every series has timestamps); ``point``; and one column per
        quantile level named ``q<level>`` (``q0.1``, ``q0.5``, ...). Rows keep the input
        order of the series and increasing ``step`` within a series.
        """
        n, h = self.point.shape
        columns: dict[str, object] = {
            "series_id": np.repeat(np.asarray(self.ids, dtype=object), h),
            "step": np.tile(np.arange(1, h + 1), n),
        }
        if all(index is not None for index in self.timestamps):
            stamps = [index for index in self.timestamps if index is not None]
            columns["timestamp"] = stamps[0].append(stamps[1:]) if len(stamps) > 1 else stamps[0]
        columns["point"] = self.point.reshape(n * h)
        for k, level in enumerate(self.quantile_levels):
            columns[quantile_column(level)] = self.quantiles[:, :, k].reshape(n * h)
        frame = pd.DataFrame(columns)
        frame["series_id"] = frame["series_id"].infer_objects()
        return frame
