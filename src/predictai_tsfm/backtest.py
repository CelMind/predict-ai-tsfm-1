"""Chronological (rolling-origin) backtesting.

A backtest replays the past: at each cutoff the forecaster receives only the observations
before the cutoff and its forecast is scored against the observations that follow. Nothing
after a cutoff reaches the forecaster, and the scale used by MASE and SQL is computed from
the history before the cutoff, so no step of the procedure can leak the future.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from predictai_tsfm import metrics
from predictai_tsfm._validation import positive_int
from predictai_tsfm.base import Forecaster
from predictai_tsfm.errors import ContextLengthError, InputValidationError
from predictai_tsfm.frequency import default_season_length
from predictai_tsfm.series import SeriesCollection

__all__ = ["METRICS", "BacktestResult", "backtest", "compare"]

#: Metric columns of :attr:`BacktestResult.windows`, in reporting order.
METRICS: tuple[str, ...] = ("mae", "mase", "sql", "wql", "coverage")


@dataclass(frozen=True, eq=False)
class BacktestResult:
    """Scores of one forecaster on every evaluation window.

    Attributes:
        model: Label of the forecaster (:attr:`Forecaster.name`).
        horizon: Number of steps forecast in every window.
        coverage_level: Nominal coverage of the interval scored in the ``coverage`` column,
            or ``None`` when no interval was scored.
        windows: One row per series and window with the columns ``series_id``, ``window``
            (0 is the oldest), ``cutoff`` (number of observations given to the forecaster),
            ``forecast_start`` (timestamp of the first forecast step; only for series with
            timestamps), ``season_length`` (period of the MASE/SQL scale), ``n_observed``
            (actual values present in the window) and the metrics ``mae``, ``mase``,
            ``sql``, ``wql`` and ``coverage``. An undefined metric is ``NaN``.
    """

    model: str
    horizon: int
    coverage_level: float | None
    windows: pd.DataFrame

    def per_series(self) -> pd.DataFrame:
        """Mean of each metric over the windows of each series (undefined windows left out).

        Returns:
            A table indexed by ``series_id`` in input order, one column per metric.
        """
        grouped = self.windows.groupby("series_id", sort=False)[list(METRICS)]
        return grouped.mean()

    def summary(self) -> pd.DataFrame:
        """Mean of the per-series means, with the number of series that entered it.

        Returns:
            A table indexed by metric with the columns ``mean``, ``n_series`` (series with a
            defined value) and ``n_undefined`` (series for which the metric was undefined in
            every window).
        """
        table = self.per_series()
        return pd.DataFrame(
            {
                "mean": table.mean(),
                "n_series": table.notna().sum(),
                "n_undefined": table.isna().sum(),
            }
        ).rename_axis("metric")


def _cutoffs(length: int, horizon: int, n_windows: int, step: int) -> list[int]:
    last = length - horizon
    return [last - (n_windows - 1 - k) * step for k in range(n_windows)]


def backtest(
    forecaster: Forecaster,
    series: Any,
    *,
    horizon: int,
    n_windows: int = 1,
    step: int | None = None,
    season_length: int | None = None,
    coverage_level: float | None = 0.8,
    quantile_levels: Sequence[float] | None = None,
    context_length: int | Literal["max"] | None = None,
    freq: str | pd.offsets.BaseOffset | None = None,
) -> BacktestResult:
    """Score a forecaster on the last ``n_windows`` windows of every series.

    The last window covers the final ``horizon`` observations of a series; each earlier
    window ends ``step`` observations before the next one. For every window the forecaster
    is called with the observations before the window's cutoff and nothing else.

    Args:
        forecaster: The forecaster to score.
        series: One or several series; see :meth:`SeriesCollection.coerce`.
        horizon: Number of steps to forecast in each window.
        n_windows: Number of evaluation windows per series.
        step: Distance in observations between consecutive cutoffs. Defaults to ``horizon``
            (windows do not overlap).
        season_length: Seasonal period of the MASE and SQL scale. Defaults per series to
            :func:`predictai_tsfm.default_season_length` of its frequency, and to 1 when the
            frequency is unknown or has no default.
        coverage_level: Nominal coverage of the central interval scored in the ``coverage``
            column (0.8 needs the quantile levels 0.1 and 0.9), or ``None`` to skip it.
        quantile_levels: Quantile levels to forecast and score; the forecaster's default
            when omitted.
        context_length: Passed to :meth:`Forecaster.forecast` (how much history is used).
            The MASE/SQL scale always uses the whole history before the cutoff.
        freq: Sampling frequency for inputs that do not carry one.

    Returns:
        A :class:`BacktestResult`.

    Raises:
        InputValidationError: If an argument is invalid or the interval levels were not
            requested.
        ContextLengthError: If a series is too short for the requested windows.
    """
    collection = SeriesCollection.coerce(series, freq=freq)
    horizon = positive_int(horizon, "horizon")
    n_windows = positive_int(n_windows, "n_windows")
    stride = horizon if step is None else positive_int(step, "step")
    if season_length is not None:
        season_length = positive_int(season_length, "season_length")

    capabilities = forecaster.capabilities
    cutoffs: list[list[int]] = []
    seasons: list[int] = []
    for item in collection:
        own = _cutoffs(len(item), horizon, n_windows, stride)
        if own[0] < capabilities.min_context:
            needed = capabilities.min_context + horizon + (n_windows - 1) * stride
            raise ContextLengthError(
                f"series {item.id!r} has {len(item)} observations; {n_windows} window(s) of "
                f"horizon {horizon} with step {stride} need at least {needed} so that the "
                f"first cutoff leaves {capabilities.min_context} for {forecaster.name}."
            )
        cutoffs.append(own)
        seasons.append(season_length or default_season_length(item.freq) or 1)

    rows: list[dict[str, Any]] = []
    for window in range(n_windows):
        contexts = [item.head(cutoffs[i][window]) for i, item in enumerate(collection)]
        forecast = forecaster.forecast(
            SeriesCollection(contexts),
            horizon,
            quantile_levels=quantile_levels,
            context_length=context_length,
        )
        bounds = None if coverage_level is None else forecast.interval(coverage_level)
        for i, item in enumerate(collection):
            cutoff = cutoffs[i][window]
            actual = item.values[cutoff : cutoff + horizon]
            scale = metrics.seasonal_scale(item.values[:cutoff], seasons[i])
            row: dict[str, Any] = {
                "_position": i,
                "series_id": item.id,
                "window": window,
                "cutoff": cutoff,
                "season_length": seasons[i],
                "n_observed": int((~np.isnan(actual)).sum()),
                "mae": metrics.mae(actual, forecast.point[i]),
                "mase": metrics.mase(actual, forecast.point[i], scale),
                "sql": metrics.sql(actual, forecast.quantiles[i], forecast.quantile_levels, scale),
                "wql": metrics.wql(actual, forecast.quantiles[i], forecast.quantile_levels),
                "coverage": np.nan
                if bounds is None
                else metrics.coverage(actual, bounds[0][i], bounds[1][i]),
            }
            if item.timestamps is not None:
                row["forecast_start"] = item.timestamps[cutoff]
            rows.append(row)

    frame = pd.DataFrame(rows).sort_values(
        by=["_position", "window"], kind="stable", ignore_index=True
    )
    leading = ["series_id", "window", "cutoff"]
    if "forecast_start" in frame.columns:
        leading.append("forecast_start")
    frame = frame[[*leading, "season_length", "n_observed", *METRICS]]
    return BacktestResult(forecaster.name, horizon, coverage_level, frame)


def compare(
    results: Mapping[str, BacktestResult], *, baseline: str, metric: str = "mase"
) -> pd.DataFrame:
    """Compare forecasters that were backtested on the same series and windows.

    For every forecaster the per-series mean of ``metric`` is divided by the baseline's
    per-series mean and the ratios are combined by :func:`predictai_tsfm.metrics.relative_score`
    (geometric mean, ratios clipped to ``[0.01, 100]``).

    Args:
        results: Backtest results by display name.
        baseline: Key of ``results`` that serves as the reference.
        metric: One of ``"mae"``, ``"mase"``, ``"sql"``, ``"wql"``.

    Returns:
        A table indexed by display name with the columns ``mean`` (mean of the per-series
        means), ``relative`` (geometric mean ratio to the baseline; below 1 is better),
        ``skill`` (``1 - relative``), ``n_series`` (series that entered the ratio) and
        ``n_excluded`` (series left out because the metric was undefined or the baseline's
        value was zero).

    Raises:
        InputValidationError: If ``baseline`` or ``metric`` is unknown, or the results do not
            cover the same series, windows and horizon.
    """
    if baseline not in results:
        raise InputValidationError(
            f"baseline {baseline!r} is not one of the results {sorted(results)}."
        )
    if metric not in METRICS or metric == "coverage":
        raise InputValidationError(
            f"metric must be one of {[m for m in METRICS if m != 'coverage']}, got {metric!r}."
        )
    reference = results[baseline]
    key_columns = ["series_id", "window", "cutoff"]
    for name, result in results.items():
        if result.horizon != reference.horizon or not result.windows[key_columns].equals(
            reference.windows[key_columns]
        ):
            raise InputValidationError(
                f"{name!r} and {baseline!r} were not backtested on the same series, windows "
                "and horizon; run backtest() with identical arguments for every forecaster."
            )
    baseline_scores: dict[Hashable, float] = reference.per_series()[metric].to_dict()
    rows = []
    for name, result in results.items():
        table = result.per_series()[metric]
        relative = metrics.relative_score(table.to_dict(), baseline_scores)
        rows.append(
            {
                "model": name,
                "mean": float(table.mean()),
                "relative": relative.geometric_mean_ratio,
                "skill": relative.skill,
                "n_series": relative.n_tasks,
                "n_excluded": len(relative.excluded),
            }
        )
    return pd.DataFrame(rows).set_index("model")
