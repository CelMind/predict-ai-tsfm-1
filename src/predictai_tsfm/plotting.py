"""Plot a forecast against its history. Needs the optional ``plot`` extra (matplotlib)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from predictai_tsfm.errors import InputValidationError
from predictai_tsfm.forecast import Forecast
from predictai_tsfm.series import SeriesCollection

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["plot_forecast"]


def plot_forecast(
    history: Any,
    forecast: Forecast,
    *,
    series_id: Hashable | None = None,
    actual: Sequence[float] | np.ndarray | None = None,
    coverage: float | None = 0.8,
    max_history: int | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Draw one series: observed history, forecast boundary, forecast and interval.

    The figure separates what was observed from what was forecast: the history is a solid
    line, a vertical line marks the last observation, and the point forecast and its
    prediction interval lie to the right of it. Held-out actual values, when given, are
    drawn over the forecast so the two can be compared. The legend names the forecaster
    that produced the values (:attr:`Forecast.model`).

    Args:
        history: The series that were forecast (any input accepted by
            :meth:`SeriesCollection.coerce`).
        forecast: The forecast returned for ``history``.
        series_id: Identity of the series to draw; the first series when omitted.
        actual: Observed values for the forecast steps (at most ``forecast.horizon``), when
            they are known, for example in a backtest.
        coverage: Nominal coverage of the shaded central interval, or ``None`` for no
            interval. The two quantile levels it needs must have been forecast.
        max_history: Draw only the most recent ``max_history`` observations.
        title: Title above the legend; the identity of the series when omitted.
        ax: Axes to draw on; a new figure is created when omitted.

    Returns:
        The Matplotlib axes. No global Matplotlib state is changed.

    Raises:
        ImportError: If Matplotlib is not installed.
        InputValidationError: If the series is unknown or ``actual`` is too long.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError(
            "plot_forecast needs Matplotlib. Install it with the 'plot' extra: "
            "pip install 'predictai-tsfm[plot]'."
        ) from exc

    collection = SeriesCollection.coerce(history)
    chosen = forecast.ids[0] if series_id is None else series_id
    if chosen not in forecast.ids or chosen not in collection.ids:
        raise InputValidationError(
            f"series_id {chosen!r} is not in both the history and the forecast "
            f"(forecast ids: {list(forecast.ids)[:10]})."
        )
    row = forecast.ids.index(chosen)
    series = collection.get(chosen)
    shown = series if max_history is None else series.tail(max_history)
    horizon = forecast.horizon

    future = forecast.timestamps[row]
    x_history: Any
    x_future: Any
    if shown.timestamps is not None and future is not None:
        x_history, x_future = shown.timestamps, future
    else:
        x_history = np.arange(len(series) - len(shown), len(series))
        x_future = np.arange(len(series), len(series) + horizon)

    if ax is None:
        _, ax = plt.subplots(figsize=(9.0, 4.0), layout="constrained")
    ax.plot(x_history, shown.values, color="0.25", linewidth=1.3, label="observed history")
    ax.axvline(x_history[-1], color="0.55", linewidth=1.0, linestyle=":")
    if coverage is not None:
        lower, upper = forecast.interval(coverage)
        ax.fill_between(
            x_future,
            lower[row],
            upper[row],
            color="C0",
            alpha=0.22,
            linewidth=0,
            label=f"{coverage:.0%} prediction interval",
        )
    ax.plot(
        x_future,
        forecast.point[row],
        color="C0",
        linewidth=1.6,
        label=f"forecast ({forecast.point_statistic}), {forecast.model}",
    )
    if actual is not None:
        values = np.asarray(actual, dtype=np.float64)
        if values.ndim != 1 or values.shape[0] > horizon:
            raise InputValidationError(
                f"actual must be one-dimensional with at most {horizon} values, got shape "
                f"{values.shape}."
            )
        ax.plot(
            x_future[: values.shape[0]],
            values,
            color="0.25",
            linewidth=1.3,
            linestyle="--",
            label="held-out actual",
        )
    # The legend sits above the axes so that it never covers data; the title goes above it.
    legend = ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncols=2,
        fontsize=8,
        frameon=False,
        borderaxespad=0.3,
    )
    rows = (len(legend.get_texts()) + 1) // 2
    ax.set_title(
        f"series {chosen!r}" if title is None else title,
        loc="left",
        fontsize=10,
        pad=10 + 14 * rows,
    )
    ax.margins(x=0.01)
    return ax
