"""Forecast accuracy metrics and their aggregation.

All metrics are *lower is better*, except :func:`coverage`, which is compared with a nominal
level. Every function takes one evaluation window of one series as 1-D arrays; unobserved
actual values (NaN) are left out of every sum. A metric that is undefined (for example a
scale of zero) is returned as ``NaN`` rather than replaced by a number, so that callers
can count and report exclusions.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "RelativeScore",
    "coverage",
    "mae",
    "mase",
    "relative_score",
    "seasonal_scale",
    "sql",
    "wql",
]


def _observed(actual: np.ndarray) -> np.ndarray:
    return ~np.isnan(np.asarray(actual, dtype=np.float64))


def seasonal_scale(history: np.ndarray, season_length: int = 1) -> float:
    """In-sample mean absolute seasonal difference, the scale of MASE and SQL.

    ``mean(|history[t] - history[t - season_length]|)`` over every ``t`` for which both values
    are observed. This is the mean absolute error of the seasonal-naive forecast on the
    history, so it uses no information from the evaluation window.

    Returns:
        The scale, or ``NaN`` when no pair of observations ``season_length`` steps apart
        exists (history too short or missing).
    """
    if season_length < 1:
        raise ValueError(f"season_length must be at least 1, got {season_length}.")
    values = np.asarray(history, dtype=np.float64)
    if values.shape[0] <= season_length:
        return math.nan
    differences = np.abs(values[season_length:] - values[:-season_length])
    differences = differences[~np.isnan(differences)]
    return float(differences.mean()) if differences.size else math.nan


def mae(actual: np.ndarray, point: np.ndarray) -> float:
    """Mean absolute error of the point forecast, in the units of the series."""
    keep = _observed(actual)
    if not keep.any():
        return math.nan
    return float(np.abs(np.asarray(actual)[keep] - np.asarray(point)[keep]).mean())


def _scaled(value: float, scale: float) -> float:
    if math.isnan(value) or math.isnan(scale) or scale <= 0.0:
        return math.nan
    return value / scale


def mase(actual: np.ndarray, point: np.ndarray, scale: float) -> float:
    """Mean absolute scaled error: ``mae(actual, point) / scale``.

    ``scale`` is :func:`seasonal_scale` of the history that preceded the window. A value
    below 1 means the forecast beat the in-sample seasonal-naive error.

    Returns:
        The MASE, or ``NaN`` when ``scale`` is zero (a constant or exactly periodic history)
        or undefined, or when no actual value is observed.
    """
    return _scaled(mae(actual, point), scale)


def _mean_quantile_loss(
    actual: np.ndarray, quantiles: np.ndarray, levels: Sequence[float]
) -> float:
    """Mean over observed steps and levels of twice the pinball loss."""
    keep = _observed(actual)
    if not keep.any():
        return math.nan
    y = np.asarray(actual, dtype=np.float64)[keep][:, None]
    forecast = np.asarray(quantiles, dtype=np.float64)[keep]
    q = np.asarray(levels, dtype=np.float64)[None, :]
    error = y - forecast
    pinball = np.maximum(q * error, (q - 1.0) * error)
    return float(2.0 * pinball.mean())


def sql(actual: np.ndarray, quantiles: np.ndarray, levels: Sequence[float], scale: float) -> float:
    """Scaled quantile loss: mean of twice the pinball loss, divided by ``scale``.

    With ``rho_q(y, f) = max(q * (y - f), (q - 1) * (y - f))`` this is
    ``mean over steps and levels of 2 * rho_q(actual, quantile forecast) / scale``. With the
    single level 0.5 it equals the MASE of the median. It rewards quantiles that are both
    sharp and correctly placed.

    Returns:
        The SQL, or ``NaN`` under the same conditions as :func:`mase`.
    """
    return _scaled(_mean_quantile_loss(actual, quantiles, levels), scale)


def wql(actual: np.ndarray, quantiles: np.ndarray, levels: Sequence[float]) -> float:
    """Weighted quantile loss: pinball loss relative to the magnitude of the actual values.

    ``mean over levels of [2 * sum_t rho_q(y_t, f_t) / sum_t |y_t|]``. Unlike SQL it needs
    no history, but it is undefined when the actual values sum to zero in absolute value.

    Returns:
        The WQL, or ``NaN`` when ``sum_t |y_t|`` is zero or no actual value is observed.
    """
    keep = _observed(actual)
    if not keep.any():
        return math.nan
    denominator = float(np.abs(np.asarray(actual, dtype=np.float64)[keep]).sum())
    if denominator <= 0.0:
        return math.nan
    return _mean_quantile_loss(actual, quantiles, levels) * int(keep.sum()) / denominator


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of observed actual values inside ``[lower, upper]`` (bounds included).

    Compare it with the nominal coverage of the interval: a well-calibrated 80 % interval
    contains about 80 % of the outcomes over many windows. On a single short window the
    share is noisy.
    """
    keep = _observed(actual)
    if not keep.any():
        return math.nan
    y = np.asarray(actual, dtype=np.float64)[keep]
    inside = (np.asarray(lower)[keep] <= y) & (y <= np.asarray(upper)[keep])
    return float(inside.mean())


@dataclass(frozen=True)
class RelativeScore:
    """Result of :func:`relative_score`.

    Attributes:
        geometric_mean_ratio: Geometric mean over tasks of ``score / baseline score``.
        skill: ``1 - geometric_mean_ratio``; positive when better than the baseline.
        n_tasks: Number of tasks that entered the geometric mean.
        n_clipped: Number of ratios that were clipped to the allowed range.
        excluded: Tasks left out because a score was missing, undefined or the baseline
            score was not positive.
    """

    geometric_mean_ratio: float
    skill: float
    n_tasks: int
    n_clipped: int
    excluded: tuple[Hashable, ...]


def relative_score(
    scores: Mapping[Hashable, float],
    baseline_scores: Mapping[Hashable, float],
    *,
    clip: tuple[float, float] | None = (0.01, 100.0),
) -> RelativeScore:
    """Aggregate per-task scores as a geometric mean of ratios to a baseline.

    For every task of ``baseline_scores`` the ratio ``scores[task] / baseline_scores[task]``
    is formed; ratios are clipped to ``clip`` and combined by the geometric mean. A task is
    excluded, and listed in the result, when it is missing from ``scores``, when either
    score is ``NaN`` or negative, or when the baseline score is zero. Exclusions are
    reported, never imputed.

    Args:
        scores: Error (lower is better) of the evaluated forecaster per task.
        baseline_scores: Error of the baseline per task; its keys define the task list.
        clip: Lower and upper bound applied to each ratio before averaging, or ``None`` for
            no clipping. Clipping keeps a single perfect or catastrophic task from deciding
            the aggregate.

    Returns:
        A :class:`RelativeScore`; its numbers are ``NaN`` when every task was excluded.
    """
    logs: list[float] = []
    excluded: list[Hashable] = []
    n_clipped = 0
    for task, baseline in baseline_scores.items():
        score = scores.get(task, math.nan)
        if (
            math.isnan(score)
            or math.isnan(baseline)
            or score < 0.0
            or baseline <= 0.0
            or (score == 0.0 and clip is None)
        ):
            excluded.append(task)
            continue
        ratio = score / baseline
        if clip is not None:
            clipped = min(max(ratio, clip[0]), clip[1])
            n_clipped += clipped != ratio
            ratio = clipped
        logs.append(math.log(ratio))
    if not logs:
        return RelativeScore(math.nan, math.nan, 0, 0, tuple(excluded))
    gmean = math.exp(sum(logs) / len(logs))
    return RelativeScore(gmean, 1.0 - gmean, len(logs), n_clipped, tuple(excluded))
