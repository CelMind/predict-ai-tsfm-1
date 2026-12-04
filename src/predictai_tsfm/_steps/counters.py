"""Resetting event-counter ramp forecasting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from predictai_tsfm._architecture import interval_seconds

if TYPE_CHECKING:
    from predictai_tsfm._steps import StepForecaster, StepSeries

CLIMB = (0.4, 1.6)
FALL = 1.5
MIN_CLIMB_SHARE = 0.6
MIN_FALLS = 8
FLOOR_REACH = 12.0
MIN_COUNTER_POINTS = 400
QUIET_MISS_MAX = 2.0 / 3.0
SPREAD_MIN = 0.5
SPREAD_CLIMBS = 200
CYCLES = 12
MIN_CYCLES = 3
CYCLES_FOR_WEEK = 5
DAY_S = 86400.0


def reset_step(y: np.ndarray) -> float | None:
    """Return dominant climb step if ``y`` is a resetting counter, else ``None``."""
    if y.size < MIN_COUNTER_POINTS or not np.isfinite(y).all():
        return None
    d = np.diff(y)
    pos = d[d > 0]
    if pos.size < 50:
        return None
    s = float(np.median(pos))
    if not np.isfinite(s) or s <= 0:
        return None
    climb = (d > CLIMB[0] * s) & (d < CLIMB[1] * s)
    fall = d < -FALL * s
    if float(climb.mean()) < MIN_CLIMB_SHARE or int(fall.sum()) < MIN_FALLS:
        return None
    if float(np.median(y[1:][fall] - y.min())) > FLOOR_REACH * s:
        return None
    return s


def climb_spread(y: np.ndarray, s: float) -> float:
    """Return coefficient of variation of climb lengths."""
    falls = np.flatnonzero(np.diff(y) < -FALL * s)
    if falls.size < MIN_FALLS:
        return 0.0
    lengths = np.diff(falls)[-SPREAD_CLIMBS:].astype(np.float64)
    return float(lengths.std() / max(float(lengths.mean()), 1e-9))


def _events(y: np.ndarray, s: float) -> np.ndarray:
    return np.concatenate([[False], np.diff(y) < CLIMB[0] * s])


def quiet_miss(y: np.ndarray, cycle: int, s: float, horizon: int, cycles: int = CYCLES) -> float:
    """Estimate probability of a reset within one horizon during historically quiet phases."""
    T = y.shape[0]
    event = _events(y, s)
    idx = np.arange(max(T - cycles * cycle, MIN_CYCLES * cycle), T)
    had = np.zeros(idx.size, dtype=bool)
    seen = np.zeros(idx.size, dtype=np.int64)
    for k in range(1, cycles + 1):
        src = idx - k * cycle
        ok = src >= 1
        had[ok] |= event[src[ok]]
        seen += ok
    quiet = ~had & (seen >= MIN_CYCLES)
    if not quiet.any():
        return 1.0
    return float(1.0 - (1.0 - float(event[idx][quiet].mean())) ** horizon)


def cycle_steps(interval_s: float | None, n: int) -> int:
    """Return replay cycle length in steps (week if available, else day, else 0)."""
    if not interval_s or interval_s <= 0:
        return 0
    day = DAY_S / float(interval_s)
    if day < 2 or abs(day - round(day)) > 1e-6:
        return 0
    day_i = round(day)
    if n >= CYCLES_FOR_WEEK * 7 * day_i:
        return 7 * day_i
    return day_i if n >= CYCLES_FOR_WEEK * day_i else 0


def replay(
    y: np.ndarray, horizon: int, cycle: int, s: float, cycles: int = CYCLES
) -> np.ndarray | None:
    """Replay up to ``cycles`` historical cycles from the last observed counter value."""
    T = y.shape[0]
    event = _events(y, s)
    paths = []
    for k in range(1, cycles + 1):
        if T - k * cycle < 1:
            break
        p = np.empty(horizon)
        last = float(y[-1])
        for h in range(horizon):
            src = T + h - k * cycle
            last = float(y[src]) if (1 <= src < T and event[src]) else last + s
            p[h] = last
        paths.append(p)
    return np.stack(paths) if len(paths) >= MIN_CYCLES else None


def under_ramp(
    paths: np.ndarray, last: float, s: float, q: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    """Blend replayed reset probabilities with model quantiles below the deterministic ramp."""
    H = paths.shape[1]
    ramp = last + s * (np.arange(H) + 1.0)
    fell = np.maximum.accumulate(paths < ramp[None] - 0.5 * s, axis=1).mean(axis=0)
    out = np.empty((H, levels.size))
    for h in range(H):
        f = float(fell[h])
        if f <= 0.0:
            out[h] = ramp[h]
            continue
        below = np.interp(np.clip(levels / f, levels[0], levels[-1]), levels, q[h])
        out[h] = np.where(levels < f, np.minimum(below, ramp[h]), ramp[h])
    return np.maximum.accumulate(out, axis=1)


class CounterForecaster:
    """Wraps a forecaster with guarded resetting-counter replay."""

    def __init__(self, inner: StepForecaster) -> None:
        self.inner = inner
        self.name = inner.name

    @staticmethod
    def _row(
        y: np.ndarray, interval_s: float | None, q: np.ndarray, levels: np.ndarray
    ) -> np.ndarray | None:
        gaps = np.flatnonzero(~np.isfinite(y))
        tail = y[gaps[-1] + 1 :] if gaps.size else y
        cycle = cycle_steps(interval_s, tail.shape[0])
        s = reset_step(tail) if cycle else None
        if s is None:
            return None
        if (
            climb_spread(tail, s) < SPREAD_MIN
            or quiet_miss(tail, cycle, s, q.shape[0]) >= QUIET_MISS_MAX
        ):
            return None
        paths = replay(tail, q.shape[0], cycle, s)
        if paths is None:
            return None
        return under_ramp(paths, float(tail[-1]), s, q, levels)

    def forecast(
        self,
        series: Sequence[StepSeries],
        horizon: int,
        levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> list[np.ndarray]:
        """Forecast ``series``, replacing counter rows that pass the replay guard."""
        base = self.inner.forecast(series, horizon, levels)
        lv = np.asarray(levels, dtype=np.float64)
        out: list[np.ndarray] = []
        for s, q in zip(series, base, strict=True):
            q_arr = np.array(q, dtype=np.float64, copy=True)
            step = s.interval_s or interval_seconds(s.freq)
            for v in range(q_arr.shape[0]):
                new = self._row(np.asarray(s.target[v], dtype=np.float64), step, q_arr[v], lv)
                if new is not None and np.isfinite(new).all():
                    q_arr[v] = new
            out.append(q_arr)
        return out
