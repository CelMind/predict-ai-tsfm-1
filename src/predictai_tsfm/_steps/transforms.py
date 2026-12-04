"""Co-origin panel chunking, guarded trend differencing, and integer rounding."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from predictai_tsfm._steps import StepForecaster, StepSeries

TREND_THRESHOLD = 1.5
TREND_MIN_R2 = 0.87
MAX_HORIZON = 48
BAND_SCALE = 1.68
BAND_EXPONENT = 0.59
MIN_POINTS = 8
BT_Z = 1.64
BT_MAX_RATIO = 1.0
BT_SD_FLOOR = 0.2
CHUNK_ROWS = 32
COV_CHUNK_NEIGHBORS = 7
COV_CHUNK_CORR_LEN = 2048
COV_CHUNK_MIN_OVERLAP = 32
COV_CHUNK_BLOCK = 512
BOUND_STEPS = 3.0


def observed(y: np.ndarray) -> np.ndarray:
    """Return finite observations of ``y``."""
    out: np.ndarray = y[np.isfinite(y)]
    return out


def never_negative(y: np.ndarray) -> bool:
    """Return True if ``y`` has at least one finite value and all are >= 0."""
    obs = observed(y)
    return obs.size > 0 and bool((obs >= 0).all())


def whole_numbers(y: np.ndarray) -> bool:
    """Return True if every finite observation in ``y`` is an integer."""
    obs = observed(y)
    return obs.size > 0 and bool((obs == np.round(obs)).all())


def trending(y: np.ndarray) -> bool:
    """Detect strong linear trends."""
    obs = observed(y)
    n = obs.size
    if n < MIN_POINTS:
        return False
    sd = float(obs.std())
    if not math.isfinite(sd) or sd < 1e-12:
        return False
    z = (obs - obs.mean()) / sd
    t = np.arange(n, dtype=np.float64)
    tc = t - t.mean()
    beta = float((tc * z).sum() / (tc * tc).sum())
    resid = z - beta * tc
    r2 = 1.0 - float((resid * resid).sum()) / float((z * z).sum())
    return abs(beta) * n >= TREND_THRESHOLD and r2 >= TREND_MIN_R2


def running_total(y: np.ndarray) -> bool:
    """Detect monotonic cumulative series."""
    obs = observed(y)
    if obs.size < MIN_POINTS:
        return False
    d = np.diff(obs)
    return bool(((d >= 0).all() or (d <= 0).all()) and float((d != 0).mean()) >= 0.5)


def differenced_rows(s: StepSeries) -> list[bool]:
    """Return per-target-channel boolean mask for trend differencing."""
    return [trending(s.target[v]) or running_total(s.target[v]) for v in range(s.target.shape[0])]


def differences(y: np.ndarray) -> np.ndarray:
    """First differences with leading zero."""
    d = np.empty_like(y, dtype=np.float64)
    d[0] = 0.0
    d[1:] = y[1:] - y[:-1]
    return d


def integrate(q: np.ndarray, last: float, med: int) -> np.ndarray:
    """Integrate forecasted increment quantiles back to levels."""
    H = q.shape[0]
    m = q[:, med]
    level = last + np.cumsum(m)
    off = q - m[:, None]
    side = np.sign(off.sum(axis=0))
    env = np.sqrt(np.cumsum(off * off, axis=0))
    t = np.arange(1, H + 1, dtype=np.float64)[:, None]
    out = level[:, None] + side[None, :] * math.sqrt(BAND_SCALE) * t ** (BAND_EXPONENT - 0.5) * env
    return np.sort(out, axis=-1)


def pinball(truth: np.ndarray, q: np.ndarray, levels: Sequence[float]) -> float:
    """Mean pinball loss over finite target steps."""
    ok = np.isfinite(truth)
    if not ok.any():
        return float("nan")
    lv = np.asarray(levels, dtype=np.float64)[None, :]
    u = truth[ok, None] - q[ok]
    return float(np.mean(np.where(u >= 0, lv * u, (lv - 1.0) * u)))


def target_encode(
    history: Sequence[Any], future: Sequence[Any] | None, z: np.ndarray, lam: float = 1.0
) -> tuple[np.ndarray, np.ndarray | None]:
    """Encode categorical covariates by smoothed target mean over history."""
    hist = np.asarray([str(c) for c in history], dtype=object)
    z_arr = np.asarray(z, dtype=np.float64)
    ok = np.isfinite(z_arr)
    mu = float(z_arr[ok].mean()) if ok.any() else 0.0
    enc: dict[str, float] = {}
    for c in set(hist.tolist()):
        sel = (hist == c) & ok
        enc[c] = (lam * mu + float(z_arr[sel].sum())) / (lam + float(sel.sum()))
    h = np.asarray([enc[c] for c in hist], dtype=np.float64)
    f = (
        None
        if future is None
        else np.asarray([enc.get(str(c), mu) for c in future], dtype=np.float64)
    )
    return h, f


def _with_differences(s: StepSeries, flags: list[bool]) -> StepSeries:
    tg = np.array(s.target, dtype=np.float64, copy=True)
    for v, f in enumerate(flags):
        if f:
            tg[v] = differences(tg[v])
    return dataclasses.replace(s, target=tg)


def _level_paths(q: np.ndarray, history: np.ndarray, med: int) -> np.ndarray:
    obs = observed(history)
    lvl = integrate(q, float(obs[-1]), med)
    return np.maximum(lvl, 0.0) if never_negative(history) else lvl


def runs_away(
    path: np.ndarray, history: np.ndarray, horizon: int, bound: float = BOUND_STEPS
) -> bool:
    """Return True if an integrated median path exceeds ``bound`` usual steps per step."""
    obs = observed(history)
    inc = np.abs(np.diff(obs))[-horizon:]
    usual = float(np.median(inc)) if inc.size else 0.0
    if usual <= 0.0:
        usual = float(np.mean(inc)) if inc.size else 0.0
    move = float(np.max(np.abs(path - obs[-1])))
    if usual <= 0.0:
        return move != 0.0
    return move / (horizon * usual) > bound


class TrendDifferenceForecaster:
    """Guarded bounded first-difference forecasting for trending/cumulative rows."""

    def __init__(
        self,
        inner: StepForecaster,
        *,
        guard: bool = True,
        max_horizon: int = MAX_HORIZON,
        bound: float | None = BOUND_STEPS,
    ) -> None:
        self.inner = inner
        self.name = inner.name
        self.guard = bool(guard)
        self.max_horizon = int(max_horizon)
        self.bound = None if bound is None else float(bound)
        self._units: list[float] = []

    def _evidence(
        self,
        series: Sequence[StepSeries],
        idx: list[int],
        flags: list[list[bool]],
        horizon: int,
        levels: tuple[float, ...],
        med: int,
    ) -> list[tuple[float, float]]:
        plain: list[StepSeries] = []
        diff: list[StepSeries] = []
        keep: list[int] = []
        for i in idx:
            s = series[i]
            T = s.target.shape[1]
            if T - horizon < max(2 * MIN_POINTS, 2 * horizon):
                continue
            cut = dataclasses.replace(
                s,
                target=s.target[:, : T - horizon],
                past_cov=None if s.past_cov is None else s.past_cov[:, : T - horizon],
                known_cov=None if s.known_cov is None else s.known_cov[:, :T],
            )
            plain.append(cut)
            diff.append(_with_differences(cut, flags[i]))
            keep.append(i)
        if not keep:
            return []
        qp = self.inner.forecast(plain, horizon, levels)
        qd = self.inner.forecast(diff, horizon, levels)
        pairs: list[tuple[float, float]] = []
        for i, a, b in zip(keep, qp, qd, strict=True):
            s = series[i]
            T = s.target.shape[1]
            for v, f in enumerate(flags[i]):
                if not f:
                    continue
                hist, truth = s.target[v, : T - horizon], s.target[v, T - horizon :]
                obs = observed(hist)
                if obs.size < 2:
                    continue
                scale = float(np.mean(np.abs(np.diff(obs)))) or 1.0
                x = pinball(truth, a[v], levels)
                y = pinball(truth, _level_paths(b[v], hist, med), levels)
                if math.isfinite(x) and math.isfinite(y):
                    pairs.append((x / scale, y / scale))
        return pairs

    def _backtest(
        self,
        series: Sequence[StepSeries],
        idx: list[int],
        flags: list[list[bool]],
        horizon: int,
        levels: tuple[float, ...],
        med: int,
    ) -> bool:
        for x, y in self._evidence(series, idx, flags, horizon, levels, med):
            self._units.append(float(np.clip(math.log(max(y, 1e-12) / max(x, 1e-12)), -3.0, 3.0)))
        n = len(self._units)
        if not n:
            return False
        mean = float(np.mean(self._units))
        sd = max(BT_SD_FLOOR, float(np.std(self._units, ddof=1))) if n > 1 else BT_SD_FLOOR
        return bool(mean + BT_Z * (1.0 + 2.0 / n) * sd / math.sqrt(n) < math.log(BT_MAX_RATIO))

    def forecast(
        self,
        series: Sequence[StepSeries],
        horizon: int,
        levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> list[np.ndarray]:
        """Forecast ``series``, applying guarded bounded differencing where appropriate."""
        base = self.inner.forecast(series, horizon, levels)
        if horizon > self.max_horizon:
            return base
        flags = [differenced_rows(s) for s in series]
        idx = [i for i, f in enumerate(flags) if any(f)]
        if not idx:
            return base
        med = int(np.argmin(np.abs(np.asarray(levels, dtype=np.float64) - 0.5)))
        if self.guard and not self._backtest(series, idx, flags, horizon, levels, med):
            return base
        out = [np.array(q, dtype=np.float64, copy=True) for q in base]
        qd = self.inner.forecast(
            [_with_differences(series[i], flags[i]) for i in idx], horizon, levels
        )
        for i, q in zip(idx, qd, strict=True):
            for v, f in enumerate(flags[i]):
                if f:
                    path = _level_paths(q[v], series[i].target[v], med)
                    if self.bound is not None and runs_away(
                        path[:, med], series[i].target[v], horizon, self.bound
                    ):
                        continue
                    out[i][v] = path
        return out


def origin_key(s: StepSeries) -> tuple[Any, ...] | None:
    """Return a hashable forecast-origin key when timestamps are available."""
    extra = s.extra or {}
    T = int(s.target.shape[1])
    if T <= 0:
        return None
    dates = extra.get("dates")
    if dates is not None and len(dates) >= T:
        return ("end", str(np.asarray(dates)[T - 1]))
    if extra.get("start") is not None:
        return ("start", str(extra["start"]), T, str(s.interval_s or s.freq))
    return None


class ChunkForecaster:
    """Jointly forecasts co-origin univariate series in chunks up to ``rows`` wide."""

    def __init__(self, inner: StepForecaster, *, rows: int = CHUNK_ROWS) -> None:
        self.inner = inner
        self.name = inner.name
        self.rows = max(2, int(rows))

    def _parts(self, series: Sequence[StepSeries]) -> list[list[int]]:
        groups: dict[tuple[Any, ...], list[int]] = {}
        for i, s in enumerate(series):
            if s.target.shape[0] != 1 or s.past_cov is not None or s.known_cov is not None:
                continue
            key = origin_key(s)
            if key is not None:
                groups.setdefault(key, []).append(i)
        parts: list[list[int]] = []
        for idx in groups.values():
            if len(idx) < 2:
                continue
            size = -(-len(idx) // -(-len(idx) // self.rows))
            parts += [idx[a : a + size] for a in range(0, len(idx), size)]
        return [p for p in parts if len(p) >= 2]

    @staticmethod
    def _join(series: Sequence[StepSeries], part: list[int]) -> StepSeries:
        from predictai_tsfm._steps import StepSeries as _StepSeries

        T = max(int(series[i].target.shape[1]) for i in part)
        rows = np.full((len(part), T), np.nan, dtype=np.float64)
        for r, i in enumerate(part):
            y = np.asarray(series[i].target[0], dtype=np.float64)
            rows[r, T - y.shape[0] :] = y
        first = series[part[0]]
        members = [(series[i].item_id, int(series[i].target.shape[1])) for i in part]
        return _StepSeries(
            item_id=f"chunk:{first.item_id}",
            target=rows,
            seasonal_period=first.seasonal_period,
            freq=first.freq,
            extra={"_chunk_members": members},
            interval_s=first.interval_s,
        )

    def forecast(
        self,
        series: Sequence[StepSeries],
        horizon: int,
        levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> list[np.ndarray]:
        """Forecast ``series``, joining co-origin univariate series into multivariate chunks."""
        parts = self._parts(series)
        if not parts:
            return self.inner.forecast(series, horizon, levels)
        joined = {i for p in parts for i in p}
        rest = [i for i in range(len(series)) if i not in joined]
        out: list[np.ndarray | None] = [None] * len(series)
        together = self.inner.forecast([self._join(series, p) for p in parts], horizon, levels)
        for p, q in zip(parts, together, strict=True):
            q_arr = np.asarray(q, dtype=np.float64)
            for r, i in enumerate(p):
                out[i] = q_arr[r : r + 1]
        if rest:
            for i, q in zip(
                rest, self.inner.forecast([series[i] for i in rest], horizon, levels), strict=True
            ):
                out[i] = q
        return [item for item in out if item is not None]


class CovChunkForecaster:
    """Augments co-origin covariate series with correlated neighbor targets."""

    def __init__(
        self,
        inner: StepForecaster,
        *,
        neighbors: int = COV_CHUNK_NEIGHBORS,
        corr_len: int = COV_CHUNK_CORR_LEN,
        min_overlap: int = COV_CHUNK_MIN_OVERLAP,
        block_size: int = COV_CHUNK_BLOCK,
    ) -> None:
        self.inner = inner
        self.name = inner.name
        self.neighbors = max(1, int(neighbors))
        self.corr_len = max(int(min_overlap), int(corr_len))
        self.min_overlap = max(2, int(min_overlap))
        self.block_size = max(self.neighbors + 1, int(block_size))

    def _pick_neighbors(self, series: Sequence[StepSeries], idx: list[int]) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        k_max, L, min_ov = self.neighbors, self.corr_len, self.min_overlap
        for b0 in range(0, len(idx), self.block_size):
            blk = idx[b0 : b0 + self.block_size]
            m = len(blk)
            if m < 2:
                continue
            max_t = min(L, max(int(series[i].target.shape[1]) for i in blk))
            if max_t < min_ov:
                continue
            mat = np.full((m, max_t), np.nan, dtype=np.float64)
            for r, i in enumerate(blk):
                y = np.asarray(series[i].target[0], dtype=np.float64)[-max_t:]
                mat[r, max_t - y.shape[0] :] = y
            fin = np.isfinite(mat)
            cnt = fin.astype(np.float64) @ fin.astype(np.float64).T
            mu = np.nanmean(mat, axis=1, keepdims=True)
            sd = np.nanstd(mat, axis=1, keepdims=True)
            ok_row = np.isfinite(mu[:, 0]) & np.isfinite(sd[:, 0]) & (sd[:, 0] > 1e-12)
            z = np.where(
                fin & ok_row[:, None],
                (mat - np.where(ok_row[:, None], mu, 0.0)) / np.where(ok_row[:, None], sd, 1.0),
                0.0,
            )
            corr = (z @ z.T) / np.maximum(cnt, 1.0)
            abs_c = np.abs(corr)
            np.fill_diagonal(abs_c, -1.0)
            abs_c = np.where((cnt >= min_ov) & ok_row[:, None] & ok_row[None, :], abs_c, -1.0)
            for r, i in enumerate(blk):
                row_c = abs_c[r]
                cand = np.flatnonzero(row_c > 0.05)
                if cand.size == 0:
                    continue
                if cand.size > k_max:
                    top = cand[np.argpartition(-row_c[cand], k_max)[:k_max]]
                    top = top[np.argsort(-row_c[top])]
                else:
                    top = cand[np.argsort(-row_c[cand])]
                out[i] = [blk[int(t)] for t in top]
        return out

    @staticmethod
    def _augment(s: StepSeries, peers: list[StepSeries]) -> StepSeries:
        from predictai_tsfm._steps import StepSeries as _StepSeries

        T = int(s.target.shape[1])
        rows = np.full((1 + len(peers), T), np.nan, dtype=np.float64)
        rows[0] = np.asarray(s.target[0], dtype=np.float64)
        for r, p in enumerate(peers, start=1):
            y = np.asarray(p.target[0], dtype=np.float64)[-T:]
            rows[r, T - y.shape[0] :] = y
        extra = {**(s.extra or {}), "_cov_chunk_primary": True}
        return _StepSeries(
            item_id=s.item_id,
            target=rows,
            past_cov=s.past_cov,
            known_cov=s.known_cov,
            seasonal_period=s.seasonal_period,
            freq=s.freq,
            extra=extra,
            interval_s=s.interval_s,
        )

    def forecast(
        self,
        series: Sequence[StepSeries],
        horizon: int,
        levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> list[np.ndarray]:
        """Forecast ``series``, adding correlated peer rows for co-origin covariate series."""
        groups: dict[tuple[Any, ...], list[int]] = {}
        for i, s in enumerate(series):
            if s.target.shape[0] != 1 or (s.past_cov is None and s.known_cov is None):
                continue
            key = origin_key(s)
            if key is not None:
                groups.setdefault(key, []).append(i)
        neigh_map: dict[int, list[int]] = {}
        for idx in groups.values():
            if len(idx) >= 2:
                neigh_map.update(self._pick_neighbors(series, idx))
        if not neigh_map:
            return self.inner.forecast(series, horizon, levels)
        aug_idx = sorted(neigh_map)
        rest_idx = [i for i in range(len(series)) if i not in neigh_map]
        out: list[np.ndarray | None] = [None] * len(series)
        aug_series = [self._augment(series[i], [series[j] for j in neigh_map[i]]) for i in aug_idx]
        max_pts = max(
            (
                s.target.shape[0]
                + (0 if s.past_cov is None else s.past_cov.shape[0])
                + (0 if s.known_cov is None else s.known_cov.shape[0])
            )
            * min(int(s.target.shape[1]), 32768)
            for s in aug_series
        )
        if max_pts > 262_144:
            step = max(1, 524_288 // max_pts)
            for b0 in range(0, len(aug_idx), step):
                sub_idx = aug_idx[b0 : b0 + step]
                sub_ser = aug_series[b0 : b0 + step]
                for i, q in zip(
                    sub_idx, self.inner.forecast(sub_ser, horizon, levels), strict=True
                ):
                    out[i] = np.asarray(q, dtype=np.float64)[:1]
        else:
            for i, q in zip(aug_idx, self.inner.forecast(aug_series, horizon, levels), strict=True):
                out[i] = np.asarray(q, dtype=np.float64)[:1]
        if rest_idx:
            for i, q in zip(
                rest_idx,
                self.inner.forecast([series[i] for i in rest_idx], horizon, levels),
                strict=True,
            ):
                out[i] = q
        return [item for item in out if item is not None]


class StepsForecaster:
    """Outermost pipeline stage applying integer rounding to whole-number histories."""

    def __init__(self, inner: StepForecaster, *, round_integers: bool = True) -> None:
        self.inner = inner
        self.name = inner.name
        self.round_integers = bool(round_integers)

    def forecast(
        self,
        series: Sequence[StepSeries],
        horizon: int,
        levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> list[np.ndarray]:
        """Forecast ``series`` and round quantiles for integer-valued target histories."""
        paths = self.inner.forecast(series, horizon, levels)
        if not self.round_integers:
            return paths
        out: list[np.ndarray] = []
        for s, q in zip(series, paths, strict=True):
            q_arr = np.array(q, dtype=np.float64, copy=True)
            for v in range(q_arr.shape[0]):
                if whole_numbers(s.target[v]):
                    q_arr[v] = np.round(q_arr[v])
            out.append(q_arr)
        return out
