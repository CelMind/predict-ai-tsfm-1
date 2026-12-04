"""Adapter for running zero-shot TSFM-1 models on official ``fev`` benchmark tasks."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from predictai_tsfm._architecture import (
    TSFM1Network,
    _RawStepForecaster,
    interval_seconds,
)
from predictai_tsfm._steps import StepSeries, target_encode, wrap_with_steps
from predictai_tsfm.model import TSFMModel

__all__ = ["predict_fev_task"]


def _numeric(v: Any) -> np.ndarray | None:
    try:
        return np.asarray(v, dtype=np.float64)
    except (TypeError, ValueError):
        return None


def _interval_from_timestamps(ts: Any) -> float | None:
    if ts is None:
        return None
    try:
        t = np.asarray(ts, dtype="datetime64[ns]")
    except Exception:
        return None
    if t.ndim != 1 or t.size < 2:
        return None
    t = t[-4096:]
    t = t[~np.isnat(t)]
    d = np.diff(t.astype(np.int64)).astype(np.float64) / 1e9
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if d.size else None


def _task_interval(task: Any, rows: list[Any]) -> float | None:
    col = getattr(task, "timestamp_column", None) or "timestamp"
    for r in rows[:3]:
        try:
            iv = _interval_from_timestamps(r[col])
        except (KeyError, TypeError, IndexError):
            iv = None
        if iv:
            return iv
    try:
        return interval_seconds(getattr(task, "freq", None))
    except Exception:
        return None


def _dates(past_row: Any, future_row: Any, col: str, n: int) -> np.ndarray | None:
    try:
        d = np.asarray(past_row[col]).astype("datetime64[s]")
        f = np.asarray(future_row[col]).astype("datetime64[s]") if future_row is not None else d[:0]
    except (KeyError, TypeError, ValueError):
        return None
    out = np.full(n, np.datetime64("NaT", "s"), dtype="datetime64[s]")
    both = np.concatenate([d, f])[:n]
    out[: both.shape[0]] = both
    return out


def _rows_to_series(past: Any, future: Any, task: Any) -> list[StepSeries]:
    past_rows = list(past)
    fut_rows = {r[task.id_column]: r for r in future} if future is not None else {}
    H = int(task.horizon)
    interval = _task_interval(task, past_rows)
    ts_col = getattr(task, "timestamp_column", None) or "timestamp"
    out: list[StepSeries] = []
    for r in past_rows:
        tgt = np.stack([np.asarray(r[c], dtype=np.float64) for c in task.target_columns])
        T = int(tgt.shape[1])
        ok = np.isfinite(tgt)
        z = np.where(
            ok.any(axis=0),
            np.where(ok, tgt, 0.0).sum(axis=0) / np.maximum(ok.sum(axis=0), 1),
            np.nan,
        )
        past_cov = None
        if task.past_dynamic_columns:
            p_cols: list[np.ndarray] = []
            for c in task.past_dynamic_columns:
                a = _numeric(r[c])
                if a is None:
                    a, _ = target_encode(r[c], None, z)
                p_cols.append(a)
            past_cov = np.stack(p_cols) if p_cols else None
        known = None
        fr = fut_rows.get(r[task.id_column])
        if task.known_dynamic_columns:
            k_cols: list[np.ndarray] = []
            for c in task.known_dynamic_columns:
                p = _numeric(r[c])
                if p is None:
                    p, f = target_encode(r[c], None if fr is None else list(fr[c])[:H], z)
                else:
                    f = _numeric(fr[c]) if fr is not None else None
                if f is None:
                    f = np.full(H, np.nan)
                k_cols.append(np.concatenate([p, f[:H]]))
            known = np.stack(k_cols) if k_cols else None
        extra: dict[str, Any] = {"T": T, "dates": _dates(r, fr, ts_col, T + H)}
        out.append(
            StepSeries(
                item_id=str(r[task.id_column]),
                target=tgt,
                past_cov=past_cov,
                known_cov=known,
                seasonal_period=int(task.seasonality or 1),
                extra=extra,
                interval_s=interval,
            )
        )
    return out


def _to_dataset_dict(task: Any, paths: list[np.ndarray], levels: tuple[float, ...]) -> Any:
    import datasets  # type: ignore[import-not-found]

    med = int(np.argmin(np.abs(np.asarray(levels) - 0.5)))
    per_target: dict[str, list[dict[str, list[float]]]] = {c: [] for c in task.target_columns}
    for q in paths:
        for v, col in enumerate(task.target_columns):
            row: dict[str, list[float]] = {"predictions": q[v, :, med].tolist()}
            for ql in task.quantile_levels:
                k = int(np.argmin(np.abs(np.asarray(levels) - ql)))
                row[str(ql)] = q[v, :, k].tolist()
            per_target[col].append(row)
    return datasets.DatasetDict(
        {col: datasets.Dataset.from_list(rows) for col, rows in per_target.items()}
    )


def predict_fev_task(model: TSFMModel, task: Any) -> tuple[list[Any], float]:
    """Run zero-shot TSFM-1 on all windows of an official ``fev.Task``."""
    module = model._module
    assert isinstance(module, TSFM1Network)
    levels = tuple(float(q) for q in task.quantile_levels) or (
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    )
    if not any(abs(q - 0.5) < 1e-9 for q in levels):
        levels = tuple(sorted({*levels, 0.5}))

    raw = _RawStepForecaster(
        module,
        device=model._device,
        dtype=model._dtype,
        mirror_average=model.mirror_average,
    )
    pipeline = wrap_with_steps(raw)

    t0 = time.perf_counter()
    preds: list[Any] = []
    for window in task.iter_windows():
        past, future = window.get_input_data()
        items = _rows_to_series(past, future, task)
        paths = pipeline.forecast(items, int(task.horizon), levels)
        preds.append(_to_dataset_dict(task, paths, levels))
    return preds, time.perf_counter() - t0
