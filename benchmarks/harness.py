"""Shared code of the benchmark entry points: task evaluation, provenance and result files.

A result file records what is needed to assess a number independently: the code commit, the
checkpoint identity, the dataset digest, the task settings, per-task scores for every
forecaster, the aggregation and every exclusion. The format is described by
``results.schema.json`` in this directory and explained in ``benchmarks/README.md``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import platform
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import predictai_tsfm as tsfm
from predictai_tsfm import metrics

REPO = Path(__file__).resolve().parents[1]
SCHEMA_PATH = Path(__file__).resolve().parent / "results.schema.json"
SCHEMA_VERSION = 1
#: Error metrics reported per task (lower is better); coverage is reported next to them.
SCORES: tuple[str, ...] = ("mase", "sql", "wql", "mae")
#: Metrics aggregated across tasks relative to the baseline.
AGGREGATED: tuple[str, ...] = ("mase", "sql")


@dataclass(frozen=True)
class Task:
    """One evaluation task: a dataset and the settings of its chronological backtest."""

    name: str
    path: Path
    provenance: str
    horizon: int
    n_windows: int
    timestamp_col: str = "timestamp"
    target_col: str = "target"
    id_col: str | None = None
    season_length: int | None = None
    coverage_level: float = 0.8

    def load(self) -> tsfm.SeriesCollection:
        """Read and validate the dataset of the task."""
        return tsfm.read_csv(
            self.path,
            timestamp_col=self.timestamp_col,
            target_col=self.target_col,
            id_col=self.id_col,
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nan_to_none(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def evaluate(forecaster: tsfm.Forecaster, task: Task) -> dict[str, Any]:
    """Backtest one forecaster on one task and return its row of the result file."""
    series = task.load()
    started = time.perf_counter()
    try:
        result = tsfm.backtest(
            forecaster,
            series,
            horizon=task.horizon,
            n_windows=task.n_windows,
            season_length=task.season_length,
            coverage_level=task.coverage_level,
            context_length="max",
        )
    except tsfm.TSFMError as error:
        # A failed task is recorded as failed. It is never scored with another forecaster.
        return {"task": task.name, "failed": True, "error": f"{type(error).__name__}: {error}"}
    elapsed = time.perf_counter() - started
    summary = result.summary()
    row: dict[str, Any] = {"task": task.name, "failed": False, "error": None}
    for name in (*SCORES, "coverage"):
        row[name] = _nan_to_none(float(summary.loc[name, "mean"]))
    row["n_series"] = len(series)
    row["n_series_undefined"] = {
        name: int(summary.loc[name, "n_undefined"]) for name in (*SCORES, "coverage")
    }
    row["elapsed_seconds"] = round(elapsed, 4)
    return row


def aggregate(
    rows: Sequence[Mapping[str, Any]], baseline_rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Geometric-mean ratio to the baseline over tasks, for each aggregated metric."""

    def scores(source: Sequence[Mapping[str, Any]], name: str) -> dict[Any, float]:
        return {
            row["task"]: math.nan if row.get(name) is None else float(row[name])
            for row in source
            if not row["failed"]
        }

    result = {}
    for name in AGGREGATED:
        relative = metrics.relative_score(scores(rows, name), scores(baseline_rows, name))
        result[name] = {
            "relative": _nan_to_none(relative.geometric_mean_ratio),
            "skill": _nan_to_none(relative.skill),
            "n_tasks": relative.n_tasks,
            "n_clipped": relative.n_clipped,
            "excluded": list(relative.excluded),
        }
    return result


def describe_task(task: Task) -> dict[str, Any]:
    series = task.load()
    return {
        "task": task.name,
        "dataset": {
            "path": task.path.relative_to(REPO).as_posix(),
            "sha256": _sha256(task.path),
            "provenance": task.provenance,
        },
        "n_series": len(series),
        "frequency": sorted({str(item.freq) for item in series}),
        "horizon": task.horizon,
        "n_windows": task.n_windows,
        "step": task.horizon,
        "season_length": sorted(
            {task.season_length or tsfm.default_season_length(item.freq) or 1 for item in series}
        ),
        "context_length": "max",
        "coverage_level": task.coverage_level,
        "covariates": "none",
    }


def describe_forecaster(forecaster: tsfm.Forecaster) -> dict[str, Any]:
    if isinstance(forecaster, tsfm.TSFMModel):
        return {
            "model": forecaster.name,
            "kind": "tsfm",
            "setting": "zero-shot",
            "checkpoint": {
                "model_id": forecaster.model_id,
                "revision": forecaster.revision,
                "digest": forecaster.checkpoint_digest,
            },
            "device": forecaster.device,
            "dtype": forecaster.dtype,
            "batch_size": forecaster.batch_size,
            "quantile_levels": list(forecaster.capabilities.default_quantile_levels),
        }
    return {
        "model": forecaster.name,
        "kind": "baseline",
        "setting": "no training; fitted on each window's history",
        "checkpoint": None,
        "device": None,
        "dtype": None,
        "batch_size": None,
        "quantile_levels": list(forecaster.capabilities.default_quantile_levels),
    }


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def provenance() -> dict[str, Any]:
    """Code and environment in which the results were produced."""
    status = _git("status", "--porcelain")
    return {
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code": {
            "package": "predictai-tsfm",
            "version": tsfm.__version__,
            "commit": _git("rev-parse", "HEAD"),
            "uncommitted_changes": None if status is None else bool(status),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": _version("numpy"),
            "pandas": _version("pandas"),
            "torch": _version("torch"),
        },
    }


def run(
    *,
    benchmark: Mapping[str, Any],
    tasks: Sequence[Task],
    forecasters: Sequence[tsfm.Forecaster],
    baseline: str,
) -> dict[str, Any]:
    """Evaluate every forecaster on every task and assemble the result document."""
    rows = {f.name: [evaluate(f, task) for task in tasks] for f in forecasters}
    if baseline not in rows:
        raise ValueError(f"baseline {baseline!r} is not among the forecasters {sorted(rows)}")
    models = []
    for forecaster in forecasters:
        entry = describe_forecaster(forecaster)
        entry["results"] = rows[forecaster.name]
        entry["aggregate"] = aggregate(rows[forecaster.name], rows[baseline])
        models.append(entry)
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": dict(benchmark),
        **provenance(),
        "protocol": {
            "evaluation": "chronological backtest (predictai_tsfm.backtest); last windows of "
            "each series; non-overlapping windows; the forecaster receives only observations "
            "before each cutoff",
            "metrics": "docs/evaluation.md",
            "task_score": "mean over series of the mean over windows",
            "aggregation": "geometric mean over tasks of the ratio to the baseline's task "
            "score, ratios clipped to [0.01, 100] (predictai_tsfm.metrics.relative_score)",
            "baseline": baseline,
        },
        "tasks": [describe_task(task) for task in tasks],
        "models": models,
    }


def validate(document: Mapping[str, Any]) -> None:
    """Validate a result document against ``results.schema.json`` (needs ``jsonschema``)."""
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(document)


def write(document: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _cell(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def table(document: Mapping[str, Any]) -> str:
    """Plain-text summary of a result document."""
    lines = []
    for task in document["tasks"]:
        lines.append(
            f"task {task['task']}: {task['n_series']} series, horizon {task['horizon']}, "
            f"{task['n_windows']} windows, season {task['season_length']}"
        )
        lines.append(f"  {'model':28s} {'MASE':>8s} {'SQL':>8s} {'WQL':>8s} {'coverage':>9s}")
        for model in document["models"]:
            row = next(r for r in model["results"] if r["task"] == task["task"])
            if row["failed"]:
                lines.append(f"  {model['model']:28s} failed: {row['error']}")
                continue
            cells = " ".join(f"{_cell(row[name]):>8s}" for name in ("mase", "sql", "wql"))
            lines.append(f"  {model['model']:28s} {cells} {_cell(row['coverage'], '.2f'):>9s}")
    lines.append(f"aggregate (ratio to {document['protocol']['baseline']}; below 1 is better)")
    for model in document["models"]:
        cells = ", ".join(
            f"{name.upper()} {_cell(value['relative'])} over {value['n_tasks']} task(s)"
            for name, value in model["aggregate"].items()
        )
        lines.append(f"  {model['model']:28s} {cells}")
    return "\n".join(lines)
