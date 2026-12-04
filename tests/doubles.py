"""Test doubles. Nothing in this module is a forecasting model.

``StubImplementation`` stands in for a network implementation so that the loading and
batching code can be exercised without the TSFM-1 weights. Its arithmetic is deliberately
trivial and has no forecasting merit; it can show that the package passes data through
unchanged, but it says nothing about TSFM-1's accuracy or numerical behaviour.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file

from predictai_tsfm import Capabilities, Forecaster, TimeSeries
from predictai_tsfm.checkpoint import file_record
from predictai_tsfm.manifest import MANIFEST_FILENAME, Manifest

STUB_IMPLEMENTATION = "stub.v1"
STUB_LEVELS = (0.1, 0.5, 0.9)


class StubNetwork(torch.nn.Module):
    """Two parameters: a multiplier of the last observation and one offset per level."""

    def __init__(self, levels: Sequence[float]) -> None:
        super().__init__()
        self.levels = tuple(levels)
        self.multiplier = torch.nn.Parameter(torch.ones(1))
        self.offsets = torch.nn.Parameter(torch.zeros(len(self.levels)))


@dataclass
class Call:
    n_series: int
    lengths: list[int]
    training: bool
    inference_mode: bool
    device: str
    dtype: str


@dataclass
class StubImplementation:
    """point = last observation * multiplier; quantile = point + offset[level] * step."""

    calls: list[Call] = field(default_factory=list)
    fail_with: BaseException | None = None
    wrong_shape: bool = False

    def build(self, config: Mapping[str, Any]) -> torch.nn.Module:
        return StubNetwork(config["quantile_levels"])

    def predict(
        self,
        module: torch.nn.Module,
        contexts: Sequence[TimeSeries],
        horizon: int,
        quantile_levels: tuple[float, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert isinstance(module, StubNetwork)
        self.calls.append(
            Call(
                n_series=len(contexts),
                lengths=[len(c) for c in contexts],
                training=module.training,
                inference_mode=torch.is_inference_mode_enabled(),
                device=str(module.multiplier.device),
                dtype=str(module.multiplier.dtype).removeprefix("torch."),
            )
        )
        if self.fail_with is not None:
            raise self.fail_with
        last = [float(c.values[~np.isnan(c.values)][-1]) for c in contexts]
        base = torch.tensor(last, device=device, dtype=dtype) * module.multiplier
        point = base[:, None].expand(-1, horizon)
        index = [module.levels.index(level) for level in quantile_levels]
        steps = torch.arange(1, horizon + 1, device=device, dtype=dtype)
        quantiles = point[:, :, None] + module.offsets[index][None, None, :] * steps[None, :, None]
        if self.wrong_shape:
            point = point[:, :-1]
        return point.float().cpu().numpy(), quantiles.float().cpu().numpy()


def write_checkpoint(
    directory: Path,
    *,
    revision: str = "test-r1",
    implementation: str = STUB_IMPLEMENTATION,
    levels: Sequence[float] = STUB_LEVELS,
    multiplier: float = 2.0,
    offsets: Sequence[float] = (-1.0, 0.0, 1.0),
    spec: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
    extra_tensors: Mapping[str, torch.Tensor] | None = None,
) -> Path:
    """Write a complete stub checkpoint (config, weights, manifest) and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"quantile_levels": list(levels)}))
    state = {
        "multiplier": torch.tensor([multiplier]),
        "offsets": torch.tensor(list(offsets), dtype=torch.float32),
        **(extra_tensors or {}),
    }
    save_file(state, str(directory / "model.safetensors"))
    manifest = {
        "manifest_version": 1,
        "model_id": "tsfm-1",
        "revision": revision,
        "implementation": implementation,
        "config_file": "config.json",
        "weights_file": "model.safetensors",
        "files": {
            name: {"sha256": record.sha256, "size": record.size}
            for name in ("config.json", "model.safetensors")
            for record in [file_record(directory / name)]
        },
        "spec": {
            "min_context": 4,
            "max_context": 64,
            "max_horizon": 16,
            "quantile_levels": list(levels),
            "point_statistic": "median",
            "accepts_missing_values": True,
            "parameter_count": 1 + len(levels),
            **(spec or {}),
        },
        "runtime": {
            "framework": "torch",
            "dtypes": ["float32", "float64"],
            "devices": ["cpu"],
            **(runtime or {}),
        },
    }
    write_manifest(directory, manifest)
    return directory


def write_manifest(directory: Path, manifest: Mapping[str, Any]) -> None:
    (directory / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2))


def read_manifest_dict(directory: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((directory / MANIFEST_FILENAME).read_text())
    return data


def manifest_of(directory: Path) -> Manifest:
    return Manifest.from_dict(read_manifest_dict(directory))


class RecordingForecaster(Forecaster):
    """A forecaster with configurable limits that records the contexts it receives.

    It returns the mean of each context as point forecast and ``mean + level`` as quantile,
    which makes its output trivially predictable in assertions.
    """

    def __init__(self, **limits: Any) -> None:
        self.limits = {
            "min_context": 2,
            "max_context": None,
            "max_horizon": None,
            "quantile_levels": None,
            "default_quantile_levels": (0.1, 0.5, 0.9),
            "point_statistic": "mean",
            "accepts_missing_values": False,
            **limits,
        }
        self.seen: list[list[TimeSeries]] = []
        self.output: tuple[Any, Any] | None = None

    @property
    def name(self) -> str:
        return "recording"

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(**self.limits)

    def _predict(
        self, contexts: Sequence[TimeSeries], horizon: int, quantile_levels: tuple[float, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        self.seen.append(list(contexts))
        if self.output is not None:
            return self.output
        mean = np.array([np.nanmean(c.values) for c in contexts])
        point = np.repeat(mean[:, None], horizon, axis=1)
        quantiles = point[:, :, None] + np.asarray(quantile_levels)[None, None, :]
        return point, quantiles
