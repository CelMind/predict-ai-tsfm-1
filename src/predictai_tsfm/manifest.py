"""Checkpoint manifests and the release record that pins them to this package.

A checkpoint is a directory that describes itself with a ``manifest.json``: which model it
is, which revision, which implementation can run it, the limits of that revision, and the
size and SHA-256 digest of every file. The package carries its own copy of the manifests of
the revisions it was released with (``release.json``), so that a downloaded checkpoint is
verified against metadata that did not travel with it.

Every value that describes a model lives in those two files. Nothing in the code or the
documentation hard-codes a model specification.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import PurePosixPath
from typing import Any

from predictai_tsfm.errors import CheckpointIntegrityError

__all__ = [
    "MANIFEST_FILENAME",
    "MANIFEST_VERSION",
    "FileRecord",
    "Manifest",
    "ModelSpec",
    "ReleaseRecord",
    "RuntimeSpec",
    "release_record",
]

#: Name of the manifest inside a checkpoint directory.
MANIFEST_FILENAME = "manifest.json"
#: Manifest schema version understood by this package.
MANIFEST_VERSION = 1

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_KNOWN_DTYPES = ("float16", "bfloat16", "float32", "float64")
_KNOWN_DEVICES = ("cpu", "cuda", "mps")
_STATUSES = ("pending", "released")


def _fail(where: str, message: str) -> CheckpointIntegrityError:
    return CheckpointIntegrityError(f"Invalid {where}: {message}")


def _mapping(value: Any, where: str, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise _fail(where, f"{name!r} must be an object.")
    return value


def _keys(data: Mapping[str, Any], where: str, required: set[str], optional: set[str]) -> None:
    missing = sorted(required - set(data))
    unknown = sorted(set(data) - required - optional)
    if missing:
        raise _fail(where, f"missing field(s) {missing}.")
    if unknown:
        raise _fail(where, f"unknown field(s) {unknown}.")


def _string(value: Any, where: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, f"{name!r} must be a non-empty string.")
    return value


def _integer(value: Any, where: str, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _fail(where, f"{name!r} must be an integer >= {minimum}, got {value!r}.")
    return value


def _relative_path(value: Any, where: str, name: str) -> str:
    text = _string(value, where, name)
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or "\\" in text or str(path) != text:
        raise _fail(where, f"{name!r} must be a plain relative path, got {text!r}.")
    return text


@dataclass(frozen=True)
class FileRecord:
    """Size in bytes and lowercase hexadecimal SHA-256 digest of one checkpoint file."""

    sha256: str
    size: int


@dataclass(frozen=True)
class ModelSpec:
    """The limits and outputs of one checkpoint revision.

    Attributes:
        min_context: Smallest history, in observations, the revision accepts.
        max_context: Largest history, in observations, the revision reads.
        max_horizon: Largest horizon, in steps, the revision forecasts in one call.
        quantile_levels: Quantile levels the revision outputs, strictly increasing.
        point_statistic: What the point forecast estimates (``"median"``, ``"mean"``).
        accepts_missing_values: Whether histories may contain missing (NaN) observations.
        parameter_count: Number of parameters of the network.
        architecture: One-line public description of the architecture, if disclosed.
    """

    min_context: int
    max_context: int
    max_horizon: int
    quantile_levels: tuple[float, ...]
    point_statistic: str
    accepts_missing_values: bool
    parameter_count: int
    architecture: str | None = None


@dataclass(frozen=True)
class RuntimeSpec:
    """The runtime a revision was validated with.

    Attributes:
        framework: Deep-learning framework of the weights (``"torch"``).
        dtypes: Floating-point precisions the revision supports; the first is the default.
        devices: Device types the revision was validated on (``"cpu"``, ``"cuda"``, ``"mps"``).
    """

    framework: str
    dtypes: tuple[str, ...]
    devices: tuple[str, ...]


@dataclass(frozen=True)
class Manifest:
    """The validated content of a checkpoint's ``manifest.json``.

    Attributes:
        model_id: Model identifier, for example ``"tsfm-1"``.
        revision: Immutable identifier of this set of weights.
        implementation: Identifier of the network code that runs the weights.
        config_file: Name of the JSON file with the network configuration.
        weights_file: Name of the ``.safetensors`` file with the weights.
        files: Size and digest of every file of the checkpoint, by relative path.
        spec: Limits and outputs of the revision.
        runtime: Framework, precisions and devices of the revision.
        metadata: Free-form descriptive entries (licence, provenance); not interpreted.
    """

    model_id: str
    revision: str
    implementation: str
    config_file: str
    weights_file: str
    files: Mapping[str, FileRecord]
    spec: ModelSpec
    runtime: RuntimeSpec
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        """SHA-256 over the sorted ``path:sha256`` lines of ``files``.

        One identifier for the exact bytes of a checkpoint; record it with every result.
        """
        lines = "".join(f"{path}:{self.files[path].sha256}\n" for path in sorted(self.files))
        return hashlib.sha256(lines.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return the manifest as JSON-serialisable data (the inverse of :meth:`from_dict`)."""
        return {
            "manifest_version": MANIFEST_VERSION,
            "model_id": self.model_id,
            "revision": self.revision,
            "implementation": self.implementation,
            "config_file": self.config_file,
            "weights_file": self.weights_file,
            "files": {
                path: {"sha256": record.sha256, "size": record.size}
                for path, record in sorted(self.files.items())
            },
            "spec": {
                "min_context": self.spec.min_context,
                "max_context": self.spec.max_context,
                "max_horizon": self.spec.max_horizon,
                "quantile_levels": list(self.spec.quantile_levels),
                "point_statistic": self.spec.point_statistic,
                "accepts_missing_values": self.spec.accepts_missing_values,
                "parameter_count": self.spec.parameter_count,
                "architecture": self.spec.architecture,
            },
            "runtime": {
                "framework": self.runtime.framework,
                "dtypes": list(self.runtime.dtypes),
                "devices": list(self.runtime.devices),
            },
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Any, *, where: str = "manifest") -> Manifest:
        """Validate parsed JSON and return a manifest.

        Raises:
            CheckpointIntegrityError: If a field is missing, unknown or malformed.
        """
        data = _mapping(data, where, "manifest")
        version = data.get("manifest_version")
        if version != MANIFEST_VERSION:
            raise _fail(
                where,
                f"manifest_version is {version!r}; this version of predictai-tsfm reads "
                f"version {MANIFEST_VERSION}. Upgrade the package for a newer checkpoint.",
            )
        _keys(
            data,
            where,
            required={
                "manifest_version",
                "model_id",
                "revision",
                "implementation",
                "config_file",
                "weights_file",
                "files",
                "spec",
                "runtime",
            },
            optional={"metadata"},
        )
        files_raw = _mapping(data["files"], where, "files")
        files: dict[str, FileRecord] = {}
        for path, raw in files_raw.items():
            _relative_path(path, where, "files key")
            raw = _mapping(raw, where, f"files[{path!r}]")
            _keys(raw, where, {"sha256", "size"}, set())
            digest = raw["sha256"]
            if not isinstance(digest, str) or not _SHA256.match(digest):
                raise _fail(where, f"files[{path!r}].sha256 must be 64 lowercase hex digits.")
            files[path] = FileRecord(digest, _integer(raw["size"], where, "size", minimum=0))

        config_file = _relative_path(data["config_file"], where, "config_file")
        weights_file = _relative_path(data["weights_file"], where, "weights_file")
        for name in (config_file, weights_file):
            if name not in files:
                raise _fail(where, f"{name!r} is not listed in 'files'.")
        if not weights_file.endswith(".safetensors"):
            raise _fail(
                where,
                f"weights_file {weights_file!r} is not a .safetensors file. Pickle-based "
                "formats can execute code when read and are never loaded.",
            )

        spec_raw = _mapping(data["spec"], where, "spec")
        _keys(
            spec_raw,
            where,
            required={
                "min_context",
                "max_context",
                "max_horizon",
                "quantile_levels",
                "point_statistic",
                "accepts_missing_values",
                "parameter_count",
            },
            optional={"architecture"},
        )
        levels_raw = spec_raw["quantile_levels"]
        if (
            not isinstance(levels_raw, list)
            or not levels_raw
            or any(isinstance(v, bool) or not isinstance(v, int | float) for v in levels_raw)
        ):
            raise _fail(where, "spec.quantile_levels must be a non-empty list of numbers.")
        levels = tuple(float(v) for v in levels_raw)
        if any(not math.isfinite(v) or not 0.0 < v < 1.0 for v in levels) or any(
            b <= a for a, b in itertools.pairwise(levels)
        ):
            raise _fail(
                where, "spec.quantile_levels must be strictly increasing and inside (0, 1)."
            )
        if not isinstance(spec_raw["accepts_missing_values"], bool):
            raise _fail(where, "spec.accepts_missing_values must be true or false.")
        architecture = spec_raw.get("architecture")
        if architecture is not None:
            architecture = _string(architecture, where, "spec.architecture")
        spec = ModelSpec(
            min_context=_integer(spec_raw["min_context"], where, "spec.min_context", minimum=1),
            max_context=_integer(spec_raw["max_context"], where, "spec.max_context", minimum=1),
            max_horizon=_integer(spec_raw["max_horizon"], where, "spec.max_horizon", minimum=1),
            quantile_levels=levels,
            point_statistic=_string(spec_raw["point_statistic"], where, "spec.point_statistic"),
            accepts_missing_values=spec_raw["accepts_missing_values"],
            parameter_count=_integer(
                spec_raw["parameter_count"], where, "spec.parameter_count", minimum=1
            ),
            architecture=architecture,
        )
        if spec.min_context > spec.max_context:
            raise _fail(where, "spec.min_context exceeds spec.max_context.")

        runtime_raw = _mapping(data["runtime"], where, "runtime")
        _keys(runtime_raw, where, {"framework", "dtypes", "devices"}, set())
        runtime = RuntimeSpec(
            framework=_string(runtime_raw["framework"], where, "runtime.framework"),
            dtypes=_choices(runtime_raw["dtypes"], _KNOWN_DTYPES, where, "runtime.dtypes"),
            devices=_choices(runtime_raw["devices"], _KNOWN_DEVICES, where, "runtime.devices"),
        )
        return cls(
            model_id=_string(data["model_id"], where, "model_id"),
            revision=_string(data["revision"], where, "revision"),
            implementation=_string(data["implementation"], where, "implementation"),
            config_file=config_file,
            weights_file=weights_file,
            files=files,
            spec=spec,
            runtime=runtime,
            metadata=dict(_mapping(data.get("metadata", {}), where, "metadata")),
        )


def _choices(value: Any, allowed: tuple[str, ...], where: str, name: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(item not in allowed for item in value)
        or len(set(value)) != len(value)
    ):
        raise _fail(where, f"{name!r} must be a non-empty list drawn from {list(allowed)}.")
    return tuple(value)


@dataclass(frozen=True)
class ReleaseRecord:
    """What this version of the package knows about the released checkpoints.

    Attributes:
        model_id: Model identifier this package serves.
        display_name: Public name of the model.
        status: ``"pending"`` until a checkpoint revision has been released, then
            ``"released"``.
        default_revision: Revision recommended for new work, or ``None`` while pending.
        revisions: Trusted copies of the manifests of the released revisions, by revision.
    """

    model_id: str
    display_name: str
    status: str
    default_revision: str | None
    revisions: Mapping[str, Manifest]

    @classmethod
    def from_dict(cls, data: Any) -> ReleaseRecord:
        """Validate parsed JSON and return a release record."""
        where = "release record"
        data = _mapping(data, where, "record")
        _keys(
            data,
            where,
            {
                "record_version",
                "model_id",
                "display_name",
                "status",
                "default_revision",
                "revisions",
            },
            set(),
        )
        if data["record_version"] != 1:
            raise _fail(where, f"record_version is {data['record_version']!r}, expected 1.")
        status = data["status"]
        if status not in _STATUSES:
            raise _fail(where, f"status must be one of {list(_STATUSES)}, got {status!r}.")
        model_id = _string(data["model_id"], where, "model_id")
        revisions: dict[str, Manifest] = {}
        for revision, raw in _mapping(data["revisions"], where, "revisions").items():
            manifest = Manifest.from_dict(raw, where=f"release record revision {revision!r}")
            if manifest.revision != revision or manifest.model_id != model_id:
                raise _fail(where, f"revision {revision!r} does not match its manifest.")
            revisions[revision] = manifest
        default = data["default_revision"]
        if status == "pending" and (default is not None or revisions):
            raise _fail(where, "a pending record must not list revisions.")
        if status == "released" and default not in revisions:
            raise _fail(where, "default_revision must name one of the listed revisions.")
        return cls(
            model_id=model_id,
            display_name=_string(data["display_name"], where, "display_name"),
            status=status,
            default_revision=default,
            revisions=revisions,
        )


def release_record() -> ReleaseRecord:
    """Return the release record shipped with this version of the package."""
    text = resources.files("predictai_tsfm").joinpath("release.json").read_text(encoding="utf-8")
    return ReleaseRecord.from_dict(json.loads(text))
