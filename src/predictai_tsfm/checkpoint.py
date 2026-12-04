"""Locating a checkpoint directory and verifying its files.

This module does not import a deep-learning framework and never touches the network. A
checkpoint is used only if every file listed in its manifest is present with the recorded
size and SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from predictai_tsfm.errors import CheckpointIntegrityError, CheckpointNotFoundError
from predictai_tsfm.manifest import MANIFEST_FILENAME, FileRecord, Manifest, release_record

__all__ = [
    "CHECKPOINT_ENV_VAR",
    "file_record",
    "read_manifest",
    "resolve_checkpoint_dir",
    "verify_files",
]

#: Environment variable read when no checkpoint path is passed explicitly.
CHECKPOINT_ENV_VAR = "PREDICTAI_TSFM_CHECKPOINT"

_CHUNK = 1024 * 1024


def resolve_checkpoint_dir(checkpoint: str | os.PathLike[str] | None) -> Path:
    """Return the checkpoint directory to load.

    Resolution order: the ``checkpoint`` argument, then the environment variable
    ``PREDICTAI_TSFM_CHECKPOINT``. Nothing is downloaded.

    Raises:
        CheckpointNotFoundError: If neither is set, or the path is not a directory that
            contains a ``manifest.json``.
    """
    source = "checkpoint argument"
    location: str | os.PathLike[str] | None = checkpoint
    if location is None:
        location = os.environ.get(CHECKPOINT_ENV_VAR) or None
        source = f"environment variable {CHECKPOINT_ENV_VAR}"
    if location is None:
        record = release_record()
        if record.status == "pending":
            state = (
                f"{record.display_name} weights have not been released yet, so there is "
                "nothing to download."
            )
        else:
            state = (
                f"This version of predictai-tsfm does not download {record.display_name} weights."
            )
        raise CheckpointNotFoundError(
            f"No checkpoint was given. {state} Once you have a checkpoint directory, pass "
            f"checkpoint='<directory>' or set {CHECKPOINT_ENV_VAR}. See docs/USAGE.md."
        )
    directory = Path(location).expanduser()
    if not directory.is_dir():
        raise CheckpointNotFoundError(
            f"The {source} points to {str(directory)!r}, which is not a directory."
        )
    if not (directory / MANIFEST_FILENAME).is_file():
        raise CheckpointNotFoundError(
            f"{str(directory)!r} does not contain {MANIFEST_FILENAME}; it is not a "
            "checkpoint directory (see docs/USAGE.md for the expected layout)."
        )
    return directory


def read_manifest(directory: Path) -> Manifest:
    """Read and validate ``manifest.json`` of a checkpoint directory.

    Raises:
        CheckpointIntegrityError: If the manifest is not valid JSON or breaks the schema.
    """
    path = directory / MANIFEST_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointIntegrityError(f"{path} cannot be read as JSON: {exc}") from exc
    return Manifest.from_dict(data, where=str(path))


def file_record(path: Path) -> FileRecord:
    """Compute the size and SHA-256 digest of a file."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return FileRecord(digest.hexdigest(), size)


def verify_files(directory: Path, manifest: Manifest) -> None:
    """Check every file of the manifest against its recorded size and digest.

    Raises:
        CheckpointNotFoundError: If a listed file is missing.
        CheckpointIntegrityError: If a size or digest differs (truncated download, modified
            or corrupt file).
    """
    for name, expected in manifest.files.items():
        path = directory / name
        if not path.is_file():
            raise CheckpointNotFoundError(
                f"Checkpoint file {name!r} is missing from {str(directory)!r}. The "
                "checkpoint is incomplete; obtain it again."
            )
        size = path.stat().st_size
        if size != expected.size:
            raise CheckpointIntegrityError(
                f"Checkpoint file {name!r} has {size} bytes, expected {expected.size}. The "
                "file is truncated or modified; obtain the checkpoint again."
            )
        actual = file_record(path)
        if actual.sha256 != expected.sha256:
            raise CheckpointIntegrityError(
                f"Checkpoint file {name!r} does not match its recorded SHA-256 digest "
                f"(expected {expected.sha256}, found {actual.sha256}). The file is corrupt "
                "or modified and was not loaded."
            )
