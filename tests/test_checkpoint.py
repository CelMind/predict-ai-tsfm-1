"""Manifest validation, file verification and the failure modes of load_model.

These tests use a stub checkpoint (tests/doubles.py). They prove that the loader refuses
what it must refuse; they prove nothing about the TSFM-1 weights.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from doubles import (
    StubImplementation,
    manifest_of,
    read_manifest_dict,
    write_checkpoint,
    write_manifest,
)
from predictai_tsfm import (
    CheckpointIntegrityError,
    CheckpointNotFoundError,
    IncompatibleCheckpointError,
    InputValidationError,
    TSFMWarning,
    UnsupportedConfigurationError,
    load_model,
    release_record,
)
from predictai_tsfm._implementations import available_implementations, get_implementation
from predictai_tsfm.checkpoint import CHECKPOINT_ENV_VAR, file_record
from predictai_tsfm.manifest import Manifest, ReleaseRecord

# ---------------------------------------------------------------- the shipped release record


def test_shipped_release_record_is_consistent_with_the_package() -> None:
    """Whatever the record claims must be loadable by this version of the package."""
    record = release_record()
    assert record.model_id == "tsfm-1"
    assert record.display_name == "Predict.ai TSFM-1"
    if record.status == "pending":
        assert record.revisions == {}
        assert record.default_revision is None
    for manifest in record.revisions.values():
        assert manifest.implementation in available_implementations()
        get_implementation(manifest.implementation)


def test_release_record_rejects_inconsistent_states(checkpoint: Path) -> None:
    manifest = read_manifest_dict(checkpoint)
    base = {"record_version": 1, "model_id": "tsfm-1", "display_name": "Predict.ai TSFM-1"}
    with pytest.raises(CheckpointIntegrityError, match=r"pending record must not list"):
        ReleaseRecord.from_dict(
            {
                **base,
                "status": "pending",
                "default_revision": None,
                "revisions": {"test-r1": manifest},
            }
        )
    with pytest.raises(CheckpointIntegrityError, match=r"default_revision must name"):
        ReleaseRecord.from_dict(
            {
                **base,
                "status": "released",
                "default_revision": "other",
                "revisions": {"test-r1": manifest},
            }
        )
    with pytest.raises(CheckpointIntegrityError, match=r"does not match its manifest"):
        ReleaseRecord.from_dict(
            {**base, "status": "released", "default_revision": "x", "revisions": {"x": manifest}}
        )


# ---------------------------------------------------------------- manifest schema


def test_manifest_round_trip_and_digest(checkpoint: Path) -> None:
    manifest = manifest_of(checkpoint)
    assert Manifest.from_dict(manifest.to_dict()).to_dict() == manifest.to_dict()
    assert manifest.spec.quantile_levels == (0.1, 0.5, 0.9)
    assert manifest.files["model.safetensors"] == file_record(checkpoint / "model.safetensors")
    other = manifest_of(write_checkpoint(checkpoint.parent / "other", multiplier=3.0))
    assert len(manifest.digest) == 64
    assert manifest.digest != other.digest  # different weights, different identity


def _set(path: tuple[str, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def change(manifest: dict[str, Any]) -> None:
        target = manifest
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


def _delete(path: tuple[str, ...]) -> Callable[[dict[str, Any]], None]:
    def change(manifest: dict[str, Any]) -> None:
        target = manifest
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return change


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_set(("manifest_version",), 2), "manifest_version is 2"),
        (_delete(("revision",)), r"missing field\(s\) \['revision'\]"),
        (_set(("surprise",), 1), r"unknown field\(s\) \['surprise'\]"),
        (_set(("revision",), ""), "'revision' must be a non-empty string"),
        (_set(("files", "model.safetensors", "sha256"), "ABC"), "64 lowercase hex digits"),
        (_set(("files", "model.safetensors", "size"), -1), "integer >= 0"),
        (_set(("files", "../escape.json"), {"sha256": "0" * 64, "size": 1}), "plain relative path"),
        (_set(("config_file",), "/etc/passwd"), "plain relative path"),
        (_set(("config_file",), "absent.json"), "not listed in 'files'"),
        (_set(("weights_file",), "config.json"), r"not a \.safetensors file"),
        (_set(("spec", "quantile_levels"), [0.5, 0.1]), "strictly increasing"),
        (_set(("spec", "quantile_levels"), []), "non-empty list of numbers"),
        (_set(("spec", "max_context"), 0), "integer >= 1"),
        (_set(("spec", "min_context"), 500), "min_context exceeds"),
        (_set(("spec", "accepts_missing_values"), "yes"), "true or false"),
        (_delete(("spec", "parameter_count")), "missing field"),
        (_set(("runtime", "dtypes"), ["float128"]), "drawn from"),
        (_set(("runtime", "devices"), []), "drawn from"),
    ],
)
def test_malformed_manifest_is_rejected(
    checkpoint: Path, change: Callable[[dict[str, Any]], None], match: str
) -> None:
    manifest = read_manifest_dict(checkpoint)
    change(manifest)
    with pytest.raises(CheckpointIntegrityError, match=match):
        Manifest.from_dict(manifest)


def test_manifest_that_is_not_json_is_rejected(checkpoint: Path, stub: StubImplementation) -> None:
    (checkpoint / "manifest.json").write_text("{not json")
    with pytest.raises(CheckpointIntegrityError, match=r"cannot be read as JSON"):
        load_model(checkpoint=checkpoint, allow_unpinned=True)


# ---------------------------------------------------------------- locating a checkpoint


def test_without_a_checkpoint_the_error_states_the_release_status() -> None:
    with pytest.raises(CheckpointNotFoundError) as error:
        load_model()
    message = str(error.value)
    assert CHECKPOINT_ENV_VAR in message
    if release_record().status == "pending":
        assert "have not been released yet" in message


def test_environment_variable_is_used_when_no_path_is_passed(
    checkpoint: Path, stub: StubImplementation, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CHECKPOINT_ENV_VAR, str(checkpoint))
    with pytest.warns(TSFMWarning, match=r"not pinned"):
        model = load_model(allow_unpinned=True)
    assert model.revision == "test-r1"


def test_path_that_is_not_a_checkpoint_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(CheckpointNotFoundError, match=r"is not a directory"):
        load_model(checkpoint=tmp_path / "absent")
    with pytest.raises(CheckpointNotFoundError, match=r"does not contain manifest\.json"):
        load_model(checkpoint=tmp_path)


def test_unknown_model_id_is_rejected(checkpoint: Path) -> None:
    with pytest.raises(InputValidationError, match=r"Unknown model_id 'tsfm-2'"):
        load_model("tsfm-2", checkpoint=checkpoint)


# ---------------------------------------------------------------- pinning and integrity


def test_unpinned_revision_is_refused_unless_explicitly_allowed(
    checkpoint: Path, stub: StubImplementation
) -> None:
    with pytest.raises(IncompatibleCheckpointError, match=r"not listed in the release record"):
        load_model(checkpoint=checkpoint)
    assert stub.calls == []
    with pytest.warns(TSFMWarning, match=r"verified against its own manifest only"):
        load_model(checkpoint=checkpoint, allow_unpinned=True)


def test_pinned_revision_loads_without_a_warning(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    pin(checkpoint)
    model = load_model(checkpoint=checkpoint)
    assert model.name == "tsfm-1@test-r1"
    assert model.checkpoint_digest == manifest_of(checkpoint).digest


def test_manifest_that_differs_from_the_pinned_one_is_refused(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    pin(checkpoint)
    tampered = read_manifest_dict(checkpoint)
    tampered["spec"]["max_horizon"] = 9999
    write_manifest(checkpoint, tampered)
    with pytest.raises(CheckpointIntegrityError, match=r"differs from the one pinned"):
        load_model(checkpoint=checkpoint)


def test_replaced_weights_with_a_rewritten_manifest_are_refused_when_pinned(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    """An attacker who rewrites both the weights and the manifest is caught by the pin."""
    pin(checkpoint)
    write_checkpoint(checkpoint, multiplier=5.0)  # same revision, new weights and digests
    with pytest.raises(CheckpointIntegrityError, match=r"differs from the one pinned"):
        load_model(checkpoint=checkpoint)


def test_corrupt_weights_are_refused(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    pin(checkpoint)
    weights = checkpoint / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 0xFF  # same size, one flipped byte
    weights.write_bytes(bytes(data))
    with pytest.raises(CheckpointIntegrityError, match=r"does not match its recorded SHA-256"):
        load_model(checkpoint=checkpoint)


def test_truncated_weights_are_refused(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    pin(checkpoint)
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-8])
    with pytest.raises(CheckpointIntegrityError, match=r"truncated or modified"):
        load_model(checkpoint=checkpoint)


def test_missing_file_is_reported(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    pin(checkpoint)
    (checkpoint / "config.json").unlink()
    with pytest.raises(CheckpointNotFoundError, match=r"'config.json' is missing"):
        load_model(checkpoint=checkpoint)


def test_unpinned_checkpoint_is_still_verified_against_its_own_manifest(
    checkpoint: Path, stub: StubImplementation
) -> None:
    weights = checkpoint / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 0xFF
    weights.write_bytes(bytes(data))
    with (
        pytest.raises(CheckpointIntegrityError, match=r"does not match its recorded SHA-256"),
        pytest.warns(TSFMWarning, match=r"not pinned"),
    ):
        load_model(checkpoint=checkpoint, allow_unpinned=True)


def test_pickle_weights_are_never_loaded(checkpoint: Path, stub: StubImplementation) -> None:
    pickled = checkpoint / "model.pt"
    pickled.write_bytes(pickle.dumps({"multiplier": [2.0]}))
    manifest = read_manifest_dict(checkpoint)
    record = file_record(pickled)
    manifest["files"]["model.pt"] = {"sha256": record.sha256, "size": record.size}
    manifest["weights_file"] = "model.pt"
    write_manifest(checkpoint, manifest)
    with pytest.raises(CheckpointIntegrityError, match=r"Pickle-based formats"):
        load_model(checkpoint=checkpoint, allow_unpinned=True)


def test_file_that_is_not_safetensors_is_refused(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(b"not a safetensors file")
    manifest = read_manifest_dict(checkpoint)
    record = file_record(weights)
    manifest["files"]["model.safetensors"] = {"sha256": record.sha256, "size": record.size}
    write_manifest(checkpoint, manifest)
    pin(checkpoint)
    with pytest.raises(CheckpointIntegrityError, match=r"cannot be read as a safetensors file"):
        load_model(checkpoint=checkpoint)


# ---------------------------------------------------------------- compatibility


def test_checkpoint_for_an_unknown_implementation_is_refused(
    checkpoint: Path, pin: Callable[[Path], None]
) -> None:
    """Without the stub registered this is exactly what a real checkpoint meets today."""
    pin(checkpoint)
    with pytest.raises(IncompatibleCheckpointError, match=r"needs the implementation 'stub.v1'"):
        load_model(checkpoint=checkpoint)


def test_checkpoint_for_another_model_or_revision_is_refused(
    tmp_path: Path, stub: StubImplementation
) -> None:
    directory = write_checkpoint(tmp_path / "ckpt")
    with pytest.raises(IncompatibleCheckpointError, match=r"revision='r2' was requested"):
        load_model(checkpoint=directory, revision="r2", allow_unpinned=True)
    manifest = read_manifest_dict(directory)
    manifest["model_id"] = "other-model"
    write_manifest(directory, manifest)
    with pytest.raises(IncompatibleCheckpointError, match=r"is for model 'other-model'"):
        load_model(checkpoint=directory, allow_unpinned=True)


def test_weights_that_do_not_match_the_network_are_refused(
    tmp_path: Path, stub: StubImplementation
) -> None:
    extra = write_checkpoint(tmp_path / "extra", extra_tensors={"stray": torch.zeros(2)})
    with (
        pytest.raises(IncompatibleCheckpointError, match=r"do not match the network"),
        pytest.warns(TSFMWarning),
    ):
        load_model(checkpoint=extra, allow_unpinned=True)

    wrong_shape = write_checkpoint(tmp_path / "shape", offsets=(0.0, 1.0))
    with (
        pytest.raises(IncompatibleCheckpointError, match=r"do not match the network"),
        pytest.warns(TSFMWarning),
    ):
        load_model(checkpoint=wrong_shape, allow_unpinned=True)


def test_parameter_count_is_checked_against_the_network(
    tmp_path: Path, stub: StubImplementation
) -> None:
    directory = write_checkpoint(tmp_path / "ckpt", spec={"parameter_count": 123})
    with (
        pytest.raises(IncompatibleCheckpointError, match=r"has 4 parameters.*records 123"),
        pytest.warns(TSFMWarning),
    ):
        load_model(checkpoint=directory, allow_unpinned=True)


def test_other_frameworks_are_refused(tmp_path: Path, stub: StubImplementation) -> None:
    directory = write_checkpoint(tmp_path / "ckpt", runtime={"framework": "jax"})
    with (
        pytest.raises(IncompatibleCheckpointError, match=r"framework 'jax'"),
        pytest.warns(TSFMWarning),
    ):
        load_model(checkpoint=directory, allow_unpinned=True)


# ---------------------------------------------------------------- device and precision


def test_unsupported_dtype_is_refused(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    pin(checkpoint)
    with pytest.raises(UnsupportedConfigurationError, match=r"dtype='float16' is not supported"):
        load_model(checkpoint=checkpoint, dtype="float16")
    assert load_model(checkpoint=checkpoint).dtype == "float32"  # the checkpoint's default
    assert load_model(checkpoint=checkpoint, dtype="float64").dtype == "float64"


@pytest.mark.parametrize("device", ["gpu", "auto", "cuda:x", "", "CPU"])
def test_malformed_device_is_refused(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None], device: str
) -> None:
    pin(checkpoint)
    with pytest.raises(UnsupportedConfigurationError, match=r"device must be"):
        load_model(checkpoint=checkpoint, device=device)


def test_unavailable_accelerator_raises_instead_of_falling_back(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    pin(checkpoint)
    if not torch.cuda.is_available():
        with pytest.raises(UnsupportedConfigurationError, match=r"CUDA is not available"):
            load_model(checkpoint=checkpoint, device="cuda")
    if not torch.backends.mps.is_available():
        with pytest.raises(UnsupportedConfigurationError, match=r"Metal backend is not available"):
            load_model(checkpoint=checkpoint, device="mps")


@pytest.mark.accelerator
def test_device_that_was_not_validated_for_the_revision_warns(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else None
    )
    if device is None:
        pytest.skip("no CUDA or MPS device on this machine")
    pin(checkpoint)  # the stub manifest lists only "cpu" as validated
    with pytest.warns(TSFMWarning, match=r"not covered by the release checks"):
        model = load_model(checkpoint=checkpoint, device=device)
    assert model.device.startswith(device)


def test_config_must_be_a_json_object(checkpoint: Path, stub: StubImplementation) -> None:
    config = checkpoint / "config.json"
    config.write_text(json.dumps([1, 2, 3]))
    manifest = read_manifest_dict(checkpoint)
    record = file_record(config)
    manifest["files"]["config.json"] = {"sha256": record.sha256, "size": record.size}
    write_manifest(checkpoint, manifest)
    with (
        pytest.raises(CheckpointIntegrityError, match=r"must hold a JSON object"),
        pytest.warns(TSFMWarning),
    ):
        load_model(checkpoint=checkpoint, allow_unpinned=True)
