from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from doubles import STUB_IMPLEMENTATION, StubImplementation, read_manifest_dict, write_checkpoint
from predictai_tsfm import _implementations
from predictai_tsfm.checkpoint import CHECKPOINT_ENV_VAR
from predictai_tsfm.manifest import ReleaseRecord

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_ambient_checkpoint(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Offline tests must not pick up a real checkpoint from the developer's environment."""
    if "release" not in request.keywords:
        monkeypatch.delenv(CHECKPOINT_ENV_VAR, raising=False)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> StubImplementation:
    """Register the stub implementation for the duration of one test."""
    implementation = StubImplementation()
    monkeypatch.setitem(_implementations._IMPLEMENTATIONS, STUB_IMPLEMENTATION, implementation)
    return implementation


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """A complete stub checkpoint directory."""
    return write_checkpoint(tmp_path / "checkpoint")


@pytest.fixture
def pin(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], None]:
    """Make the package's release record pin the manifest of a stub checkpoint."""

    def _pin(directory: Path) -> None:
        manifest = read_manifest_dict(directory)
        record = ReleaseRecord.from_dict(
            {
                "record_version": 1,
                "model_id": "tsfm-1",
                "display_name": "Predict.ai TSFM-1",
                "status": "released",
                "default_revision": manifest["revision"],
                "revisions": {manifest["revision"]: manifest},
            }
        )
        for module in ("predictai_tsfm.model", "predictai_tsfm.checkpoint"):
            monkeypatch.setattr(f"{module}.release_record", lambda: record)

    return _pin


@pytest.fixture
def hourly() -> pd.Series:
    """Ten days of synthetic hourly data with a daily cycle (deterministic)."""
    rng = np.random.default_rng(7)
    t = np.arange(240)
    values = 50 + 0.05 * t + 8 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.0, t.size)
    return pd.Series(values, index=pd.date_range("2025-03-01", periods=t.size, freq="h"))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip release tests with an explicit reason when no release checkpoint is configured."""
    if os.environ.get(CHECKPOINT_ENV_VAR):
        return
    skip = pytest.mark.skip(
        reason=f"needs the TSFM-1 release checkpoint: set {CHECKPOINT_ENV_VAR} to its "
        "directory. A skipped release test is not a passed release test."
    )
    for item in items:
        if "release" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def run_cli(capsys: pytest.CaptureFixture[str]) -> Callable[..., tuple[int, str, str]]:
    """Run the command line in-process and return (exit code, stdout, stderr)."""
    from predictai_tsfm.cli import main

    def _run(*argv: Any) -> tuple[int, str, str]:
        try:
            code = main([str(a) for a in argv])
        except SystemExit as exit_:
            code = int(exit_.code or 0)
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return _run
