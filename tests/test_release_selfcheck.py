"""Offline self-check of the release test suite and the pinned release record."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import predictai_tsfm as tsfm
import test_release
from doubles import StubImplementation, write_checkpoint


@pytest.fixture
def model(tmp_path: Path, stub: StubImplementation, pin: Callable[[Path], None]) -> tsfm.TSFMModel:
    directory = write_checkpoint(
        tmp_path / "checkpoint",
        spec={"min_context": 8, "max_context": 512, "max_horizon": 32},
    )
    pin(directory)
    return tsfm.load_model(checkpoint=directory)


def test_structural_release_checks_execute(model: tsfm.TSFMModel) -> None:
    histories = test_release.make_histories(model)
    assert [len(h) for h in histories] == [8, 260, 512]
    test_release.test_forecast_has_the_documented_structure(model, histories)
    test_release.test_limits_of_the_manifest_hold(model)
    test_release.test_forecasts_are_repeatable(model, histories)
    test_release.test_series_are_forecast_independently_of_batch_and_order(model, histories)
    test_release.test_missing_values_follow_the_manifest(model, histories)


def test_parity_check_detects_missing_and_mismatched_fixtures(
    model: tsfm.TSFMModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parity = tmp_path / "parity"
    parity.mkdir()
    monkeypatch.setattr(test_release, "PARITY_DIR", parity)
    with pytest.raises(AssertionError, match="no parity fixtures"):
        test_release.test_numerical_parity_with_the_approved_implementation(model)

    history = np.arange(1.0, 21.0)
    forecast = model.forecast(history, 4)
    fixture = {
        "checkpoint_digest": model.checkpoint_digest,
        "rtol": 1e-6,
        "atol": 1e-6,
        "cases": [
            {
                "history": history.tolist(),
                "horizon": 4,
                "quantile_levels": list(forecast.quantile_levels),
                "expected_point": forecast.point[0].tolist(),
                "expected_quantiles": forecast.quantiles[0].tolist(),
            }
        ],
    }
    (parity / "case.json").write_text(json.dumps(fixture))
    test_release.test_numerical_parity_with_the_approved_implementation(model)

    fixture["cases"][0]["expected_point"][0] += 0.5
    (parity / "case.json").write_text(json.dumps(fixture))
    with pytest.raises(AssertionError, match="point"):
        test_release.test_numerical_parity_with_the_approved_implementation(model)

    fixture["checkpoint_digest"] = "0" * 64
    (parity / "case.json").write_text(json.dumps(fixture))
    with pytest.raises(AssertionError, match="matches checkpoint digest"):
        test_release.test_numerical_parity_with_the_approved_implementation(model)


def test_all_five_frozen_revisions_are_pinned_and_have_parity_fixtures() -> None:
    record = tsfm.release_record()
    expected = {
        "tsfm-1-4m-v1",
        "tsfm-1-10m-v1",
        "tsfm-1-28m-v1",
        "tsfm-1-120m-v1",
        "tsfm-1-224m-v1",
    }
    assert record.status == "released"
    assert record.default_revision == "tsfm-1-224m-v1"
    assert set(record.revisions) == expected
    digests = {
        json.loads(p.read_text(encoding="utf-8"))["checkpoint_digest"]
        for p in test_release.PARITY_DIR.glob("*.json")
    }
    for rev in expected:
        assert record.revisions[rev].digest in digests, f"missing parity fixture for {rev}"
