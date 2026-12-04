"""Release checks against any frozen TSFM-1 checkpoint.

PREDICTAI_TSFM_CHECKPOINT=/path/to/tsfm-1-224m-v1 python -m pytest -m release
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import predictai_tsfm as tsfm

pytestmark = pytest.mark.release

REPO = Path(__file__).resolve().parents[1]
PARITY_DIR = Path(__file__).resolve().parent / "release" / "parity"
BATCH_RTOL = 1e-4
BATCH_ATOL = 1e-4


@pytest.fixture(scope="module")
def model() -> tsfm.TSFMModel:
    allow_unpinned = os.environ.get("PREDICTAI_TSFM_ALLOW_UNPINNED") == "1"
    device = os.environ.get("PREDICTAI_TSFM_DEVICE", "cpu")
    with warnings.catch_warnings():
        if allow_unpinned:
            warnings.simplefilter("ignore", tsfm.TSFMWarning)
        return tsfm.load_model("tsfm-1", device=device, allow_unpinned=allow_unpinned)


def make_histories(model: tsfm.TSFMModel) -> list[np.ndarray]:
    limits = model.capabilities
    assert limits.max_context is not None
    rng = np.random.default_rng(11)
    longest = min(limits.max_context, 512)
    lengths = sorted(
        {max(limits.min_context, 8), (max(limits.min_context, 8) + longest) // 2, longest}
    )
    series = []
    for i, n in enumerate(lengths):
        t = np.arange(n)
        seasonal = 10 * np.sin(2 * np.pi * t / 24)
        series.append(100.0 * (i + 1) + seasonal + rng.normal(0, 1, n).cumsum())
    return series


@pytest.fixture(scope="module")
def histories(model: tsfm.TSFMModel) -> list[np.ndarray]:
    return make_histories(model)


def test_checkpoint_is_pinned_in_release_record(model: tsfm.TSFMModel) -> None:
    record = tsfm.release_record()
    if os.environ.get("PREDICTAI_TSFM_ALLOW_UNPINNED") == "1":
        pytest.skip("unpinned release candidate")
    assert record.status == "released"
    assert model.revision in record.revisions
    assert model.checkpoint_digest == record.revisions[model.revision].digest


def test_forecast_has_the_documented_structure(
    model: tsfm.TSFMModel, histories: list[np.ndarray]
) -> None:
    limits = model.capabilities
    assert limits.max_horizon is not None
    horizon = min(limits.max_horizon, 24)
    forecast = model.forecast(histories, horizon)
    levels = limits.default_quantile_levels
    assert forecast.model == f"tsfm-1@{model.revision}"
    assert forecast.ids == tuple(range(len(histories)))
    assert forecast.point.shape == (len(histories), horizon)
    assert forecast.quantiles.shape == (len(histories), horizon, len(levels))
    assert forecast.quantile_levels == levels
    assert forecast.point_statistic == limits.point_statistic
    assert np.isfinite(forecast.point).all()
    assert np.isfinite(forecast.quantiles).all()
    assert (np.diff(forecast.quantiles, axis=-1) >= -1e-6).all()


def test_multivariate_panel_and_covariates(model: tsfm.TSFMModel) -> None:
    rng = np.random.default_rng(3)
    L, H = 128, 16
    t = np.arange(L + H)
    future_cov = np.stack([np.sin(2 * np.pi * t / 24.0), (t % 7 == 0).astype(float)], axis=0)
    past_cov = rng.normal(0, 1, (1, L))
    targets = np.stack(
        [
            50.0 + 3.0 * future_cov[0, :L] + rng.normal(0, 0.5, L),
            20.0 + 1.5 * future_cov[0, :L] + rng.normal(0, 0.5, L),
        ],
        axis=0,
    )
    targets[0, 20] = np.nan
    fc = model.forecast_panel(
        targets,
        H,
        past_covariates=past_cov,
        future_covariates=future_cov,
        freq="h",
        ids=["a", "b"],
    )
    assert fc.ids == ("a", "b")
    assert fc.point.shape == (2, H)
    assert np.isfinite(fc.quantiles).all()
    assert (np.diff(fc.quantiles, axis=-1) >= -1e-6).all()


def test_limits_of_the_manifest_hold(model: tsfm.TSFMModel) -> None:
    limits = model.capabilities
    assert limits.max_context is not None
    assert limits.max_horizon is not None
    sample = np.random.default_rng(0).normal(size=min(limits.max_context, 256)).cumsum()
    with pytest.raises(tsfm.HorizonError):
        model.forecast(sample, limits.max_horizon + 1)
    with pytest.raises(tsfm.ContextLengthError):
        model.forecast(np.zeros(limits.max_context + 1), 1)
    shortest = sample[: limits.min_context]
    assert np.isfinite(model.forecast(shortest, 1).point).all()
    if limits.min_context > 1:
        with pytest.raises(tsfm.ContextLengthError):
            model.forecast(shortest[:-1], 1)


def test_forecasts_are_repeatable(model: tsfm.TSFMModel, histories: list[np.ndarray]) -> None:
    first = model.forecast(histories, 8)
    second = model.forecast(histories, 8)
    np.testing.assert_array_equal(first.quantiles, second.quantiles)


def test_series_are_forecast_independently_of_batch_and_order(
    model: tsfm.TSFMModel, histories: list[np.ndarray]
) -> None:
    together = model.forecast(histories, 8, batch_size=len(histories))
    one_by_one = model.forecast(histories, 8, batch_size=1)
    np.testing.assert_allclose(
        one_by_one.quantiles, together.quantiles, rtol=BATCH_RTOL, atol=BATCH_ATOL
    )
    reversed_ = model.forecast(histories[::-1], 8, batch_size=len(histories))
    np.testing.assert_allclose(
        reversed_.quantiles[::-1], together.quantiles, rtol=BATCH_RTOL, atol=BATCH_ATOL
    )


def test_missing_values_follow_the_manifest(
    model: tsfm.TSFMModel, histories: list[np.ndarray]
) -> None:
    gapped = histories[-1].copy()
    gapped[len(gapped) // 2] = np.nan
    if model.capabilities.accepts_missing_values:
        assert np.isfinite(model.forecast(gapped, 4).quantiles).all()
    else:
        with pytest.raises(tsfm.MissingValuesError):
            model.forecast(gapped, 4)


def test_numerical_parity_with_the_approved_implementation(model: tsfm.TSFMModel) -> None:
    fixtures = sorted(PARITY_DIR.glob("*.json"))
    assert fixtures, f"no parity fixtures in {PARITY_DIR}"
    matching = [
        p
        for p in fixtures
        if json.loads(p.read_text(encoding="utf-8")).get("checkpoint_digest")
        == model.checkpoint_digest
    ]
    assert matching, (
        f"no parity fixture in {PARITY_DIR} matches checkpoint digest {model.checkpoint_digest}"
    )
    for path in matching:
        fixture = json.loads(path.read_text(encoding="utf-8"))
        for case in fixture["cases"]:
            history = np.array(
                [np.nan if value is None else value for value in case["history"]], dtype=float
            )
            forecast = model.forecast(
                history, case["horizon"], quantile_levels=case["quantile_levels"]
            )
            np.testing.assert_allclose(
                forecast.point[0],
                case["expected_point"],
                rtol=fixture["rtol"],
                atol=fixture["atol"],
                err_msg=f"{path.name}: point",
            )
            np.testing.assert_allclose(
                forecast.quantiles[0],
                case["expected_quantiles"],
                rtol=fixture["rtol"],
                atol=fixture["atol"],
                err_msg=f"{path.name}: quantiles",
            )


def test_documented_quickstart_runs() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO / "examples" / "quickstart.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "forecaster: tsfm-1@" in result.stdout
    assert "point: (1, 24)" in result.stdout


def test_csv_command_runs_on_the_sample(tmp_path: Path) -> None:
    output = tmp_path / "forecast.csv"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "predictai_tsfm",
            "forecast",
            "--input",
            str(REPO / "examples" / "data" / "hourly_synthetic.csv"),
            "--output",
            str(output),
            "--horizon",
            "24",
            "--context-length",
            "max",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "forecaster: tsfm-1@" in result.stdout
    assert len(output.read_text().splitlines()) == 25
