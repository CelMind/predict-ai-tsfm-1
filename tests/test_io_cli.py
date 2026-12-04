"""CSV reading and the command-line interface, including its exit codes."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import predictai_tsfm as tsfm
from doubles import StubImplementation
from predictai_tsfm.cli import EXIT_INPUT, EXIT_MODEL, EXIT_OK, EXIT_USAGE

Run = Callable[..., tuple[int, str, str]]


@pytest.fixture
def stores_csv(tmp_path: Path) -> Path:
    """Two daily series with text identifiers, interleaved, plus an unused column."""
    days = pd.date_range("2025-01-01", periods=28, freq="D")
    rows = []
    for i, day in enumerate(days):
        rows.append(
            {"date": day.date().isoformat(), "store": "007", "units": 10.0 + i % 7, "promo": 0}
        )
        rows.append(
            {
                "date": day.date().isoformat(),
                "store": "north",
                "units": 100.0 + 2 * (i % 7),
                "promo": 1,
            }
        )
    path = tmp_path / "stores.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- read_csv


def test_read_csv_keeps_identifiers_as_text_and_file_order(stores_csv: Path) -> None:
    series = tsfm.read_csv(stores_csv, timestamp_col="date", target_col="units", id_col="store")
    assert series.ids == ("007", "north")  # not 7, and not sorted
    assert series.get("007").freq == "D"
    assert series.get("north").values[:3].tolist() == [100.0, 102.0, 104.0]


def test_read_csv_errors_are_input_errors(tmp_path: Path, stores_csv: Path) -> None:
    with pytest.raises(tsfm.InputValidationError, match=r"does not exist"):
        tsfm.read_csv(tmp_path / "absent.csv")
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(tsfm.InputValidationError, match=r"is empty"):
        tsfm.read_csv(empty)
    with pytest.raises(tsfm.InputValidationError, match=r"\['timestamp', 'target'\] not found"):
        tsfm.read_csv(stores_csv)
    header_only = tmp_path / "header.csv"
    header_only.write_text("timestamp,target\n")
    with pytest.raises(tsfm.InputValidationError, match=r"no rows"):
        tsfm.read_csv(header_only)


def test_read_csv_without_timestamps(tmp_path: Path) -> None:
    path = tmp_path / "plain.csv"
    path.write_text("target\n1.5\n\n2.5\n")  # pandas skips the blank line
    series = tsfm.read_csv(path, timestamp_col=None)
    assert series[0].values.tolist() == [1.5, 2.5]
    assert series[0].timestamps is None


# ---------------------------------------------------------------- forecast command


def test_forecast_command_writes_one_row_per_series_and_step(
    stores_csv: Path, tmp_path: Path, run_cli: Run
) -> None:
    output = tmp_path / "out" / "forecast.csv"
    code, out, err = run_cli(
        "forecast",
        "--input",
        stores_csv,
        "--output",
        output,
        "--horizon",
        7,
        "--timestamp-col",
        "date",
        "--target-col",
        "units",
        "--id-col",
        "store",
        "--model",
        "seasonal-naive",
        "--quantiles",
        "0.1,0.5,0.9",
    )
    assert code == EXIT_OK, err
    assert "Wrote 14 rows (2 series x 7 steps)" in out
    assert "forecaster: seasonal-naive" in out
    assert "columns not read: promo" in err

    frame = pd.read_csv(output, dtype={"store": "string"})
    assert list(frame.columns) == ["store", "step", "date", "point", "q0.1", "q0.5", "q0.9"]
    assert frame["store"].tolist() == ["007"] * 7 + ["north"] * 7
    assert frame["date"].iloc[0] == "2025-01-29"
    # the data repeat every 7 days exactly, so the seasonal-naive forecast is exact
    np.testing.assert_array_equal(frame["point"].iloc[:7], 10.0 + np.arange(7))
    np.testing.assert_array_equal(frame["q0.1"], frame["q0.9"])


def test_forecast_command_for_a_single_series_has_no_id_column(
    tmp_path: Path, run_cli: Run
) -> None:
    source = tmp_path / "one.csv"
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=48, freq="h").astype(str),
            "target": np.tile(np.arange(24.0), 2),
        }
    ).to_csv(source, index=False)
    output = tmp_path / "forecast.csv"
    code, _, err = run_cli(
        "forecast",
        "--input",
        source,
        "--output",
        output,
        "--horizon",
        3,
        "--model",
        "naive",
        "--quiet",
    )
    assert code == EXIT_OK, err
    frame = pd.read_csv(output)
    assert list(frame.columns)[:3] == ["step", "timestamp", "point"]
    assert frame["point"].tolist() == [23.0, 23.0, 23.0]


def test_existing_output_is_not_overwritten_by_default(
    stores_csv: Path, tmp_path: Path, run_cli: Run
) -> None:
    output = tmp_path / "forecast.csv"
    output.write_text("keep me")
    args = [
        "forecast",
        "--input",
        stores_csv,
        "--output",
        output,
        "--horizon",
        2,
        "--timestamp-col",
        "date",
        "--target-col",
        "units",
        "--id-col",
        "store",
        "--model",
        "naive",
        "--quiet",
    ]
    code, _, err = run_cli(*args)
    assert code == EXIT_USAGE
    assert "pass --overwrite" in err
    assert output.read_text() == "keep me"
    code, _, _ = run_cli(*args, "--overwrite")
    assert code == EXIT_OK
    assert output.read_text() != "keep me"

    code, _, err = run_cli(
        "forecast", "--input", stores_csv, "--output", stores_csv, "--horizon", 2
    )
    assert code == EXIT_USAGE
    assert "must not be the input file" in err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--target-col", "missing"], "Column(s) ['missing'] not found"),
        (["--target-col", "units"], "duplicate timestamp"),  # no --id-col: two rows per day
        (
            ["--target-col", "units", "--id-col", "store", "--quantiles", "0.9,0.1"],
            "strictly increasing",
        ),
        (
            ["--target-col", "units", "--id-col", "store", "--season-length", "40"],
            "fewer than the 41 observations",
        ),
    ],
)
def test_invalid_input_exits_with_code_3_and_writes_nothing(
    stores_csv: Path, tmp_path: Path, run_cli: Run, extra: list[str], message: str
) -> None:
    output = tmp_path / "forecast.csv"
    code, _, err = run_cli(
        "forecast",
        "--input",
        stores_csv,
        "--output",
        output,
        "--horizon",
        2,
        "--timestamp-col",
        "date",
        "--model",
        "seasonal-naive",
        *extra,
    )
    assert code == EXIT_INPUT
    assert message in err
    assert err.startswith("error: ") or "note:" in err
    assert not output.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["forecast"],
        ["forecast", "--input", "a.csv", "--output", "b.csv", "--horizon", "0"],
        ["forecast", "--input", "a.csv", "--output", "b.csv", "--horizon", "2", "--model", "arima"],
        [
            "forecast",
            "--input",
            "a.csv",
            "--output",
            "b.csv",
            "--horizon",
            "2",
            "--context-length",
            "some",
        ],
        ["forecast", "--input", "a.csv", "--output", "b.csv", "--horizon", "2", "--quantiles", "x"],
        [],
    ],
)
def test_invalid_command_line_exits_with_code_2(run_cli: Run, argv: list[str]) -> None:
    code, _, err = run_cli(*argv)
    assert code == EXIT_USAGE
    assert "usage:" in err


def test_tsfm1_without_a_checkpoint_exits_with_code_4(
    stores_csv: Path, tmp_path: Path, run_cli: Run
) -> None:
    output = tmp_path / "forecast.csv"
    code, _, err = run_cli(
        "forecast",
        "--input",
        stores_csv,
        "--output",
        output,
        "--horizon",
        2,
        "--timestamp-col",
        "date",
        "--target-col",
        "units",
        "--id-col",
        "store",
    )
    assert code == EXIT_MODEL
    assert "No checkpoint was given" in err
    assert not output.exists()  # no forecast from any other model is written instead


def test_tsfm1_path_runs_end_to_end_with_a_stub_checkpoint(
    stores_csv: Path,
    tmp_path: Path,
    run_cli: Run,
    checkpoint: Path,
    stub: StubImplementation,
    pin: Callable[[Path], None],
) -> None:
    pin(checkpoint)
    output = tmp_path / "forecast.csv"
    code, out, err = run_cli(
        "forecast",
        "--input",
        stores_csv,
        "--output",
        output,
        "--horizon",
        2,
        "--timestamp-col",
        "date",
        "--target-col",
        "units",
        "--id-col",
        "store",
        "--checkpoint",
        checkpoint,
        "--revision",
        "test-r1",
        "--batch-size",
        1,
    )
    assert code == EXIT_OK, err
    assert "forecaster: tsfm-1@test-r1" in out
    assert [call.n_series for call in stub.calls] == [1, 1]
    frame = pd.read_csv(output)
    assert list(frame.columns) == ["store", "step", "date", "point", "q0.1", "q0.5", "q0.9"]

    code, _, err = run_cli(
        "forecast",
        "--input",
        stores_csv,
        "--output",
        output,
        "--overwrite",
        "--horizon",
        2,
        "--timestamp-col",
        "date",
        "--target-col",
        "units",
        "--id-col",
        "store",
        "--checkpoint",
        checkpoint,
        "--device",
        "gpu",
    )
    assert code == EXIT_MODEL
    assert "device must be" in err


# ---------------------------------------------------------------- info and entry points


def test_info_reports_version_status_and_environment(run_cli: Run) -> None:
    code, out, _ = run_cli("info")
    assert code == EXIT_OK
    assert f"predictai-tsfm {tsfm.__version__}" in out
    assert "model: Predict.ai TSFM-1 (tsfm-1)" in out
    assert "release status:" in out
    assert "torch " in out
    assert "checkpoint: none given" in out


def test_info_verifies_a_checkpoint(checkpoint: Path, run_cli: Run) -> None:
    code, out, _ = run_cli("info", "--checkpoint", checkpoint)
    assert code == EXIT_OK
    assert "revision: test-r1" in out
    assert "pinned by this package version: no" in out
    assert "files: 2 verified" in out
    (checkpoint / "model.safetensors").write_bytes(b"x")
    code, _, err = run_cli("info", "--checkpoint", checkpoint)
    assert code == EXIT_MODEL
    assert "truncated or modified" in err


def test_help_and_module_entry_point() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "predictai_tsfm", "forecast", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    for option in (
        "--input",
        "--output",
        "--horizon",
        "--timestamp-col",
        "--target-col",
        "--id-col",
        "--model",
        "--checkpoint",
        "--context-length",
    ):
        assert option in result.stdout
    version = subprocess.run(
        [sys.executable, "-m", "predictai_tsfm", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert version.stdout.strip() == f"predictai-tsfm {tsfm.__version__}"
