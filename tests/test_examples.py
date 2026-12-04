"""Exercise every example script with baselines and with a loaded stub checkpoint."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from doubles import StubImplementation, write_checkpoint

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
OUR_WARNING = r"(examples|benchmarks|scripts|predictai_tsfm)/[^\n:]+:\d+: \w*Warning"


def _run(script: str, *arguments: object, cwd: Path) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / script), *[str(a) for a in arguments]],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = re.sub(
        r"\S+: DeprecationWarning: \nPyarrow will become.*?import pandas as pd\n",
        "",
        result.stderr,
        flags=re.DOTALL,
    )
    assert not re.search(OUR_WARNING, stderr), result.stderr
    return result


def _load(script: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"example_{Path(script).stem}", EXAMPLES / script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quickstart_baseline(tmp_path: Path) -> None:
    result = _run("quickstart_baseline.py", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "forecaster: seasonal-naive"
    assert lines[1] == "point: (1, 24) median"
    assert lines[2].startswith("quantiles: (1, 24, 9) levels (0.1, 0.2,")
    assert lines[3].startswith("step 1: ")


def test_quickstart_without_a_checkpoint_fails_cleanly(tmp_path: Path) -> None:
    result = _run("quickstart.py", cwd=tmp_path)
    assert result.returncode != 0
    assert "CheckpointNotFoundError" in result.stderr
    assert "No checkpoint was given" in result.stderr
    assert result.stdout == ""


def test_multivariate_example_without_checkpoint_fails_cleanly(tmp_path: Path) -> None:
    result = _run("multivariate.py", cwd=tmp_path)
    assert result.returncode != 0
    assert "CheckpointNotFoundError" in result.stderr


def test_forecast_csv(tmp_path: Path) -> None:
    output = tmp_path / "out" / "forecast.csv"
    result = _run("forecast_csv.py", "--model", "seasonal-naive", "--output", output, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    table = pd.read_csv(output)
    assert len(table) == 24
    assert table["timestamp"].iloc[0] == "2026-03-30 00:00:00"

    stores = tmp_path / "stores.csv"
    result = _run(
        "forecast_csv.py",
        "--model",
        "naive",
        "--output",
        stores,
        "--horizon",
        7,
        "--input",
        EXAMPLES / "data" / "daily_sales_synthetic.csv",
        "--timestamp-col",
        "date",
        "--target-col",
        "units",
        "--id-col",
        "store",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    table = pd.read_csv(stores)
    assert table["series_id"].drop_duplicates().tolist() == [
        "north",
        "harbour",
        "central",
        "airport",
    ]
    assert len(table) == 4 * 7


def test_forecast_csv_reports_bad_input_and_missing_checkpoint(tmp_path: Path) -> None:
    result = _run("forecast_csv.py", "--model", "naive", "--target-col", "nope", cwd=tmp_path)
    assert result.returncode == 1
    assert result.stderr.startswith("error: Column(s) ['nope'] not found")
    result = _run("forecast_csv.py", "--output", tmp_path / "x.csv", cwd=tmp_path)
    assert result.returncode == 1
    assert "No checkpoint was given" in result.stderr
    assert not (tmp_path / "x.csv").exists()


def test_batch_forecast(tmp_path: Path) -> None:
    output = tmp_path / "batch.csv"
    result = _run(
        "batch_forecast.py", "--model", "seasonal-naive", "--output", output, cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr
    table = pd.read_csv(output)
    assert table.groupby("series_id", sort=False).size().to_dict() == {
        "north": 14,
        "harbour": 14,
        "central": 14,
        "airport": 14,
    }


def test_plot_forecast(tmp_path: Path) -> None:
    output = tmp_path / "figure.png"
    result = _run("plot_forecast.py", "--model", "seasonal-naive", "--output", output, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert output.read_bytes().startswith(b"\x89PNG")
    assert output.stat().st_size > 10_000


def test_backtest(tmp_path: Path) -> None:
    output = tmp_path / "windows.csv"
    result = _run("backtest.py", "--model", "seasonal-naive", "--output", output, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    windows = pd.read_csv(output)
    assert set(windows["model"]) == {"naive", "seasonal-naive"}
    assert len(windows) == 2 * 4 * 4
    assert windows[["mase", "sql", "coverage"]].notna().all().all()


@pytest.fixture
def loaded_checkpoint(
    tmp_path: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> Path:
    directory = write_checkpoint(
        tmp_path / "checkpoint", spec={"max_context": 96, "max_horizon": 96}
    )
    pin(directory)
    return directory


@pytest.mark.parametrize(
    "script", ["forecast_csv.py", "batch_forecast.py", "plot_forecast.py", "backtest.py"]
)
def test_examples_run_through_a_loaded_checkpoint(
    script: str,
    loaded_checkpoint: Path,
    stub: StubImplementation,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    suffix = ".png" if script == "plot_forecast.py" else ".csv"
    output = tmp_path / f"{Path(script).stem}{suffix}"
    code = _load(script).main(["--checkpoint", str(loaded_checkpoint), "--output", str(output)])
    assert code == 0
    assert stub.calls
    assert "tsfm-1@test-r1" in capsys.readouterr().out
    assert output.stat().st_size > 0
