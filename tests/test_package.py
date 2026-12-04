"""The package as installed: public names, version, import side effects, optional extras."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from importlib import metadata

import pytest

import predictai_tsfm as tsfm

PUBLIC_API = {
    "DEFAULT_QUANTILE_LEVELS",
    "BacktestResult",
    "Capabilities",
    "CheckpointError",
    "CheckpointIntegrityError",
    "CheckpointNotFoundError",
    "ContextLengthError",
    "Forecast",
    "Forecaster",
    "HorizonError",
    "IncompatibleCheckpointError",
    "InferenceError",
    "InputValidationError",
    "MissingValuesError",
    "Naive",
    "SeasonalNaive",
    "SeriesCollection",
    "TSFMError",
    "TSFMModel",
    "TSFMWarning",
    "TimeSeries",
    "TimestampError",
    "UnsupportedConfigurationError",
    "__version__",
    "backtest",
    "compare",
    "default_season_length",
    "load_model",
    "plot_forecast",
    "read_csv",
    "release_record",
}


def _python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, check=False
    )


def test_public_api_is_exactly_the_documented_names() -> None:
    """Adding or removing a public name is an interface change: update docs/api.md with it."""
    assert set(tsfm.__all__) == PUBLIC_API
    for name in PUBLIC_API:
        assert hasattr(tsfm, name), name


def test_version_has_a_single_source() -> None:
    assert metadata.version("predictai-tsfm") == tsfm.__version__


def test_errors_share_one_base_class_and_standard_parents() -> None:
    assert issubclass(tsfm.InputValidationError, tsfm.TSFMError | ValueError)
    assert issubclass(tsfm.InputValidationError, ValueError)
    assert issubclass(tsfm.CheckpointNotFoundError, FileNotFoundError)
    for name in PUBLIC_API:
        value = getattr(tsfm, name)
        if isinstance(value, type) and issubclass(value, Exception) and name != "TSFMWarning":
            assert issubclass(value, tsfm.TSFMError), name


def test_import_has_no_side_effects() -> None:
    """No framework import, no accelerator, no logging configuration, no network module."""
    result = _python(
        """
        import logging, sys
        before = set(sys.modules)
        import predictai_tsfm
        loaded = set(sys.modules) - before
        heavy = sorted(m for m in loaded if m.split(".")[0] in
                       {"torch", "safetensors", "matplotlib", "urllib3", "requests", "socket"})
        assert not heavy, heavy
        assert logging.getLogger().handlers == []
        assert logging.getLogger("predictai_tsfm").handlers == []
        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_baselines_run_without_importing_torch() -> None:
    result = _python(
        """
        import sys
        import predictai_tsfm as tsfm
        forecast = tsfm.SeasonalNaive(season_length=2).forecast([1.0, 2.0, 1.5, 2.5], horizon=2)
        tsfm.backtest(tsfm.Naive(), list(range(20)), horizon=2, coverage_level=None)
        assert "torch" not in sys.modules
        print(forecast.point.tolist())
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[[1.5, 2.5]]"


def test_package_works_without_the_plot_extra() -> None:
    """Everything except plot_forecast must work when Matplotlib is not installed."""
    result = _python(
        """
        import sys
        sys.modules["matplotlib"] = None  # makes `import matplotlib` raise ImportError
        sys.modules["matplotlib.pyplot"] = None
        import predictai_tsfm as tsfm
        forecast = tsfm.Naive().forecast([1.0, 2.0, 4.0], horizon=2)
        try:
            tsfm.plot_forecast([1.0, 2.0, 4.0], forecast)
        except ImportError as error:
            assert "predictai-tsfm[plot]" in str(error), error
            print("ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_failed_load_does_not_import_torch() -> None:
    result = _python(
        """
        import os, sys
        os.environ.pop("PREDICTAI_TSFM_CHECKPOINT", None)
        import predictai_tsfm as tsfm
        try:
            tsfm.load_model()
        except tsfm.CheckpointNotFoundError:
            pass
        assert "torch" not in sys.modules
        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["py.typed", "release.json"])
def test_package_data_is_installed(name: str) -> None:
    from importlib import resources

    assert resources.files("predictai_tsfm").joinpath(name).is_file()
