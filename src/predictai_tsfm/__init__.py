"""Inference, data and evaluation tooling for Predict.ai TSFM-1.

Importing this package reads no checkpoint, opens no network connection and does not import
PyTorch or Matplotlib. A model is loaded only by :func:`load_model`.

The public interface is the set of names below; see ``docs/USAGE.md``.
"""

from predictai_tsfm._version import __version__
from predictai_tsfm.backtest import BacktestResult, backtest, compare
from predictai_tsfm.base import DEFAULT_QUANTILE_LEVELS, Capabilities, Forecaster
from predictai_tsfm.baselines import Naive, SeasonalNaive
from predictai_tsfm.errors import (
    CheckpointError,
    CheckpointIntegrityError,
    CheckpointNotFoundError,
    ContextLengthError,
    HorizonError,
    IncompatibleCheckpointError,
    InferenceError,
    InputValidationError,
    MissingValuesError,
    TimestampError,
    TSFMError,
    TSFMWarning,
    UnsupportedConfigurationError,
)
from predictai_tsfm.forecast import Forecast
from predictai_tsfm.frequency import default_season_length
from predictai_tsfm.io import read_csv
from predictai_tsfm.manifest import release_record
from predictai_tsfm.model import TSFMModel, load_model
from predictai_tsfm.plotting import plot_forecast
from predictai_tsfm.series import SeriesCollection, TimeSeries

__all__ = [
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
]
