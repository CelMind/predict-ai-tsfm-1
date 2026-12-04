"""Exceptions raised by ``predictai_tsfm``.

Every error raised on purpose by this package derives from :class:`TSFMError`, so one ``except``
clause can separate package failures from everything else. Nothing in this package answers a
failure with a substitute forecast: a call either returns what was asked for or raises.
"""

from __future__ import annotations

__all__ = [
    "CheckpointError",
    "CheckpointIntegrityError",
    "CheckpointNotFoundError",
    "ContextLengthError",
    "HorizonError",
    "IncompatibleCheckpointError",
    "InferenceError",
    "InputValidationError",
    "MissingValuesError",
    "TSFMError",
    "TSFMWarning",
    "TimestampError",
    "UnsupportedConfigurationError",
]


class TSFMError(Exception):
    """Base class of every error raised on purpose by this package."""


class InputValidationError(TSFMError, ValueError):
    """The input does not satisfy the data contract (see ``docs/USAGE.md``)."""


class MissingValuesError(InputValidationError):
    """A series holds missing values (NaN) and the forecaster does not accept them."""


class TimestampError(InputValidationError):
    """Timestamps are unsorted, duplicated, irregular or cannot be parsed."""


class ContextLengthError(InputValidationError):
    """A history is shorter than the forecaster's minimum or longer than its maximum context."""


class HorizonError(InputValidationError):
    """The requested horizon is not a positive integer or exceeds the forecaster's maximum."""


class CheckpointError(TSFMError):
    """Base class of checkpoint loading failures."""


class CheckpointNotFoundError(CheckpointError, FileNotFoundError):
    """No checkpoint was given, or the checkpoint directory or one of its files is missing."""


class CheckpointIntegrityError(CheckpointError):
    """A checkpoint file or its manifest is malformed or does not match its recorded digest."""


class IncompatibleCheckpointError(CheckpointError):
    """The checkpoint cannot be run by this version of the package."""


class UnsupportedConfigurationError(TSFMError, ValueError):
    """The requested device or dtype is unavailable or not supported by the checkpoint."""


class InferenceError(TSFMError, RuntimeError):
    """Inference failed: out of memory, or output that violates the contract."""


class TSFMWarning(UserWarning):
    """A configuration works but was not validated (unpinned checkpoint, untested device)."""
