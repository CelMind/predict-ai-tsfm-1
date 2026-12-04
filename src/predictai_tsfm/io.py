"""Reading series from CSV files."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from predictai_tsfm.errors import InputValidationError
from predictai_tsfm.series import SeriesCollection

__all__ = ["csv_columns", "read_csv"]


def csv_columns(path: str | os.PathLike[str]) -> list[str]:
    """Return the column names of a CSV file without reading its rows."""
    return list(_read(path, nrows=0).columns)


def _read(path: str | os.PathLike[str], **options: object) -> pd.DataFrame:
    location = Path(path)
    if not location.is_file():
        raise InputValidationError(f"Input file {str(location)!r} does not exist.")
    try:
        return pd.read_csv(location, **options)  # type: ignore[call-overload,no-any-return]
    except pd.errors.EmptyDataError as exc:
        raise InputValidationError(f"Input file {str(location)!r} is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InputValidationError(
            f"Input file {str(location)!r} cannot be parsed as comma-separated text: {exc}"
        ) from exc


def read_csv(
    path: str | os.PathLike[str],
    *,
    timestamp_col: str | None = "timestamp",
    target_col: str = "target",
    id_col: str | None = None,
    freq: str | pd.offsets.BaseOffset | None = None,
    timestamp_format: str | None = None,
) -> SeriesCollection:
    """Read a long-format CSV file (one row per observation) into a collection.

    The file needs a header row. Only the named columns are read. Identifiers are read as
    text, so ``007`` stays ``"007"``. See :meth:`SeriesCollection.from_dataframe` for the
    rules on ordering, timestamps and missing values; they are checked, never repaired.

    Args:
        path: The CSV file.
        timestamp_col: Column with the observation times (ISO 8601 unless
            ``timestamp_format`` is given), or ``None`` for a file without timestamps.
        target_col: Column with the values to forecast; an empty cell is a missing value.
        id_col: Column identifying the series of each row, or ``None`` for a single series.
        freq: Sampling frequency as a pandas offset alias; inferred when omitted.
        timestamp_format: ``strftime`` format of the timestamps, for non-ISO notations.

    Returns:
        The series in order of first appearance in the file.

    Raises:
        InputValidationError: If the file is missing, empty or malformed, a column is
            missing, or a value is not numeric.
        TimestampError: If timestamps cannot be parsed or are unsorted, duplicated or
            irregular within a series.

    Example:
        ::

            series = read_csv("examples/data/daily_sales_synthetic.csv",
                              timestamp_col="date", target_col="units", id_col="store")
    """
    wanted = [c for c in (timestamp_col, target_col, id_col) if c is not None]
    available = csv_columns(path)
    missing = [c for c in wanted if c not in available]
    if missing:
        hint = ""
        if len(available) == 1 and any(mark in available[0] for mark in (";", "\t", "|")):
            hint = " The file does not look comma-separated; convert it to comma-separated text."
        raise InputValidationError(
            f"Column(s) {missing} not found in {str(path)!r}. Available columns: {available}.{hint}"
        )
    text_columns = {c: "string" for c in (timestamp_col, id_col) if c is not None}
    frame = _read(path, usecols=wanted, dtype=text_columns)
    return SeriesCollection.from_dataframe(
        frame,
        timestamp_col=timestamp_col,
        target_col=target_col,
        id_col=id_col,
        freq=freq,
        timestamp_format=timestamp_format,
    )
