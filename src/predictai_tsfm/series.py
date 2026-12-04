"""The input side of the data contract: validated univariate series and ordered collections.

Everything a forecaster receives passes through :meth:`SeriesCollection.coerce`. Validation
never repairs data: values are not interpolated, rows are not reordered, duplicates are not
dropped and timestamps are not resampled. An input that breaks the contract raises an
:class:`~predictai_tsfm.errors.InputValidationError` that names the series and the position.
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
import pandas as pd

from predictai_tsfm.errors import InputValidationError, TimestampError

__all__ = ["SeriesCollection", "TimeSeries"]

_NUMERIC_KINDS = "iuf"


def _label(series_id: Hashable) -> str:
    return f"series {series_id!r}"


def _to_values(obj: Any, series_id: Hashable) -> np.ndarray:
    """Copy one series-like object into a read-only 1-D float64 array (NaN marks a gap)."""
    label = _label(series_id)
    if isinstance(obj, pd.Series):
        if pd.api.types.is_bool_dtype(obj.dtype) or not pd.api.types.is_numeric_dtype(obj.dtype):
            raise InputValidationError(
                f"{label}: values have dtype {obj.dtype}, expected a real numeric dtype. "
                "Convert the column with pandas.to_numeric and use NaN for missing values."
            )
        raw = obj.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        try:
            raw = np.asarray(obj)
        except (ValueError, TypeError) as exc:  # ragged or otherwise unconvertible
            raise InputValidationError(
                f"{label}: cannot be read as a one-dimensional array of numbers ({exc})."
            ) from exc
        if raw.dtype.kind not in _NUMERIC_KINDS:
            raise InputValidationError(
                f"{label}: values have dtype {raw.dtype}, expected integers or floats. "
                "Use NaN (not None or text) for missing values."
            )
    if raw.ndim != 1:
        raise InputValidationError(
            f"{label}: expected a one-dimensional series, got an array of shape {raw.shape}."
        )
    if raw.size == 0:
        raise InputValidationError(f"{label}: the series is empty.")
    values = np.array(raw, dtype=np.float64, copy=True)
    infinite = np.flatnonzero(np.isinf(values))
    if infinite.size:
        raise InputValidationError(
            f"{label}: {infinite.size} infinite value(s), the first at position "
            f"{int(infinite[0])}. Values must be finite; use NaN to mark a missing value."
        )
    values.setflags(write=False)
    return values


def _normalise_freq(freq: str | pd.offsets.BaseOffset | None) -> pd.offsets.BaseOffset | None:
    if freq is None:
        return None
    try:
        return pd.tseries.frequencies.to_offset(freq)
    except ValueError as exc:
        raise TimestampError(
            f"freq={freq!r} is not a pandas offset alias (examples: 'h', '15min', 'D', 'MS')."
        ) from exc


def _validate_timestamps(
    index: pd.DatetimeIndex, freq: pd.offsets.BaseOffset | None, series_id: Hashable
) -> tuple[pd.DatetimeIndex, pd.offsets.BaseOffset]:
    """Check that ``index`` is a sorted, duplicate-free, regular grid and return its frequency."""
    label = _label(series_id)
    if index.hasnans:
        position = int(np.flatnonzero(index.isna())[0])
        raise TimestampError(f"{label}: missing timestamp (NaT) at position {position}.")
    if len(index) > 1:
        steps = np.diff(index.asi8)
        backwards = np.flatnonzero(steps <= 0)
        if backwards.size:
            position = int(backwards[0]) + 1
            previous, current = index[position - 1], index[position]
            if steps[position - 1] == 0:
                raise TimestampError(
                    f"{label}: duplicate timestamp {current} at position {position}. "
                    "Aggregate or remove duplicates before forecasting; nothing is dropped "
                    "for you."
                )
            raise TimestampError(
                f"{label}: timestamps are not in increasing order ({current} at position "
                f"{position} follows {previous}). Sort the rows by time before forecasting; "
                "nothing is reordered for you."
            )
    if freq is None:
        inferred = index.freq
        if inferred is None and len(index) >= 3:
            inferred = pd.DatetimeIndex(index, freq="infer").freq
        if inferred is None:
            reason = (
                "the spacing between timestamps is not regular"
                if len(index) >= 3
                else "at least three timestamps are needed to infer it"
            )
            raise TimestampError(
                f"{label}: cannot determine the sampling frequency ({reason}). Pass freq= "
                "(for example freq='h'), and resample or fill gaps with NaN rows if the "
                "timestamps are irregular."
            )
        freq = inferred
    expected = pd.date_range(start=index[0], periods=len(index), freq=freq)
    # Compared as timestamps, not as integers, so that the resolution of the two indexes
    # (nanoseconds, microseconds) does not matter.
    mismatch = np.asarray(expected != index)
    if mismatch.any():
        position = int(np.flatnonzero(mismatch)[0])
        if position == 0:
            raise TimestampError(
                f"{label}: the first timestamp {index[0]} does not lie on the frequency "
                f"{freq.freqstr!r} (the nearest grid point is {expected[0]})."
            )
        raise TimestampError(
            f"{label}: timestamps do not follow the frequency {freq.freqstr!r}: expected "
            f"{expected[position]} at position {position}, found {index[position]}. Insert a "
            "row with an empty target for every missing period, or resample to a regular grid."
        )
    return index, freq


@dataclass(frozen=True, eq=False)
class TimeSeries:
    """One validated univariate series.

    Attributes:
        id: Identity of the series. Mapping keys and identifier columns are kept as they are;
            series given without identities are numbered by position, starting at 0.
        values: Observations in their original units, oldest first, as a read-only float64
            array of shape ``(n_observations,)``. ``NaN`` marks a missing observation.
        timestamps: The time of each observation, or ``None`` when the series was given
            without timestamps. Always sorted, duplicate-free and regular at ``freq``.
        freq: The sampling frequency as a pandas offset alias (``"h"``, ``"15min"``, ``"MS"``),
            or ``None`` when unknown.
    """

    id: Hashable
    values: np.ndarray
    timestamps: pd.DatetimeIndex | None = None
    freq: str | None = None

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __repr__(self) -> str:
        span = ""
        if self.timestamps is not None:
            span = f", {self.timestamps[0]} to {self.timestamps[-1]}"
        return f"TimeSeries(id={self.id!r}, n={len(self)}, freq={self.freq!r}{span})"

    @property
    def n_missing(self) -> int:
        """Number of missing (NaN) observations."""
        return int(np.isnan(self.values).sum())

    def tail(self, n: int) -> TimeSeries:
        """Return the most recent ``n`` observations (the whole series when it is shorter)."""
        if n < 1:
            raise InputValidationError(f"tail length must be at least 1, got {n}.")
        if n >= len(self):
            return self
        timestamps = None if self.timestamps is None else self.timestamps[-n:]
        return TimeSeries(self.id, self.values[-n:], timestamps, self.freq)

    def head(self, n: int) -> TimeSeries:
        """Return the oldest ``n`` observations (the whole series when it is shorter)."""
        if n < 1:
            raise InputValidationError(f"head length must be at least 1, got {n}.")
        if n >= len(self):
            return self
        timestamps = None if self.timestamps is None else self.timestamps[:n]
        return TimeSeries(self.id, self.values[:n], timestamps, self.freq)

    def future_timestamps(self, horizon: int) -> pd.DatetimeIndex | None:
        """Timestamps of the ``horizon`` steps that follow the last observation.

        They continue the series' own frequency and keep its time zone. Returns ``None`` when
        the series has no timestamps.
        """
        if self.timestamps is None:
            return None
        grid = pd.date_range(start=self.timestamps[-1], periods=horizon + 1, freq=self.freq)
        return grid[1:]


def _make_series(obj: Any, series_id: Hashable, freq: pd.offsets.BaseOffset | None) -> TimeSeries:
    if isinstance(obj, TimeSeries):
        if freq is not None and obj.freq is not None:
            own = pd.tseries.frequencies.to_offset(obj.freq)
            if own != freq:
                raise TimestampError(
                    f"{_label(obj.id)}: freq={freq.freqstr!r} was requested but the series "
                    f"already has frequency {obj.freq!r}."
                )
        if freq is not None and obj.freq is None:
            return TimeSeries(obj.id, obj.values, obj.timestamps, freq.freqstr)
        return obj
    values = _to_values(obj, series_id)
    timestamps: pd.DatetimeIndex | None = None
    if isinstance(obj, pd.Series):
        index = obj.index
        if isinstance(index, pd.DatetimeIndex):
            timestamps, freq = _validate_timestamps(index, freq, series_id)
        elif not pd.api.types.is_integer_dtype(index.dtype):
            raise TimestampError(
                f"{_label(series_id)}: the index has dtype {index.dtype}. Use a DatetimeIndex "
                "(pandas.to_datetime) for timestamps, or an integer index for a series "
                "without timestamps."
            )
    return TimeSeries(series_id, values, timestamps, None if freq is None else freq.freqstr)


class SeriesCollection(Sequence[TimeSeries]):
    """An ordered collection of independent univariate series.

    The order of the series is the order in which they were given and is preserved by every
    operation in this package. Each series is forecast on its own: a collection is a batch,
    not a multivariate system.

    Build one with :meth:`coerce` (arrays, lists, mappings, ``pandas.Series``) or
    :meth:`from_dataframe` (long-format tables); :func:`predictai_tsfm.read_csv` reads a file.
    """

    def __init__(self, series: Iterable[TimeSeries]) -> None:
        self._series: tuple[TimeSeries, ...] = tuple(series)
        if not self._series:
            raise InputValidationError("At least one series is required.")
        seen: set[Hashable] = set()
        for item in self._series:
            if item.id in seen:
                raise InputValidationError(f"Duplicate series id {item.id!r}; ids must be unique.")
            seen.add(item.id)

    # ------------------------------------------------------------------ sequence protocol
    def __len__(self) -> int:
        return len(self._series)

    @overload
    def __getitem__(self, index: int) -> TimeSeries: ...
    @overload
    def __getitem__(self, index: slice) -> SeriesCollection: ...
    def __getitem__(self, index: int | slice) -> TimeSeries | SeriesCollection:
        if isinstance(index, slice):
            return SeriesCollection(self._series[index])
        return self._series[index]

    def __iter__(self) -> Iterator[TimeSeries]:
        return iter(self._series)

    def __repr__(self) -> str:
        lengths = [len(s) for s in self._series]
        return (
            f"SeriesCollection(n_series={len(self)}, "
            f"length_min={min(lengths)}, length_max={max(lengths)})"
        )

    # ------------------------------------------------------------------ accessors
    @property
    def ids(self) -> tuple[Hashable, ...]:
        """Series identities, in order."""
        return tuple(s.id for s in self._series)

    def get(self, series_id: Hashable) -> TimeSeries:
        """Return the series with the given identity."""
        for item in self._series:
            if item.id == series_id:
                return item
        raise KeyError(series_id)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def coerce(
        cls, data: Any, *, freq: str | pd.offsets.BaseOffset | None = None
    ) -> SeriesCollection:
        """Validate ``data`` and return it as a collection.

        Accepted inputs:

        * one series: a 1-D ``numpy.ndarray``, a list or tuple of numbers, a ``pandas.Series``
          or a :class:`TimeSeries`;
        * several independent series: a list or tuple of the above (lengths may differ), a
          mapping from identity to series, a 2-D ``numpy.ndarray`` of shape
          ``(n_series, n_observations)``, or a :class:`SeriesCollection`.

        A ``pandas.Series`` with a ``DatetimeIndex`` carries timestamps; any other input is a
        series without timestamps. A ``pandas.DataFrame`` is rejected because its layout is
        ambiguous: use :meth:`from_dataframe`.

        Args:
            data: The series, as described above.
            freq: Sampling frequency as a pandas offset alias. Required when timestamps are
                present but their frequency cannot be inferred; optional otherwise.

        Raises:
            InputValidationError: If a value is infinite or non-numeric, a series is empty or
                not one-dimensional, identities repeat, or the input type is not accepted.
            TimestampError: If timestamps are unsorted, duplicated or irregular.
        """
        offset = _normalise_freq(freq)
        if isinstance(data, SeriesCollection):
            if offset is None:
                return data
            return cls(_make_series(item, item.id, offset) for item in data)
        if isinstance(data, TimeSeries):
            return cls([_make_series(data, data.id, offset)])
        if isinstance(data, pd.DataFrame):
            raise InputValidationError(
                "A pandas.DataFrame is ambiguous (one row per observation, or one column per "
                "series?). Use SeriesCollection.from_dataframe(df, timestamp_col=..., "
                "target_col=..., id_col=...) for a long table, or pass "
                "{name: df[name] for name in df.columns} to forecast each column on its own."
            )
        if isinstance(data, pd.Series):
            return cls([_make_series(data, 0, offset)])
        if isinstance(data, Mapping):
            return cls(_make_series(value, key, offset) for key, value in data.items())
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                return cls([_make_series(data, 0, offset)])
            if data.ndim == 2:
                return cls(_make_series(row, i, offset) for i, row in enumerate(data))
            raise InputValidationError(
                f"Expected a 1-D array (one series) or a 2-D array of shape (n_series, "
                f"n_observations), got shape {data.shape}."
            )
        if isinstance(data, Sequence) and not isinstance(data, str | bytes):
            if len(data) == 0:
                raise InputValidationError("At least one series is required.")
            scalar = [isinstance(item, numbers.Real) for item in data]
            if all(scalar):
                return cls([_make_series(data, 0, offset)])
            if any(scalar) or any(item is None for item in data):
                raise InputValidationError(
                    "A list must hold either numbers (one series) or series (several "
                    "independent series), not a mix. Use NaN, not None, for a missing value."
                )
            return cls(_make_series(item, i, offset) for i, item in enumerate(data))
        raise InputValidationError(
            f"Unsupported input type {type(data).__name__}. Pass a numpy array, a list of "
            "numbers, a pandas.Series, a list or mapping of those, or a SeriesCollection "
            "(convert tensors with .numpy() first)."
        )

    @classmethod
    def from_dataframe(
        cls,
        frame: pd.DataFrame,
        *,
        timestamp_col: str | None = "timestamp",
        target_col: str = "target",
        id_col: str | None = None,
        freq: str | pd.offsets.BaseOffset | None = None,
        timestamp_format: str | None = None,
    ) -> SeriesCollection:
        """Build a collection from a long-format table (one row per observation).

        Rows of one series must already be in increasing time order; rows of different series
        may be interleaved. Series keep the order in which their identity first appears.
        Columns other than the ones named here are not read.

        Args:
            frame: The table.
            timestamp_col: Column holding the observation times, or ``None`` for a table
                without timestamps (rows are then taken in file order).
            target_col: Column holding the values to forecast. Empty cells become missing
                values (NaN).
            id_col: Column identifying the series of each row, or ``None`` when the table
                holds a single series.
            freq: Sampling frequency as a pandas offset alias; inferred when omitted.
            timestamp_format: ``strftime`` format of text timestamps. Text is parsed as
                ISO 8601 (``2025-03-01`` or ``2025-03-01T13:00:00+00:00``) when omitted;
                other notations are rejected rather than guessed.

        Raises:
            InputValidationError: If a column is missing, an identity is empty, or a target
                value is not numeric.
            TimestampError: If timestamps cannot be parsed or are unsorted, duplicated or
                irregular within a series.
        """
        wanted = [c for c in (timestamp_col, target_col, id_col) if c is not None]
        missing = [c for c in wanted if c not in frame.columns]
        if missing:
            raise InputValidationError(
                f"Column(s) {missing} not found. Available columns: {list(frame.columns)}."
            )
        if len(frame) == 0:
            raise InputValidationError("The table has no rows.")
        offset = _normalise_freq(freq)
        target = frame[target_col]
        if pd.api.types.is_bool_dtype(target.dtype) or not pd.api.types.is_numeric_dtype(
            target.dtype
        ):
            converted = pd.to_numeric(target, errors="coerce")
            bad = converted.isna() & target.notna()
            if pd.api.types.is_bool_dtype(target.dtype) or bad.any():
                example = (
                    ""
                    if not bad.any()
                    else (
                        f" (first non-numeric value {target[bad].iloc[0]!r} in data row "
                        f"{int(np.flatnonzero(bad.to_numpy())[0])}, counting from 0)"
                    )
                )
                raise InputValidationError(
                    f"Column {target_col!r} must hold numbers{example}. Leave a cell empty "
                    "to mark a missing value."
                )
            target = converted
        timestamps: pd.Series | None = None
        if timestamp_col is not None:
            timestamps = _parse_timestamps(frame[timestamp_col], timestamp_col, timestamp_format)

        if id_col is None:
            groups: list[tuple[Hashable, np.ndarray]] = [(0, np.arange(len(frame)))]
        else:
            ids = frame[id_col]
            if ids.isna().any():
                row = int(np.flatnonzero(ids.isna().to_numpy())[0])
                raise InputValidationError(
                    f"Column {id_col!r} is empty in data row {row} (counting from 0)."
                )
            codes, uniques = pd.factorize(ids, sort=False)
            groups = [
                (_python_scalar(unique), np.flatnonzero(codes == code))
                for code, unique in enumerate(uniques)
            ]

        series = []
        for series_id, rows in groups:
            values = target.iloc[rows]
            if timestamps is not None:
                values = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(timestamps.iloc[rows]))
            else:
                values = values.reset_index(drop=True)
            series.append(_make_series(values, series_id, offset))
        return cls(series)


def _python_scalar(value: Any) -> Hashable:
    """Turn a numpy scalar identity into the equivalent Python value."""
    item = getattr(value, "item", None)
    result: Hashable = item() if callable(item) else value
    return result


def _parse_timestamps(column: pd.Series, name: str, fmt: str | None) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(column.dtype):
        return column
    if pd.api.types.is_numeric_dtype(column.dtype):
        raise TimestampError(
            f"Column {name!r} holds numbers, not timestamps. Convert epoch values with "
            "pandas.to_datetime(..., unit=...) first, or pass timestamp_col=None to treat "
            "the rows as an ordered series without timestamps."
        )
    mixed = TimestampError(
        f"Column {name!r} mixes UTC offsets or time zones. Convert every timestamp to one "
        "time zone (for example UTC) before forecasting."
    )
    try:
        with warnings.catch_warnings():
            # pandas 2 announces the mixed-offset error of pandas 3 with a FutureWarning and
            # returns objects instead of timestamps; both outcomes are reported below.
            warnings.simplefilter("ignore", FutureWarning)
            parsed = pd.to_datetime(column, format=fmt if fmt is not None else "ISO8601")
    except (ValueError, TypeError) as exc:
        reason = str(exc).splitlines()[0]
        if "mixed timezones" in reason.lower():
            raise mixed from exc
        hint = (
            "Timestamps must be ISO 8601 (2025-03-01 or 2025-03-01T13:00:00+00:00); pass "
            "timestamp_format (for example '%d/%m/%Y %H:%M') for another notation."
            if fmt is None
            else f"Timestamps do not match timestamp_format={fmt!r}."
        )
        raise TimestampError(f"Column {name!r}: {hint} ({reason})") from exc
    if not pd.api.types.is_datetime64_any_dtype(parsed.dtype):
        raise mixed
    return parsed
