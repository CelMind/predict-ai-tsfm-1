"""The input side of the data contract: what is accepted, kept and rejected."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from predictai_tsfm import InputValidationError, SeriesCollection, TimeSeries, TimestampError

# ---------------------------------------------------------------- accepted inputs


def test_single_series_inputs_are_equivalent() -> None:
    values = [1.0, 2.0, 3.5]
    for data in (values, tuple(values), np.array(values), pd.Series(values)):
        collection = SeriesCollection.coerce(data)
        assert collection.ids == (0,)
        assert collection[0].values.dtype == np.float64
        assert collection[0].values.tolist() == values
        assert collection[0].timestamps is None


def test_values_are_copied_and_read_only() -> None:
    source = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    series = SeriesCollection.coerce(source)[0]
    source[0] = 99.0
    assert series.values[0] == 1.0
    assert source.flags.writeable  # the caller's array is left alone
    with pytest.raises(ValueError, match=r"read-only"):
        series.values[0] = 5.0


def test_batch_keeps_order_identity_and_lengths() -> None:
    batch = [np.arange(5.0), np.arange(3.0), np.arange(8.0)]
    collection = SeriesCollection.coerce(batch)
    assert collection.ids == (0, 1, 2)
    assert [len(s) for s in collection] == [5, 3, 8]

    named = {"zeta": [1.0, 2.0], "alpha": [3.0, 4.0, 5.0]}
    collection = SeriesCollection.coerce(named)
    assert collection.ids == ("zeta", "alpha")  # insertion order, not sorted
    assert collection.get("alpha").values.tolist() == [3.0, 4.0, 5.0]


def test_two_dimensional_array_is_rows_of_independent_series() -> None:
    collection = SeriesCollection.coerce(np.arange(12.0).reshape(3, 4))
    assert len(collection) == 3
    assert collection[1].values.tolist() == [4.0, 5.0, 6.0, 7.0]


def test_missing_values_are_kept_not_repaired() -> None:
    series = SeriesCollection.coerce([1.0, np.nan, 3.0])[0]
    assert series.n_missing == 1
    assert np.isnan(series.values[1])


def test_integer_and_nullable_values_convert_without_loss() -> None:
    assert SeriesCollection.coerce(np.array([1, 2, 3]))[0].values.tolist() == [1.0, 2.0, 3.0]
    nullable = pd.Series([1, None, 3], dtype="Int64")
    values = SeriesCollection.coerce(nullable)[0].values
    assert values[0] == 1.0
    assert np.isnan(values[1])


# ---------------------------------------------------------------- rejected inputs


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ([], "At least one series"),
        (np.array([]), "empty"),
        ([1.0, np.inf, 3.0], "infinite value.*position 1"),
        (["a", "b"], "dtype"),
        ([1.0, None, 3.0], "NaN, not None"),
        ([1.0, [2.0, 3.0]], "not a mix"),
        (np.array([True, False]), "dtype"),
        (np.zeros((2, 3, 4)), r"shape \(2, 3, 4\)"),
        ([[1.0, 2.0], [[3.0], [4.0]]], "one-dimensional"),
        ("12345", "Unsupported input type"),
        (iter([1.0, 2.0]), "Unsupported input type"),
    ],
)
def test_malformed_values_are_rejected(data: object, match: str) -> None:
    with pytest.raises(InputValidationError, match=match):
        SeriesCollection.coerce(data)


def test_dataframe_is_rejected_as_ambiguous() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    with pytest.raises(InputValidationError, match=r"ambiguous"):
        SeriesCollection.coerce(frame)


def test_duplicate_ids_are_rejected() -> None:
    one = TimeSeries("x", np.array([1.0, 2.0]))
    with pytest.raises(InputValidationError, match=r"Duplicate series id 'x'"):
        SeriesCollection([one, one])


# ---------------------------------------------------------------- timestamps


def test_frequency_is_inferred_and_future_timestamps_continue_it() -> None:
    index = pd.date_range("2025-01-30", periods=6, freq="D")
    series = SeriesCollection.coerce(pd.Series(np.arange(6.0), index=index))[0]
    assert series.freq == "D"
    future = series.future_timestamps(3)
    assert list(future) == list(pd.date_range("2025-02-05", periods=3, freq="D"))


def test_month_start_frequency_follows_the_calendar() -> None:
    index = pd.date_range("2024-11-01", periods=5, freq="MS")
    series = SeriesCollection.coerce(pd.Series(np.arange(5.0), index=index))[0]
    assert series.freq == "MS"
    assert [t.strftime("%Y-%m-%d") for t in series.future_timestamps(2)] == [
        "2025-04-01",
        "2025-05-01",
    ]


def test_time_zone_is_preserved_across_a_dst_change() -> None:
    # Europe/Berlin leaves DST on 2025-10-26: local midnights are 25 hours apart that day.
    index = pd.date_range("2025-10-22", periods=5, freq="D", tz="Europe/Berlin")
    series = SeriesCollection.coerce(pd.Series(np.arange(5.0), index=index))[0]
    future = series.future_timestamps(2)
    assert str(future.tz) == "Europe/Berlin"
    assert [t.strftime("%Y-%m-%d %H:%M %z") for t in future] == [
        "2025-10-27 00:00 +0100",
        "2025-10-28 00:00 +0100",
    ]


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timestamp_resolution_does_not_matter(unit: str) -> None:
    index = pd.DatetimeIndex(pd.date_range("2025-01-01", periods=30, freq="h").as_unit(unit).values)
    series = SeriesCollection.coerce(pd.Series(np.arange(30.0), index=index))[0]
    assert series.freq == "h"
    assert series.future_timestamps(1)[0] == pd.Timestamp("2025-01-02 06:00")


def test_unsorted_timestamps_are_rejected_not_reordered() -> None:
    index = pd.DatetimeIndex(["2025-01-01", "2025-01-03", "2025-01-02", "2025-01-04"])
    with pytest.raises(TimestampError, match=r"not in increasing order.*position 2"):
        SeriesCollection.coerce(pd.Series(np.arange(4.0), index=index))


def test_duplicate_timestamps_are_rejected_not_dropped() -> None:
    index = pd.DatetimeIndex(["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-03"])
    with pytest.raises(TimestampError, match=r"duplicate timestamp.*position 2"):
        SeriesCollection.coerce(pd.Series(np.arange(4.0), index=index))


def test_gap_in_timestamps_is_rejected_not_filled() -> None:
    index = pd.DatetimeIndex(["2025-01-01", "2025-01-02", "2025-01-04", "2025-01-05"])
    with pytest.raises(TimestampError, match=r"cannot determine the sampling frequency"):
        SeriesCollection.coerce(pd.Series(np.arange(4.0), index=index))
    with pytest.raises(TimestampError, match=r"expected 2025-01-03.*position 2"):
        SeriesCollection.coerce(pd.Series(np.arange(4.0), index=index), freq="D")


def test_frequency_must_be_given_when_it_cannot_be_inferred() -> None:
    index = pd.DatetimeIndex(["2025-01-01", "2025-01-02"])
    short = pd.Series([1.0, 2.0], index=index)
    with pytest.raises(TimestampError, match=r"at least three timestamps"):
        SeriesCollection.coerce(short)
    assert SeriesCollection.coerce(short, freq="D")[0].freq == "D"


def test_first_timestamp_off_the_frequency_grid_is_rejected() -> None:
    index = pd.DatetimeIndex(["2025-01-15", "2025-02-15", "2025-03-15"])
    with pytest.raises(TimestampError, match=r"does not lie on the frequency 'MS'"):
        SeriesCollection.coerce(pd.Series(np.arange(3.0), index=index), freq="MS")


def test_invalid_frequency_alias_is_rejected() -> None:
    with pytest.raises(TimestampError, match=r"not a pandas offset alias"):
        SeriesCollection.coerce([1.0, 2.0], freq="fortnightly")


def test_non_datetime_index_is_rejected_integer_index_is_positional() -> None:
    with pytest.raises(TimestampError, match=r"DatetimeIndex"):
        SeriesCollection.coerce(pd.Series([1.0, 2.0], index=["2025-01-01", "2025-01-02"]))
    sliced = pd.Series(np.arange(10.0))[4:8]
    assert SeriesCollection.coerce(sliced)[0].timestamps is None


def test_freq_without_timestamps_is_recorded() -> None:
    series = SeriesCollection.coerce([1.0, 2.0, 3.0], freq="h")[0]
    assert series.freq == "h"
    assert series.future_timestamps(2) is None


def test_head_and_tail_keep_timestamps_aligned() -> None:
    index = pd.date_range("2025-01-01", periods=10, freq="h")
    series = SeriesCollection.coerce(pd.Series(np.arange(10.0), index=index))[0]
    tail = series.tail(3)
    assert tail.values.tolist() == [7.0, 8.0, 9.0]
    assert tail.timestamps is not None
    assert tail.timestamps[0] == index[7]
    head = series.head(4)
    assert head.values.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert head.future_timestamps(1)[0] == index[4]


# ---------------------------------------------------------------- long tables


def _long_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "when": [
                "2025-01-01",
                "2025-01-01",
                "2025-01-02",
                "2025-01-02",
                "2025-01-03",
                "2025-01-03",
            ],
            "store": ["b", "a", "b", "a", "b", "a"],
            "units": [10.0, 1.0, 20.0, 2.0, 30.0, 3.0],
            "note": ["x"] * 6,
        }
    )


def test_long_table_keeps_first_appearance_order_and_interleaved_rows() -> None:
    collection = SeriesCollection.from_dataframe(
        _long_frame(), timestamp_col="when", target_col="units", id_col="store"
    )
    assert collection.ids == ("b", "a")
    assert collection.get("b").values.tolist() == [10.0, 20.0, 30.0]
    assert collection.get("a").values.tolist() == [1.0, 2.0, 3.0]
    assert collection.get("a").freq == "D"


def test_long_table_reports_missing_columns_with_the_available_ones() -> None:
    with pytest.raises(InputValidationError, match=r"\['target'\] not found.*'units'"):
        SeriesCollection.from_dataframe(_long_frame(), timestamp_col="when", id_col="store")


def test_long_table_unsorted_rows_within_a_series_are_rejected() -> None:
    frame = _long_frame().iloc[[2, 0, 4, 1, 3, 5]]
    with pytest.raises(TimestampError, match=r"series 'b'.*not in increasing order"):
        SeriesCollection.from_dataframe(
            frame, timestamp_col="when", target_col="units", id_col="store"
        )


def test_long_table_empty_target_is_missing_and_text_is_rejected() -> None:
    frame = _long_frame()
    frame.loc[2, "units"] = np.nan
    collection = SeriesCollection.from_dataframe(
        frame, timestamp_col="when", target_col="units", id_col="store"
    )
    assert collection.get("b").n_missing == 1

    frame["units"] = frame["units"].astype(object)
    frame.loc[3, "units"] = "n/a"
    with pytest.raises(InputValidationError, match=r"must hold numbers.*'n/a'.*data row 3"):
        SeriesCollection.from_dataframe(
            frame, timestamp_col="when", target_col="units", id_col="store"
        )


def test_non_iso_timestamps_need_an_explicit_format() -> None:
    frame = pd.DataFrame({"when": ["01/02/2025", "02/02/2025", "03/02/2025"], "y": [1.0, 2, 3]})
    with pytest.raises(TimestampError, match=r"ISO 8601"):
        SeriesCollection.from_dataframe(frame, timestamp_col="when", target_col="y")
    collection = SeriesCollection.from_dataframe(
        frame, timestamp_col="when", target_col="y", timestamp_format="%d/%m/%Y"
    )
    assert collection[0].timestamps is not None
    assert collection[0].timestamps[1] == pd.Timestamp("2025-02-02")  # day first, as declared


def test_mixed_utc_offsets_are_rejected() -> None:
    frame = pd.DataFrame(
        {
            "when": [
                "2025-03-29T23:00:00+01:00",
                "2025-03-30T00:00:00+01:00",
                "2025-03-30T03:00:00+02:00",
            ],
            "y": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(TimestampError, match=r"mixes UTC offsets or time zones"):
        SeriesCollection.from_dataframe(frame, timestamp_col="when", target_col="y")


def test_numeric_timestamp_column_is_rejected_with_guidance() -> None:
    frame = pd.DataFrame({"when": [1, 2, 3], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(TimestampError, match=r"holds numbers"):
        SeriesCollection.from_dataframe(frame, timestamp_col="when", target_col="y")
    collection = SeriesCollection.from_dataframe(frame, timestamp_col=None, target_col="y")
    assert collection[0].values.tolist() == [1.0, 2.0, 3.0]
