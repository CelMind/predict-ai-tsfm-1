"""Checks that Forecaster.forecast applies to every forecaster, shown on a recording double."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from doubles import RecordingForecaster
from predictai_tsfm import (
    ContextLengthError,
    HorizonError,
    InferenceError,
    InputValidationError,
    MissingValuesError,
)


def test_output_axes_ids_and_metadata() -> None:
    forecaster = RecordingForecaster()
    forecast = forecaster.forecast({"b": [1.0, 3.0], "a": [10.0, 20.0, 30.0]}, horizon=4)
    assert forecast.ids == ("b", "a")
    assert forecast.point.shape == (2, 4)
    assert forecast.quantiles.shape == (2, 4, 3)
    assert forecast.quantile_levels == (0.1, 0.5, 0.9)
    assert forecast.point_statistic == "mean"
    assert forecast.model == "recording"
    assert forecast.timestamps == (None, None)
    np.testing.assert_allclose(forecast.point[:, 0], [2.0, 20.0])
    np.testing.assert_allclose(forecast.quantile(0.9)[1], 20.9)


def test_values_reach_the_forecaster_unchanged_and_in_order() -> None:
    rng = np.random.default_rng(0)
    batch = [rng.normal(size=n) * 1e9 for n in (7, 3, 12)]
    forecaster = RecordingForecaster()
    forecaster.forecast(batch, horizon=2)
    (seen,) = forecaster.seen
    assert [c.id for c in seen] == [0, 1, 2]
    for given, received in zip(batch, seen, strict=True):
        assert received.values.dtype == np.float64
        np.testing.assert_array_equal(received.values, given)  # bit-identical, no rescaling


@pytest.mark.parametrize("horizon", [0, -3, 2.5, "4", True, None])
def test_invalid_horizon_is_rejected(horizon: object) -> None:
    with pytest.raises(HorizonError):
        RecordingForecaster().forecast([1.0, 2.0, 3.0], horizon=horizon)  # type: ignore[arg-type]


def test_horizon_beyond_the_maximum_is_rejected_not_extended() -> None:
    forecaster = RecordingForecaster(max_horizon=8)
    assert forecaster.forecast([1.0, 2.0], horizon=8).horizon == 8
    with pytest.raises(HorizonError, match=r"exceeds the maximum of 8"):
        forecaster.forecast([1.0, 2.0], horizon=9)
    assert len(forecaster.seen) == 1


@pytest.mark.parametrize(
    ("levels", "match"),
    [
        ([], "must not be empty"),
        ([0.5, 0.1], "strictly increasing"),
        ([0.1, 0.1], "strictly increasing"),
        ([0.0, 0.5], "strictly between 0 and 1"),
        ([0.5, 1.0], "strictly between 0 and 1"),
        ([float("nan")], "strictly between 0 and 1"),
        (["low"], "sequence of numbers"),
    ],
)
def test_invalid_quantile_levels_are_rejected(levels: list[object], match: str) -> None:
    with pytest.raises(InputValidationError, match=match):
        RecordingForecaster().forecast([1.0, 2.0], horizon=1, quantile_levels=levels)  # type: ignore[arg-type]


def test_fixed_quantile_levels_are_a_closed_set() -> None:
    forecaster = RecordingForecaster(quantile_levels=(0.1, 0.5, 0.9))
    subset = forecaster.forecast([1.0, 2.0], horizon=1, quantile_levels=[0.1, 0.9])
    assert subset.quantile_levels == (0.1, 0.9)
    with pytest.raises(InputValidationError, match=r"0.25 is not produced.*not interpolated"):
        forecaster.forecast([1.0, 2.0], horizon=1, quantile_levels=[0.25])
    with pytest.raises(InputValidationError, match=r"was not forecast"):
        subset.quantile(0.5)


def test_interval_uses_the_matching_levels_only() -> None:
    forecast = RecordingForecaster().forecast([1.0, 3.0], horizon=2)
    lower, upper = forecast.interval(0.8)
    np.testing.assert_allclose(lower, 2.1)
    np.testing.assert_allclose(upper, 2.9)
    with pytest.raises(InputValidationError, match=r"0.05 was not forecast"):
        forecast.interval(0.9)
    with pytest.raises(InputValidationError, match=r"coverage must lie"):
        forecast.interval(1.0)


def test_history_longer_than_the_maximum_context_is_an_error_by_default() -> None:
    forecaster = RecordingForecaster(max_context=5)
    with pytest.raises(ContextLengthError, match=r"never cut implicitly.*context_length='max'"):
        forecaster.forecast({"long": np.arange(9.0), "ok": np.arange(4.0)}, horizon=1)
    assert forecaster.seen == []


def test_context_length_keeps_exactly_the_most_recent_observations() -> None:
    forecaster = RecordingForecaster(max_context=5)
    forecaster.forecast(
        {"long": np.arange(9.0), "short": np.arange(3.0)}, horizon=1, context_length=4
    )
    long, short = forecaster.seen[0]
    assert long.values.tolist() == [5.0, 6.0, 7.0, 8.0]
    assert short.values.tolist() == [0.0, 1.0, 2.0]  # shorter series are used in full

    forecaster.forecast(np.arange(9.0), horizon=1, context_length="max")
    assert forecaster.seen[1][0].values.tolist() == [4.0, 5.0, 6.0, 7.0, 8.0]


@pytest.mark.parametrize(
    ("context_length", "match"),
    [
        (6, "exceeds the maximum context of 5"),
        (1, "below the minimum history of 2"),
        (0, "positive integer, 'max' or None"),
        (2.5, "positive integer, 'max' or None"),
        ("all", "positive integer, 'max' or None"),
    ],
)
def test_invalid_context_length_is_rejected(context_length: object, match: str) -> None:
    forecaster = RecordingForecaster(max_context=5)
    with pytest.raises(ContextLengthError, match=match):
        forecaster.forecast(np.arange(4.0), horizon=1, context_length=context_length)  # type: ignore[arg-type]


def test_too_short_history_is_rejected() -> None:
    forecaster = RecordingForecaster(min_context=4)
    with pytest.raises(ContextLengthError, match=r"fewer than the 4 observations.*'b'"):
        forecaster.forecast({"a": np.arange(4.0), "b": np.arange(3.0)}, horizon=1)


def test_missing_values_are_rejected_unless_the_forecaster_accepts_them() -> None:
    data = [1.0, 2.0, np.nan, 4.0]
    with pytest.raises(MissingValuesError, match=r"first at position 2.*nothing is imputed"):
        RecordingForecaster().forecast(data, horizon=1)

    accepting = RecordingForecaster(accepts_missing_values=True)
    accepting.forecast(data, horizon=1)
    received = accepting.seen[0][0].values
    assert np.isnan(received[2])  # passed through as a gap, not interpolated
    assert received[[0, 1, 3]].tolist() == [1.0, 2.0, 4.0]

    with pytest.raises(MissingValuesError, match=r"every observation in the context is missing"):
        accepting.forecast([np.nan, np.nan, np.nan], horizon=1)


def test_missing_values_outside_the_used_context_do_not_matter() -> None:
    forecaster = RecordingForecaster()
    forecast = forecaster.forecast([np.nan, 1.0, 2.0, 3.0], horizon=1, context_length=3)
    assert forecast.point[0, 0] == 2.0


def test_forecast_timestamps_continue_each_series() -> None:
    index = pd.date_range("2025-06-01", periods=6, freq="h")
    series = pd.Series(np.arange(6.0), index=index)
    forecast = RecordingForecaster().forecast({"x": series, "y": series[:4]}, horizon=2)
    assert forecast.timestamps[0][0] == pd.Timestamp("2025-06-01 06:00")
    assert forecast.timestamps[1][0] == pd.Timestamp("2025-06-01 04:00")
    frame = forecast.to_dataframe()
    assert list(frame.columns) == [
        "series_id",
        "step",
        "timestamp",
        "point",
        "q0.1",
        "q0.5",
        "q0.9",
    ]
    assert frame["series_id"].tolist() == ["x", "x", "y", "y"]
    assert frame["step"].tolist() == [1, 2, 1, 2]
    assert frame["timestamp"].iloc[3] == pd.Timestamp("2025-06-01 05:00")


def test_dataframe_without_timestamps_has_no_timestamp_column() -> None:
    frame = RecordingForecaster().forecast([[1.0, 2.0], [3.0, 5.0]], horizon=1).to_dataframe()
    assert list(frame.columns) == ["series_id", "step", "point", "q0.1", "q0.5", "q0.9"]
    assert frame["series_id"].tolist() == [0, 1]


@pytest.mark.parametrize(
    "output",
    [
        (np.zeros((1, 3)), np.zeros((1, 3, 3))),  # wrong horizon
        (np.zeros((1, 2)), np.zeros((1, 2, 2))),  # wrong number of levels
        (np.array([[1.0, np.nan]]), np.zeros((1, 2, 3))),  # non-finite point
        (np.zeros((1, 2)), np.full((1, 2, 3), np.inf)),  # non-finite quantiles
    ],
)
def test_malformed_model_output_raises_instead_of_being_returned(
    output: tuple[np.ndarray, np.ndarray],
) -> None:
    forecaster = RecordingForecaster()
    forecaster.output = output
    with pytest.raises(InferenceError):
        forecaster.forecast([1.0, 2.0, 3.0], horizon=2)
