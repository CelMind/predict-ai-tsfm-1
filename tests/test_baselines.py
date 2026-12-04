"""The reference baselines against values computed by hand."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from predictai_tsfm import (
    ContextLengthError,
    InputValidationError,
    MissingValuesError,
    Naive,
    SeasonalNaive,
    default_season_length,
)


def test_naive_repeats_the_last_value_with_square_root_spread() -> None:
    y = [3.0, 5.0, 4.0, 8.0]  # one-step differences 2, -1, 4 -> sigma = sqrt(21 / 3)
    forecast = Naive().forecast(y, horizon=3, quantile_levels=[0.1, 0.5, 0.9])
    assert forecast.model == "naive"
    np.testing.assert_array_equal(forecast.point, [[8.0, 8.0, 8.0]])
    sigma = np.sqrt(7.0)
    z = NormalDist().inv_cdf(0.9)
    np.testing.assert_allclose(forecast.quantile(0.9)[0], 8.0 + z * sigma * np.sqrt([1, 2, 3]))
    np.testing.assert_allclose(forecast.quantile(0.1)[0], 8.0 - z * sigma * np.sqrt([1, 2, 3]))
    np.testing.assert_array_equal(forecast.quantile(0.5), forecast.point)  # median = point


def test_seasonal_naive_repeats_the_last_cycle() -> None:
    y = [1.0, 2.0, 3.0, 2.0, 4.0, 3.0, 3.0]  # m=3; seasonal differences 1, 2, 0, 1
    forecast = SeasonalNaive(season_length=3).forecast(y, horizon=7, quantile_levels=[0.5, 0.8])
    assert forecast.model == "seasonal-naive(m=3)"
    np.testing.assert_array_equal(forecast.point[0], [4.0, 3.0, 3.0, 4.0, 3.0, 3.0, 4.0])
    sigma = np.sqrt((1 + 4 + 0 + 1) / 4)
    cycles = np.array([1, 1, 1, 2, 2, 2, 3])  # floor((h - 1) / m) + 1
    expected = forecast.point[0] + NormalDist().inv_cdf(0.8) * sigma * np.sqrt(cycles)
    np.testing.assert_allclose(forecast.quantile(0.8)[0], expected)


def test_quantiles_increase_with_the_level() -> None:
    rng = np.random.default_rng(1)
    forecast = SeasonalNaive(season_length=4).forecast(rng.normal(size=(3, 40)), horizon=9)
    assert (np.diff(forecast.quantiles, axis=-1) > 0).all()


def test_exactly_periodic_history_gives_zero_width_intervals() -> None:
    forecast = SeasonalNaive(season_length=2).forecast([1.0, 5.0] * 4, horizon=4)
    np.testing.assert_array_equal(forecast.quantile(0.1), forecast.quantile(0.9))
    np.testing.assert_array_equal(forecast.point, [[1.0, 5.0, 1.0, 5.0]])


def test_season_length_defaults_to_the_frequency() -> None:
    index = pd.date_range("2025-01-01", periods=72, freq="h")
    values = np.tile(np.arange(24.0), 3)
    forecast = SeasonalNaive().forecast(pd.Series(values, index=index), horizon=24)
    np.testing.assert_array_equal(forecast.point[0], np.arange(24.0))
    from_freq = SeasonalNaive().forecast(values, horizon=24, freq="h")
    np.testing.assert_array_equal(from_freq.point, forecast.point)


def test_season_length_must_be_known() -> None:
    with pytest.raises(InputValidationError, match=r"sampling frequency is unknown"):
        SeasonalNaive().forecast(np.arange(30.0), horizon=2)
    with pytest.raises(InputValidationError, match=r"'s' has no default"):
        SeasonalNaive().forecast(np.arange(30.0), horizon=2, freq="s")
    with pytest.raises(InputValidationError, match=r"positive integer"):
        SeasonalNaive(season_length=0)


def test_history_must_cover_more_than_one_cycle() -> None:
    with pytest.raises(ContextLengthError):
        SeasonalNaive(season_length=7).forecast(np.arange(7.0), horizon=1)
    with pytest.raises(ContextLengthError, match=r"at least 25 are needed"):
        SeasonalNaive().forecast(np.arange(20.0), horizon=1, freq="h")
    assert SeasonalNaive(season_length=7).forecast(np.arange(8.0), horizon=1).point[0, 0] == 1.0


def test_baselines_do_not_impute_missing_values() -> None:
    with pytest.raises(MissingValuesError):
        Naive().forecast([1.0, np.nan, 3.0], horizon=1)


@pytest.mark.parametrize(
    ("freq", "expected"),
    [
        ("h", 24),
        ("2h", 12),
        ("15min", 96),
        ("7min", None),
        ("D", 7),
        ("2D", None),
        ("B", 5),
        ("W-SUN", 1),
        ("MS", 12),
        ("ME", 12),
        ("QS", 4),
        ("YS", 1),
        ("s", None),
        (None, None),
    ],
)
def test_default_season_length(freq: str | None, expected: int | None) -> None:
    assert default_season_length(freq) == expected
