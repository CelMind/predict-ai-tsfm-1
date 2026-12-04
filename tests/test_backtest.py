"""Chronological backtesting: window layout, absence of leakage, scores and comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from doubles import RecordingForecaster
from predictai_tsfm import (
    ContextLengthError,
    InputValidationError,
    Naive,
    SeasonalNaive,
    backtest,
    compare,
    metrics,
)


def test_windows_end_at_the_end_of_each_series() -> None:
    forecaster = RecordingForecaster()
    data = {"long": np.arange(30.0), "short": np.arange(20.0)}
    result = backtest(forecaster, data, horizon=4, n_windows=3, coverage_level=None)
    table = result.windows
    assert table["series_id"].tolist() == ["long"] * 3 + ["short"] * 3
    assert table["window"].tolist() == [0, 1, 2, 0, 1, 2]
    assert table["cutoff"].tolist() == [18, 22, 26, 8, 12, 16]

    stepped = backtest(
        forecaster, data["long"], horizon=4, n_windows=3, step=1, coverage_level=None
    )
    assert stepped.windows["cutoff"].tolist() == [24, 25, 26]


def test_the_forecaster_only_ever_sees_observations_before_the_cutoff() -> None:
    forecaster = RecordingForecaster()
    values = np.arange(40.0)
    backtest(forecaster, values, horizon=5, n_windows=4, coverage_level=None)
    cutoffs = [20, 25, 30, 35]
    assert [len(call[0]) for call in forecaster.seen] == cutoffs
    for call, cutoff in zip(forecaster.seen, cutoffs, strict=True):
        np.testing.assert_array_equal(call[0].values, values[:cutoff])


def test_changing_the_future_does_not_change_earlier_windows(hourly: pd.Series) -> None:
    poisoned = hourly.copy()
    poisoned.iloc[-24:] = 1e9  # only the last window's actuals differ
    clean = backtest(SeasonalNaive(), hourly, horizon=24, n_windows=3).windows
    dirty = backtest(SeasonalNaive(), poisoned, horizon=24, n_windows=3).windows
    pd.testing.assert_frame_equal(clean.iloc[:2], dirty.iloc[:2])
    assert dirty["mae"].iloc[2] > 1e8


def test_scores_match_the_metric_functions(hourly: pd.Series) -> None:
    result = backtest(SeasonalNaive(), hourly, horizon=24, n_windows=1)
    row = result.windows.iloc[0]
    history, actual = hourly.to_numpy()[:216], hourly.to_numpy()[216:]
    forecast = SeasonalNaive().forecast(history, horizon=24, freq="h")
    scale = metrics.seasonal_scale(history, 24)
    assert row["season_length"] == 24
    assert row["forecast_start"] == hourly.index[216]
    assert row["mae"] == pytest.approx(metrics.mae(actual, forecast.point[0]))
    assert row["mase"] == pytest.approx(metrics.mase(actual, forecast.point[0], scale))
    assert row["sql"] == pytest.approx(
        metrics.sql(actual, forecast.quantiles[0], forecast.quantile_levels, scale)
    )
    lower, upper = forecast.interval(0.8)
    assert row["coverage"] == pytest.approx(metrics.coverage(actual, lower[0], upper[0]))


def test_the_scale_uses_the_whole_history_even_when_the_context_is_cut() -> None:
    values = np.concatenate([np.zeros(20), np.arange(20.0)])
    full = backtest(Naive(), values, horizon=5, coverage_level=None)
    cut = backtest(Naive(), values, horizon=5, coverage_level=None, context_length=4)
    assert cut.windows["mae"].iloc[0] == full.windows["mae"].iloc[0]
    assert cut.windows["mase"].iloc[0] == full.windows["mase"].iloc[0]


def test_undefined_scores_are_reported_not_replaced() -> None:
    constant = np.full(30, 5.0)  # the scale is zero: MASE and SQL are undefined
    result = backtest(
        Naive(), {"flat": constant, "ramp": np.arange(30.0)}, horizon=5, coverage_level=None
    )
    summary = result.summary()
    assert np.isnan(result.per_series().loc["flat", "mase"])
    assert summary.loc["mase", "n_series"] == 1
    assert summary.loc["mase", "n_undefined"] == 1
    assert summary.loc["mae", "n_undefined"] == 0


def test_too_short_series_is_rejected_with_the_required_length() -> None:
    with pytest.raises(ContextLengthError, match=r"need at least 14"):
        backtest(Naive(), np.arange(13.0), horizon=4, n_windows=3, coverage_level=None)
    backtest(Naive(), np.arange(14.0), horizon=4, n_windows=3, coverage_level=None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 0},
        {"horizon": 2, "n_windows": 0},
        {"horizon": 2, "step": 0},
        {"horizon": 2, "season_length": 0},
    ],
)
def test_invalid_arguments_are_rejected(kwargs: dict[str, int]) -> None:
    with pytest.raises(InputValidationError):
        backtest(Naive(), np.arange(30.0), **kwargs)  # type: ignore[arg-type]


def test_coverage_needs_its_quantile_levels() -> None:
    with pytest.raises(InputValidationError, match=r"was not forecast"):
        backtest(Naive(), np.arange(30.0), horizon=2, quantile_levels=[0.5])
    backtest(Naive(), np.arange(30.0), horizon=2, quantile_levels=[0.5], coverage_level=None)


def test_compare_reports_ratios_to_the_baseline(hourly: pd.Series) -> None:
    data = {"a": hourly, "b": hourly * 3 + 5}
    results = {
        "seasonal-naive": backtest(SeasonalNaive(), data, horizon=24, n_windows=2),
        "naive": backtest(Naive(), data, horizon=24, n_windows=2),
    }
    table = compare(results, baseline="seasonal-naive", metric="mase")
    assert table.loc["seasonal-naive", "relative"] == pytest.approx(1.0)
    assert table.loc["seasonal-naive", "skill"] == pytest.approx(0.0)
    ratios = results["naive"].per_series()["mase"] / results["seasonal-naive"].per_series()["mase"]
    assert table.loc["naive", "relative"] == pytest.approx(np.exp(np.log(ratios).mean()))
    assert table.loc["naive", "relative"] > 1.0  # the daily cycle makes naive worse here
    assert table.loc["naive", "n_series"] == 2


def test_compare_rejects_results_from_different_windows(hourly: pd.Series) -> None:
    one = backtest(Naive(), hourly, horizon=24, n_windows=2)
    other = backtest(Naive(), hourly, horizon=24, n_windows=3)
    with pytest.raises(InputValidationError, match=r"same series, windows and horizon"):
        compare({"one": one, "other": other}, baseline="one")
    with pytest.raises(InputValidationError, match=r"is not one of the results"):
        compare({"one": one}, baseline="missing")
    with pytest.raises(InputValidationError, match=r"metric must be one of"):
        compare({"one": one}, baseline="one", metric="coverage")
