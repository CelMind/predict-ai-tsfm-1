"""plot_forecast draws the four elements a reader needs and labels the forecaster."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import predictai_tsfm as tsfm


@pytest.fixture(autouse=True)
def _close_figures() -> None:
    yield
    plt.close("all")


def test_plot_separates_history_forecast_interval_and_actuals(hourly: pd.Series) -> None:
    history, actual = hourly[:-24], hourly[-24:]
    forecast = tsfm.SeasonalNaive().forecast(history, horizon=24)
    before = dict(matplotlib.rcParams)
    ax = tsfm.plot_forecast(history, forecast, actual=actual.to_numpy(), max_history=72)
    assert dict(matplotlib.rcParams) == before  # no global style change

    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == [
        "observed history",
        "80% prediction interval",
        "forecast (median), seasonal-naive",
        "held-out actual",
    ]
    observed, boundary, point, held_out = ax.get_lines()
    assert len(observed.get_xdata()) == 72
    assert boundary.get_xdata()[0] == observed.get_xdata()[-1]  # boundary at the last observation
    np.testing.assert_allclose(point.get_ydata(), forecast.point[0])
    np.testing.assert_allclose(held_out.get_ydata(), actual.to_numpy())
    assert min(point.get_xdata()) > max(observed.get_xdata())  # forecast lies after the history


def test_plot_without_timestamps_uses_positions() -> None:
    data = {"a": np.arange(30.0), "b": np.arange(30.0) * 2}
    forecast = tsfm.Naive().forecast(data, horizon=5)
    _, ax = plt.subplots()
    returned = tsfm.plot_forecast(data, forecast, series_id="b", coverage=None, ax=ax)
    assert returned is ax
    point = ax.get_lines()[-1]
    assert point.get_xdata().tolist() == [30, 31, 32, 33, 34]
    assert point.get_ydata().tolist() == [58.0] * 5
    assert len(ax.collections) == 0  # no interval band


def test_plot_rejects_unknown_series_and_overlong_actuals() -> None:
    forecast = tsfm.Naive().forecast(np.arange(10.0), horizon=3)
    with pytest.raises(tsfm.InputValidationError, match=r"series_id 'x' is not in both"):
        tsfm.plot_forecast(np.arange(10.0), forecast, series_id="x")
    with pytest.raises(tsfm.InputValidationError, match=r"at most 3 values"):
        tsfm.plot_forecast(np.arange(10.0), forecast, actual=np.arange(4.0))
    with pytest.raises(tsfm.InputValidationError, match=r"was not forecast"):
        tsfm.plot_forecast(np.arange(10.0), forecast, coverage=0.95)
