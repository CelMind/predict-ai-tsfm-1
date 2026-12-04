"""Metric definitions against values computed by hand, including the undefined cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from predictai_tsfm import metrics


def test_seasonal_scale() -> None:
    history = np.array([1.0, 4.0, 2.0, 8.0])
    assert metrics.seasonal_scale(history, 1) == pytest.approx((3 + 2 + 6) / 3)
    assert metrics.seasonal_scale(history, 2) == pytest.approx((1 + 4) / 2)
    assert math.isnan(metrics.seasonal_scale(history, 4))  # no pair four steps apart
    with_gap = np.array([1.0, np.nan, 2.0, 8.0])
    assert metrics.seasonal_scale(with_gap, 1) == pytest.approx(6.0)  # only (2, 8) is a pair
    with pytest.raises(ValueError, match=r"at least 1"):
        metrics.seasonal_scale(history, 0)


def test_mae_and_mase() -> None:
    actual = np.array([10.0, 12.0, np.nan, 9.0])
    point = np.array([11.0, 10.0, 50.0, 9.0])
    assert metrics.mae(actual, point) == pytest.approx(1.0)  # the unobserved step is left out
    assert metrics.mase(actual, point, scale=2.0) == pytest.approx(0.5)


@pytest.mark.parametrize("scale", [0.0, math.nan, -1.0])
def test_scaled_metrics_are_undefined_for_a_degenerate_scale(scale: float) -> None:
    actual, point = np.array([1.0, 2.0]), np.array([1.5, 2.5])
    assert math.isnan(metrics.mase(actual, point, scale))
    assert math.isnan(metrics.sql(actual, point[:, None], [0.5], scale))


def test_metrics_are_undefined_without_observed_actuals() -> None:
    actual = np.array([np.nan, np.nan])
    forecast = np.zeros(2)
    assert math.isnan(metrics.mae(actual, forecast))
    assert math.isnan(metrics.wql(actual, forecast[:, None], [0.5]))
    assert math.isnan(metrics.coverage(actual, forecast, forecast))


def test_sql_is_twice_the_mean_pinball_loss_over_the_scale() -> None:
    actual = np.array([10.0, 20.0])
    quantiles = np.array([[8.0, 13.0], [22.0, 24.0]])  # levels 0.1 and 0.9
    # pinball: step 0 -> 0.1 * 2 = 0.2 and 0.1 * 3 = 0.3; step 1 -> 0.9 * 2 = 1.8 and 0.1 * 4 = 0.4
    expected = 2 * (0.2 + 0.3 + 1.8 + 0.4) / 4
    assert metrics.sql(actual, quantiles, [0.1, 0.9], scale=1.0) == pytest.approx(expected)
    assert metrics.sql(actual, quantiles, [0.1, 0.9], scale=4.0) == pytest.approx(expected / 4)


def test_sql_of_the_median_alone_equals_mase() -> None:
    rng = np.random.default_rng(3)
    actual, median = rng.normal(size=12), rng.normal(size=12)
    assert metrics.sql(actual, median[:, None], [0.5], scale=0.7) == pytest.approx(
        metrics.mase(actual, median, scale=0.7)
    )


def test_wql() -> None:
    actual = np.array([10.0, -20.0])
    quantiles = np.array([[8.0], [-16.0]])  # level 0.5: pinball 1.0 and 2.0
    assert metrics.wql(actual, quantiles, [0.5]) == pytest.approx(2 * (1.0 + 2.0) / 30.0)
    assert math.isnan(metrics.wql(np.zeros(2), quantiles, [0.5]))  # zero denominator


def test_coverage_counts_bounds_as_inside() -> None:
    actual = np.array([1.0, 2.0, 3.0, np.nan])
    lower = np.array([1.0, 2.5, 0.0, 0.0])
    upper = np.array([1.0, 3.0, 3.0, 9.0])
    assert metrics.coverage(actual, lower, upper) == pytest.approx(2 / 3)


def test_relative_score_is_a_geometric_mean_of_ratios() -> None:
    scores = {"a": 0.5, "b": 2.0, "c": 1.0}
    baseline = {"a": 1.0, "b": 1.0, "c": 4.0}
    result = metrics.relative_score(scores, baseline)
    assert result.geometric_mean_ratio == pytest.approx((0.5 * 2.0 * 0.25) ** (1 / 3))
    assert result.skill == pytest.approx(1 - result.geometric_mean_ratio)
    assert (result.n_tasks, result.n_clipped, result.excluded) == (3, 0, ())


def test_relative_score_reports_exclusions_and_clipping() -> None:
    scores = {"ok": 1.0, "undefined": math.nan, "perfect": 0.0, "huge": 1e6}
    baseline = {
        "ok": 2.0,
        "undefined": 1.0,
        "perfect": 1.0,
        "huge": 1.0,
        "missing": 1.0,
        "zero_baseline": 0.0,
    }
    result = metrics.relative_score(scores, baseline)
    assert set(result.excluded) == {"undefined", "missing", "zero_baseline"}
    assert result.n_tasks == 3
    assert result.n_clipped == 2  # 0 -> 0.01 and 1e6 -> 100
    assert result.geometric_mean_ratio == pytest.approx((0.5 * 0.01 * 100.0) ** (1 / 3))

    unclipped = metrics.relative_score(scores, baseline, clip=None)
    assert "perfect" in unclipped.excluded  # log(0) is not averaged without clipping

    empty = metrics.relative_score({}, {"a": 1.0})
    assert math.isnan(empty.skill)
    assert empty.n_tasks == 0
