"""Forecast a multivariate target panel with past and known-future covariates."""

from __future__ import annotations

import numpy as np

import predictai_tsfm as tsfm


def main() -> None:
    rng = np.random.default_rng(0)
    history_len = 24 * 14
    horizon = 24
    t = np.arange(history_len + horizon)

    temperature = 20.0 + 6.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.5, t.size)
    is_weekend = ((t // 24) % 7 >= 5).astype(np.float64)
    future_cov = np.stack([temperature, is_weekend], axis=0)
    past_cov = rng.normal(0.0, 1.0, size=(1, history_len))

    load_north = (
        100.0
        + 2.5 * temperature[:history_len]
        - 8.0 * is_weekend[:history_len]
        + rng.normal(0.0, 1.5, history_len)
    )
    load_south = (
        80.0
        + 1.8 * temperature[:history_len]
        - 5.0 * is_weekend[:history_len]
        + rng.normal(0.0, 1.2, history_len)
    )
    targets = np.stack([load_north, load_south], axis=0)

    model = tsfm.load_model("tsfm-1")
    fc = model.forecast_panel(
        targets,
        horizon=horizon,
        past_covariates=past_cov,
        future_covariates=future_cov,
        freq="h",
        ids=["load_north", "load_south"],
    )
    print("forecaster:", fc.model)
    print("point:", fc.point.shape, fc.point_statistic)
    print("quantiles:", fc.quantiles.shape)


if __name__ == "__main__":
    main()
