"""Quickstart: forecast one series with Predict.ai TSFM-1."""

import numpy as np

import predictai_tsfm as tsfm

# Four weeks of synthetic hourly observations with a daily cycle (deterministic).
rng = np.random.default_rng(0)
hours = np.arange(24 * 28)
history = 100 + 10 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 2, hours.size)

# Reads the checkpoint directory from PREDICTAI_TSFM_CHECKPOINT; nothing is downloaded.
model = tsfm.load_model("tsfm-1")
forecast = model.forecast(history, horizon=24, freq="h")

print("forecaster:", forecast.model)
print("point:", forecast.point.shape, forecast.point_statistic)
print("quantiles:", forecast.quantiles.shape, "levels", forecast.quantile_levels)
lowest, highest = forecast.quantiles[0, 0, 0], forecast.quantiles[0, 0, -1]
print(f"step 1: {forecast.point[0, 0]:.2f} ({lowest:.2f} to {highest:.2f})")
