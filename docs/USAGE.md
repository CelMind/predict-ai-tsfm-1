# Usage Reference

## Checkpoint Layout and Verification

Each frozen TSFM-1 checkpoint directory contains three files:

```text
tsfm-1-224m-v1/
├── config.json
├── manifest.json
└── model.safetensors
```

`load_model()` verifies every file's byte size and SHA-256 digest against `manifest.json`, and checks `manifest.json` against the pinned record in `src/predictai_tsfm/release.json`. Weights are loaded from `.safetensors` only (`strict=True`). No network requests are made.

```python
import predictai_tsfm as tsfm

model = tsfm.load_model(
    "tsfm-1",  # or "tsfm-1-4m", "tsfm-1-10m", "tsfm-1-28m", "tsfm-1-120m", "tsfm-1-224m"
    checkpoint="/path/to/tsfm-1-28m-v1",
    device="cpu",  # "cpu", "cuda", "cuda:0", or "mps"
    dtype="float32",  # "float32" or "bfloat16"
    batch_size=32,
    mirror_average=True,  # set False for faster single-pass inference
)
```

If `checkpoint` is omitted, `PREDICTAI_TSFM_CHECKPOINT` is read. Pass `allow_unpinned=True` only to load custom or local candidate checkpoints not listed in `release.json`.

## Data Contract

Input validation is strict: the package never imputes missing values, reorders timestamps, drops duplicates, or resamples silently.

- **Accepted univariate inputs (`model.forecast`):** 1D `numpy.ndarray`, `list[float]`, `pandas.Series`, `TimeSeries`, `SeriesCollection`, or a mapping/list of any of the above.
- **Context length:** If any input exceeds `max_context` (`32,768`), `ContextLengthError` is raised unless `context_length="max"` or an integer cap is passed explicitly.
- **Missing values:** `NaN` observations are permitted in history (`accepts_missing_values=True`), provided at least one finite observation exists.
- **Quantiles:** Available levels are the 21 `chronos21` quantiles (`0.01, 0.05, 0.10, ..., 0.90, 0.95, 0.99`). Default output returns the 9 deciles (`0.1..0.9`); `point` is the median (`0.5`).

## Multivariate Panels and Covariates

Use `model.forecast_panel()` for jointly modeled target channels and covariates:

```python
fc = model.forecast_panel(
    targets,  # (n_targets, L)
    horizon=24,
    past_covariates=past_cov,  # optional (n_past, L)
    future_covariates=future_cov,  # optional (n_future, L + horizon)
    quantile_levels=(0.1, 0.5, 0.9),
    context_length="max",
    freq="h",
    ids=["load_north", "load_south"],
)
```

`Forecast` exposes:
- `fc.point` — shape `(n_series, horizon)`
- `fc.quantiles` — shape `(n_series, horizon, n_quantiles)`
- `fc.quantile(level)` — shape `(n_series, horizon)`
- `fc.interval(coverage=0.8)` — `(lower, upper)`
- `fc.to_dataframe()` — long-format DataFrame (`series_id`, `step`, optional `timestamp`, `point`, `q<level>`)

## CSV and CLI

CSV files require a timestamp column, a target value column, and an optional series ID column.

```bash
# Forecast with a checkpoint
predictai-tsfm forecast \
  --input examples/data/hourly_synthetic.csv \
  --output forecast.csv \
  --horizon 24 \
  --checkpoint /path/to/tsfm-1-224m-v1 \
  --context-length max

# Forecast with a reference baseline (no checkpoint required)
predictai-tsfm forecast \
  --input examples/data/hourly_synthetic.csv \
  --output forecast.csv \
  --horizon 24 \
  --model seasonal-naive

# Inspect environment and pinned revisions
predictai-tsfm info
```

Exit codes: `0` success, `2` CLI usage error, `3` invalid input data, `4` checkpoint/device error, `5` inference failure.

## Evaluation and Baselines

`Naive()` and `SeasonalNaive(season_length=...)` implement the same `Forecaster` interface as `TSFMModel`.

```python
import predictai_tsfm as tsfm

series = tsfm.read_csv(
    "examples/data/daily_sales_synthetic.csv",
    timestamp_col="date",
    target_col="units",
    id_col="store",
)
table = tsfm.compare(
    {"naive": tsfm.Naive(), "seasonal-naive": tsfm.SeasonalNaive()},
    series,
    horizon=14,
    windows=4,
)
print(table)
```

Metrics (`mase`, `sql`, `wql`, `mae`, `rmse`, `smape`, `coverage`) are available in `predictai_tsfm.metrics`.

## Verification Tests

```bash
# Offline checks (lint, formatting, strict mypy, unit tests)
make check

# Release checks against a frozen checkpoint
PREDICTAI_TSFM_CHECKPOINT=/path/to/tsfm-1-224m-v1 make release-tests

# Build wheel/sdist and test in a clean isolated venv
make verify-package
```
