# Predict.ai TSFM-1

Standalone inference, validation, and evaluation package for the **Predict.ai TSFM-1** family of probabilistic time-series foundation models from CelMind Labs.

All five models (`4M`, `10M`, `28M`, `120M`, `224M`) share one unified architecture and training recipe, support context lengths up to 32,768 steps, output 21 calibrated quantile levels (`0.01` to `0.99`), and handle univariate series, joint multivariate panels, missing values (`NaN`), past covariates, and known-future covariates.

## Models

| Revision | Inference Params | Weights (fp32) | Layers (`T+C`) | Width (`d`) | Context | Horizon |
|---|---:|---:|---:|---:|---:|---:|
| `tsfm-1-4m-v1` | `3,872,072` | `15.5 MB` | `8T + 4C` | `168` | `32,768` | `720` |
| `tsfm-1-10m-v1` | `9,987,584` | `40.0 MB` | `12T + 6C` | `224` | `32,768` | `720` |
| `tsfm-1-28m-v1` | `26,882,648` | `107.5 MB` | `12T + 6C` | `368` | `32,768` | `720` |
| `tsfm-1-120m-v1` | `120,384,032` | `481.6 MB` | `24T + 12C` | `560` | `32,768` | `720` |
| `tsfm-1-224m-v1` *(default)* | `223,698,432` | `894.8 MB` | `24T + 12C` | `768` | `32,768` | `720` |

Every checkpoint is stored in `.safetensors` format and verified against its SHA-256 manifest pinned in [`src/predictai_tsfm/release.json`](src/predictai_tsfm/release.json). See [`MODEL_CARD.md`](MODEL_CARD.md) for full digests and architecture details.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/CelMind/predict-ai-tsfm-1.git
cd predict-ai-tsfm-1
python -m pip install .
```

Optional extras:

```bash
python -m pip install ".[plot]"   # matplotlib plotting
python -m pip install ".[dev]"    # pytest, mypy, ruff, build
```

## Quickstart

### Univariate forecasting

```python
import numpy as np
import predictai_tsfm as tsfm

rng = np.random.default_rng(0)
t = np.arange(24 * 28)
history = 100.0 + 10.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 2.0, t.size)

model = tsfm.load_model("tsfm-1", checkpoint="/path/to/tsfm-1-224m-v1", device="cpu")
fc = model.forecast(history, horizon=24, freq="h")

print(fc.point.shape)  # (1, 24)
print(
    fc.quantiles.shape
)  # (1, 24, 9) deciles by default; pass quantile_levels for any subset of 21 levels
lo, hi = fc.interval(0.8)  # q0.1 and q0.9
```

Any of the five revisions can be loaded directly with `model_id="tsfm-1"` or with its size alias (`"tsfm-1-4m"`, `"tsfm-1-10m"`, `"tsfm-1-28m"`, `"tsfm-1-120m"`, `"tsfm-1-224m"`). Setting `PREDICTAI_TSFM_CHECKPOINT` avoids passing `checkpoint=...`.

### Multivariate panels and covariates

```python
fc = model.forecast_panel(
    targets,  # shape (n_targets, L)
    horizon=24,
    past_covariates=past_cov,  # optional, shape (n_past, L)
    future_covariates=future_cov,  # optional, shape (n_future, L + horizon)
    freq="h",
)
```

### Command line

```bash
predictai-tsfm forecast \
  --input examples/data/hourly_synthetic.csv \
  --output forecast.csv \
  --horizon 24 \
  --checkpoint /path/to/tsfm-1-224m-v1 \
  --context-length max
```

Pass `--model seasonal-naive` or `--model naive` to run reference baselines without a checkpoint. See [`docs/USAGE.md`](docs/USAGE.md) for full CLI and Python API documentation.

## Benchmarks

Evaluated at 32,768 context length across three public benchmarks (`fev-bench` 100 tasks, `GIFT-Eval` 97 configurations, `TIME` 98 tasks) using the default TSFM-1 inference pipeline.

| Model | `fev-bench` (`100/100`) | `GIFT-Eval` (`97/97`, `skill / MASE / CRPS`) | `TIME` (`MASE / CRPS`) |
|---|---:|---:|---:|
| `tsfm-1-4m-v1` | `49.38%` | `0.3185` (`0.681 / 0.466`) | `0.6584 / 0.5544` |
| `tsfm-1-10m-v1` | `50.16%` | `0.3296` (`0.670 / 0.457`) | `0.6485 / 0.5439` |
| `tsfm-1-28m-v1` | `50.83%` | `0.3344` (`0.666 / 0.456`) | `0.6442 / 0.5401` |
| `tsfm-1-120m-v1` | `51.09%` | `0.3395` (`0.660 / 0.451`) | `0.6368 / 0.5330` |
| `tsfm-1-224m-v1` | `51.37%` | `0.3413` (`0.659 / 0.452`) | `~0.637 / 0.533`* |

\* `tsfm-1-224m-v1` measured across 89/98 `TIME` tasks (`×1.0004` MASE / `×1.0007` CRPS relative to `tsfm-1-120m-v1`).

## Documentation and Tests

- [`MODEL_CARD.md`](MODEL_CARD.md) — architecture, training recipe, benchmark details, checkpoint SHA-256 manifests, limitations.
- [`docs/USAGE.md`](docs/USAGE.md) — Python API, multivariate/covariate contract, checkpoint verification, evaluation, CLI.
- `make check` runs `ruff`, `mypy --strict`, and the offline `pytest` suite.
- `PREDICTAI_TSFM_CHECKPOINT=/path/to/checkpoint make release-tests` runs numerical parity and contract checks against a frozen checkpoint.

## License

Licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)** for both source code and model weights. See [`LICENSE`](LICENSE). For commercial licensing, contact `hello@celmind.com`.
