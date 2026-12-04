# Predict.ai TSFM-1 Model Card

## Overview

Predict.ai TSFM-1 is a family of five pretrained probabilistic time-series forecasting models (`4M`, `10M`, `28M`, `120M`, `224M`) trained from random initialization by CelMind Labs. All five sizes share the same architecture, tokenization, scaling, quantile head, and four-stage training recipe.

## Architecture

- **Input scaling (`CausalZScaler`):** Patch-aware running Welford z-score (`patch=16`, `ddof=1`, `arcsinh` tail squash, `min_scale=1e-6`, binary-series bypass). Known-future covariates are standardized once over their full known span (`history + horizon`).
- **Tokenization (`PatchTokenizer`):** Fixed patch size `16` (`3` per-step features: standardized value, missingness indicator, `log10(interval_s) / 7`), embedded via a SiLU residual MLP (`2*d` hidden width). Missing patches after series onset remain attendable.
- **Positional encoding:** Split partial RoPE (`theta=10000`, `rotary_frac=0.5`, token-unit coordinates).
- **Backbone (`Hybrid DHF`):** `repeat` repeated groups (`4`, `6`, `6`, `12`, `12`). Each group contains five pre-RMSNorm CompleteP-scaled (`ms = 8 / (5 * repeat)`) residual blocks:
  1. Causal temporal attention (`QK-RMSNorm`, sigmoid output gate)
  2. SwiGLU FFN (`hidden = round8(2.67 * d)`)
  3. Causal temporal attention
  4. Cross-variate attention (`QK-RMSNorm`, sigmoid output gate, asymmetric target/covariate mask, known-future firewall)
  5. SwiGLU FFN
- **Self-echo and input view:** Causal autocorrelation period extraction (`2` lags, `8`-cycle robust seasonal profile, significance shrinkage `3.0`, linear copy gate underneath `arcsinh`) and causal step-wise ridge regression on up to `16` known-future covariates (`ridge=0.01`).
- **Forecasting head:** Patch quantile residual MLP outputting 21 non-uniform quantiles (`0.01, 0.05, 0.10, ..., 0.90, 0.95, 0.99`) with monotonic `cumsum_gap` parameterization.
- **Inference pipeline:** Built-in inference processing applies non-negative clipping, quantile capping (`10000 * scale`), mirror averaging (`0.5 * (f(x) - flip(f(-x)))`), co-origin panel chunking and correlated-neighbor context, guarded bounded first-difference forecasting, recurring special-date and national-holiday adjustments, resetting-counter replay, and integer rounding automatically on every forecast call.

## Family Specifications

| Revision | Inference Params | Width (`d`) | Groups | Time / Cross Layers | `head_dim` | Cross Heads | FFN Hidden |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tsfm-1-4m-v1` | `3,872,072` | `168` | `4` | `8T + 4C` | `32` | `4` | `448` |
| `tsfm-1-10m-v1` | `9,987,584` | `224` | `6` | `12T + 6C` | `32` | `4` | `600` |
| `tsfm-1-28m-v1` | `26,882,648` | `368` | `6` | `12T + 6C` | `64` | `8` | `984` |
| `tsfm-1-120m-v1` | `120,384,032` | `560` | `12` | `24T + 12C` | `64` | `8` | `1,496` |
| `tsfm-1-224m-v1` | `223,698,432` | `768` | `12` | `24T + 12C` | `64` | `8` | `2,048` |

## Training Summary

All five models were trained from random weights through the same four-stage curriculum:
1. **Stage 1 (synthetic warm-up):** Synthetic multivariate/univariate panels up to `8,192` context with `NorMuon (wd=0)`.
2. **Stage 2 (main pretraining):** Continuous `NorMuon (wd=0)` on mixed real public time series and synthetic panels (`512..8,192` context, variable-length DHF tiling, dense auxiliary origin grading, balanced multivariate couplings, cloud burst and synoptic weather-load synthetic panels).
3. **Stage 3 (long-context extension):** `NorMuon (wd=0)` on `prior32` windows (`512..32,768` context).
4. **Stage 4 (annealing):** `AdamW (lr=4e-4, beta2=0.95, wd=0)` on `prior32` windows (`55%` synthetic / `45%` real).

None of the public benchmark evaluation datasets (`fev-bench`, `GIFT-Eval`, `TIME`) were included in training.

## Frozen Checkpoint Digests

All weights are exported in `float32` `.safetensors` format (active inference parameters only; training-only auxiliary parameters removed) and verified to match the reference training runtime within `<= 3.5e-5` max absolute difference across univariate, multivariate, and covariate test cases (`0.00e+00` on univariate).

| Revision | `model.safetensors` Bytes | Manifest Digest (`sha256`) |
|---|---:|---|
| `tsfm-1-4m-v1` | `15,501,248` | `84c3bed1c8758c8f2cf8df0977382d59bfa58ba60385e7fb673e40c7cdc4cc90` |
| `tsfm-1-10m-v1` | `39,969,208` | `2e8da04d9a7a303e9e3072d36ee27b10e71677ba4d326361061d9b3e83b39968` |
| `tsfm-1-28m-v1` | `107,549,592` | `b6f70b2100a3fedcc89f5fda0d9549b94dd9b2519b0b1a06fb23b55df9e0925e` |
| `tsfm-1-120m-v1` | `481,573,336` | `b9b0aaf5da870e8c6baf17e29492a97432a4f968642b1aaeadc09f60e2159103` |
| `tsfm-1-224m-v1` | `894,831,008` | `5346a12b370d6f8e62b196b616d55f47bd4ce4460d83c9a7b1784949ac71d11d` |

## Evaluation Summary

All scores below are measured at `max_context=32768` using the default TSFM-1 inference pipeline.

- **`fev-bench` (100 tasks, skill vs seasonal naive, higher is better):**
  - `49.38%` (`4M`) · `50.16%` (`10M`) · `50.83%` (`28M`) · `51.09%` (`120M`) · `51.37%` (`224M`)
- **`GIFT-Eval` (97 configs, skill = `1 - gmean(MASE / naive)`, higher is better):**
  - `0.3185` (`4M`, `0.681 / 0.466`) · `0.3296` (`10M`, `0.670 / 0.457`) · `0.3344` (`28M`, `0.666 / 0.456`) · `0.3395` (`120M`, `0.660 / 0.451`) · `0.3413` (`224M`, `0.659 / 0.452`)
- **`TIME` (98 tasks, geometric mean vs seasonal naive, lower is better):**
  - `0.6584 / 0.5544` (`4M`) · `0.6485 / 0.5439` (`10M`) · `0.6442 / 0.5401` (`28M`) · `0.6368 / 0.5330` (`120M`) · `~0.637 / 0.533` (`224M`, 89/98 completed)

## Intended Use and Limitations

- Intended for research and non-commercial forecasting of regularly sampled numeric time series.
- Forecasts extrapolate historical patterns and provided covariates; they do not model unrepresented structural breaks or interventions.
- Prediction intervals are nominal quantile estimates and do not provide guaranteed finite-sample coverage; validate empirical coverage via backtesting on target data.
- Very short low-frequency panels (`L < 64`, e.g., monthly/quarterly macro series) can lose fine resolution under fixed `patch=16` tokenization.

## License

Code and model weights are licensed under **CC BY-NC 4.0** (non-commercial open source). See [`LICENSE`](LICENSE). Contact `hello@celmind.com` for commercial use.
