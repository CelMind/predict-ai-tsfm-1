"""Offline unit tests for the standalone TSFM-1 Hybrid DHF architecture."""

from __future__ import annotations

import numpy as np
import torch

from predictai_tsfm._architecture import CHRONOS_LEVELS, TSFM1Implementation, TSFM1Network
from predictai_tsfm._implementations import available_implementations, get_implementation
from predictai_tsfm.series import TimeSeries


def _tiny_config() -> dict[str, object]:
    return {
        "architecture": "hybrid_dhf_v1",
        "width": 32,
        "repeat": 1,
        "patch": 16,
        "head_dim": 16,
        "cross_heads": 2,
        "ffn_hidden": 64,
        "max_horizon_patches": 8,
    }


def test_implementation_is_registered() -> None:
    assert "tsfm1_dhf_v1" in available_implementations()
    impl = get_implementation("tsfm1_dhf_v1")
    assert isinstance(impl, TSFM1Implementation)


def test_tiny_network_univariate_and_panel_shapes() -> None:
    torch.manual_seed(0)
    impl = TSFM1Implementation()
    net = impl.build(_tiny_config()).eval()
    assert isinstance(net, TSFM1Network)

    rng = np.random.default_rng(0)
    s1 = TimeSeries(id="a", values=10.0 + rng.normal(0, 1, 64), freq="h")
    s2 = TimeSeries(id="b", values=20.0 + rng.normal(0, 1, 48), freq="h")
    point, quantiles = impl.predict(
        net,
        [s1, s2],
        horizon=16,
        quantile_levels=(0.1, 0.5, 0.9),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert point.shape == (2, 16)
    assert quantiles.shape == (2, 16, 3)
    assert np.isfinite(quantiles).all()
    assert (np.diff(quantiles, axis=-1) >= -1e-6).all()

    L, H = 64, 16
    targets = np.abs(rng.normal(10.0, 2.0, (2, L)))
    targets[0, 10] = np.nan
    past_cov = rng.normal(0.0, 1.0, (1, L))
    future_cov = rng.normal(0.0, 1.0, (2, L + H))
    p_mv, q_mv = impl.predict_panel(
        net,
        targets,
        horizon=H,
        quantile_levels=CHRONOS_LEVELS,
        past_covariates=past_cov,
        future_covariates=future_cov,
        sample_rate_hz=1.0 / 3600.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert p_mv.shape == (2, H)
    assert q_mv.shape == (2, H, 21)
    assert np.isfinite(q_mv).all()
    assert (q_mv >= 0.0).all()
