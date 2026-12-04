"""TSFMModel around a stub implementation: batching, ordering, limits, runtime state.

The stub (tests/doubles.py) is not a forecasting model. These tests cover what the package
does around an implementation; the release tests in tests/release cover TSFM-1 itself.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from doubles import StubImplementation, write_checkpoint
from predictai_tsfm import (
    ContextLengthError,
    HorizonError,
    InferenceError,
    InputValidationError,
    TSFMModel,
    load_model,
)


@pytest.fixture
def model(checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]) -> TSFMModel:
    pin(checkpoint)
    return load_model(checkpoint=checkpoint)


def test_weights_are_loaded_and_used(model: TSFMModel) -> None:
    # stub: point = last * multiplier (2.0); quantile = point + offset (-1, 0, 1) * step
    forecast = model.forecast([1.0, 2.0, 3.0, 4.0], horizon=3)
    assert forecast.model == "tsfm-1@test-r1"
    assert forecast.point_statistic == "median"
    assert forecast.quantile_levels == (0.1, 0.5, 0.9)
    np.testing.assert_allclose(forecast.point, [[8.0, 8.0, 8.0]])
    np.testing.assert_allclose(forecast.quantile(0.1), [[7.0, 6.0, 5.0]])
    np.testing.assert_allclose(forecast.quantile(0.9), [[9.0, 10.0, 11.0]])
    assert forecast.point.dtype == np.float32  # the precision the implementation returned


def test_capabilities_come_from_the_manifest(model: TSFMModel) -> None:
    capabilities = model.capabilities
    assert (capabilities.min_context, capabilities.max_context, capabilities.max_horizon) == (
        4,
        64,
        16,
    )
    assert capabilities.quantile_levels == (0.1, 0.5, 0.9)
    assert capabilities.accepts_missing_values is True
    assert (model.model_id, model.revision, model.device, model.dtype) == (
        "tsfm-1",
        "test-r1",
        "cpu",
        "float32",
    )


def test_limits_of_the_manifest_are_enforced(model: TSFMModel, stub: StubImplementation) -> None:
    with pytest.raises(HorizonError, match=r"exceeds the maximum of 16"):
        model.forecast(np.arange(10.0), horizon=17)
    with pytest.raises(ContextLengthError, match=r"maximum context of 64"):
        model.forecast(np.arange(65.0), horizon=1)
    with pytest.raises(ContextLengthError, match=r"fewer than the 4 observations"):
        model.forecast(np.arange(3.0), horizon=1)
    with pytest.raises(InputValidationError, match=r"0.25 is not produced"):
        model.forecast(np.arange(10.0), horizon=1, quantile_levels=[0.25])
    assert stub.calls == []  # nothing reached the network

    model.forecast(np.arange(100.0), horizon=1, context_length="max")
    assert stub.calls[-1].lengths == [64]


def test_batches_preserve_order_and_do_not_change_results(
    model: TSFMModel, stub: StubImplementation
) -> None:
    rng = np.random.default_rng(5)
    series = {f"s{i}": rng.normal(size=4 + i) for i in range(7)}
    together = model.forecast(series, horizon=4, batch_size=7)
    stub.calls.clear()
    split = model.forecast(series, horizon=4, batch_size=3)
    assert [call.n_series for call in stub.calls] == [3, 3, 1]
    assert [call.lengths for call in stub.calls] == [[4, 5, 6], [7, 8, 9], [10]]
    assert split.ids == together.ids == tuple(series)
    np.testing.assert_array_equal(split.point, together.point)
    np.testing.assert_array_equal(split.quantiles, together.quantiles)
    expected = [2.0 * np.float32(values[-1]) for values in series.values()]
    np.testing.assert_allclose(split.point[:, 0], expected, rtol=1e-6)


def test_per_call_batch_size_does_not_change_the_model(
    model: TSFMModel, stub: StubImplementation
) -> None:
    assert model.batch_size == 32
    model.forecast([np.arange(5.0)] * 4, horizon=1, batch_size=1)
    assert len(stub.calls) == 4
    assert model.batch_size == 32
    model.batch_size = 2
    stub.calls.clear()
    model.forecast([np.arange(5.0)] * 4, horizon=1)
    assert len(stub.calls) == 2
    with pytest.raises(InputValidationError, match=r"batch_size must be a positive integer"):
        model.forecast(np.arange(5.0), horizon=1, batch_size=0)


def test_inference_runs_in_eval_and_inference_mode_without_global_side_effects(
    model: TSFMModel, stub: StubImplementation
) -> None:
    default_dtype = torch.get_default_dtype()
    threads = torch.get_num_threads()
    state = torch.random.get_rng_state()
    model._module.train()  # even if someone flips the mode, forecasting restores eval
    model.forecast(np.arange(8.0), horizon=2)
    call = stub.calls[-1]
    assert call.training is False
    assert call.inference_mode is True
    assert (call.device, call.dtype) == ("cpu", "float32")
    assert all(not p.requires_grad for p in model._module.parameters())
    assert torch.is_grad_enabled()
    assert not torch.is_inference_mode_enabled()
    assert torch.get_default_dtype() == default_dtype
    assert torch.get_num_threads() == threads
    assert torch.equal(torch.random.get_rng_state(), state)


def test_repeated_forecasts_are_identical(model: TSFMModel) -> None:
    data = np.random.default_rng(2).normal(size=(3, 20))
    first = model.forecast(data, horizon=5)
    second = model.forecast(data, horizon=5)
    np.testing.assert_array_equal(first.quantiles, second.quantiles)


def test_missing_values_reach_the_implementation_as_gaps(
    model: TSFMModel, stub: StubImplementation
) -> None:
    forecast = model.forecast([1.0, 2.0, 3.0, np.nan], horizon=1)
    assert forecast.point[0, 0] == 6.0  # the stub reads the last observed value, 3.0


def test_out_of_memory_becomes_an_actionable_error(
    model: TSFMModel, stub: StubImplementation
) -> None:
    for failure in (
        torch.cuda.OutOfMemoryError("CUDA out of memory"),
        RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)"),
    ):
        stub.fail_with = failure
        with pytest.raises(InferenceError, match=r"Lower batch_size \(now 32\) or context_length"):
            model.forecast(np.arange(8.0), horizon=2)


def test_other_failures_propagate_and_no_forecast_is_substituted(
    model: TSFMModel, stub: StubImplementation
) -> None:
    stub.fail_with = RuntimeError("shape mismatch in layer 3")
    with pytest.raises(RuntimeError, match=r"shape mismatch in layer 3"):
        model.forecast(np.arange(8.0), horizon=2)
    stub.fail_with = None
    stub.wrong_shape = True
    with pytest.raises(InferenceError, match=r"for a batch"):
        model.forecast(np.arange(8.0), horizon=2)


def test_non_finite_weights_surface_as_an_inference_error(
    tmp_path: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    directory = write_checkpoint(tmp_path / "nan", multiplier=float("nan"))
    pin(directory)
    with pytest.raises(InferenceError, match=r"non-finite values"):
        load_model(checkpoint=directory).forecast(np.arange(8.0), horizon=2)


def test_float64_precision_is_applied_to_the_network(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    pin(checkpoint)
    model = load_model(checkpoint=checkpoint, dtype="float64")
    model.forecast(np.arange(8.0), horizon=1)
    assert stub.calls[-1].dtype == "float64"


@pytest.mark.accelerator
def test_accelerator_matches_cpu_within_tolerance(
    checkpoint: Path, stub: StubImplementation, pin: Callable[[Path], None]
) -> None:
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else None
    )
    if device is None:
        pytest.skip("no CUDA or MPS device on this machine")
    directory = write_checkpoint(
        checkpoint.parent / "accelerated",
        runtime={"devices": ["cpu", "cuda", "mps"], "dtypes": ["float32"]},
    )
    pin(directory)
    data = np.random.default_rng(4).normal(size=(5, 30))
    on_cpu = load_model(checkpoint=directory).forecast(data, horizon=6)
    accelerated = load_model(checkpoint=directory, device=device)
    assert accelerated.device.startswith(device)
    on_device = accelerated.forecast(data, horizon=6)
    assert stub.calls[-1].device.startswith(device)
    np.testing.assert_allclose(on_device.quantiles, on_cpu.quantiles, rtol=1e-5, atol=1e-5)
