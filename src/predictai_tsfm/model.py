"""Loading verified TSFM-1 checkpoints and forecasting univariate or multivariate series."""

from __future__ import annotations

import copy
import json
import os
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from predictai_tsfm._implementations import Implementation, get_implementation
from predictai_tsfm._validation import positive_int
from predictai_tsfm.base import (
    DEFAULT_QUANTILE_LEVELS,
    Capabilities,
    Forecaster,
    _validate_horizon,
    _validate_levels,
)
from predictai_tsfm.checkpoint import read_manifest, resolve_checkpoint_dir, verify_files
from predictai_tsfm.errors import (
    CheckpointIntegrityError,
    ContextLengthError,
    IncompatibleCheckpointError,
    InferenceError,
    InputValidationError,
    MissingValuesError,
    TSFMWarning,
    UnsupportedConfigurationError,
)
from predictai_tsfm.forecast import Forecast
from predictai_tsfm.manifest import Manifest, release_record
from predictai_tsfm.series import TimeSeries

if TYPE_CHECKING:
    import torch

__all__ = ["TSFMModel", "load_model"]

_MODEL_ALIASES: dict[str, str] = {
    "tsfm-1-4m": "tsfm-1-4m-v1",
    "tsfm-1-10m": "tsfm-1-10m-v1",
    "tsfm-1-28m": "tsfm-1-28m-v1",
    "tsfm-1-120m": "tsfm-1-120m-v1",
    "tsfm-1-224m": "tsfm-1-224m-v1",
}


class TSFMModel(Forecaster):
    """A loaded TSFM-1 checkpoint in evaluation mode.

    Obtain instances via :func:`load_model`. Supports both univariate batches
    (:meth:`forecast`) and joint multivariate panels with optional past and
    known-future covariates (:meth:`forecast_panel`).
    """

    def __init__(
        self,
        *,
        manifest: Manifest,
        implementation: Implementation,
        module: torch.nn.Module,
        device: torch.device,
        dtype: torch.dtype,
        dtype_name: str,
        batch_size: int,
        mirror_average: bool = True,
    ) -> None:
        self._manifest = manifest
        self._implementation = implementation
        self._module = module
        self._device = device
        self._dtype = dtype
        self._dtype_name = dtype_name
        self.batch_size = positive_int(batch_size, "batch_size")
        self.mirror_average = bool(mirror_average)
        if hasattr(self._module, "mirror_average"):
            self._module.mirror_average = self.mirror_average  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"TSFMModel(model_id={self.model_id!r}, revision={self.revision!r}, "
            f"device={self.device!r}, dtype={self.dtype!r}, batch_size={self.batch_size}, "
            f"mirror_average={self.mirror_average})"
        )

    @property
    def name(self) -> str:
        """Model identifier and revision recorded in each :class:`Forecast`."""
        return f"{self._manifest.model_id}@{self._manifest.revision}"

    @property
    def model_id(self) -> str:
        """Model identifier of the checkpoint."""
        return self._manifest.model_id

    @property
    def revision(self) -> str:
        """Immutable revision of the checkpoint."""
        return self._manifest.revision

    @property
    def checkpoint_digest(self) -> str:
        """SHA-256 digest over the checkpoint files."""
        return self._manifest.digest

    @property
    def manifest(self) -> Manifest:
        """Validated checkpoint manifest."""
        return self._manifest

    @property
    def device(self) -> str:
        """Device holding the weights (e.g. ``'cpu'``, ``'cuda:0'``, ``'mps'``)."""
        return str(self._device)

    @property
    def dtype(self) -> str:
        """Floating-point precision of the loaded weights."""
        return self._dtype_name

    @property
    def capabilities(self) -> Capabilities:
        """Limits declared in the checkpoint manifest."""
        spec = self._manifest.spec
        defaults = tuple(
            lv
            for lv in DEFAULT_QUANTILE_LEVELS
            if any(abs(lv - k) < 1e-9 for k in spec.quantile_levels)
        )
        return Capabilities(
            min_context=spec.min_context,
            max_context=spec.max_context,
            max_horizon=spec.max_horizon,
            quantile_levels=spec.quantile_levels,
            default_quantile_levels=defaults or spec.quantile_levels,
            point_statistic=spec.point_statistic,
            accepts_missing_values=spec.accepts_missing_values,
        )

    def forecast(
        self,
        series: Any,
        horizon: int,
        *,
        quantile_levels: Sequence[float] | None = None,
        context_length: int | Literal["max"] | None = None,
        freq: str | pd.offsets.BaseOffset | None = None,
        batch_size: int | None = None,
    ) -> Forecast:
        """Forecast one or more univariate series independently."""
        target = self
        if batch_size is not None:
            target = copy.copy(self)
            target.batch_size = positive_int(batch_size, "batch_size")
        return Forecaster.forecast(
            target,
            series,
            horizon,
            quantile_levels=quantile_levels,
            context_length=context_length,
            freq=freq,
        )

    def forecast_panel(
        self,
        targets: np.ndarray | Sequence[Sequence[float]],
        horizon: int,
        *,
        past_covariates: np.ndarray | Sequence[Sequence[float]] | None = None,
        future_covariates: np.ndarray | Sequence[Sequence[float]] | None = None,
        quantile_levels: Sequence[float] | None = None,
        context_length: int | Literal["max"] | None = None,
        freq: str | None = None,
        ids: Sequence[Any] | None = None,
        mirror_average: bool | None = None,
    ) -> Forecast:
        """Jointly forecast a multivariate target panel with optional covariates.

        Args:
            targets: 2D array of shape ``(n_targets, L)`` (or 1D ``(L,)`` for a single target).
                ``NaN`` indicates missing observations.
            horizon: Number of future steps to forecast.
            past_covariates: Optional 2D array of shape ``(n_past, L)`` observed only over the
                history.
            future_covariates: Optional 2D array of shape ``(n_future, L + horizon)`` observed
                over both history and forecast horizon.
            quantile_levels: Subset of ``capabilities.quantile_levels``; defaults to deciles.
            context_length: ``None``, an integer, or ``"max"``.
            freq: Optional pandas frequency alias (e.g. ``"h"``, ``"15min"``, ``"D"``) used for
                the sampling-rate feature and calendar period detection.
            ids: Optional sequence of length ``n_targets`` naming each target channel.
            mirror_average: Override ``self.mirror_average`` for this call.
        """
        import torch

        from predictai_tsfm._architecture import interval_seconds
        from predictai_tsfm._runtime import OUT_OF_MEMORY_ERRORS

        caps = self.capabilities
        steps = _validate_horizon(horizon, caps.max_horizon)
        levels = _validate_levels(quantile_levels, caps)

        tgt = np.asarray(targets, dtype=np.float64)
        if tgt.ndim == 1:
            tgt = tgt[None, :]
        if tgt.ndim != 2 or tgt.shape[0] < 1 or tgt.shape[1] < 1:
            raise InputValidationError(
                f"targets must be a non-empty 1D or 2D numeric array, got shape {tgt.shape}."
            )
        V, L = int(tgt.shape[0]), int(tgt.shape[1])

        pc: np.ndarray | None = None
        if past_covariates is not None:
            pc = np.asarray(past_covariates, dtype=np.float64)
            if pc.ndim == 1:
                pc = pc[None, :]
            if pc.ndim != 2 or pc.shape[1] != L:
                raise InputValidationError(
                    f"past_covariates must have shape (n_past, {L}), got {pc.shape}."
                )

        fc: np.ndarray | None = None
        if future_covariates is not None:
            fc = np.asarray(future_covariates, dtype=np.float64)
            if fc.ndim == 1:
                fc = fc[None, :]
            if fc.ndim != 2 or fc.shape[1] < L + steps:
                raise InputValidationError(
                    f"future_covariates must have shape (n_future, >= {L + steps}), got {fc.shape}."
                )
            fc = fc[:, : L + steps]

        keep: int | None
        if context_length is None:
            keep = None
        elif context_length == "max":
            keep = caps.max_context
        else:
            keep = positive_int(context_length, "context_length", error=ContextLengthError)
            if caps.max_context is not None and keep > caps.max_context:
                raise ContextLengthError(
                    f"context_length={keep} exceeds max_context={caps.max_context}."
                )

        if keep is not None and keep < L:
            cut = L - keep
            tgt = tgt[:, cut:]
            if pc is not None:
                pc = pc[:, cut:]
            if fc is not None:
                fc = fc[:, cut:]
            L = keep
        elif caps.max_context is not None and caps.max_context < L:
            raise ContextLengthError(
                f"Panel length {L} exceeds max_context={caps.max_context}; "
                "pass context_length='max' or an integer cap explicitly."
            )

        if caps.min_context > L:
            raise ContextLengthError(f"Panel length {L} is below min_context={caps.min_context}.")
        if np.isnan(tgt).all(axis=1).any():
            raise MissingValuesError("At least one target channel has no finite observations.")

        if ids is None:
            series_ids: tuple[Any, ...] = tuple(f"target_{i}" for i in range(V))
        else:
            series_ids = tuple(ids)
            if len(series_ids) != V:
                raise InputValidationError(f"ids has length {len(series_ids)}, expected {V}.")

        iv = interval_seconds(freq)
        rate_hz = (1.0 / iv) if (iv is not None and iv > 0) else 1.0

        predict_panel = getattr(self._implementation, "predict_panel", None)
        if predict_panel is None:
            raise UnsupportedConfigurationError(
                f"Implementation {self._manifest.implementation!r} does not support "
                "multivariate panels."
            )

        self._module.eval()
        with torch.inference_mode():
            try:
                point, quantiles = predict_panel(
                    self._module,
                    tgt,
                    steps,
                    levels,
                    past_covariates=pc,
                    future_covariates=fc,
                    sample_rate_hz=rate_hz,
                    mirror_average=self.mirror_average
                    if mirror_average is None
                    else mirror_average,
                    device=self._device,
                    dtype=self._dtype,
                )
            except OUT_OF_MEMORY_ERRORS as exc:
                raise InferenceError(
                    f"{self.device} ran out of memory forecasting panel ({V}x{L})."
                ) from exc

        point, quantiles = self._check_output(point, quantiles, V, steps, len(levels))
        return Forecast(
            ids=series_ids,
            point=point,
            point_statistic=caps.point_statistic,
            quantiles=quantiles,
            quantile_levels=levels,
            timestamps=(None,) * V,
            model=self.name,
        )

    def _predict(
        self, contexts: Sequence[TimeSeries], horizon: int, quantile_levels: tuple[float, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        from predictai_tsfm._runtime import OUT_OF_MEMORY_ERRORS

        points: list[np.ndarray] = []
        quantiles: list[np.ndarray] = []
        self._module.eval()
        if hasattr(self._module, "mirror_average"):
            self._module.mirror_average = self.mirror_average  # type: ignore[assignment]
        with torch.inference_mode():
            for start in range(0, len(contexts), self.batch_size):
                batch = contexts[start : start + self.batch_size]
                try:
                    point, quantile = self._implementation.predict(
                        self._module,
                        batch,
                        horizon,
                        quantile_levels,
                        device=self._device,
                        dtype=self._dtype,
                    )
                except OUT_OF_MEMORY_ERRORS as exc:
                    raise self._out_of_memory(len(batch), batch) from exc
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        raise self._out_of_memory(len(batch), batch) from exc
                    raise
                point = np.asarray(point)
                quantile = np.asarray(quantile)
                expected = (len(batch), horizon, len(quantile_levels))
                if point.shape != expected[:2] or quantile.shape != expected:
                    raise InferenceError(
                        f"{self.name} returned point {point.shape} and quantiles "
                        f"{quantile.shape} for a batch; expected {expected[:2]} and {expected}."
                    )
                points.append(point)
                quantiles.append(quantile)
        return np.concatenate(points, axis=0), np.concatenate(quantiles, axis=0)

    def _out_of_memory(self, n_series: int, batch: Sequence[TimeSeries]) -> InferenceError:
        longest = max(len(item) for item in batch)
        return InferenceError(
            f"{self.device} ran out of memory forecasting {n_series} series of up to "
            f"{longest} observations. Lower batch_size (now {self.batch_size}) or "
            "context_length, or use a device with more memory."
        )


def load_model(
    model_id: str = "tsfm-1",
    *,
    checkpoint: str | os.PathLike[str] | None = None,
    revision: str | None = None,
    device: str = "cpu",
    dtype: str | None = None,
    batch_size: int = 32,
    mirror_average: bool = True,
    allow_unpinned: bool = False,
) -> TSFMModel:
    """Load a verified TSFM-1 checkpoint from a local directory.

    Args:
        model_id: ``"tsfm-1"`` (accepts any of the five pinned sizes) or a specific size
            alias (``"tsfm-1-4m"``, ``"tsfm-1-10m"``, ``"tsfm-1-28m"``, ``"tsfm-1-120m"``,
            ``"tsfm-1-224m"``).
        checkpoint: Path to the checkpoint directory; defaults to ``PREDICTAI_TSFM_CHECKPOINT``.
        revision: Optional revision assertion (e.g. ``"tsfm-1-224m-v1"``).
        device: ``"cpu"``, ``"cuda"``, ``"cuda:<index>"``, or ``"mps"``.
        dtype: Supported precision; defaults to the checkpoint manifest's first listed dtype.
        batch_size: Series per forward pass for univariate batches.
        mirror_average: Average predictions on ``x`` and ``-x`` (default ``True``).
        allow_unpinned: Accept checkpoints not pinned in ``release.json`` (still SHA-256 verified).
    """
    record = release_record()
    expected_revision = revision
    if model_id in _MODEL_ALIASES:
        alias_rev = _MODEL_ALIASES[model_id]
        if expected_revision is not None and expected_revision != alias_rev:
            raise InputValidationError(
                f"model_id={model_id!r} implies revision {alias_rev!r}, conflicting with "
                f"revision={expected_revision!r}."
            )
        expected_revision = alias_rev
    elif model_id != record.model_id:
        valid = [record.model_id, *sorted(_MODEL_ALIASES)]
        raise InputValidationError(f"Unknown model_id {model_id!r}; expected one of {valid}.")

    batch_size = positive_int(batch_size, "batch_size")
    directory = resolve_checkpoint_dir(checkpoint)
    manifest = read_manifest(directory)

    if manifest.model_id != record.model_id:
        raise IncompatibleCheckpointError(
            f"Checkpoint in {str(directory)!r} is for model {manifest.model_id!r}, not "
            f"{record.model_id!r}."
        )
    if expected_revision is not None and manifest.revision != expected_revision:
        raise IncompatibleCheckpointError(
            f"revision={expected_revision!r} was requested but the checkpoint in "
            f"{str(directory)!r} is revision {manifest.revision!r}."
        )
    pinned = record.revisions.get(manifest.revision)
    if pinned is None:
        if not allow_unpinned:
            known = sorted(record.revisions) or "none"
            raise IncompatibleCheckpointError(
                f"Checkpoint revision {manifest.revision!r} is not listed in the release "
                f"record of this version of predictai-tsfm (known revisions: {known}). "
                "Pass allow_unpinned=True to override."
            )
        warnings.warn(
            f"Checkpoint revision {manifest.revision!r} is not pinned by this version of "
            "predictai-tsfm; verified against its own manifest only.",
            TSFMWarning,
            stacklevel=2,
        )
    elif pinned.to_dict() != manifest.to_dict():
        raise CheckpointIntegrityError(
            f"The manifest of revision {manifest.revision!r} in {str(directory)!r} differs "
            "from the one pinned by this version of predictai-tsfm."
        )

    implementation = get_implementation(manifest.implementation)
    if manifest.runtime.framework != "torch":
        raise IncompatibleCheckpointError(
            f"Checkpoint requires framework {manifest.runtime.framework!r}; "
            "only PyTorch is supported."
        )
    dtype_name = manifest.runtime.dtypes[0] if dtype is None else dtype

    from predictai_tsfm import _runtime

    torch_dtype = _runtime.resolve_dtype(dtype_name, manifest.runtime.dtypes)
    torch_device = _runtime.resolve_device(device)
    if torch_device.type not in manifest.runtime.devices:
        warnings.warn(
            f"Revision {manifest.revision!r} was validated on {list(manifest.runtime.devices)}, "
            f"not on {torch_device.type!r}; results on this device are not covered by the "
            "release checks.",
            TSFMWarning,
            stacklevel=2,
        )

    verify_files(directory, manifest)
    try:
        config = json.loads((directory / manifest.config_file).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointIntegrityError(
            f"{manifest.config_file} cannot be read as JSON: {exc}"
        ) from exc
    if not isinstance(config, dict):
        raise CheckpointIntegrityError(f"{manifest.config_file} must hold a JSON object.")

    module = implementation.build(config)
    _runtime.load_weights(module, directory / manifest.weights_file)
    count = sum(parameter.numel() for parameter in module.parameters())
    if count != manifest.spec.parameter_count:
        raise IncompatibleCheckpointError(
            f"Network has {count} parameters but manifest records {manifest.spec.parameter_count}."
        )
    try:
        module = module.to(device=torch_device, dtype=torch_dtype)
    except (RuntimeError, TypeError) as exc:
        raise UnsupportedConfigurationError(
            f"Cannot place network on device={device!r} with dtype={dtype_name!r}: {exc}"
        ) from exc
    module.requires_grad_(False)
    module.eval()
    return TSFMModel(
        manifest=manifest,
        implementation=implementation,
        module=module,
        device=torch_device,
        dtype=torch_dtype,
        dtype_name=dtype_name,
        batch_size=batch_size,
        mirror_average=mirror_average,
    )
