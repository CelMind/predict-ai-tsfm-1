"""PyTorch-specific helpers: device and precision selection and safe weight loading.

This is the only module that imports ``torch`` and ``safetensors``, and it is imported only
when a checkpoint is loaded. Importing ``predictai_tsfm`` therefore never initialises an
accelerator. Nothing here changes global PyTorch state (seeds, default dtype, threads).
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

from predictai_tsfm.errors import (
    CheckpointIntegrityError,
    IncompatibleCheckpointError,
    UnsupportedConfigurationError,
)

__all__ = ["OUT_OF_MEMORY_ERRORS", "load_weights", "resolve_device", "resolve_dtype"]

_DEVICE = re.compile(r"^(cpu|mps|cuda(:\d+)?)$")
_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}

#: Exception types PyTorch raises when an accelerator runs out of memory.
OUT_OF_MEMORY_ERRORS: tuple[type[BaseException], ...] = (torch.cuda.OutOfMemoryError,)


def resolve_device(device: object) -> torch.device:
    """Return the requested device, or raise if it cannot be used.

    Accepted values are ``"cpu"``, ``"cuda"``, ``"cuda:<index>"`` and ``"mps"``. A device
    that is not available raises; there is no fallback to another device.
    """
    if not isinstance(device, str) or not _DEVICE.match(device):
        raise UnsupportedConfigurationError(
            f"device must be 'cpu', 'cuda', 'cuda:<index>' or 'mps', got {device!r}."
        )
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise UnsupportedConfigurationError(
                f"device={device!r} was requested but CUDA is not available in this PyTorch "
                "installation. Install a CUDA build of PyTorch or pass device='cpu'; the "
                "device is never changed for you."
            )
        index: int | None = torch.device(device).index
        if index is not None and index >= torch.cuda.device_count():
            raise UnsupportedConfigurationError(
                f"device={device!r} does not exist; {torch.cuda.device_count()} CUDA "
                "device(s) are visible."
            )
    if device == "mps" and not torch.backends.mps.is_available():
        raise UnsupportedConfigurationError(
            "device='mps' was requested but the Metal backend is not available (it needs "
            "macOS on Apple silicon and a PyTorch build with MPS). Pass device='cpu'; the "
            "device is never changed for you."
        )
    return torch.device(device)


def resolve_dtype(dtype: str, supported: tuple[str, ...]) -> torch.dtype:
    """Return the requested floating-point precision if the checkpoint supports it."""
    if dtype not in supported:
        raise UnsupportedConfigurationError(
            f"dtype={dtype!r} is not supported by this checkpoint (supported: "
            f"{list(supported)}). Precision is never changed for you."
        )
    return _DTYPES[dtype]


def load_weights(module: torch.nn.Module, weights_path: Path) -> None:
    """Load a ``.safetensors`` state dictionary into ``module``, requiring an exact match.

    Raises:
        CheckpointIntegrityError: If the file is not a valid safetensors file.
        IncompatibleCheckpointError: If the tensors do not match the network exactly
            (missing, unexpected or differently shaped parameters).
    """
    try:
        state = load_file(str(weights_path), device="cpu")
    except (SafetensorError, OSError) as exc:
        raise CheckpointIntegrityError(
            f"{weights_path.name} cannot be read as a safetensors file: {exc}"
        ) from exc
    try:
        module.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise IncompatibleCheckpointError(
            f"The weights in {weights_path.name} do not match the network built from the "
            f"checkpoint configuration: {exc}"
        ) from exc
