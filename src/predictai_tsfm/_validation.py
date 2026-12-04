"""Argument checks shared by the public entry points."""

from __future__ import annotations

from predictai_tsfm.errors import InputValidationError

__all__ = ["as_positive_int", "positive_int"]


def as_positive_int(value: object) -> int | None:
    """Return ``value`` as ``int`` if it is an integer of at least 1, else ``None``.

    Integer types of NumPy are accepted through ``__index__``; ``bool`` is not an integer here.
    """
    if isinstance(value, bool) or not hasattr(value, "__index__"):
        return None
    number = int(value.__index__())
    return number if number >= 1 else None


def positive_int(
    value: object,
    name: str,
    *,
    error: type[InputValidationError] = InputValidationError,
) -> int:
    """Return ``value`` as ``int``, or raise ``error`` if it is not an integer of at least 1."""
    number = as_positive_int(value)
    if number is None:
        raise error(f"{name} must be a positive integer, got {value!r}.")
    return number
