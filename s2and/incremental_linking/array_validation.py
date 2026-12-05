"""Array boundary validation shared by incremental-linking Rust bridges."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np

_UINT32 = np.iinfo(np.uint32)
_UINT16 = np.iinfo(np.uint16)
UINT32_MAX = int(_UINT32.max)
UINT16_MAX = int(_UINT16.max)


def _as_unsigned_1d(name: str, values: Sequence[Any] | np.ndarray, limits: np.iinfo) -> np.ndarray:
    """Return a contiguous array after validating against its unsigned dtype."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape={array.shape}")
    dtype = limits.dtype
    if array.size == 0:
        return np.zeros(0, dtype=dtype)
    maximum = int(limits.max)
    valid_range = f"{dtype.name} range [0, {maximum}]"
    if np.issubdtype(array.dtype, np.integer):
        if np.any(array < 0) or np.any(array > maximum):
            raise ValueError(f"{name} values must be in {valid_range}")
        return np.ascontiguousarray(array, dtype=dtype)
    if array.dtype != object:
        raise ValueError(f"{name} values must be integers in {valid_range}")

    checked = np.empty(array.size, dtype=dtype)
    for offset, value in enumerate(array.tolist()):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name}[{offset}] must be an integer in {valid_range}")
        integer_value = int(value)
        if not 0 <= integer_value <= maximum:
            raise ValueError(f"{name}[{offset}]={integer_value} is outside {valid_range}")
        checked[offset] = integer_value
    return checked


def as_uint32_1d(name: str, values: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Return a contiguous uint32 array without allowing wraparound casts."""
    return _as_unsigned_1d(name, values, _UINT32)


def as_uint16_1d(name: str, values: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Return a contiguous uint16 array without allowing wraparound casts."""
    return _as_unsigned_1d(name, values, _UINT16)


def as_retrieval_rank_uint16_1d(name: str, values: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Return one-based retrieval ranks as contiguous uint16 values."""

    ranks = as_uint16_1d(name, values)
    if np.any(ranks == 0):
        raise ValueError(f"{name} values must be in uint16 range [1, {UINT16_MAX}]")
    return ranks
