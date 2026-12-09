# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/fft/core/Frequency.hpp and src/noa/runtime/core/Shape.hpp.
"""Index and frequency arithmetic for FFT layouts.

The scalar helpers take Python integers or integer arrays (NumPy or CuPy) and use only
arithmetic and ``where``, so they are exact on both backends. The centre of an axis of size
``n`` is always ``n // 2``.
"""
from __future__ import annotations

from typing import Sequence

from ..backend import array_namespace


def _where(cond, a, b):
    """``where`` for Python scalars or arrays."""
    if isinstance(cond, bool):
        return a if cond else b
    return array_namespace(cond).where(cond, a, b)


# -- shapes -------------------------------------------------------------------------------------
def rfft_shape(shape: Sequence[int]) -> tuple[int, ...]:
    """Physical shape of the half transform of an array of logical ``shape``."""
    shape = tuple(int(s) for s in shape)
    return shape[:-1] + (shape[-1] // 2 + 1,)


def shape_rank(shape: Sequence[int]) -> int:
    """Rank read from a shape under the B..DHW convention (noa ``Shape::rank``)."""
    n = len(shape)
    if n >= 3 and shape[n - 3] > 1:
        return 3
    if n >= 2 and shape[n - 2] > 1:
        return 2
    return 1


def rank_checked(shape: Sequence[int], rank: int | None = None) -> int:
    """The number of trailing axes that are transformed (noa ``Shape::rank_checked``).

    A given rank of 1, 2 or 3 is returned, limited to the number of axes. Without one, the rank
    is 1 for a 1-D shape and is read from the B..DHW convention for 4 or more axes. For 2-D and
    3-D shapes it is ambiguous (``HW`` or ``BW``?), and an error is raised.
    """
    n = len(shape)
    rank = 0 if rank is None else int(rank)
    if 1 <= rank <= 3:
        return min(rank, n)
    if rank <= 0:
        if n <= 1:
            return 1
        if n == 2:
            raise ValueError("the rank of a 2-D shape is ambiguous (BW or HW): pass rank=")
        if n == 3:
            raise ValueError("the rank of a 3-D shape is ambiguous (DHW, BHW or BBW): pass rank=")
        return shape_rank(shape)
    raise ValueError(f"rank should be 1, 2, 3 or unset, but got {rank}")


# -- frequencies --------------------------------------------------------------------------------
def highest_normalized_frequency(size: int) -> float:
    """Highest frequency, in cycles per pixel, an axis of ``size`` holds: 0.5 if even."""
    return (int(size) // 2) / int(size)


highest_fftfreq = highest_normalized_frequency


def fftshift(index, size):
    """Centred index of a non-centred index (full axis)."""
    return _where(index < (size + 1) // 2, index + size // 2, index - (size + 1) // 2)


def ifftshift(index, size):
    """Non-centred index of a centred index (full axis)."""
    return _where(index < size // 2, index + (size + 1) // 2, index - size // 2)


def index2frequency(index, size, *, centered: bool):
    """Frequency, in samples, at an index of a full axis.

    Not for the last axis of a half transform, where the index is the frequency.
    """
    if centered:
        return index - size // 2
    return _where(index < (size + 1) // 2, index, index - size)


def frequency2index(frequency, size, *, centered: bool):
    """Index of a frequency in ``[-size // 2, (size - 1) // 2]`` along a full axis."""
    if centered:
        return frequency + size // 2
    return _where(frequency < 0, frequency + size, frequency)


def to_centered_index(index, size, *, centered: bool):
    return index if centered else fftshift(index, size)


def frequency_bounds(shape: Sequence[int], *, rfft: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Lowest and highest frequency along each axis of a logical ``shape``."""
    lo = [-(int(s) // 2) for s in shape]
    hi = [(int(s) - 1) // 2 for s in shape]
    if rfft:
        lo[-1] = 0
        hi[-1] = int(shape[-1]) // 2
    return tuple(lo), tuple(hi)


def frequency_grid(shape: Sequence[int], *, xp, rfft: bool, centered: bool, sparse: bool = True):
    """Integer frequencies at every position of a spectrum, one array per axis.

    ``shape`` is the logical shape of the transformed axes only. With ``sparse`` (the default)
    the arrays broadcast against each other, like ``numpy.meshgrid(..., sparse=True)``.
    """
    rank = len(shape)
    axes = []
    for i, n in enumerate(shape):
        n = int(n)
        if rfft and i == rank - 1:
            f = xp.arange(n // 2 + 1, dtype=xp.int64)
        else:
            f = index2frequency(xp.arange(n, dtype=xp.int64), n, centered=centered)
        axes.append(f.reshape((1,) * i + (-1,) + (1,) * (rank - 1 - i)))
    if sparse:
        return tuple(axes)
    return tuple(xp.broadcast_arrays(*axes))


def fftfreq_grid(shape: Sequence[int], *, xp, rfft: bool, centered: bool, dtype="float64"):
    """Normalised frequencies (cycles per pixel), one broadcastable array per axis."""
    freqs = frequency_grid(shape, xp=xp, rfft=rfft, centered=centered)
    return tuple(f.astype(dtype) / dtype_scalar(xp, dtype, int(n)) for f, n in zip(freqs, shape))


def dtype_scalar(xp, dtype, value):
    """A scalar of exactly ``dtype``, so that NumPy 1.x does not promote or demote it."""
    return xp.asarray(value, dtype=dtype)
