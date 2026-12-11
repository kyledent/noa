# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Whole-array operations of noa's runtime that NumPy and CuPy do not give with noa's semantics:
``median``, ``normalize`` and ``extract_subregions`` (noa ``runtime/Reduce.hpp``,
``runtime/Subregion.hpp``).

Most of noa's runtime (reductions, element-wise operators, indexing) is what the array library
already does and is not ported. These three are here because their results depend on choices
noa makes: the precision the statistics are accumulated in, the formula of the variance, and the
border of a subregion that leaves the array.

Functions return new arrays; noa writes into an output argument.
"""
from __future__ import annotations

import enum
from typing import Sequence

import numpy as np

from .backend import array_namespace
from .xform.interpolation import Border, index_at

_REAL = (np.float16, np.float32, np.float64)
_COMPLEX = (np.complex64, np.complex128)


class Norm(enum.IntEnum):
    """Normalization mode of :func:`normalize`. The order is noa's."""

    #: Set the ``[min, max]`` range to ``[0, 1]``.
    MIN_MAX = 0
    #: Set the mean to 0 and the standard deviation to 1.
    MEAN_STD = 1
    #: Set the L2-norm to 1.
    L2 = 2
    #: Set the mean to 0 and the L2-norm to 1.
    MEAN_L2 = 3

    @classmethod
    def parse(cls, value: "Norm | str | int") -> "Norm":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls[value.upper()]
        return cls(int(value))


def median(input):
    """The median of all the elements of an array (noa ``median``).

    Returns a NumPy scalar of the dtype of ``input`` (real floating point or integer). With an
    even number of elements it is the sum of the two middle elements divided by two, computed in
    the dtype of the array: for integers the sum may wrap and the division truncates towards
    zero, as in the C++.

    The array is not modified (noa's ``overwrite`` option is not ported). NaNs are not handled:
    noa's selection does not define where they go, and neither does this function.
    """
    xp = array_namespace(input)
    if input.size == 0:
        raise ValueError("empty array detected")
    if input.dtype.kind not in "fiu":
        raise TypeError(f"median takes real floating-point or integer arrays, but got {input.dtype}")
    count = int(input.size)
    flat = input.reshape(-1)
    upper = count // 2
    if count % 2:
        return _host_scalar(xp.partition(flat, upper)[upper])
    parted = xp.partition(flat, (upper - 1, upper)) if xp is np else xp.sort(flat)
    low, high = _host_scalar(parted[upper - 1]), _host_scalar(parted[upper])
    dtype = input.dtype
    if dtype.kind == "f":
        return dtype.type(dtype.type(low + high) / dtype.type(2))
    # C++: static_cast<T>(low + high) / T{2}: the sum is cast back to T (it may wrap), then divided
    # as integers (the quotient truncates towards zero).
    total = np.array(int(low) + int(high)).astype(dtype).item()
    return dtype.type(abs(total) // 2 * (1 if total >= 0 else -1))


def _host_scalar(value):
    """A 0-d device or host array as a NumPy scalar."""
    return value.get()[()] if hasattr(value, "get") else np.asarray(value)[()]


def normalize(input, *, mode: Norm | str = Norm.MEAN_STD, axis: int | Sequence[int] | None = None, ddof: int = 0):
    """Normalize an array (noa ``normalize``).

    Parameters
    ----------
    input:
        float16, float32, float64, complex64 or complex128 array. ``Norm.MIN_MAX`` takes real
        arrays only.
    mode:
        ``Norm.MIN_MAX``: ``(x - min) / (max - min)``. ``Norm.MEAN_STD``: ``(x - mean) / std``.
        ``Norm.L2``: ``x / sqrt(sum |x|^2)``. ``Norm.MEAN_L2``: ``(x - mean) / norm`` with the
        centred norm ``sqrt(sum |x|^2 - |sum x|^2 / n)``.
    axis:
        The axes that are reduced to get the statistics: each remaining index is normalized on
        its own (noa's ``ReduceAxes``). ``None`` (default): the whole array is one set.
        noa's ``normalize_per_batch`` is ``axis`` = every axis but the first.
    ddof:
        Delta degrees of freedom of the variance, 0 (default, the population variance) or 1.
        Only used by ``Norm.MEAN_STD``.

    Returns
    -------
    A new array of the shape and dtype of ``input``.

    Notes
    -----
    The precision is noa's, and it depends on ``axis``:

    - the sums are always accumulated in double precision, and the variance is
      ``(sum |x|^2 - |sum x|^2 / n) / (n - ddof)``, not the mean of the squared deviations;
    - ``Norm.L2`` squares the elements in the precision of the array before summing them; the two
      ``MEAN`` modes convert them to double precision first;
    - with ``axis=None`` the mean, the deviation and the norms stay in double precision, the
      subtraction and the division are done in double precision, and the result is then
      converted to the dtype of the array;
    - with ``axis`` given, the means and the norms are first converted to the dtype of the array
      and the subtraction and the division are done in that precision;
    - ``Norm.MIN_MAX`` works in the dtype of the array throughout.

    Nothing guards a constant input: the deviation, the centred norm or the range is then zero
    (or, from rounding, slightly negative before the square root) and the result is infinite or
    NaN, as in noa. noa's ``accurate`` option (Kahan summation) is not ported: the sums are the
    pairwise double-precision sums of the array library either way.
    """
    xp = array_namespace(input)
    mode = Norm.parse(mode)
    if input.size == 0:
        raise ValueError("empty array detected")
    if input.dtype not in _REAL + _COMPLEX:
        raise TypeError(f"normalize takes floating-point or complex arrays, but got {input.dtype}")
    if ddof not in (0, 1):
        raise ValueError(f"ddof should be 0 or 1, but got {ddof}")
    is_complex = input.dtype.kind == "c"
    whole = axis is None
    if whole:
        axes = tuple(range(input.ndim))
    else:
        axes = tuple(sorted({int(a) % input.ndim for a in ((axis,) if isinstance(axis, int) else axis)}))
        if not axes:
            raise ValueError("axis should name at least one axis, or be None for the whole array")
    count = 1
    for a in axes:
        count *= int(input.shape[a])
    dtype = input.dtype
    real = np.dtype(np.float32 if dtype == np.complex64 else np.float64) if is_complex else dtype

    if mode is Norm.MIN_MAX:
        if is_complex:
            raise TypeError("Norm.MIN_MAX takes real arrays")
        lowest = input.min(axis=axes, keepdims=True)
        highest = input.max(axis=axes, keepdims=True)
        return ((input - lowest) / (highest - lowest)).astype(dtype, copy=False)

    wide = np.dtype(np.complex128 if is_complex else np.float64)
    if mode is Norm.L2:
        squared = input.real * input.real + input.imag * input.imag if is_complex else input * input
        norm = xp.sqrt(squared.astype(np.float64).sum(axis=axes, keepdims=True))
        if whole:
            return (input.astype(wide) / norm).astype(dtype)
        return (input / norm.astype(real)).astype(dtype, copy=False)

    values = input.astype(wide)
    total = values.sum(axis=axes, keepdims=True)
    total_squared = (values.real * values.real + values.imag * values.imag if is_complex else values * values).sum(
        axis=axes, keepdims=True)
    mean = total / count
    centred = total_squared - (total.real * total.real + total.imag * total.imag if is_complex else total * total) / count
    scale = xp.sqrt(centred / (count - ddof)) if mode is Norm.MEAN_STD else xp.sqrt(centred)
    if whole:
        return ((values - mean) / scale).astype(dtype)
    return ((input - mean.astype(dtype)) / scale.astype(real)).astype(dtype, copy=False)


def normalize_per_batch(input, *, mode: Norm | str = Norm.MEAN_STD, ddof: int = 0):
    """Normalize every element of the first axis on its own (noa ``normalize_per_batch``)."""
    if input.ndim < 2:
        raise ValueError("normalize_per_batch needs a batch axis and one more axis at least")
    return normalize(input, mode=mode, axis=tuple(range(1, input.ndim)), ddof=ddof)


def extract_subregions(input, origins, subregion_shape: Sequence[int], *, border: Border | str = Border.ZERO,
                       border_value=0):
    """Extract subregions of an array at the given origins (noa ``extract_subregions``).

    Parameters
    ----------
    input:
        ``(...)`` array of N axes to extract from.
    origins:
        ``(b, N)`` integers: for every subregion, the index in ``input`` of its first element,
        in the order of the axes. A subregion may lie partly or wholly outside the array.
        A NumPy array or a sequence is accepted whatever ``input`` is.
    subregion_shape:
        The N sizes of a subregion.
    border:
        What the elements outside the array are: ``Border.ZERO`` (default), ``VALUE``, ``CLAMP``,
        ``PERIODIC``, ``MIRROR`` or ``REFLECT``. ``Border.NOTHING`` is not accepted: in noa it
        leaves those elements of the output as they were, and there is no output to leave here.
    border_value:
        The constant of ``Border.VALUE``.

    Returns
    -------
    A new array ``(b, *subregion_shape)`` of the dtype of ``input``.
    """
    xp = array_namespace(input)
    border = Border.parse(border)
    if border is Border.NOTHING:
        raise ValueError("Border.NOTHING is not supported: this function returns a new array")
    if input.size == 0:
        raise ValueError("empty array detected")
    n = input.ndim
    subregion_shape = tuple(int(s) for s in subregion_shape)
    if len(subregion_shape) != n or any(s <= 0 for s in subregion_shape):
        raise ValueError(f"subregion_shape should be {n} positive sizes, but got {subregion_shape}")
    origins = origins.get() if hasattr(origins, "get") else np.asarray(origins)
    if origins.ndim != 2 or origins.shape[1] != n or origins.dtype.kind not in "iu":
        raise ValueError(f"origins should be (b, {n}) integers, but got shape {origins.shape} of {origins.dtype}")
    count = int(origins.shape[0])

    indices, valid = [], None
    for axis in range(n):
        raw = origins[:, axis].astype(np.int64)[:, None] + np.arange(subregion_shape[axis], dtype=np.int64)[None, :]
        size = int(input.shape[axis])
        if border in (Border.ZERO, Border.VALUE):
            inside = (raw >= 0) & (raw < size)
            mapped = np.clip(raw, 0, size - 1)
        else:
            inside = None
            mapped = index_at(border, size, raw)
        shape = [count] + [1] * n
        shape[axis + 1] = subregion_shape[axis]
        indices.append(xp.asarray(mapped.reshape(shape)))
        if inside is not None:
            inside = inside.reshape(shape)
            valid = inside if valid is None else valid & inside
    output = input[tuple(indices)]
    if valid is not None:
        fill = input.dtype.type(border_value) if border is Border.VALUE else input.dtype.type(0)
        output = xp.where(xp.asarray(np.broadcast_to(valid, (count,) + subregion_shape)), output, fill)
    return xp.ascontiguousarray(output)
