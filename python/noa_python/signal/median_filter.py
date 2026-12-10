# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/MedianFilter.hpp.
"""Median filter with a 1-D, square or cubic window.

What noa computes, and so what this module computes:

- **Window.** One number, ``window_size``, is the number of elements of the window along every
  filtered axis: ``W`` (rank 1), ``H`` and ``W`` (rank 2), ``D``, ``H`` and ``W`` (rank 3). The
  window holds ``window_size ** rank`` elements and is centred on the output element: with
  ``halo = window_size // 2``, ``output[i]`` is the median of ``input[i - halo .. i + halo]`` on
  each filtered axis. Axes in front of the filtered ones are batch axes and are never mixed.
- **Median.** The element of rank ``n // 2`` of the ``n`` sorted window elements (noa:
  ``std::nth_element``). ``n`` is odd, so this is the median and it is always one of the window
  elements: nothing is averaged, and integers stay integers.
- **Window size rules.** ``window_size <= 1`` (0 and negative numbers included) returns a copy of
  the input, before anything else is checked. Above that, only odd sizes are accepted. A window
  larger than the axis is allowed.
- **Borders.** ``Border.REFLECT`` (the default): the index is reflected about the edge element,
  ``(d c b | a b c d | c b a)``, by noa's ``index_at``, as many times as needed; an axis of size
  1 reads its only element. ``Border.ZERO``: elements outside the array are zeros, and these
  zeros **take part in the median** (they are not left out of the window). No other border is
  available.
- **Precision.** The output has the dtype of the input. noa sorts 1- and 2-byte types in a
  4-byte scratch type (int32, uint32, float32) and casts the selected element back; that
  changes no value, and is done here too.
- **NaN.** Not defined: noa selects with ``std::nth_element`` and ``operator<``, which have no
  defined result with NaN in the window. Here the backend's ``partition`` decides (NaN sorts
  last).

noa has a CPU path (selection in a scratch buffer per thread) and a GPU path (an exchange sort
in shared memory, compiled for windows up to 21, 11 and 5 elements per axis at rank 1, 2 and 3,
and an error above). Both select the same element, so one implementation stands for both here,
and the GPU limits on the window do not apply.

Memory: the windows are materialised for a block of output elements at a time, at most
``_CHUNK_ELEMENTS`` window elements per block (or one line/plane of the output, whichever is
larger), plus one padded copy of the input.

Not ported: the output argument (the result is a new array, with the shape of the input, so
noa's broadcast of an input batch axis of 1 to a larger output batch does not arise),
``CompileOptions``, and the ``MedianFilterOptions`` struct, whose members are the
``window_size`` and ``border=`` arguments here.
"""
from __future__ import annotations

import operator

import numpy as np

from ..backend import array_namespace
from ..xform.interpolation import Border, index_at
from .filter_spectrum import checked_rank

__all__ = [
    "median_filter",
    "median_filter_1d",
    "median_filter_2d",
    "median_filter_3d",
]

#: Largest number of window elements gathered at once (16.8 million: 64 MB in single precision).
_CHUNK_ELEMENTS = 1 << 24


def _scratch_dtype(dtype) -> np.dtype:
    # MedianFilter.hpp, launch_median_filter: types of fewer than 4 bytes are sorted as i32, u32 or f32.
    dtype = np.dtype(dtype)
    if dtype.itemsize >= 4:
        return dtype
    return np.dtype({"i": np.int32, "u": np.uint32, "f": np.float32}[dtype.kind])


def _padded(xp, x, rank: int, halo: int, border: Border):
    """``x`` with ``halo`` more elements on both sides of its last ``rank`` axes (a new array)."""
    nb = x.ndim - rank
    if border is Border.REFLECT:
        # Gather every index a window can reach, once per axis.
        for a in range(rank):
            n = x.shape[nb + a]
            indices = index_at(Border.REFLECT, n, xp.arange(-halo, n + halo))
            x = xp.take(x, indices, axis=nb + a)
        return x
    out = xp.zeros(tuple(x.shape[:nb]) + tuple(n + 2 * halo for n in x.shape[nb:]), dtype=x.dtype)
    out[(slice(None),) * nb + tuple(slice(halo, halo + n) for n in x.shape[nb:])] = x
    return out


def _chunk_steps(n_lead: int, n_first: int, per_cell: int, budget: int) -> tuple:
    """Block sizes along the flattened batch axis and the first filtered axis.

    ``per_cell`` window elements are needed per element of those two axes. The product of the two
    steps and ``per_cell`` is at most ``budget``, except that a block is never smaller than one
    cell.
    """
    cells = max(1, int(budget) // max(1, per_cell))
    if cells >= n_first:
        return max(1, min(n_lead, cells // n_first)), n_first
    return 1, cells


def median_filter(input, window_size: int, *, rank: int | None = None, border: Border | str = Border.REFLECT):
    """1-D, 2-D or 3-D median filter (noa ``median_filter<RANK>``).

    Parameters
    ----------
    input:
        ``((B..,) W)``, ``((B..,) H, W)`` or ``((B..,) D, H, W)`` array of integers or
        floating-points.
    window_size:
        Number of elements of the window along each of the last ``rank`` axes. 1 or less returns
        a copy of the input; otherwise it should be odd.
    rank:
        Number of trailing axes to filter (a template argument in noa). Without it, it is 1 for
        a 1-D array and is read from the shape by the ``B..DHW`` rule for arrays with four or
        more axes: ``(1, 1, H, W)`` has rank 2.
    border:
        ``Border.REFLECT`` (the default, as in noa) or ``Border.ZERO``.

    Returns
    -------
    A new array with the shape and the dtype of the input.
    """
    xp = array_namespace(input)
    rank = checked_rank(input.shape, rank)
    if np.dtype(input.dtype).kind not in "iuf":  # noa: "integers or floating-points" (nt::scalar)
        raise TypeError(f"input should hold integers or floating-points, but got input:dtype={input.dtype}")
    window = operator.index(window_size)

    # noa tests this first, before the arrays, the parity of the window and the border.
    if window <= 1:
        return input.copy()

    if input.size == 0:
        raise ValueError("Empty array detected")
    if window % 2 != 1:
        raise ValueError(f"Only odd windows are currently supported, but got window_size={window}")
    border = Border.parse(border)
    if border not in (Border.ZERO, Border.REFLECT):
        # MedianFilter.hpp, median_filter: for another border noa returns without writing its
        # output (the panic that follows the two branches is not reached). Refused here.
        raise NotImplementedError(
            f"The border mode should be {Border.ZERO!r} or {Border.REFLECT!r}, but got {border!r}"
        )

    nb = input.ndim - rank
    ranked = tuple(input.shape[nb:])
    halo = window // 2
    n_window = window**rank
    kth = n_window // 2

    padded = _padded(xp, input, rank, halo, border)
    padded = padded.reshape((-1,) + tuple(padded.shape[nb:]))
    n_lead, n_first, rest = padded.shape[0], ranked[0], ranked[1:]
    out = xp.empty((n_lead,) + ranked, dtype=input.dtype)
    scratch_dtype = _scratch_dtype(input.dtype)

    per_cell = n_window * int(np.prod(rest, dtype=np.int64))
    step_lead, step_first = _chunk_steps(n_lead, n_first, per_cell, _CHUNK_ELEMENTS)
    offsets = list(np.ndindex(*((window,) * rank)))  # row-major order of the window, as noa loads it
    for m0 in range(0, n_lead, step_lead):
        m1 = min(n_lead, m0 + step_lead)
        for a0 in range(0, n_first, step_first):
            a1 = min(n_first, a0 + step_first)
            scratch = xp.empty((m1 - m0, a1 - a0) + rest + (n_window,), dtype=scratch_dtype)
            for j, w in enumerate(offsets):
                src = (slice(m0, m1), slice(a0 + w[0], a1 + w[0]))
                src += tuple(slice(w[k], w[k] + ranked[k]) for k in range(1, rank))
                scratch[..., j] = padded[src]
            scratch.partition(kth, axis=-1)  # in place
            out[m0:m1, a0:a1] = scratch[..., kth]  # noa: static_cast<output_value_type>
            del scratch
    return out.reshape(input.shape)


def median_filter_1d(input, window_size: int, *, border: Border | str = Border.REFLECT):
    """:func:`median_filter` with a window of ``window_size`` elements along the last axis."""
    return median_filter(input, window_size, rank=1, border=border)


def median_filter_2d(input, window_size: int, *, border: Border | str = Border.REFLECT):
    """:func:`median_filter` with a square window over the last two axes."""
    return median_filter(input, window_size, rank=2, border=border)


def median_filter_3d(input, window_size: int, *, border: Border | str = Border.REFLECT):
    """:func:`median_filter` with a cubic window over the last three axes."""
    return median_filter(input, window_size, rank=3, border=border)
