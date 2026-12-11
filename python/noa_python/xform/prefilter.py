# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/CubicBSplinePrefilter.hpp.
#
# Adapted, via noa, from Danny Ruijters' CubicInterpolationCUDA
# (https://github.com/DannyRuijters/CubicInterpolationCUDA):
# Copyright (c) 2008-2013, Danny Ruijters. All rights reserved.
# BSD-3-Clause style licence, http://www.dannyruijters.nl/cubicinterpolation/
"""Prefilter for cubic B-spline interpolation.

A cubic B-spline does not pass through its coefficients: at a sample it puts 2/3 of the weight
on that coefficient and 1/6 on each neighbour, so ``Interp.CUBIC_BSPLINE`` applied to raw data
smooths them. The prefilter replaces the data by the coefficients whose B-spline does pass
through the data, which turns ``Interp.CUBIC_BSPLINE`` into an interpolation.

Compared with noa: there is no output argument and no in-place form (a new array is returned),
and on the CPU the lines are filtered together, one array expression per sample along the
filtered axis. On a GPU each line is one thread of a single kernel launch per axis.
"""
from __future__ import annotations

import numpy as np

from ..backend import array_namespace, for_each_block, real_dtype, threads
from ..fft.frequency import rank_checked

# sqrt(3) - 2, the pole of the cubic B-spline.
_POLE = -0.2679491924311228
_HORIZON = 12


# One GPU thread per line, the same operations in the same order as the array expressions below.
# It is compiled without fused multiply-add, so that the result is the one NumPy gives.
_GPU_SOURCE = r"""
extern "C" __global__ void prefilter_line(
    REAL* data, long long size, long long inner, long long lines, long long horizon,
    REAL pole, REAL gain, REAL last)
{
    const long long line = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= lines)
        return;
    REAL* c = data + (line / inner) * size * inner + line % inner;
    REAL zn = pole;
    REAL total = c[0];
    for (long long n = 0; n < horizon; ++n) {
        total = total + zn * c[n * inner];
        zn = zn * pole;
    }
    REAL previous = gain * total;
    c[0] = previous;
    for (long long n = 1; n < size; ++n) {
        previous = gain * c[n * inner] + pole * previous;
        c[n * inner] = previous;
    }
    previous = last * c[(size - 1) * inner];
    c[(size - 1) * inner] = previous;
    for (long long n = size - 2; n >= 0; --n) {
        previous = pole * (previous - c[n * inner]);
        c[n * inner] = previous;
    }
}
"""
_GPU_KERNELS: dict = {}


_SMALLEST_PIECE = 8192  # lines per piece below which the CPU filter does not use threads


def _filter_axis_gpu(xp, data, axis: int, real) -> None:
    """:func:`_filter_axis` of a C-contiguous CuPy array, as one kernel launch."""
    kernel = _GPU_KERNELS.get(real.name)
    if kernel is None:
        source = _GPU_SOURCE.replace("REAL", "float" if real == np.float32 else "double")
        kernel = xp.RawKernel(source, "prefilter_line", options=("--fmad=false",))
        _GPU_KERNELS[real.name] = kernel
    t = real.type
    pole = t(_POLE)
    gain = (t(1) - pole) * (t(1) - t(1) / pole)
    size = data.shape[axis]
    # A complex array is filtered as interleaved real and imaginary lines.
    components = 2 if data.dtype.kind == "c" else 1
    inner = components * int(np.prod(data.shape[data.ndim + axis + 1:], dtype=np.int64))
    lines = components * data.size // size
    threads = 128
    kernel(
        ((lines + threads - 1) // threads,), (threads,),
        (data, np.int64(size), np.int64(inner), np.int64(lines), np.int64(min(_HORIZON, size)),
         pole, gain, t(pole / (pole - t(1)))),
    )


def _filter_axis(xp, data, axis: int, real) -> None:
    """Filter ``data`` along ``axis``, in place (noa ``BSplinePrefilter1d::filter_inplace``)."""
    if data.shape[axis] == 1:
        return  # the prefilter of a single sample is the identity (mirrored boundaries)
    if xp is not np:
        return _filter_axis_gpu(xp, data, axis, real)
    t = real.type
    # The lines are independent, so on several threads the array is cut along its longest
    # other axis and every piece is filtered on its own: the result is the same to the bit.
    axis = axis % data.ndim
    others = [other for other in range(data.ndim) if other != axis]
    if not others:
        return _filter_lines(xp.moveaxis(data, axis, 0), t)
    split = max(others, key=lambda other: data.shape[other])
    length = data.shape[split]
    # Every step of the recursion is one array operation over the lines of a piece. Threads
    # only gain when that operation is long enough to outweigh its dispatch, so a piece
    # keeps at least _SMALLEST_PIECE lines; with fewer lines than two such pieces the
    # filter runs in turn.
    lines_per_index = data.size // (data.shape[axis] * length)
    step = max(-(-length // threads()), -(-_SMALLEST_PIECE // lines_per_index))
    if step >= length:
        return _filter_lines(xp.moveaxis(data, axis, 0), t)

    def filter_piece(start: int) -> None:
        piece = [slice(None)] * data.ndim
        piece[split] = slice(start, start + step)
        _filter_lines(xp.moveaxis(data[tuple(piece)], axis, 0), t)

    for_each_block(xp, filter_piece, range(0, length, step))


def _filter_lines(c, t) -> None:
    """Filter the view ``c`` along its first axis, in place."""
    size = c.shape[0]
    # The constants are computed in the precision of the data, as noa's constexprs are.
    pole = t(_POLE)
    gain = (t(1) - pole) * (t(1) - t(1) / pole)  # the overall gain, 6

    # Causal initialisation: the sum over the samples mirrored about the first edge
    # (.. s1 s0 | s0 s1 ..), cut after min(12, size) terms.
    zn = pole
    total = c[0].copy()
    for n in range(min(_HORIZON, size)):
        total = total + zn * c[n]
        zn = t(zn * pole)
    # Causal recursion.
    previous = gain * total
    c[0] = previous
    for n in range(1, size):
        previous = gain * c[n] + pole * previous
        c[n] = previous

    # Anticausal initialisation and recursion.
    previous = (pole / (pole - t(1))) * c[size - 1]
    c[size - 1] = previous
    for n in range(size - 2, -1, -1):
        previous = pole * (previous - c[n])
        c[n] = previous


def cubic_bspline_prefilter(input, *, rank: int | None = None):
    """Prefilter so that the cubic B-spline passes through the samples (noa ``cubic_bspline_prefilter``).

    Parameters
    ----------
    input:
        Array ``(B.., [[D,] H,] W)`` of float32, float64, complex64 or complex128.
    rank:
        Number of trailing axes to filter: 1, 2 or 3. Required for 2-D and 3-D arrays; deduced
        for 1-D arrays and, by the ``BDHW`` rule, for arrays with four or more axes.

    Returns
    -------
    A new array of the same shape and dtype: the B-spline coefficients.

    Notes
    -----
    The axes are filtered one after the other, the width first, then the height, then the
    depth. Along an axis of size ``n`` the result ``c`` satisfies
    ``(c[k - 1] + 4 c[k] + c[k + 1]) / 6 == input[k]`` for ``1 <= k <= n - 2`` exactly (up to
    rounding), whatever the edges do. At the two edges it holds with ``c[-1] = c[0]`` and
    ``c[n] = c[n - 1]``, i.e. under ``Border.MIRROR``, up to the truncation of the initial sum
    after ``min(12, n)`` terms: a relative error of the order of ``0.268 ** 13`` for ``n >= 12``
    and of ``0.268 ** (n + 1)`` for axes of 2 to 11 samples. An axis of size 1 is left as it is.
    """
    xp = array_namespace(input)
    real = real_dtype(input.dtype)
    if input.size == 0:
        raise ValueError("empty array detected")
    rank = rank_checked(input.shape, rank)
    output = xp.array(input, dtype=input.dtype, order="C", copy=True)
    for axis in range(1, rank + 1):  # width, then height, then depth
        _filter_axis(xp, output, -axis, np.dtype(real))
    return output


def cubic_bspline_prefilter_1d(input):
    return cubic_bspline_prefilter(input, rank=1)


def cubic_bspline_prefilter_2d(input):
    return cubic_bspline_prefilter(input, rank=2)


def cubic_bspline_prefilter_3d(input):
    return cubic_bspline_prefilter(input, rank=3)
