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
and the lines are filtered together, one array expression per sample along the filtered axis.
"""
from __future__ import annotations

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import rank_checked

# sqrt(3) - 2, the pole of the cubic B-spline.
_POLE = -0.2679491924311228
_HORIZON = 12


def _filter_axis(xp, data, axis: int, real) -> None:
    """Filter ``data`` along ``axis``, in place (noa ``BSplinePrefilter1d::filter_inplace``)."""
    c = xp.moveaxis(data, axis, 0)  # a view: writing to it writes to data
    size = c.shape[0]
    if size == 1:
        return  # the prefilter of a single sample is the identity (mirrored boundaries)
    t = real.type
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
