# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/FourierInterpolationCorrection.hpp.
"""Real-space correction for the interpolation kernel applied to a Fourier transform.

Interpolating a Fourier transform convolves it with the interpolation kernel, so the inverse
transform of the result is the wanted image multiplied by the inverse transform of the kernel.
This module divides a real-space array by that response:

    u        = (index - center) / shape              per axis, in cycles ("normalised coordinates")
    sinc     = prod over the axes of sin(pi * u) / (pi * u)       (1 where u == 0)
    response = sinc        for Interp.NEAREST
               sinc ** 2   for Interp.LINEAR
               sinc ** 4   for Interp.CUBIC_BSPLINE
    output   = input / response

The correction can be applied to the interpolated output, or to the input before it is
transformed and interpolated. Only these three methods (and their ``_FAST`` variants) are
supported, as in noa.

The coordinates and the response are computed in the precision of the array, as in noa.

Inherited from the C++ (see the test that pins it): the default centre is recognised by
comparing the centre, *after* its cast to the precision of the array, with the largest value of
that precision, while the default is the largest double. For float32 arrays the comparison
never holds, so the documented default (``n // 2``) is not applied there: the cast is out of
range. ``center=None`` with a float32 array therefore raises ``NotImplementedError``; pass the
centre explicitly. float64 arrays have the documented default.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..backend import array_namespace
from ..fft.frequency import rank_checked
from .interpolation import Interp

__all__ = [
    "fourier_interpolation_correction",
    "fourier_interpolation_correction_2d",
    "fourier_interpolation_correction_3d",
]


def fourier_interpolation_correction(
    input,
    *,
    interp: Interp | str,
    rank: int | None = None,
    center: Sequence[float] | None = None,
    shape: Sequence[int] | None = None,
    output_shape: Sequence[int] | None = None,
):
    """Correct inverse Fourier transform(s) for the kernel of a Fourier-space interpolation
    (noa ``fourier_interpolation_correction``).

    Parameters
    ----------
    input:
        ``(B.., [[D,] H,] W)`` real array(s), float32 or float64.
    interp:
        The method that was (or will be) used to interpolate the Fourier transform:
        NEAREST, LINEAR or CUBIC_BSPLINE.
    rank:
        Number of trailing axes that were transformed: 1, 2 or 3. Without it the rank is read
        from the shape as in ``fft.rank_checked`` (ambiguous, hence an error, for 2-D and 3-D
        shapes).
    center:
        Centre of the correction, one value per transformed axis: the real-space centre about
        which the Fourier interpolation happened. ``n // 2`` of each axis by default (float64
        arrays only; see the module docstring).
    shape:
        Logical shape of the Fourier transform in which the interpolation happened, one size
        per transformed axis; a size of 0 or less means the size of the array. The array's
        shape by default.
    output_shape:
        Full shape to which ``input`` is broadcast first; the input's by default.

    Returns
    -------
    A new array of the dtype of ``input``.
    """
    xp = array_namespace(input)
    interp = Interp.parse(interp)
    if not interp.is_almost_any(Interp.NEAREST, Interp.LINEAR, Interp.CUBIC_BSPLINE):
        raise ValueError(f"{interp.name} is currently not supported")
    interp = interp.erase_fast()
    dtype = input.dtype
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"expected a float32 or float64 array, but got {dtype}")
    if output_shape is not None:
        input = xp.broadcast_to(input, tuple(int(s) for s in output_shape))
    if input.size == 0:
        raise ValueError("empty array detected")
    r = rank_checked(tuple(input.shape), rank)
    first = input.ndim - r
    sizes = [int(s) for s in input.shape[first:]]

    if center is None:
        if dtype == np.float32:
            raise NotImplementedError(
                "noa does not apply the default centre to float32 arrays (the largest double is "
                "cast to float32 before it is compared); pass center= explicitly"
            )
        centers = [dtype.type(s // 2) for s in sizes]
    else:
        centers = [dtype.type(c) for c in np.asarray(center, dtype=np.float64).reshape(-1)]
        if len(centers) != r:
            raise ValueError(f"center should have {r} values, but got {len(centers)}")

    extents = list(sizes)
    if shape is not None:
        shape = [int(s) for s in shape]
        if len(shape) != r:
            raise ValueError(f"shape should have {r} sizes, but got {len(shape)}")
        extents = [s if s > 0 else n for s, n in zip(shape, sizes)]

    # sinc(pi * u) per axis, multiplied outermost axis first (noa's product is a left fold).
    pi = dtype.type(np.pi)
    sinc = None
    for axis, (size, c, extent) in enumerate(zip(sizes, centers, extents)):
        u = (xp.arange(size, dtype=dtype) - c) / dtype.type(extent)
        x = pi * u
        zero = x == 0
        line = xp.where(zero, dtype.type(1), xp.sin(x) / xp.where(zero, dtype.type(1), x))
        view = [1] * r
        view[axis] = size
        line = line.astype(dtype, copy=False).reshape(view)
        sinc = line if sinc is None else sinc * line
    if interp is Interp.NEAREST:
        response = sinc
    elif interp is Interp.LINEAR:
        response = sinc * sinc
    else:
        sinc2 = sinc * sinc
        response = sinc2 * sinc2
    return (input / response).astype(dtype, copy=False)


def fourier_interpolation_correction_2d(
    input,
    *,
    interp: Interp | str,
    center: Sequence[float] | None = None,
    shape: Sequence[int] | None = None,
    output_shape: Sequence[int] | None = None,
):
    """:func:`fourier_interpolation_correction` of ``(B.., H, W)`` arrays (``rank=2``)."""
    if input.ndim < 2:
        raise ValueError(f"expected an array with 2 or more axes, but got {input.ndim}")
    return fourier_interpolation_correction(
        input, interp=interp, rank=2, center=center, shape=shape, output_shape=output_shape
    )


def fourier_interpolation_correction_3d(
    input,
    *,
    interp: Interp | str,
    center: Sequence[float] | None = None,
    shape: Sequence[int] | None = None,
    output_shape: Sequence[int] | None = None,
):
    """:func:`fourier_interpolation_correction` of ``(B.., D, H, W)`` arrays (``rank=3``)."""
    if input.ndim < 3:
        raise ValueError(f"expected an array with 3 or more axes, but got {input.ndim}")
    return fourier_interpolation_correction(
        input, interp=interp, rank=3, center=center, shape=shape, output_shape=output_shape
    )
