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

The coordinates and the response are computed in the precision of the array, as in noa. The
default centre is ``n // 2`` along each axis.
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

    if xp is not np:  # one kernel launch: the same operations in the same order
        return _correct_gpu(xp, input, r, sizes, centers, extents, interp)
    return _correct_arrays(xp, input, r, sizes, centers, extents, interp)


_GPU_SOURCE = r"""
// One thread per element. sizes, centres and extents of the corrected axes are right-aligned
// (size 1, centre 0, extent 1 for a missing axis, whose sinc is then exactly 1 and is not multiplied).
extern "C" __global__ void correct(
    const REAL* input, REAL* output, long long total, int rank, int power,
    long long size0, long long size1, long long size2,
    REAL centre0, REAL centre1, REAL centre2, REAL extent0, REAL extent1, REAL extent2)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long sizes[3] = {size0, size1, size2};
    const REAL centres[3] = {centre0, centre1, centre2};
    const REAL extents[3] = {extent0, extent1, extent2};
    const long long p = e % (size0 * size1 * size2);
    const long long index[3] = {p / (size1 * size2), (p / size2) % size1, p % size2};
    const REAL pi = (REAL)3.14159265358979323846;
    REAL sinc = (REAL)1;
    for (int i = 0; i < rank; ++i) {
        const int j = 3 - rank + i;
        const REAL u = ((REAL)index[j] - centres[j]) / extents[j];
        const REAL x = pi * u;
        const REAL line = x == (REAL)0 ? (REAL)1 : REAL_SIN(x) / x;
        sinc = i == 0 ? line : sinc * line;
    }
    REAL response = sinc;
    if (power >= 2)
        response = sinc * sinc;
    if (power == 4)
        response = response * response;
    output[e] = input[e] / response;
}
"""
_GPU_KERNELS: dict = {}


def _correct_gpu(xp, input, r, sizes, centers, extents, interp):
    dtype = input.dtype
    kernel = _GPU_KERNELS.get(dtype.name)
    if kernel is None:
        single = dtype == np.dtype(np.float32)
        source = (_GPU_SOURCE.replace("REAL_SIN", "sinf" if single else "sin")
                  .replace("REAL", "float" if single else "double"))
        kernel = _GPU_KERNELS[dtype.name] = xp.RawKernel(source, "correct", options=("--fmad=false",))
    data = xp.ascontiguousarray(input)
    output = xp.empty(data.shape, dtype=dtype)
    pad = 3 - r
    size = (1,) * pad + tuple(sizes)
    centre = (dtype.type(0),) * pad + tuple(centers)
    extent = (dtype.type(1),) * pad + tuple(dtype.type(v) for v in extents)
    power = {Interp.NEAREST: 1, Interp.LINEAR: 2}.get(interp, 4)
    total = int(data.size)
    threads = 256
    kernel(((total + threads - 1) // threads,), (threads,),
           (data, output, np.int64(total), np.int32(r), np.int32(power),
            np.int64(size[0]), np.int64(size[1]), np.int64(size[2]),
            centre[0], centre[1], centre[2], extent[0], extent[1], extent[2]))
    return output


def _correct_arrays(xp, input, r, sizes, centers, extents, interp):
    dtype = input.dtype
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
