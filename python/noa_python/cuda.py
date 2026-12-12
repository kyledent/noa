# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""CUDA device functions of noa_python, for kernels written on top of it.

The GPU kernels of this package reproduce noa's arithmetic (and so NumPy's result of the array
paths): the same operations in the same order, compiled without fused multiply-add. This module
gives that device code to other packages, so that a kernel that needs noa's interpolation does not
have to write it again.

    import cupy
    from noa_python import cuda

    code = cuda.device_source("real_space", real="float32", coord="float32") + my_kernels
    module = cupy.RawModule(code=code, options=cuda.COMPILE_OPTIONS)
    cuda.launch(module.get_function("my_kernel"), total, arguments)

``device_source`` returns CUDA C++ in which the scalar types are fixed: ``real`` is the real type
of the data (a complex array is read as interleaved real and imaginary parts, ``components = 2``)
and ``coord`` the type of the coordinates. To use two data types in one module, wrap each source
in its own namespace (``namespace=``).

Parts and the device functions they define
------------------------------------------
``"real_space"``
    ``void sample_at(const REAL* input, long long base, const COORD* c, int n, int components,
    int interp, int border, const long long* sizes, REAL fill_real, REAL fill_imag, REAL* result)``
    The ``n``-D array (n = 1, 2, 3) that starts at ``input[base * components]``, of sizes
    ``sizes[3]`` (right-aligned: 1 for a missing leading axis), read at the coordinate ``c[n]``
    (``(z, y, x)`` order); ``result[components]``. ``interp`` is ``INTERP_CODES[name]``, ``border``
    ``BORDER_CODES[name]`` (for VALUE pass the constant as the fill; ZERO passes 0). This is
    ``xform.interpolate``.

    ``void axis_weights(int interp, REAL fraction, REAL* w)`` and
    ``bool axis_index(int border, long long size, long long raw, long long* index)``: the weights of
    the window along one axis, and noa's ``index_at`` (false when the sample is out of bounds).
``"spectrum"``
    ``void sample_spectrum_at(const REAL* input, long long base, const COORD* f, int n,
    int components, int interp, const long long* geometry, int is_rfft, int centered, int flip,
    REAL* result)``
    The spectrum that starts at ``input[base * components]`` read at the frequency ``f[n]``, in
    samples. ``geometry`` is ``spectrum_geometry(...)`` on the device; ``flip`` is
    ``spectrum_flip(...)``. This is ``xform.interpolate_spectrum``. Also ``axis_weights``.
``"windowed_sinc"``
    ``COORD windowed_sinc(COORD fftfreq, COORD fftfreq_sinc, COORD fftfreq_blackman)``: noa's
    windowed sinc of the central-slice functions, for ``|fftfreq| <= fftfreq_blackman``.
``"frequency"``
    ``long long index2frequency(long long index, long long size, bool centered)`` and
    ``long long frequency2index(long long frequency, long long size, bool centered)`` along a full
    axis; ``COORD round_half_away(COORD x)``, ``std::round``.

``"real_space"`` and ``"spectrum"`` both define ``axis_weights``: ask for them together
(``device_source("real_space", "spectrum", ...)``) and it is emitted once.

What is not here: the shapes of ``xform.draw`` (they are array expressions in this package, not
device code) and the texture reads (``xform.texture.texture_source``, compiled per rank).
"""
from __future__ import annotations

import numpy as np

from .xform import _interpolate_gpu as _gpu
from .xform._fourier_project_gpu import _SOURCE as _FOURIER_SOURCE

__all__ = [
    "BORDER_CODES",
    "COMPILE_OPTIONS",
    "INTERP_CODES",
    "device_source",
    "launch",
    "spectrum_flip",
    "spectrum_geometry",
]

#: NVRTC options the kernels of this package are compiled with: no fused multiply-add, so that a
#: product followed by a sum rounds twice, as it does on the host.
COMPILE_OPTIONS = ("--fmad=false",)

#: ``interp`` argument of the device functions, by name of ``xform.Interp`` (the plain methods).
INTERP_CODES = dict(_gpu._INTERP_CODES)
#: ``border`` argument of ``sample_at`` and ``axis_index``, by name of ``xform.Border``.
BORDER_CODES = dict(_gpu._BORDER_CODES)

spectrum_geometry = _gpu.spectrum_geometry

_FREQUENCY_SOURCE = r"""
__device__ inline long long index2frequency(long long index, long long size, bool centered)
{
    return centered ? index - size / 2 : (index < (size + 1) / 2 ? index : index - size);
}

__device__ inline long long frequency2index(long long frequency, long long size, bool centered)
{
    return centered ? frequency + size / 2 : (frequency < 0 ? frequency + size : frequency);
}

__device__ inline COORD round_half_away(COORD x)
{
    return COORD_ROUND(x);
}
"""

_WINDOWED_SINC_SOURCE = _FOURIER_SOURCE[: _FOURIER_SOURCE.index("// parameters: slice height")]
_PARTS = ("real_space", "spectrum", "windowed_sinc", "frequency")


def spectrum_flip(interp, *, is_rfft: bool, always_flip_per_index: bool = False) -> int:
    """The ``flip`` argument of ``sample_spectrum_at``: 0 for a full layout, 1 for a half layout whose
    samples are negated and conjugated one by one, 2 for a half layout with one early flip (windows of
    two samples per axis: NEAREST and LINEAR, unless ``always_flip_per_index``)."""
    from .xform.interpolation import Interp

    if not is_rfft:
        return 0
    return 1 if always_flip_per_index or Interp.parse(interp).window_size() > 2 else 2


def device_source(*parts: str, real="float32", coord="float32", namespace: str | None = None) -> str:
    """The CUDA source of the named parts (see the module docstring) for one pair of types.

    ``real`` and ``coord`` are float32 or float64. With ``namespace``, the source is wrapped in that
    C++ namespace, so that two data types can live in one module.
    """
    real, coord = np.dtype(real), np.dtype(coord)
    for dtype in (real, coord):
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(f"real and coord should be float32 or float64, but got {dtype}")
    unknown = [p for p in parts if p not in _PARTS]
    if unknown or not parts:
        raise ValueError(f"parts should be among {_PARTS}, but got {parts}")
    source = ""
    if "real_space" in parts or "spectrum" in parts:
        source += _gpu._WEIGHTS_SOURCE
    if "real_space" in parts:
        source += _gpu._REAL_SPACE_SOURCE
    if "spectrum" in parts:
        source += _gpu._SPECTRUM_SOURCE
    if "windowed_sinc" in parts:
        single = coord == np.float32
        source += (_WINDOWED_SINC_SOURCE.replace("C_SIN", "sinf" if single else "sin")
                   .replace("C_COS", "cosf" if single else "cos"))
    if "frequency" in parts:
        source += _FREQUENCY_SOURCE
    source = _gpu.specialise(source, real, coord)
    return f"namespace {namespace} {{\n{source}\n}}\n" if namespace else source


def launch(kernel, total: int, arguments, *, threads: int = 256) -> None:
    """Launch ``kernel`` on a 1-D grid that covers ``total`` elements, ``threads`` per block. The
    kernel computes its element as ``blockIdx.x * blockDim.x + threadIdx.x`` and returns when it is
    not below ``total``, which it should take as an argument."""
    total = int(total)
    if total > 0:
        kernel(((total + threads - 1) // threads,), (threads,), tuple(arguments))
