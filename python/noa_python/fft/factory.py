# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/fft/Factory.hpp, src/noa/fft/cpu/Plan.cpp and
# src/noa/fft/cuda/Plan.cpp.
"""Transform sizes that the FFT libraries handle quickly."""
from __future__ import annotations

from bisect import bisect_left
from typing import Sequence

import numpy as np

from .frequency import rank_checked, rfft_shape

# Even sizes of the form 2^a 3^b 5^c 7^d 11^e 13^f with e + f <= 1, which FFTW handles well.
_SIZES_EVEN_FFTW = (
    2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 42, 44, 48, 50, 52, 54, 56, 60,
    64, 66, 70, 72, 78, 80, 84, 88, 90, 96, 98, 100, 104, 108, 110, 112, 120, 126, 128, 130, 132, 140,
    144, 150, 154, 156, 160, 162, 168, 176, 180, 182, 192, 196, 198, 200, 208, 210, 216, 220, 224, 234,
    240, 250, 252, 256, 260, 264, 270, 280, 288, 294, 300, 308, 312, 320, 324, 330, 336, 350, 352, 360,
    364, 378, 384, 390, 392, 396, 400, 416, 420, 432, 440, 448, 450, 462, 468, 480, 486, 490, 500, 504,
    512, 520, 528, 540, 546, 550, 560, 576, 588, 594, 600, 616, 624, 630, 640, 648, 650, 660, 672, 686,
    700, 702, 704, 720, 728, 750, 756, 768, 770, 780, 784, 792, 800, 810, 832, 840, 864, 880, 882, 896,
    900, 910, 924, 936, 960, 972, 980, 990, 1000, 1008, 1024, 1040, 1050, 1056, 1078, 1080, 1092, 1100,
    1120, 1134, 1152, 1170, 1176, 1188, 1200, 1232, 1248, 1250, 1260, 1274, 1280, 1296, 1300, 1320,
    1344, 1350, 1372, 1386, 1400, 1404, 1408, 1440, 1456, 1458, 1470, 1500, 1512, 1536, 1540, 1560,
    1568, 1584, 1600, 1620, 1638, 1650, 1664, 1680, 1728, 1750, 1760, 1764, 1782, 1792, 1800, 1820,
    1848, 1872, 1890, 1920, 1944, 1950, 1960, 1980, 2000, 2016, 2048, 2058, 2080, 2100, 2106, 2112,
    2156, 2160, 2184, 2200, 2240, 2250, 2268, 2304, 2310, 2340, 2352, 2376, 2400, 2430, 2450, 2464,
    2496, 2500, 2520, 2548, 2560, 2592, 2600, 2640, 2646, 2688, 2700, 2730, 2744, 2750, 2772, 2800,
    2808, 2816, 2880, 2912, 2916, 2940, 2970, 3000, 3024, 3072, 3080, 3120, 3136, 3150, 3168, 3200,
    3234, 3240, 3250, 3276, 3300, 3328, 3360, 3402, 3430, 3456, 3500, 3510, 3520, 3528, 3564, 3584,
    3600, 3640, 3696, 3744, 3750, 3780, 3822, 3840, 3850, 3888, 3900, 3920, 3960, 4000, 4032, 4050,
    4096, 4116, 4158, 4160, 4200, 4212, 4224, 4312, 4320, 4368, 4374, 4400, 4410, 4480, 4500, 4536,
    4550, 4608, 4620, 4680, 4704, 4752, 4800, 4860, 4900, 4914, 4928, 4950, 4992, 5000, 5040, 5096,
    5120, 5184, 5200, 5250, 5280, 5292, 5346, 5376, 5390, 5400, 5460, 5488, 5500, 5544, 5600, 5616,
    5632, 5670, 5760, 5824, 5832, 5850, 5880, 5940, 6000, 6048, 6144, 6160, 6174, 6240, 6250, 6272,
    6300, 6318, 6336, 6370, 6400, 6468, 6480, 6500, 6552, 6600, 6656, 6720, 6750, 6804, 6860, 6912,
    6930, 7000, 7020, 7040, 7056, 7128, 7168, 7200, 7280, 7290, 7350, 7392, 7488, 7500, 7546, 7560,
    7644, 7680, 7700, 7776, 7800, 7840, 7920, 7938, 8000, 8064, 8100, 8190, 8192, 8232, 8250, 8316,
    8320, 8400, 8424, 8448, 8624, 8640, 8736, 8748, 8750, 8800, 8820, 8910, 8918, 8960, 9000, 9072,
    9100, 9216, 9240, 9360, 9408, 9450, 9504, 9600, 9702, 9720, 9750, 9800, 9828, 9856, 9900, 9984,
    10000, 10080, 10192, 10206, 10240, 10290, 10368, 10400, 10500, 10530, 10560, 10584, 10692, 10752,
    10780, 10800, 10920, 10976, 11000, 11088, 11200, 11232, 11250, 11264, 11340, 11466, 11520, 11550,
    11648, 11664, 11700, 11760, 11880, 12000, 12096, 12150, 12250, 12288, 12320, 12348, 12474, 12480,
    12500, 12544, 12600, 12636, 12672, 12740, 12800, 12936, 12960, 13000, 13104, 13200, 13230, 13312,
    13440, 13500, 13608, 13650, 13720, 13750, 13824, 13860, 14000, 14040, 14080, 14112, 14256, 14336,
    14400, 14560, 14580, 14700, 14742, 14784, 14850, 14976, 15000, 15092, 15120, 15288, 15360, 15400,
    15552, 15600, 15680, 15750, 15840, 15876, 16000, 16038, 16128, 16170, 16200, 16250, 16380, 16384,
    16464, 16500, 16632, 16640, 16800, 16848, 16896
)

# Even sizes of the form 2^a 3^b 5^c 7^d, which cuFFT handles well.
_SIZES_EVEN_CUFFT = (
    2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 30, 32, 36, 40, 42, 48, 50, 54, 56, 60, 64, 70, 72, 80,
    84, 90, 96, 98, 100, 108, 112, 120, 126, 128, 140, 144, 150, 160, 162, 168, 180, 192, 196, 200,
    210, 216, 224, 240, 250, 252, 256, 270, 280, 288, 294, 300, 320, 324, 336, 350, 360, 378, 384, 392,
    400, 420, 432, 448, 450, 480, 486, 490, 500, 504, 512, 540, 560, 576, 588, 600, 630, 640, 648, 672,
    686, 700, 720, 750, 756, 768, 784, 800, 810, 840, 864, 882, 896, 900, 960, 972, 980, 1000, 1008,
    1024, 1050, 1080, 1120, 1134, 1152, 1176, 1200, 1250, 1260, 1280, 1296, 1344, 1350, 1372, 1400,
    1440, 1458, 1470, 1500, 1512, 1536, 1568, 1600, 1620, 1680, 1728, 1750, 1764, 1792, 1800, 1890,
    1920, 1944, 1960, 2000, 2016, 2048, 2058, 2100, 2160, 2240, 2250, 2268, 2304, 2352, 2400, 2430,
    2450, 2500, 2520, 2560, 2592, 2646, 2688, 2700, 2744, 2800, 2880, 2916, 2940, 3000, 3024, 3072,
    3136, 3150, 3200, 3240, 3360, 3402, 3430, 3456, 3500, 3528, 3584, 3600, 3750, 3780, 3840, 3888,
    3920, 4000, 4032, 4050, 4096, 4116, 4200, 4320, 4374, 4410, 4480, 4500, 4536, 4608, 4704, 4800,
    4860, 4900, 5000, 5040, 5120, 5184, 5250, 5292, 5376, 5400, 5488, 5600, 5670, 5760, 5832, 5880,
    6000, 6048, 6144, 6174, 6250, 6272, 6300, 6400, 6480, 6720, 6750, 6804, 6860, 6912, 7000, 7056,
    7168, 7200, 7290, 7350, 7500, 7560, 7680, 7776, 7840, 7938, 8000, 8064, 8100, 8192, 8232, 8400,
    8640, 8748, 8750, 8820, 8960, 9000, 9072, 9216, 9408, 9450, 9600, 9720, 9800, 10000, 10080, 10206,
    10240, 10290, 10368, 10500, 10584, 10752, 10800, 10976, 11200, 11250, 11340, 11520, 11664, 11760,
    12000, 12096, 12150, 12250, 12288, 12348, 12500, 12544, 12600, 12800, 12960, 13230, 13440, 13500,
    13608, 13720, 13824, 14000, 14112, 14336, 14400, 14580, 14700, 15000, 15120, 15360, 15552, 15680,
    15750, 15876, 16000, 16128, 16200, 16384, 16464, 16800
)

_TABLES = {"fftw": _SIZES_EVEN_FFTW, "cufft": _SIZES_EVEN_CUFFT}


def next_fast_size(size: int, *, library: str = "cufft") -> int:
    """The smallest fast even size that is greater than or equal to ``size``.

    noa answers from the cuFFT table when it is built with CUDA and from the FFTW table
    otherwise, whatever device the array is on. ``library`` selects the table here; the default
    is the cuFFT one, whose sizes are fast for FFTW and pocketfft as well.

    Beyond the end of the table the next even number is returned, which need not be fast.
    """
    table = _TABLES[library]
    size = int(size)
    i = bisect_left(table, size)
    if i < len(table):
        return table[i]
    return size if size % 2 == 0 else size + 1


def next_fast_shape(shape: Sequence[int], *, rank: int | None = None, library: str = "cufft") -> tuple[int, ...]:
    """Apply :func:`next_fast_size` to the transformed axes that are longer than 1."""
    shape = [int(s) for s in shape]
    rank = rank_checked(shape, rank)
    for i in range(len(shape) - rank, len(shape)):
        if shape[i] > 1:
            shape[i] = next_fast_size(shape[i], library=library)
    return tuple(shape)


def next_fast_shape_1d(shape, **options):
    return next_fast_shape(shape, rank=1, **options)


def next_fast_shape_2d(shape, **options):
    return next_fast_shape(shape, rank=2, **options)


def next_fast_shape_3d(shape, **options):
    return next_fast_shape(shape, rank=3, **options)


def alias_to_real(rfft, shape: Sequence[int]):
    """The real-valued array that shares the memory of a half transform (noa ``alias_to_real``).

    Parameters
    ----------
    rfft:
        complex64 or complex128 array of the half transform(s), of shape ``rfft_shape(shape)``.
    shape:
        The logical (real-space) shape, with the same number of axes as ``rfft``.

    Returns
    -------
    A real **view** of ``rfft`` of shape ``shape``: the memory of every row of ``W // 2 + 1``
    complex numbers read as ``2 * (W // 2 + 1)`` real numbers, of which the first ``W`` are
    kept. Writing to it writes to ``rfft``, and the reverse: it is the padded real buffer of an
    in-place transform. The functions of this package do not transform in place, so the view is
    for code that keeps one buffer for the image and its transform.

    The last axis of ``rfft`` has to be contiguous in memory.
    """
    shape = tuple(int(s) for s in shape)
    if rfft.dtype not in (np.complex64, np.complex128):
        raise TypeError(f"alias_to_real takes complex64 or complex128, but got {rfft.dtype}")
    if tuple(rfft.shape) != rfft_shape(shape):
        raise ValueError(
            f"given the {shape} logical shape, the rfft should have a shape of {rfft_shape(shape)}, "
            f"but got {tuple(rfft.shape)}"
        )
    if rfft.ndim and rfft.strides[-1] != rfft.dtype.itemsize:
        raise ValueError("the last axis of the rfft should be contiguous in memory")
    real = np.float32 if rfft.dtype == np.complex64 else np.float64
    return rfft.view(real)[..., : shape[-1]]
