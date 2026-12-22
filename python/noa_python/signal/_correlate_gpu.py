# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The peaks of cross-correlation maps as GPU kernels: the search and the sub-pixel registration.

A small search region is scanned by one block of threads per map, which also registers the peak: one
launch. A larger one is shared between several blocks per map, and a second launch reduces their
results and registers the peaks. The operations and their order are those of the array expressions of
``correlate``, without fused multiply-adds, so the results are NumPy's, bit for bit.
"""
from __future__ import annotations

import functools
import math

import numpy as np

_SOURCE = r"""
#define THREADS 256
#define NONE (~(POSITION)0)

// Everything is in the order of the axes (z, y, x). The search region is `sizes` positions per axis:
// with `ellipse`, from `offsets` in the centred map, whose values outside the ellipse of the radii
// `lags` (centre n / 2, single precision) are multiplied by zero, not left out; without it, the whole
// map in the order of its layout.
struct PeakSettings {
    long long shape[RANK], offsets[RANK], sizes[RANK];
    long long elements, positions, blocks;
    float lags[RANK];
    int radius[RANK];
    int centered, ellipse;
};

// Whether the value v at position p comes before w at q: the highest value, the lowest position among
// equal values, and NaN above everything, as argmax does.
__device__ inline bool comes_before(T v, POSITION p, T w, POSITION q)
{
    if (p == NONE || q == NONE)
        return p != NONE;
    const bool v_nan = v != v, w_nan = w != w;
    if (v_nan || w_nan)
        return v_nan && (!w_nan || p < q);
    return v > w || (v == w && p < q);
}

__device__ inline long long centered2stored(long long index, long long n, bool centered)
{
    return centered ? index : (index < n / 2 ? index + (n + 1) / 2 : index - n / 2);
}

__device__ inline T region_value(const T* map, POSITION position, const PeakSettings& s)
{
    if (!s.ellipse)
        return map[position];
    long long linear = 0, stride = 1;
    float terms[RANK];
    for (int a = RANK - 1; a >= 0; --a) {
        const POSITION size = (POSITION)s.sizes[a], next = position / size;
        const long long p = (long long)(position - next * size) + s.offsets[a], n = s.shape[a];
        position = next;
        linear += centered2stored(p, n, s.centered) * stride;
        stride *= n;
        const float c = ((float)p - (float)(n / 2)) / s.lags[a];
        terms[a] = c * c;
    }
    float rho = terms[0];
    for (int a = 1; a < RANK; ++a)
        rho = rho + terms[a];
    return map[linear] * (rho <= 1.0f ? (T)1 : (T)0);
}

// The best candidate of the block is left in the first element of the two shared arrays.
__device__ inline void reduce_block(T best, POSITION best_position, T* values, POSITION* positions)
{
    const int t = threadIdx.x;
    values[t] = best;
    positions[t] = best_position;
    __syncthreads();
    for (int step = THREADS / 2; step > 0; step /= 2) {
        if (t < step && comes_before(values[t + step], positions[t + step], values[t], positions[t])) {
            values[t] = values[t + step];
            positions[t] = positions[t + step];
        }
        __syncthreads();
    }
}

__device__ inline void search_map(const T* map, POSITION block, const PeakSettings& s, T* values, POSITION* positions)
{
    T best = (T)0;
    POSITION best_position = NONE;
    const POSITION step = (POSITION)s.blocks * THREADS;
    for (POSITION j = block * THREADS + threadIdx.x; j < (POSITION)s.positions; j += step) {
        const T value = region_value(map, j, s);
        if (comes_before(value, j, best, best_position)) {
            best = value;
            best_position = j;
        }
    }
    reduce_block(best, best_position, values, positions);
}

// A parabola along each axis, through the 2 * radius + 1 samples around the peak. The window does not
// wrap around the lowest and highest lags: where it would leave the map, the integer peak is kept.
__device__ inline void register_peak(
    const T* map, T value, POSITION position, const PeakSettings& s, double* coordinates, T* averaged)
{
    long long stored[RANK], centred[RANK], strides[RANK], base = 0, stride = 1;
    for (int a = RANK - 1; a >= 0; --a) {
        const POSITION size = (POSITION)s.sizes[a], next = position / size;
        const long long p = (long long)(position - next * size) + s.offsets[a], n = s.shape[a];
        position = next;
        stored[a] = s.ellipse ? centered2stored(p, n, s.centered) : p;
        centred[a] = (s.ellipse || s.centered) ? p : (p < (n + 1) / 2 ? p + n / 2 : p - (n + 1) / 2);
        strides[a] = stride;
        base += stored[a] * stride;
        stride *= n;
    }

    double sum = 0.0;
    for (int a = 0; a < RANK; ++a) {
        const long long n = s.shape[a], frequency = centred[a] - n / 2;
        const int radius = s.radius[a];
        T window[9];
        bool inside = true;
        for (int i = -radius; i <= radius; ++i) {
            const long long f = frequency + i;
            if (i == 0) {
                window[radius] = value;
            } else if (f < -(n / 2) || f > (n - 1) / 2) {
                inside = false;
            } else {
                const long long index = s.centered ? f + n / 2 : (f < 0 ? f + n : f);
                window[i + radius] = map[base + (index - stored[a]) * strides[a]];
            }
        }

        double coordinate = (double)centred[a], height = (double)value;
        if (inside && radius == 1) {  // in the precision of the map
            const T y0 = window[0], y1 = window[1], y2 = window[2];
            const T curvature = (T)2 * y1 - y0 - y2;
            const T b = y0 - y2;
            if (!((curvature < (T)0 ? -curvature : curvature) < (T)1e-6)) {
                const T x = -b / ((T)2 * curvature);
                const T y = y1 + b * b / ((T)8 * curvature);
                coordinate = coordinate + (double)x;
                height = (double)y;
            }
        } else if (inside && radius > 1) {  // least squares, in double precision
            double sy = 0.0, syx = 0.0, syx2 = 0.0;
            for (int i = 0; i <= 2 * radius; ++i) {
                const double iy = (double)window[i], ix = (double)i;
                sy = sy + iy;
                syx = syx + iy * ix;
                syx2 = syx2 + iy * ix * ix;
            }
            const double m = (double)(2 * radius), sx0 = (double)(2 * radius + 1);
            const double sx1 = m * (m + 1) / 2;
            const double sx2 = m * (m + 1) * (2 * m + 1) / 6;
            const double sx3 = m * m * (m + 1) * (m + 1) / 4;
            const double sx4 = ((6 * m * m * m * m * m) + (15 * m * m * m * m) + (10 * m * m * m) - m) / 30;
            const double tmp0 = sx2 * sx0 - sx1 * sx1;
            const double tmp1 = sx3 * sx0 - sx1 * sx2;
            const double tmp2 = sx3 * sx1 - sx2 * sx2;
            const double det = sx4 * tmp0 - sx3 * tmp1 + sx2 * tmp2;
            const double ca = (syx2 * tmp0 - syx * tmp1 + sy * tmp2) / det;
            const double cb = (sx4 * (syx * sx0 - sy * sx1) - sx3 * (syx2 * sx0 - sy * sx2)
                               + sx2 * (syx2 * sx1 - syx * sx2)) / det;
            const double cc = (sx4 * (sx2 * sy - sx1 * syx) - sx3 * (sx3 * sy - sx1 * syx2)
                               + sx2 * (sx3 * syx - sx2 * syx2)) / det;
            if ((ca < 0.0 ? -ca : ca) >= 1e-6) {  // the vertex of a nearly flat parabola is meaningless
                const double x = -cb / (2 * ca);
                coordinate = (double)(centred[a] - radius) + x;
                height = ca * x * x + cb * x + cc;
            }
        }
        coordinates[a] = coordinate;
        sum = sum + height;
    }
    *averaged = (T)(sum / (double)RANK);
}

// `s.blocks` blocks per map: the best candidate of each.
extern "C" __global__ void search_blocks(
    const T* maps, T* block_values, POSITION* block_positions, const PeakSettings s)
{
    __shared__ T values[THREADS];
    __shared__ POSITION positions[THREADS];
    const long long map = blockIdx.x / s.blocks;
    search_map(maps + map * s.elements, (POSITION)(blockIdx.x - map * s.blocks), s, values, positions);
    if (threadIdx.x == 0) {
        block_values[blockIdx.x] = values[0];
        block_positions[blockIdx.x] = positions[0];
    }
}

// One block per map: searches the map, or the candidates of `search_blocks`, and registers the peak.
extern "C" __global__ void find_peaks(
    const T* maps, const T* block_values, const POSITION* block_positions, double* coordinates, T* averaged,
    const PeakSettings s)
{
    __shared__ T values[THREADS];
    __shared__ POSITION positions[THREADS];
    const long long b = blockIdx.x;
    const T* map = maps + b * s.elements;
    if (s.blocks == 1) {
        search_map(map, 0, s, values, positions);
    } else {
        T best = (T)0;
        POSITION best_position = NONE;
        for (long long i = threadIdx.x; i < s.blocks; i += THREADS) {
            const T value = block_values[b * s.blocks + i];
            const POSITION position = block_positions[b * s.blocks + i];
            if (comes_before(value, position, best, best_position)) {
                best = value;
                best_position = position;
            }
        }
        reduce_block(best, best_position, values, positions);
    }
    if (threadIdx.x == 0)
        register_peak(map, values[0], positions[0], s, coordinates + b * RANK, averaged + b);
}
"""
_THREADS = 256
#: Largest search region, in positions per map, for one block per map and thus one launch. This limit and
#: the two below are set from benchmarks/peak_search_crossover.py.
_ONE_BLOCK_POSITIONS = 1 << 13
#: Beyond it, the positions per block, and the most blocks per map.
_POSITIONS_PER_BLOCK = 1 << 12
_MOST_BLOCKS = 1 << 10
#: Search regions from this size on are counted with 64-bit integers.
_WIDE_POSITIONS = 1 << 31

_KERNELS: dict = {}
_SETTINGS = {
    rank: np.dtype([
        ("shape", np.int64, (rank,)), ("offsets", np.int64, (rank,)), ("sizes", np.int64, (rank,)),
        ("counts", np.int64, (3,)), ("lags", np.float32, (rank,)), ("radius", np.int32, (rank,)),
        ("options", np.int32, (2,))], align=True)
    for rank in (1, 2, 3)
}


def _kernel(xp, name: str, dtype: np.dtype, rank: int, wide: bool):
    key = (name, dtype.char, rank, wide)
    kernel = _KERNELS.get(key)
    if kernel is None:
        source = (
            f"typedef {'float' if dtype == np.float32 else 'double'} T;\n"
            f"typedef unsigned {'long long' if wide else 'int'} POSITION;\n"
            f"#define RANK {rank}\n" + _SOURCE
        )
        kernel = _KERNELS[key] = xp.RawKernel(source, name, options=("--fmad=false",))
    return kernel


@functools.lru_cache(maxsize=256)
def _plan(shape_r, centered: bool, radii, region, limits):
    """``(blocks per map, whether positions are 64-bit, PeakSettings)`` of a shape and its options."""
    one_block_positions, positions_per_block, most_blocks, wide_positions = limits
    apply_ellipse, lags, offsets, sizes = region
    if not apply_ellipse:  # the whole map, in the order of the layout
        offsets, sizes = (0,) * len(shape_r), shape_r
    positions = math.prod(sizes)
    blocks = 1
    if positions > one_block_positions:
        blocks = min(most_blocks, -(-positions // max(_THREADS, positions_per_block)))
    settings = np.zeros((), dtype=_SETTINGS[len(shape_r)])
    settings["shape"] = shape_r
    settings["offsets"] = offsets
    settings["sizes"] = sizes
    settings["counts"] = (math.prod(shape_r), positions, blocks)
    settings["lags"] = np.maximum(np.array(lags, dtype=np.float32), np.float32(1e-6))
    settings["radius"] = radii
    settings["options"] = (centered, apply_ellipse)
    # As plain bytes: CuPy lists the fields of a structured argument at every launch, about 10 us each time.
    settings = settings.view(np.dtype(("V", settings.dtype.itemsize)))
    settings.flags.writeable = False  # shared between the calls
    return blocks, positions >= wide_positions, settings


def find_peaks_gpu(xp, maps, shape_r, centered: bool, radii, region):
    """The peaks of ``maps`` ``(B, R..)``. ``region``: ``(apply_ellipse, lags, offsets, sizes)`` of the search,
    as tuples. Returns new arrays: the coordinates ``(B, R)``, float64 and centred, and the values ``(B,)``."""
    limits = (_ONE_BLOCK_POSITIONS, _POSITIONS_PER_BLOCK, _MOST_BLOCKS, _WIDE_POSITIONS)
    blocks, wide, settings = _plan(shape_r, centered, radii, region, limits)
    nb, rank = int(maps.shape[0]), len(shape_r)

    maps = xp.ascontiguousarray(maps)
    coordinates = xp.empty((nb, rank), dtype=np.float64)
    values = xp.empty((nb,), dtype=maps.dtype)
    if blocks == 1:
        block_values, block_positions = values, values  # not read
    else:
        block_values = xp.empty((nb * blocks,), dtype=maps.dtype)
        block_positions = xp.empty((nb * blocks,), dtype=np.uint64 if wide else np.uint32)
        _kernel(xp, "search_blocks", maps.dtype, rank, wide)(
            (nb * blocks,), (_THREADS,), (maps, block_values, block_positions, settings))
    _kernel(xp, "find_peaks", maps.dtype, rank, wide)(
        (nb,), (_THREADS,), (maps, block_values, block_positions, coordinates, values, settings))
    return coordinates, values
