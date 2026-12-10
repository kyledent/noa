# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The interpolator as one GPU kernel: one thread per output element.

The kernel does what the array expressions of ``interpolation._interpolate`` do, in the same order
(the window summed innermost axis first, each partial sum multiplied by the weight of the next axis
out) and without fused multiply-add, so that LINEAR, CUBIC, CUBIC_BSPLINE and NEAREST give the
array NumPy gives. The Lanczos weights take a sine and a cosine, which the device may round
differently from the host: those results agree to rounding only.

A complex array is read as interleaved real and imaginary parts and each part is interpolated with
the same (real) weights.
"""
from __future__ import annotations

import numpy as np

_SOURCE = r"""
__device__ inline void axis_weights(int interp, REAL f, REAL* w)
{
    if (interp == 1) {
        w[0] = (REAL)1 - f;
        w[1] = f;
    } else if (interp == 2) {
        const REAL a = (REAL)-0.5;
        const REAL f1 = f + (REAL)1;
        const REAL g = (REAL)1 - f;
        w[0] = ((a * f1 - (REAL)5 * a) * f1 + (REAL)8 * a) * f1 - (REAL)4 * a;
        w[1] = ((a + (REAL)2) * f - (a + (REAL)3)) * f * f + (REAL)1;
        w[2] = ((a + (REAL)2) * g - (a + (REAL)3)) * g * g + (REAL)1;
        w[3] = (REAL)1 - w[0] - w[1] - w[2];
    } else if (interp == 3) {
        const REAL one_sixth = (REAL)1 / (REAL)6;
        const REAL two_third = (REAL)2 / (REAL)3;
        const REAL one_minus = (REAL)1 - f;
        const REAL one_squared = one_minus * one_minus;
        const REAL squared = f * f;
        w[0] = one_sixth * one_squared * one_minus;
        w[1] = two_third - (REAL)0.5 * squared * ((REAL)2 - f);
        w[2] = two_third - (REAL)0.5 * one_squared * ((REAL)2 - one_minus);
        w[3] = one_sixth * squared * f;
    } else {
        const double S45 = 0.7071067811865475;
        const double cs[8][2] = {
            {1.0, 0.0}, {-S45, -S45}, {0.0, 1.0}, {S45, -S45},
            {-1.0, 0.0}, {S45, S45}, {0.0, -1.0}, {-S45, S45}};
        const int size = interp - 10;
        const int center = size / 2 - 1;
        const REAL eps = (REAL)REAL_EPS;
        const bool at_first = f <= eps;
        const bool at_second = f >= (REAL)1 - eps;
        const REAL safe = (at_first || at_second) ? (REAL)0.5 : f;
        const REAL pi = (REAL)3.141592653589793;
        const REAL quarter = (REAL)0.25;
        const REAL shifted = safe + (REAL)center;
        const REAL y0 = -shifted * pi * quarter;
        const REAL s0 = REAL_SIN(y0);
        const REAL c0 = REAL_COS(y0);
        REAL total = (REAL)0;
        for (int i = 0; i < size; ++i) {
            const REAL yj = -(shifted - (REAL)i) * pi * quarter;
            w[i] = ((REAL)cs[i][0] * s0 + (REAL)cs[i][1] * c0) / (yj * yj);
            total = i == 0 ? w[i] : total + w[i];
        }
        const REAL scale = (REAL)1 / total;
        for (int i = 0; i < size; ++i) {
            w[i] = w[i] * scale;
            if (at_second)
                w[i] = i == center + 1 ? (REAL)1 : (REAL)0;
            if (at_first)
                w[i] = i == center ? (REAL)1 : (REAL)0;
        }
    }
}

// Border codes: 0 zero or value, 1 clamp, 2 periodic, 3 mirror, 4 reflect.
__device__ inline bool axis_index(int border, long long size, long long raw, long long* index)
{
    if (border == 0) {
        *index = raw;
        return raw >= 0 && raw < size;
    }
    if (border == 1) {
        *index = raw < 0 ? 0 : (raw > size - 1 ? size - 1 : raw);
    } else if (border == 2) {
        const long long r = raw % size;
        *index = r < 0 ? r + size : r;
    } else if (border == 3) {
        const long long period = 2 * size;
        const long long i = (raw < 0 ? -raw - 1 : raw) % period;
        *index = i >= size ? period - i - 1 : i;
    } else {
        if (size == 1) {
            *index = 0;
        } else {
            const long long period = 2 * size - 2;
            const long long i = (raw < 0 ? -raw : raw) % period;
            *index = i >= size ? period - i : i;
        }
    }
    return true;
}

// Interpolation codes: 0 nearest, 1 linear, 2 cubic, 3 cubic B-spline, 14/16/18 Lanczos 4/6/8.
extern "C" __global__ void interpolate(
    const REAL* input, const COORD* coordinates, REAL* output,
    const long long* offsets, const long long* coordinate_batch,
    long long total, long long points, int n, int components, int interp, int border,
    long long size0, long long size1, long long size2, REAL fill_real, REAL fill_imag)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long b = e / points;
    const COORD* c = coordinates + (coordinate_batch[b] * points + e % points) * n;
    const long long base = offsets[b];
    const long long sizes[3] = {size0, size1, size2};
    const long long strides[3] = {size1 * size2, size2, 1};
    const int window = interp == 0 ? 1 : (interp == 1 ? 2 : (interp < 10 ? 4 : interp - 10));
    const int start = -((window - 1) / 2);

    long long offset[3][8];
    bool valid[3][8];
    REAL weight[3][8];
    int count[3];
    for (int j = 0; j < 3; ++j) {
        const int axis = j - (3 - n);
        if (axis < 0) {  // an axis the data do not have: one sample, weight 1
            count[j] = 1;
            offset[j][0] = 0;
            valid[j][0] = true;
            weight[j][0] = (REAL)1;
            continue;
        }
        count[j] = window;
        const COORD x = c[axis];
        long long first;
        if (interp == 0) {
            first = (long long)COORD_ROUND(x);
            weight[j][0] = (REAL)1;
        } else {
            const COORD floored = COORD_FLOOR(x);
            first = (long long)floored + start;
            axis_weights(interp, (REAL)(x - floored), weight[j]);
        }
        for (int k = 0; k < window; ++k) {
            long long index;
            valid[j][k] = axis_index(border, sizes[j], first + k, &index);
            offset[j][k] = index * strides[j];
        }
    }

    for (int part = 0; part < components; ++part) {
        const REAL fill = part == 0 ? fill_real : fill_imag;
        REAL sum0 = (REAL)0;
        for (int k0 = 0; k0 < count[0]; ++k0) {
            REAL sum1 = (REAL)0;
            for (int k1 = 0; k1 < count[1]; ++k1) {
                REAL sum2 = (REAL)0;
                const bool ok = valid[0][k0] && valid[1][k1];
                const long long at = base + offset[0][k0] + offset[1][k1];
                for (int k2 = 0; k2 < count[2]; ++k2) {
                    const REAL value = (ok && valid[2][k2])
                        ? input[(at + offset[2][k2]) * components + part] : fill;
                    sum2 = sum2 + value * weight[2][k2];
                }
                sum1 = sum1 + sum2 * weight[1][k1];
            }
            sum0 = sum0 + sum1 * weight[0][k0];
        }
        output[e * components + part] = sum0;
    }
}
"""

_KERNELS: dict = {}
_INTERP_CODES = {"NEAREST": 0, "LINEAR": 1, "CUBIC": 2, "CUBIC_BSPLINE": 3, "LANCZOS4": 14, "LANCZOS6": 16,
                 "LANCZOS8": 18}
_BORDER_CODES = {"ZERO": 0, "VALUE": 0, "CLAMP": 1, "PERIODIC": 2, "MIRROR": 3, "REFLECT": 4}


def _kernel(xp, real: np.dtype, coord: np.dtype):
    key = (real.name, coord.name)
    kernel = _KERNELS.get(key)
    if kernel is None:
        single, single_coord = real == np.float32, coord == np.float32
        source = (
            _SOURCE.replace("REAL_EPS", "1.1920928955078125e-07" if single else "2.220446049250313e-16")
            .replace("REAL_SIN", "sinf" if single else "sin")
            .replace("REAL_COS", "cosf" if single else "cos")
            .replace("COORD_ROUND", "roundf" if single_coord else "round")
            .replace("COORD_FLOOR", "floorf" if single_coord else "floor")
            .replace("REAL", "float" if single else "double")
            .replace("COORD", "float" if single_coord else "double")
        )
        kernel = xp.RawKernel(source, "interpolate", options=("--fmad=false",))
        _KERNELS[key] = kernel
    return kernel


def interpolate_gpu(xp, input, coordinates, interp, border, fill, real, offsets, coordinate_batch, points, n):
    """Interpolate ``input`` at ``coordinates`` on the device.

    ``offsets`` and ``coordinate_batch`` have one entry per output batch element: where its data
    start in the flattened input (in elements), and which batch of coordinates it is sampled at.
    ``points`` is the shape of the points of one batch. Returns ``offsets.shape + points``.
    """
    real = np.dtype(real)
    components = 2 if input.dtype.kind == "c" else 1
    data = xp.ascontiguousarray(input)
    coordinates = xp.ascontiguousarray(coordinates)
    batch_shape = tuple(offsets.shape)  # may be (): ascontiguousarray would make it (1,)
    offsets = xp.ascontiguousarray(offsets, dtype=xp.int64).reshape(-1)
    coordinate_batch = xp.ascontiguousarray(coordinate_batch, dtype=xp.int64).reshape(-1)
    n_points = int(np.prod(points, dtype=np.int64))
    total = int(offsets.size) * n_points
    output = xp.empty(batch_shape + tuple(points), dtype=input.dtype)
    if total == 0:
        return output
    sizes = (1,) * (3 - n) + tuple(int(s) for s in input.shape[input.ndim - n:])
    fill = complex(fill)
    threads = 256
    _kernel(xp, real, coordinates.dtype)(
        ((total + threads - 1) // threads,), (threads,),
        (data, coordinates, output, offsets, coordinate_batch,
         np.int64(total), np.int64(n_points), np.int32(n), np.int32(components),
         np.int32(_INTERP_CODES[interp.name]), np.int32(_BORDER_CODES[border.name]),
         np.int64(sizes[0]), np.int64(sizes[1]), np.int64(sizes[2]),
         real.type(fill.real), real.type(fill.imag)),
    )
    return output
