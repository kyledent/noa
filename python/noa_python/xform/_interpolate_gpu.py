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

_WEIGHTS_SOURCE = r"""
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

"""

_REAL_SPACE_SOURCE = r"""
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
// The value at the coordinate c (n components, the last one along the last axis) of the array that
// starts at input[base * components]; sizes holds the three sizes, right-aligned. One result per part.
__device__ inline void sample_at(
    const REAL* input, long long base, const COORD* c, int n, int components, int interp, int border,
    const long long* sizes, REAL fill_real, REAL fill_imag, REAL* result)
{
    const long long strides[3] = {sizes[1] * sizes[2], sizes[2], 1};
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
        result[part] = sum0;
    }
}

// The 2-D case of sample_linear_at, written out.
__device__ inline void sample_linear_2d_at(
    const REAL* input, long long base, const COORD* c, int components, int height, int width,
    REAL fill_real, REAL fill_imag, REAL* result)
{
    const COORD yf = COORD_FLOOR(c[0]), xf = COORD_FLOOR(c[1]);
    const int y0 = (int)yf, x0 = (int)xf;
    const REAL ty = (REAL)(c[0] - yf), tx = (REAL)(c[1] - xf);
    const REAL wy[2] = {(REAL)1 - ty, ty}, wx[2] = {(REAL)1 - tx, tx};
    const REAL* data = input + base * components;
    REAL sum1[2] = {(REAL)0, (REAL)0};
    for (int k1 = 0; k1 < 2; ++k1) {
        const int yy = y0 + k1;
        const bool ok = yy >= 0 && yy < height;
        REAL sum2[2] = {(REAL)0, (REAL)0};
        for (int k2 = 0; k2 < 2; ++k2) {
            const int xx = x0 + k2;
            const bool read = ok && xx >= 0 && xx < width;
            const REAL* element = data + (yy * width + xx) * components;
            for (int part = 0; part < components; ++part) {
                const REAL value = read ? element[part] : (part == 0 ? fill_real : fill_imag);
                sum2[part] = sum2[part] + value * wx[k2];
            }
        }
        for (int part = 0; part < components; ++part)
            sum1[part] = sum1[part] + sum2[part] * wy[k1];
    }
    for (int part = 0; part < components; ++part)
        result[part] = (REAL)0 + sum1[part] * (REAL)1;  // the missing axis of sample_at: one sample, weight 1
}

// sample_at for LINEAR with a ZERO or VALUE border: the same operations in the same order, so the
// same bits, with a window of two samples per axis and 32-bit indices along each axis. Every size
// and every floored coordinate should fit in an int. Call it with a literal n so that it unrolls.
__device__ inline void sample_linear_at(
    const REAL* input, long long base, const COORD* c, int n, int components,
    const long long* sizes, REAL fill_real, REAL fill_imag, REAL* result)
{
    if (n == 2) {
        sample_linear_2d_at(input, base, c, components, (int)sizes[1], (int)sizes[2], fill_real, fill_imag, result);
        return;
    }
    int index[3][2];
    bool valid[3][2];
    REAL weight[3][2];
    int count[3];
    for (int j = 0; j < 3; ++j) {
        const int axis = j - (3 - n);
        if (axis < 0) {
            count[j] = 1;
            index[j][0] = 0;
            valid[j][0] = true;
            weight[j][0] = (REAL)1;
            continue;
        }
        count[j] = 2;
        const COORD x = c[axis];
        const COORD floored = COORD_FLOOR(x);
        const int first = (int)floored;
        const REAL t = (REAL)(x - floored);
        weight[j][0] = (REAL)1 - t;
        weight[j][1] = t;
        const int size = (int)sizes[j];
        for (int k = 0; k < 2; ++k) {
            index[j][k] = first + k;
            valid[j][k] = first + k >= 0 && first + k < size;
        }
    }
    const int width = (int)sizes[2];
    const long long plane = sizes[1] * sizes[2];
    REAL sum0[2] = {(REAL)0, (REAL)0};
    for (int k0 = 0; k0 < count[0]; ++k0) {
        REAL sum1[2] = {(REAL)0, (REAL)0};
        for (int k1 = 0; k1 < count[1]; ++k1) {
            REAL sum2[2] = {(REAL)0, (REAL)0};
            const bool ok = valid[0][k0] && valid[1][k1];
            const long long at = base + (long long)index[0][k0] * plane + index[1][k1] * width;
            for (int k2 = 0; k2 < count[2]; ++k2) {
                const bool read = ok && valid[2][k2];
                const REAL* element = input + (at + index[2][k2]) * components;
                for (int part = 0; part < components; ++part) {
                    const REAL value = read ? element[part] : (part == 0 ? fill_real : fill_imag);
                    sum2[part] = sum2[part] + value * weight[2][k2];
                }
            }
            for (int part = 0; part < components; ++part)
                sum1[part] = sum1[part] + sum2[part] * weight[1][k1];
        }
        for (int part = 0; part < components; ++part)
            sum0[part] = sum0[part] + sum1[part] * weight[0][k0];
    }
    for (int part = 0; part < components; ++part)
        result[part] = sum0[part];
}
"""

_REAL_SPACE_KERNEL = r"""
extern "C" __global__ void interpolate(
    const REAL* input, const COORD* coordinates, REAL* output,
    const long long* offsets, const long long* coordinate_batch,
    long long total, long long points, int n, int components, int interp, int border,
    long long size0, long long size1, long long size2, REAL fill_real, REAL fill_imag,
    int affine, long long out1, long long out2)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long b = e / points;
    COORD c[3];
    if (affine) {
        // coordinates holds one n x (n + 1) matrix per batch: the point is matrix @ (index, 1), summed
        // from the left. The points of a batch are the elements of an output of (.., out1, out2).
        const COORD* m = coordinates + coordinate_batch[b] * n * (n + 1);
        const long long p = e % points;
        const long long index[3] = {p / (out1 * out2), (p / out2) % out1, p % out2};
        for (int r = 0; r < n; ++r) {
            COORD sum = m[r * (n + 1)] * (COORD)index[3 - n];
            for (int column = 1; column < n; ++column)
                sum = sum + m[r * (n + 1) + column] * (COORD)index[3 - n + column];
            c[r] = sum + m[r * (n + 1) + n];
        }
    } else {
        const COORD* given = coordinates + (coordinate_batch[b] * points + e % points) * n;
        for (int r = 0; r < n; ++r)
            c[r] = given[r];
    }
    const long long sizes[3] = {size0, size1, size2};
    REAL result[2];
    if (interp == 1 && border == 0 && n == 2)
        sample_linear_2d_at(input, offsets[b], c, components, (int)size1, (int)size2, fill_real, fill_imag, result);
    else
        sample_at(input, offsets[b], c, n, components, interp, border, sizes, fill_real, fill_imag, result);
    for (int part = 0; part < components; ++part)
        output[e * components + part] = result[part];
}
"""

_SPECTRUM_SOURCE = r"""
// Offset of the integer frequency k along an axis, and whether k is within the bounds.
__device__ inline bool frequency_tap(
    long long k, long long lowest, long long highest, long long logical, long long physical,
    long long stride, bool is_index, bool centered, long long* offset)
{
    long long index = is_index ? k : (centered ? k + logical / 2 : (k < 0 ? k + logical : k));
    index = index < 0 ? 0 : (index > physical - 1 ? physical - 1 : index);
    *offset = index * stride;
    return k >= lowest && k <= highest;
}

// geometry: lowest[3], highest[3], logical[3], physical[3], for the axes the data have, right-aligned.
// flip: 0 full layout, 1 half layout with a flip per sample, 2 half layout with one early flip.
// The value at the frequency f (in samples; n components) of the spectrum that starts at
// input[base * components]. One result per part.
__device__ inline void sample_spectrum_at(
    const REAL* input, long long base, const COORD* f, int n, int components, int interp,
    const long long* geometry, int is_rfft, int centered, int flip, REAL* result)
{
    const long long* lowest = geometry;
    const long long* highest = geometry + 3;
    const long long* logical = geometry + 6;
    const long long* physical = geometry + 9;
    const long long strides[3] = {physical[1] * physical[2], physical[2], 1};
    const int window = interp == 0 ? 1 : (interp == 1 ? 2 : (interp < 10 ? 4 : interp - 10));
    const int start = -((window - 1) / 2);
    const bool early = flip == 2 && interp != 0 && f[n - 1] < (COORD)0;

    // Along the leading axes: the samples of the window, and the same samples negated.
    // Along the last axis: the samples, negated where the per-sample flip says so.
    long long offset[3][8], offset_flipped[2][8];
    bool valid[3][8], valid_flipped[2][8], negated[8];
    REAL weight[3][8];
    int count[3];
    long long rounded[3];
    bool nearest_negated = false;
    if (interp == 0) {
        for (int axis = 0; axis < n; ++axis)
            rounded[axis] = (long long)COORD_ROUND(f[axis]);
        nearest_negated = rounded[n - 1] < 0;  // in every layout
    }
    for (int j = 0; j < 3; ++j) {
        const int axis = j - (3 - n);
        if (axis < 0) {  // an axis the data do not have: one sample, weight 1
            count[j] = 1;
            offset[j][0] = 0;
            valid[j][0] = true;
            offset_flipped[j][0] = 0;
            valid_flipped[j][0] = true;
            weight[j][0] = (REAL)1;
            continue;
        }
        count[j] = window;
        const bool is_index = is_rfft && j == 2;
        if (interp == 0) {
            const long long k = nearest_negated ? -rounded[axis] : rounded[axis];
            valid[j][0] = frequency_tap(k, lowest[j], highest[j], logical[j], physical[j], strides[j], is_index,
                                        centered, &offset[j][0]);
            if (j < 2) {
                offset_flipped[j][0] = offset[j][0];
                valid_flipped[j][0] = valid[j][0];
            }
            negated[0] = false;
            weight[j][0] = (REAL)1;
            continue;
        }
        const COORD x = early ? -f[axis] : f[axis];
        const COORD floored = COORD_FLOOR(x);
        const long long first = (long long)floored + start;
        axis_weights(interp, (REAL)(x - floored), weight[j]);
        for (int k = 0; k < window; ++k) {
            const long long frequency = first + k;
            if (j < 2) {
                valid[j][k] = frequency_tap(frequency, lowest[j], highest[j], logical[j], physical[j], strides[j],
                                            is_index, centered, &offset[j][k]);
                valid_flipped[j][k] = frequency_tap(-frequency, lowest[j], highest[j], logical[j], physical[j],
                                                    strides[j], is_index, centered, &offset_flipped[j][k]);
            } else {
                negated[k] = flip == 1 && frequency < 0;
                valid[j][k] = frequency_tap(negated[k] ? -frequency : frequency, lowest[j], highest[j], logical[j],
                                            physical[j], strides[j], is_index, centered, &offset[j][k]);
            }
        }
    }

    for (int part = 0; part < components; ++part) {
        REAL sum0 = (REAL)0;
        for (int k0 = 0; k0 < count[0]; ++k0) {
            REAL sum1 = (REAL)0;
            for (int k1 = 0; k1 < count[1]; ++k1) {
                REAL sum2 = (REAL)0;
                const bool ok = valid[0][k0] && valid[1][k1];
                const long long at = base + offset[0][k0] + offset[1][k1];
                const bool ok_flipped = valid_flipped[0][k0] && valid_flipped[1][k1];
                const long long at_flipped = base + offset_flipped[0][k0] + offset_flipped[1][k1];
                for (int k2 = 0; k2 < count[2]; ++k2) {
                    const bool flipped = interp != 0 && negated[k2];
                    const bool conjugate = flipped || nearest_negated;
                    REAL value = (REAL)0;
                    if ((flipped ? ok_flipped : ok) && valid[2][k2]) {
                        value = input[((flipped ? at_flipped : at) + offset[2][k2]) * components + part];
                        if (conjugate && part == 1)
                            value = -value;
                    }
                    sum2 = sum2 + value * weight[2][k2];
                }
                sum1 = sum1 + sum2 * weight[1][k1];
            }
            sum0 = sum0 + sum1 * weight[0][k0];
        }
        result[part] = (early && part == 1) ? -sum0 : sum0;
    }
}

__device__ inline bool frequency_tap_int(
    int k, int lowest, int highest, int logical, int physical, bool is_index, bool centered, int* index)
{
    int i = is_index ? k : (centered ? k + logical / 2 : (k < 0 ? k + logical : k));
    *index = i < 0 ? 0 : (i > physical - 1 ? physical - 1 : i);
    return k >= lowest && k <= highest;
}

// The 2-D case of sample_spectrum_linear_at, written out.
__device__ inline void sample_spectrum_linear_2d_at(
    const REAL* input, long long base, const COORD* f, int components,
    const long long* geometry, int is_rfft, int centered, int flip, REAL* result)
{
    const int lowest_y = (int)geometry[1], lowest_x = (int)geometry[2];
    const int highest_y = (int)geometry[4], highest_x = (int)geometry[5];
    const int logical_y = (int)geometry[7], logical_x = (int)geometry[8];
    const int physical_y = (int)geometry[10], physical_x = (int)geometry[11];
    const bool early = flip == 2 && f[1] < (COORD)0;
    const COORD y = early ? -f[0] : f[0], x = early ? -f[1] : f[1];
    const COORD yf = COORD_FLOOR(y), xf = COORD_FLOOR(x);
    const int y0 = (int)yf, x0 = (int)xf;
    const REAL ty = (REAL)(y - yf), tx = (REAL)(x - xf);
    const REAL wy[2] = {(REAL)1 - ty, ty}, wx[2] = {(REAL)1 - tx, tx};
    int iy[2], iy_flipped[2], ix[2];
    bool vy[2], vy_flipped[2], vx[2], negated[2];
    for (int k = 0; k < 2; ++k) {
        vy[k] = frequency_tap_int(y0 + k, lowest_y, highest_y, logical_y, physical_y, false, centered, &iy[k]);
        iy_flipped[k] = 0;
        vy_flipped[k] = flip == 1 && frequency_tap_int(
            -(y0 + k), lowest_y, highest_y, logical_y, physical_y, false, centered, &iy_flipped[k]);
        negated[k] = flip == 1 && x0 + k < 0;
        vx[k] = frequency_tap_int(negated[k] ? -(x0 + k) : x0 + k, lowest_x, highest_x, logical_x, physical_x,
                                  is_rfft, centered, &ix[k]);
    }
    const REAL* data = input + base * components;
    REAL sum1[2] = {(REAL)0, (REAL)0};
    for (int k1 = 0; k1 < 2; ++k1) {
        REAL sum2[2] = {(REAL)0, (REAL)0};
        for (int k2 = 0; k2 < 2; ++k2) {
            const bool flipped = negated[k2];
            REAL value[2] = {(REAL)0, (REAL)0};
            if ((flipped ? vy_flipped[k1] : vy[k1]) && vx[k2]) {
                const REAL* element = data + ((flipped ? iy_flipped[k1] : iy[k1]) * physical_x + ix[k2]) * components;
                value[0] = element[0];
                if (components == 2)
                    value[1] = flipped ? -element[1] : element[1];
            }
            for (int part = 0; part < components; ++part)
                sum2[part] = sum2[part] + value[part] * wx[k2];
        }
        for (int part = 0; part < components; ++part)
            sum1[part] = sum1[part] + sum2[part] * wy[k1];
    }
    result[0] = (REAL)0 + sum1[0] * (REAL)1;
    if (components == 2) {
        const REAL imag = (REAL)0 + sum1[1] * (REAL)1;
        result[1] = early ? -imag : imag;
    }
}

// sample_spectrum_at for LINEAR: the same operations in the same order, so the same bits, with a
// window of two samples per axis and 32-bit indices along each axis. Every size and every floored
// frequency should fit in an int. Call it with literal n, is_rfft, centered and flip so that it unrolls.
__device__ inline void sample_spectrum_linear_at(
    const REAL* input, long long base, const COORD* f, int n, int components,
    const long long* geometry, int is_rfft, int centered, int flip, REAL* result)
{
    if (n == 2) {
        sample_spectrum_linear_2d_at(input, base, f, components, geometry, is_rfft, centered, flip, result);
        return;
    }
    const bool early = flip == 2 && f[n - 1] < (COORD)0;
    int index[3][2], index_flipped[2][2];
    bool valid[3][2], valid_flipped[2][2], negated[2];
    REAL weight[3][2];
    int count[3];
    for (int j = 0; j < 3; ++j) {
        const int axis = j - (3 - n);
        if (axis < 0) {
            count[j] = 1;
            index[j][0] = 0;
            valid[j][0] = true;
            index_flipped[j][0] = 0;
            valid_flipped[j][0] = true;
            weight[j][0] = (REAL)1;
            continue;
        }
        count[j] = 2;
        const int lowest = (int)geometry[j], highest = (int)geometry[3 + j];
        const int logical = (int)geometry[6 + j], physical = (int)geometry[9 + j];
        const bool is_index = is_rfft && j == 2;
        const COORD x = early ? -f[axis] : f[axis];
        const COORD floored = COORD_FLOOR(x);
        const int first = (int)floored;
        const REAL t = (REAL)(x - floored);
        weight[j][0] = (REAL)1 - t;
        weight[j][1] = t;
        for (int k = 0; k < 2; ++k) {
            const int frequency = first + k;
            if (j < 2) {
                valid[j][k] = frequency_tap_int(frequency, lowest, highest, logical, physical, is_index, centered,
                                                &index[j][k]);
                valid_flipped[j][k] = flip == 1 && frequency_tap_int(
                    -frequency, lowest, highest, logical, physical, is_index, centered, &index_flipped[j][k]);
            } else {
                negated[k] = flip == 1 && frequency < 0;
                valid[j][k] = frequency_tap_int(negated[k] ? -frequency : frequency, lowest, highest, logical,
                                                physical, is_index, centered, &index[j][k]);
            }
        }
    }
    const int width = (int)geometry[11];
    const long long plane = geometry[10] * geometry[11];
    REAL sum0[2] = {(REAL)0, (REAL)0};
    for (int k0 = 0; k0 < count[0]; ++k0) {
        REAL sum1[2] = {(REAL)0, (REAL)0};
        for (int k1 = 0; k1 < count[1]; ++k1) {
            REAL sum2[2] = {(REAL)0, (REAL)0};
            for (int k2 = 0; k2 < count[2]; ++k2) {
                const bool flipped = negated[k2];
                const bool read = (flipped ? valid_flipped[0][k0] && valid_flipped[1][k1]
                                           : valid[0][k0] && valid[1][k1]) && valid[2][k2];
                REAL value[2] = {(REAL)0, (REAL)0};
                if (read) {
                    const long long at = flipped
                        ? base + (long long)index_flipped[0][k0] * plane + index_flipped[1][k1] * width
                        : base + (long long)index[0][k0] * plane + index[1][k1] * width;
                    const REAL* element = input + (at + index[2][k2]) * components;
                    value[0] = element[0];
                    if (components == 2)
                        value[1] = flipped ? -element[1] : element[1];
                }
                for (int part = 0; part < components; ++part)
                    sum2[part] = sum2[part] + value[part] * weight[2][k2];
            }
            for (int part = 0; part < components; ++part)
                sum1[part] = sum1[part] + sum2[part] * weight[1][k1];
        }
        for (int part = 0; part < components; ++part)
            sum0[part] = sum0[part] + sum1[part] * weight[0][k0];
    }
    result[0] = sum0[0];
    if (components == 2)
        result[1] = early ? -sum0[1] : sum0[1];
}
"""

_SPECTRUM_KERNEL = r"""
extern "C" __global__ void interpolate_spectrum(
    const REAL* input, const COORD* frequencies, REAL* output,
    const long long* offsets, const long long* frequency_batch, const long long* geometry,
    long long total, long long points, int n, int components, int interp,
    int is_rfft, int centered, int flip)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long b = e / points;
    const COORD* f = frequencies + (frequency_batch[b] * points + e % points) * n;
    REAL result[2];
    if (interp == 1 && n == 2)
        sample_spectrum_linear_2d_at(input, offsets[b], f, components, geometry, is_rfft, centered, flip, result);
    else
        sample_spectrum_at(input, offsets[b], f, n, components, interp, geometry, is_rfft, centered, flip, result);
    for (int part = 0; part < components; ++part)
        output[e * components + part] = result[part];
}
"""

_KERNELS: dict = {}
_INTERP_CODES = {"NEAREST": 0, "LINEAR": 1, "CUBIC": 2, "CUBIC_BSPLINE": 3, "LANCZOS4": 14, "LANCZOS6": 16,
                 "LANCZOS8": 18}
_BORDER_CODES = {"ZERO": 0, "VALUE": 0, "CLAMP": 1, "PERIODIC": 2, "MIRROR": 3, "REFLECT": 4}


def specialise(source: str, real: np.dtype, coord: np.dtype) -> str:
    """The CUDA source with REAL and COORD (and their math functions) replaced by the two types."""
    single, single_coord = np.dtype(real) == np.float32, np.dtype(coord) == np.float32
    return (
        source
        .replace("REAL_EPS", "1.1920928955078125e-07" if single else "2.220446049250313e-16")
        .replace("REAL_SIN", "sinf" if single else "sin")
        .replace("REAL_COS", "cosf" if single else "cos")
        .replace("COORD_ROUND", "roundf" if single_coord else "round")
        .replace("COORD_FLOOR", "floorf" if single_coord else "floor")
        .replace("REAL", "float" if single else "double")
        .replace("COORD", "float" if single_coord else "double")
    )


def spectrum_source() -> str:
    """Device functions ``axis_weights``, ``frequency_tap`` and ``sample_spectrum_at``, to be specialised."""
    return _WEIGHTS_SOURCE + _SPECTRUM_SOURCE


def spectrum_geometry(lowest, highest, logical, physical) -> np.ndarray:
    """The ``geometry`` argument of ``sample_spectrum_at``: four right-aligned triplets."""
    pad = 3 - len(logical)
    return np.array(
        [0] * pad + [int(v) for v in lowest] + [0] * pad + [int(v) for v in highest]
        + [1] * pad + [int(v) for v in logical] + [1] * pad + [int(v) for v in physical],
        dtype=np.int64,
    )


def real_space_source() -> str:
    """Device functions ``axis_weights``, ``axis_index`` and ``sample_at``, to be specialised."""
    return _WEIGHTS_SOURCE + _REAL_SPACE_SOURCE


def _kernel(xp, name: str, real: np.dtype, coord: np.dtype):
    key = (name, real.name, coord.name)
    kernel = _KERNELS.get(key)
    if kernel is None:
        source = specialise(
            _WEIGHTS_SOURCE
            + {"interpolate": _REAL_SPACE_SOURCE + _REAL_SPACE_KERNEL, "interpolate_spectrum": _SPECTRUM_SOURCE + _SPECTRUM_KERNEL}[name],
            real, coord,
        )
        kernel = xp.RawKernel(source, name, options=("--fmad=false",))
        _KERNELS[key] = kernel
    return kernel


def interpolate_gpu(xp, input, coordinates, interp, border, fill, real, offsets, coordinate_batch, points, n, *,
                    affine: bool = False):
    """Interpolate ``input`` at ``coordinates`` on the device.

    ``offsets`` and ``coordinate_batch`` have one entry per output batch element: where its data
    start in the flattened input (in elements), and which batch of coordinates it is sampled at.
    ``points`` is the shape of the points of one batch. Returns ``offsets.shape + points``.

    With ``affine``, ``coordinates`` is ``(Bc, n, n + 1)`` matrices instead, ``points`` is the
    ``n``-D output shape, and the point of an output element is its matrix times its index.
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
    _kernel(xp, "interpolate", real, coordinates.dtype)(
        ((total + threads - 1) // threads,), (threads,),
        (data, coordinates, output, offsets, coordinate_batch,
         np.int64(total), np.int64(n_points), np.int32(n), np.int32(components),
         np.int32(_INTERP_CODES[interp.name]), np.int32(_BORDER_CODES[border.name]),
         np.int64(sizes[0]), np.int64(sizes[1]), np.int64(sizes[2]),
         real.type(fill.real), real.type(fill.imag),
         np.int32(affine), np.int64(points[-2] if affine and n > 1 else 1), np.int64(points[-1] if affine else 1)),
    )
    return output


def interpolate_spectrum_gpu(
    xp, input, frequency, interp, real, offsets, frequency_batch, points, n, *,
    lowest, highest, logical, physical, is_rfft: bool, centered: bool, flip_per_index: bool,
):
    """Interpolate the spectra ``input`` at ``frequency`` (in samples) on the device.

    ``offsets`` and ``frequency_batch`` are as in :func:`interpolate_gpu`; ``lowest``, ``highest``,
    ``logical`` and ``physical`` have one entry per interpolated axis. Returns
    ``offsets.shape + points``.
    """
    real = np.dtype(real)
    components = 2 if input.dtype.kind == "c" else 1
    data = xp.ascontiguousarray(input)
    frequency = xp.ascontiguousarray(frequency)
    batch_shape = tuple(offsets.shape)
    offsets = xp.ascontiguousarray(offsets, dtype=xp.int64).reshape(-1)
    frequency_batch = xp.ascontiguousarray(frequency_batch, dtype=xp.int64).reshape(-1)
    n_points = int(np.prod(points, dtype=np.int64))
    total = int(offsets.size) * n_points
    output = xp.empty(batch_shape + tuple(points), dtype=input.dtype)
    if total == 0:
        return output
    geometry = spectrum_geometry(lowest, highest, logical, physical)
    flip = 0 if not is_rfft else (1 if flip_per_index else 2)
    threads = 256
    _kernel(xp, "interpolate_spectrum", real, frequency.dtype)(
        ((total + threads - 1) // threads,), (threads,),
        (data, frequency, output, offsets, frequency_batch, xp.asarray(geometry),
         np.int64(total), np.int64(n_points), np.int32(n), np.int32(components),
         np.int32(_INTERP_CODES[interp.name]), np.int32(is_rfft), np.int32(centered), np.int32(flip)),
    )
    return output
