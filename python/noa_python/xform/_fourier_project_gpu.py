# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Central-slice insertion, extraction, insert-and-extract and rasterisation as GPU kernels.

The insertion kernels run one thread per output element (voxel or output-slice pixel), which
loops over the input slices: the operations and their order are those of the array expressions
of ``fourier_project``. The windowed sinc takes a sine and two cosines, which the device may
round differently from the host, so the results agree with NumPy's to rounding, not bit for bit.

The extraction kernel runs one thread per slice pixel. Its windowed sinc is computed on the host, so
it gives NumPy's result exactly, except with the Lanczos interpolations, whose weights are computed
on the device.

The rasterisation kernel runs one thread per slice element and adds to the volume with atomic
operations: the order of the additions to one voxel is not defined, as with a scatter-add.
"""
from __future__ import annotations

import numpy as np

from ._interpolate_gpu import _INTERP_CODES, specialise, spectrum_geometry, spectrum_source

_SOURCE = r"""
__device__ inline COORD windowed_sinc(COORD fftfreq, COORD fftfreq_sinc, COORD fftfreq_blackman)
{
    const COORD x = fftfreq * (COORD)3.14159265358979323846;
    const COORD a = x / fftfreq_sinc;
    const COORD sinc = a == (COORD)0 ? (COORD)1 : C_SIN(a) / a;
    const COORD b = x / fftfreq_blackman;
    const COORD blackman = (COORD)0.42 + (COORD)0.5 * C_COS(b) + (COORD)0.08 * C_COS((COORD)2 * b);
    return sinc * blackman;
}

// parameters: slice height, slice width, ews y, ews x, sinc, blackman, cutoff squared.
// flags: 1 slice weights, 2 weights wanted, 4 input scaling, 8 curvature, 16 inclusive window.
__device__ inline void add_slices_at(
    const REAL* slices, const W_IN* weights, long long slice_base, const COORD* rotation, const COORD* scaling,
    long long n_slices, const long long* geometry, const COORD* parameters,
    COORD fz, COORD fy, COORD fx, int components, int interp, int centered, int flip, int flags,
    REAL* value, W_OUT* weight)
{
    const long long slice_elements = geometry[10] * geometry[11];
    const COORD blackman = parameters[5];
    for (long long i = 0; i < n_slices; ++i) {
        const COORD* r = rotation + i * 9;
        COORD rz = (r[0] * fz + r[1] * fy) + r[2] * fx;
        COORD ry, rx;
        if (flags & 8) {  // the distance to the slice depends on the in-plane frequency
            ry = (r[3] * fz + r[4] * fy) + r[5] * fx;
            rx = (r[6] * fz + r[7] * fy) + r[8] * fx;
            rz = rz - ((parameters[2] * ry) * ry + (parameters[3] * rx) * rx);
        }
        const COORD distance = C_ABS(rz);
        if (!((flags & 16) ? distance <= blackman : distance < blackman))
            continue;
        if (!(flags & 8)) {
            ry = (r[3] * fz + r[4] * fy) + r[5] * fx;
            rx = (r[6] * fz + r[7] * fy) + r[8] * fx;
        }
        if (flags & 4) {
            const COORD* s = scaling + i * 4;
            const COORD t0 = s[0] * ry + s[1] * rx;
            const COORD t1 = s[2] * ry + s[3] * rx;
            ry = t0;
            rx = t1;
        }
        const COORD window = windowed_sinc(rz, parameters[4], blackman);
        const COORD f[2] = {ry * parameters[0], rx * parameters[1]};
        REAL sampled[2];
        if (interp == 1)
            nd::sample_spectrum_linear_at(slices, slice_base + i * slice_elements, f, 2, components, geometry, 1,
                                          centered, flip, sampled);
        else
            nd::sample_spectrum_at(slices, slice_base + i * slice_elements, f, 2, components, interp, geometry, 1,
                                   centered, flip, sampled);
        for (int part = 0; part < components; ++part)
            value[part] = value[part] + sampled[part] * (REAL)window;
        if (flags & 2) {
            W_OUT w = (W_OUT)window;
            if (flags & 1) {
                W_IN sampled_weight[2];
                if (interp == 1)
                    nw::sample_spectrum_linear_at(weights, slice_base + i * slice_elements, f, 2, 1, geometry, 1,
                                                  centered, flip, sampled_weight);
                else
                    nw::sample_spectrum_at(weights, slice_base + i * slice_elements, f, 2, 1, interp, geometry, 1,
                                           centered, flip, sampled_weight);
                w = (W_OUT)sampled_weight[0] * w;
            }
            *weight = *weight + w;
        }
    }
}

extern "C" __global__ void insert_central_slices(
    const REAL* slices, const W_IN* weights, const COORD* rotation, const COORD* scaling,
    const REAL* existing, const W_OUT* existing_weight, REAL* output, W_OUT* output_weight,
    const long long* slice_batch, const COORD* kz, const COORD* ky, const COORD* kx,
    const long long* geometry, const COORD* parameters,
    long long total, long long n_slices, long long depth, long long height, long long width,
    int components, int interp, int centered, int flip, int flags)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long voxels = depth * height * width;
    const long long b = e / voxels;
    const long long p = e % voxels;
    const COORD fz = kz[p / (height * width)], fy = ky[(p / width) % height], fx = kx[p % width];
    REAL value[2] = {(REAL)0, (REAL)0};
    W_OUT weight = (W_OUT)0;
    const bool inside = ((fz * fz + fy * fy) + fx * fx) <= parameters[6];
    if (inside)
        add_slices_at(slices, weights, slice_batch[b] * n_slices * geometry[10] * geometry[11],
                      rotation + b * n_slices * 9, scaling + b * n_slices * 4, n_slices, geometry, parameters,
                      fz, fy, fx, components, interp, centered, flip, flags, value, &weight);
    for (int part = 0; part < components; ++part) {
        const REAL before = existing[e * components + part];
        output[e * components + part] = inside ? before + value[part] : before;
    }
    if (flags & 2)
        output_weight[e] = inside ? existing_weight[e] + weight : existing_weight[e];
}

// The frequency in the volume of the slice frequency (sy, sx): scaling, curvature, rotation.
__device__ inline void slice2grid(
    COORD sy, COORD sx, const COORD* scaling, const COORD* rotation, const COORD* parameters,
    bool has_scaling, bool has_ews, COORD* g)
{
    if (has_scaling) {
        const COORD t0 = scaling[0] * sy + scaling[1] * sx;
        const COORD t1 = scaling[2] * sy + scaling[3] * sx;
        sy = t0;
        sx = t1;
    }
    if (has_ews) {
        const COORD sz = (parameters[2] * sy) * sy + (parameters[3] * sx) * sx;
        for (int r = 0; r < 3; ++r)
            g[r] = (rotation[r * 3] * sz + rotation[r * 3 + 1] * sy) + rotation[r * 3 + 2] * sx;
    } else {
        for (int r = 0; r < 3; ++r)
            g[r] = rotation[r * 3 + 1] * sy + rotation[r * 3 + 2] * sx;
    }
}

// More flags: 32 output scaling, 64 divide by the weights, 128 a window along w.
extern "C" __global__ void insert_and_extract_central_slices(
    const REAL* slices, const W_IN* weights, const COORD* rotation, const COORD* scaling,
    const COORD* output_rotation, const COORD* output_scaling,
    const REAL* existing, const W_OUT* existing_weight, REAL* output, W_OUT* output_weight,
    const long long* slice_batch, const COORD* fy, const COORD* fx,
    const long long* geometry, const COORD* parameters,
    const COORD* w_offsets, const REAL* w_values, const W_OUT* w_weights,
    long long total, long long n_slices, long long n_outputs, long long height, long long width,
    long long window_size, int components, int interp, int centered, int flip, int flags)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long pixels = height * width;
    const long long image = e / pixels;  // over the batches and the output slices
    const long long b = image / n_outputs;
    const long long p = e % pixels;
    COORD g[3];
    slice2grid(fy[p / width], fx[p % width], output_scaling + image * 4, output_rotation + image * 9, parameters,
               flags & 32, flags & 8, g);

    REAL out[2];
    for (int part = 0; part < components; ++part)
        out[part] = existing[e * components + part];
    W_OUT weight_out = (flags & 2) ? existing_weight[e] : (W_OUT)0;
    const int inner = (flags & 64) ? (flags | 2) : flags;  // the weights are needed to divide by them
    for (long long s = 0; s < window_size; ++s) {
        const COORD fz = (flags & 128) ? g[0] + w_offsets[s] : g[0];
        if (!(((fz * fz + g[1] * g[1]) + g[2] * g[2]) <= parameters[6]))
            continue;
        REAL value[2] = {(REAL)0, (REAL)0};
        W_OUT weight = (W_OUT)0;
        add_slices_at(slices, weights, slice_batch[b] * n_slices * geometry[10] * geometry[11],
                      rotation + b * n_slices * 9, scaling + b * n_slices * 4, n_slices, geometry, parameters,
                      fz, g[1], g[2], components, interp, centered, flip, inner, value, &weight);
        if (flags & 64) {
            const W_OUT magnitude = weight < (W_OUT)0 ? -weight : weight;
            const REAL divisor = (REAL)(magnitude > (W_OUT)1 ? magnitude : (W_OUT)1);
            for (int part = 0; part < components; ++part)
                value[part] = value[part] / divisor;
        }
        if (flags & 128) {
            for (int part = 0; part < components; ++part)
                value[part] = value[part] * w_values[s];
            weight = weight * w_weights[s];
        }
        for (int part = 0; part < components; ++part)
            out[part] = out[part] + value[part];
        weight_out = weight_out + weight;
    }
    for (int part = 0; part < components; ++part)
        output[e * components + part] = out[part];
    if (flags & 2)
        output_weight[e] = weight_out;
}

// Passed by value. parameters: ews y, ews x at 2, 3 (see slice2grid), cutoff squared at 6.
struct ExtractSettings {
    long long geometry[12];
    long long total, n_slices, height, width, logical_width, window_size;
    COORD parameters[7];
    COORD target[3];
    int components, interp, volume_centered, slices_centered, flip, flags;
};

__device__ inline COORD slice_fftfreq(long long index, long long size, bool centered)
{
    const long long k = centered ? index - size / 2 : (index < (size + 1) / 2 ? index : index - size);
    return (COORD)k / (COORD)size;
}

extern "C" __global__ void extract_central_slices(
    const REAL* volume, const W_IN* weights, const COORD* rotation, const COORD* scaling,
    REAL* output, W_OUT* output_weight, const long long* volume_batch,
    const COORD* w_offsets, const COORD* w_values, const ExtractSettings s)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= s.total)
        return;
    const long long pixels = s.height * s.width;
    const long long image = e / pixels;  // over the batches and the slices
    const unsigned int p = (unsigned int)(e - image * pixels), width = (unsigned int)s.width;
    const long long volume_base = volume_batch[image / s.n_slices] * s.geometry[9] * s.geometry[10] * s.geometry[11];
    COORD g[3];
    slice2grid(slice_fftfreq(p / width, s.height, s.slices_centered), (COORD)(p % width) / (COORD)s.logical_width,
               scaling + image * 4, rotation + image * 9, s.parameters, s.flags & 32, s.flags & 8, g);

    REAL out[2] = {(REAL)0, (REAL)0};
    W_OUT weight_out = (W_OUT)0;
    for (long long i = 0; i < s.window_size; ++i) {
        const COORD fz = (s.flags & 128) ? g[0] + w_offsets[i] : g[0];
        if (!(((fz * fz + g[1] * g[1]) + g[2] * g[2]) <= s.parameters[6]))
            continue;
        const COORD f[3] = {fz * s.target[0], g[1] * s.target[1], g[2] * s.target[2]};
        REAL value[2];
        if (s.interp == 1)
            nd::sample_spectrum_linear_at(volume, volume_base, f, 3, s.components, s.geometry, 1, s.volume_centered,
                                          2, value);
        else
            nd::sample_spectrum_at(volume, volume_base, f, 3, s.components, s.interp, s.geometry, 1,
                                   s.volume_centered, s.flip, value);
        W_OUT weight = (W_OUT)1;
        if (s.flags & 1) {
            W_IN sampled_weight[2];
            if (s.interp == 1)
                nw::sample_spectrum_linear_at(weights, volume_base, f, 3, 1, s.geometry, 1, s.volume_centered, 2,
                                              sampled_weight);
            else
                nw::sample_spectrum_at(weights, volume_base, f, 3, 1, s.interp, s.geometry, 1, s.volume_centered,
                                       s.flip, sampled_weight);
            weight = (W_OUT)sampled_weight[0];
        }
        if (s.flags & 128) {
            for (int part = 0; part < s.components; ++part)
                value[part] = value[part] * (REAL)w_values[i];
            weight = weight * (W_OUT)w_values[i];
        }
        for (int part = 0; part < s.components; ++part)
            out[part] = out[part] + value[part];
        weight_out = weight_out + weight;
    }
    for (int part = 0; part < s.components; ++part)
        output[e * s.components + part] = out[part];
    if (s.flags & 2)
        output_weight[e] = weight_out;
}

__device__ inline long long frequency_index(long long k, long long size, bool centered)
{
    return centered ? k + size / 2 : (k < 0 ? k + size : k);
}

// sizes: slice count, height, stored width; volume depth, height, stored width; logical depth, height.
// parameters: target depth, height, width, ews y, ews x (at 2, 3: see slice2grid), cutoff squared at 6.
extern "C" __global__ void rasterize_central_slices(
    const REAL* slices, const W_IN* weights, const COORD* rotation, const COORD* scaling,
    REAL* volume, W_OUT* volume_weight, const COORD* fy, const COORD* fx,
    const long long* sizes, const COORD* parameters, const COORD* target,
    long long total, int components, int centered, int flags)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long height = sizes[1], width = sizes[2];
    const long long n = e / (height * width);
    const long long p = e % (height * width);
    COORD g[3];
    slice2grid(fy[p / width], fx[p % width], scaling + n * 4, rotation + n * 9, parameters, flags & 32, flags & 8, g);
    if (((g[0] * g[0] + g[1] * g[1]) + g[2] * g[2]) > parameters[6])
        return;
    REAL value[2] = {slices[e * components], components == 2 ? slices[e * components + 1] : (REAL)0};
    if (g[2] < (COORD)0) {  // the Hermitian mate
        for (int r = 0; r < 3; ++r)
            g[r] = -g[r];
        value[1] = -value[1];
    }
    long long base[3];
    COORD fraction[2][3];
    for (int r = 0; r < 3; ++r) {
        const COORD frequency = g[r] * target[r];
        const COORD floored = COORD_FLOOR(frequency);
        base[r] = (long long)floored;
        fraction[1][r] = frequency - floored;
        fraction[0][r] = (COORD)1 - fraction[1][r];
    }
    const long long depth_v = sizes[3], height_v = sizes[4], width_v = sizes[5];
    const W_OUT slice_weight = (flags & 1) ? (W_OUT)weights[e] : (W_OUT)1;
    for (int w = 0; w < 2; ++w) {
        const long long index_w = frequency_index(base[0] + w, sizes[6], centered);
        if (index_w < 0 || index_w >= depth_v)
            continue;
        for (int v = 0; v < 2; ++v) {
            const long long index_v = frequency_index(base[1] + v, sizes[7], centered);
            if (index_v < 0 || index_v >= height_v)
                continue;
            for (int u = 0; u < 2; ++u) {
                const long long index_u = base[2] + u;
                if (index_u < 0 || index_u >= width_v)
                    continue;
                const COORD kernel = (fraction[w][0] * fraction[v][1]) * fraction[u][2];
                const long long linear = (index_w * height_v + index_v) * width_v + index_u;
                for (int part = 0; part < components; ++part)
                    atomicAdd(volume + linear * components + part, value[part] * (REAL)kernel);
                if (flags & 2)
                    atomicAdd(volume_weight + linear, (flags & 1) ? slice_weight * (W_OUT)kernel : (W_OUT)kernel);
            }
        }
    }
    if (base[2] != 0)
        return;
    // Where the window starts on the plane x = 0: the conjugate at (x = 0, -y, -z), same weights.
    for (int w = 0; w < 2; ++w) {
        const long long index_w = frequency_index(-(base[0] + w), sizes[6], centered);
        if (index_w < 0 || index_w >= depth_v)
            continue;
        for (int v = 0; v < 2; ++v) {
            const long long index_v = frequency_index(-(base[1] + v), sizes[7], centered);
            if (index_v < 0 || index_v >= height_v)
                continue;
            const COORD kernel = (fraction[w][0] * fraction[v][1]) * fraction[0][2];
            const long long linear = (index_w * height_v + index_v) * width_v;
            atomicAdd(volume + linear * components, value[0] * (REAL)kernel);
            if (components == 2)
                atomicAdd(volume + linear * components + 1, -value[1] * (REAL)kernel);
            if (flags & 2)
                atomicAdd(volume_weight + linear, (flags & 1) ? slice_weight * (W_OUT)kernel : (W_OUT)kernel);
        }
    }
}
"""

_MODULES: dict = {}
_THREADS = 256
_C = {"float32": "float", "float64": "double"}

WEIGHTS_IN, WEIGHTS_OUT, SCALING, CURVATURE, INCLUSIVE, OUTPUT_SCALING, CORRECT, W_WINDOW = 1, 2, 4, 8, 16, 32, 64, 128


def _kernel(xp, name: str, real, coord, weight_in, weight_out):
    real, coord, weight_in, weight_out = (np.dtype(t) for t in (real, coord, weight_in, weight_out))
    key = (real.name, coord.name, weight_in.name, weight_out.name)
    module = _MODULES.get(key)
    if module is None:
        single = coord == np.float32
        body = (
            _SOURCE.replace("W_IN", _C[weight_in.name]).replace("W_OUT", _C[weight_out.name])
            .replace("C_SIN", "sinf" if single else "sin").replace("C_COS", "cosf" if single else "cos")
            .replace("C_ABS", "fabsf" if single else "fabs")
        )
        code = (
            "namespace nd {" + specialise(spectrum_source(), real, coord) + "}\n"
            + "namespace nw {" + specialise(spectrum_source(), weight_in, coord) + "}\n"
            + specialise(body, real, coord)
        )
        module = xp.RawModule(code=code, options=("--fmad=false",))
        _MODULES[key] = module
    return module.get_function(name)


def _launch(kernel, total: int, arguments) -> None:
    if total:
        kernel(((total + _THREADS - 1) // _THREADS,), (_THREADS,), arguments)


def _contiguous(xp, array, dtype=None):
    return xp.ascontiguousarray(array, dtype=dtype)


def _parameters(xp, ct, values):
    return xp.asarray(np.array([ct(v) for v in values], dtype=ct))


def _real(dtype) -> np.dtype:
    return np.dtype(dtype).char.lower() == "f" and np.dtype(np.float32) or np.dtype(np.float64)


def _slice_arguments(xp, slices, weights, rotation, scaling, ct):
    """The slices, their weights and matrices as the kernels read them, and the flags they set."""
    flags = 0
    data = _contiguous(xp, slices)
    if weights is None:
        weights_in, weight_type = data, _real(slices.dtype)  # not read
    else:
        weights_in, weight_type = _contiguous(xp, weights), weights.dtype
        flags |= WEIGHTS_IN
    rotation = _contiguous(xp, rotation, ct)
    if scaling is None:
        scaling = rotation  # not read
    else:
        scaling = _contiguous(xp, scaling, ct)
        flags |= SCALING
    return data, weights_in, weight_type, rotation, scaling, flags


def insert_gpu(xp, layout, interp, slices, weights, slice_hw, rotation, scaling, ews, slice_batch,
               kz, ky, kx, fftfreq_sinc, fftfreq_blackman, cutoff_sqd, existing, existing_weight):
    """``slices`` ``(Bs.., N, H, W // 2 + 1)``; ``rotation``/``scaling`` ``(Bo.., N, 3, 3)``/``(.., 2, 2)``;
    ``slice_batch``: the index of the slices of every output batch element; ``existing`` and
    ``existing_weight`` (or None): the arrays ``(Bo.., D, H, W // 2 + 1)`` to add to (not modified)."""
    from ..fft.frequency import frequency_bounds, rfft_shape

    ct = np.dtype(kz.dtype).type
    data, weights_in, weight_in_type, rotation, scaling, flags = _slice_arguments(
        xp, slices, weights if existing_weight is not None else None, rotation, scaling, ct)
    flags |= INCLUSIVE
    if ews is not None:
        flags |= CURVATURE
    output = xp.empty_like(existing)
    if existing_weight is None:
        weight_out_type, output_weight, existing_weight = _real(slices.dtype), output, existing  # not read
    else:
        flags |= WEIGHTS_OUT
        weight_out_type = existing_weight.dtype
        output_weight = xp.empty_like(existing_weight)
    lowest, highest = frequency_bounds(slice_hw, rfft=True)
    geometry = spectrum_geometry(lowest, highest, slice_hw, rfft_shape(slice_hw))
    ews = (0, 0) if ews is None else ews
    parameters = _parameters(xp, ct, [slice_hw[0], slice_hw[1], ews[0], ews[1], fftfreq_sinc, fftfreq_blackman,
                                      cutoff_sqd])
    depth, height, width = (int(s) for s in existing.shape[-3:])
    total = int(np.prod(existing.shape, dtype=np.int64))
    _launch(
        _kernel(xp, "insert_central_slices", _real(slices.dtype), ct, weight_in_type, weight_out_type), total,
        (data, weights_in, rotation, scaling, _contiguous(xp, existing), _contiguous(xp, existing_weight),
         output, output_weight, _contiguous(xp, slice_batch, xp.int64).reshape(-1),
         _contiguous(xp, kz).reshape(-1), _contiguous(xp, ky).reshape(-1), _contiguous(xp, kx).reshape(-1),
         xp.asarray(geometry), parameters,
         np.int64(total), np.int64(slices.shape[-3]), np.int64(depth), np.int64(height), np.int64(width),
         np.int32(2 if slices.dtype.kind == "c" else 1), np.int32(_INTERP_CODES[interp.name]),
         np.int32(layout.is_xc2xx), np.int32(1 if interp.window_size() > 2 else 2), np.int32(flags)),
    )
    return output, (output_weight if flags & WEIGHTS_OUT else None)


def insert_and_extract_gpu(xp, layout, interp, slices, weights, slice_hw, rotation, scaling, output_rotation,
                           output_scaling, ews, slice_batch, fy, fx, fftfreq_sinc, fftfreq_blackman, cutoff_sqd,
                           w_offsets, w_values, correct_weights, need_weight, existing, existing_weight):
    """Arguments as in :func:`insert_gpu`; ``output_rotation``/``output_scaling`` are ``(Bo.., No, ., .)``,
    ``existing`` ``(Bo.., No, H, W // 2 + 1)``; ``w_offsets``/``w_values``: the offsets along w and the
    values of the window there (host, coordinate type), or None for a plain extraction."""
    from ..fft.frequency import frequency_bounds, rfft_shape

    ct = np.dtype(fy.dtype).type
    real = _real(slices.dtype)
    data, weights_in, weight_in_type, rotation, scaling, flags = _slice_arguments(
        xp, slices, weights if need_weight else None, rotation, scaling, ct)
    if ews is not None:
        flags |= CURVATURE
    if correct_weights:
        flags |= CORRECT
    output_rotation = _contiguous(xp, output_rotation, ct)
    if output_scaling is None:
        output_scaling = output_rotation  # not read
    else:
        output_scaling = _contiguous(xp, output_scaling, ct)
        flags |= OUTPUT_SCALING
    output = xp.empty_like(existing)
    if existing_weight is None:
        weight_out_type, output_weight, existing_weight = real, output, existing  # not read
    else:
        flags |= WEIGHTS_OUT
        weight_out_type = existing_weight.dtype
        output_weight = xp.empty_like(existing_weight)
    if w_offsets is None:
        window_size = 1
        w_offsets = np.zeros(1, dtype=ct)
        w_values = np.ones(1, dtype=ct)
    else:
        flags |= W_WINDOW
        window_size = len(w_offsets)
    lowest, highest = frequency_bounds(slice_hw, rfft=True)
    geometry = spectrum_geometry(lowest, highest, slice_hw, rfft_shape(slice_hw))
    ews = (0, 0) if ews is None else ews
    parameters = _parameters(xp, ct, [slice_hw[0], slice_hw[1], ews[0], ews[1], fftfreq_sinc, fftfreq_blackman,
                                      cutoff_sqd])
    n_outputs, height, width = (int(s) for s in existing.shape[-3:])
    total = int(np.prod(existing.shape, dtype=np.int64))
    _launch(
        _kernel(xp, "insert_and_extract_central_slices", real, ct, weight_in_type, weight_out_type), total,
        (data, weights_in, rotation, scaling, output_rotation, output_scaling,
         _contiguous(xp, existing), _contiguous(xp, existing_weight), output, output_weight,
         _contiguous(xp, slice_batch, xp.int64).reshape(-1),
         _contiguous(xp, fy).reshape(-1), _contiguous(xp, fx).reshape(-1), xp.asarray(geometry), parameters,
         xp.asarray(np.asarray(w_offsets, dtype=ct)), xp.asarray(np.asarray(w_values).astype(real)),
         xp.asarray(np.asarray(w_values).astype(weight_out_type)),
         np.int64(total), np.int64(slices.shape[-3]), np.int64(n_outputs), np.int64(height), np.int64(width),
         np.int64(window_size), np.int32(2 if slices.dtype.kind == "c" else 1),
         np.int32(_INTERP_CODES[interp.name]), np.int32(layout.is_xc2xx),
         np.int32(1 if interp.window_size() > 2 else 2), np.int32(flags)),
    )
    return output, (output_weight if flags & WEIGHTS_OUT else None)


def extract_gpu(xp, layout, interp, volume, weights, volume_batch, grid, slice_shape, rotation, scaling, ews, target,
                w_offsets, w_values, cutoff_sqd, weight_type):
    """``volume`` ``(Bv.., D, H, W // 2 + 1)`` of logical shape ``grid``; ``slice_shape``: logical ``(B.., N, H, W)``;
    ``volume_batch``: the index of the volume of every output batch element (host); ``rotation``/``scaling``
    ``(B.., N, 3, 3)``/``(.., 2, 2)``; ``w_offsets``/``w_values`` as in :func:`insert_and_extract_gpu`;
    ``weight_type``: the dtype of the weights to return, or None. Returns new arrays."""
    from ..fft.frequency import frequency_bounds, rfft_shape

    ct = rotation.dtype.type
    real = _real(volume.dtype)
    data, weights_in, weight_in_type, rotation, scaling, flags = _slice_arguments(
        xp, volume, weights if weight_type is not None else None, rotation, scaling, ct)
    if flags & SCALING:
        flags = (flags & ~SCALING) | OUTPUT_SCALING  # slice2grid reads the scaling under this flag
    if ews is not None:
        flags |= CURVATURE
    shape = rfft_shape(slice_shape)
    output = xp.empty(shape, dtype=volume.dtype)
    if weight_type is None:
        weight_out_type, output_weight = real, output  # not written
    else:
        flags |= WEIGHTS_OUT
        weight_out_type, output_weight = weight_type, xp.empty(shape, dtype=weight_type)
    if w_offsets is None:
        w_offsets = w_values = rotation  # not read
        window_size = 1
    else:
        flags |= W_WINDOW
        window_size = len(w_offsets)
        w_offsets, w_values = _parameters(xp, ct, w_offsets), _parameters(xp, ct, w_values)
    settings = np.zeros((), dtype=np.dtype([  # ExtractSettings
        ("geometry", np.int64, 12), ("sizes", np.int64, 6), ("parameters", ct, 7), ("target", ct, 3),
        ("options", np.int32, 6)], align=True))
    total = int(np.prod(shape, dtype=np.int64))
    settings["geometry"] = spectrum_geometry(*frequency_bounds(grid, rfft=True), grid, rfft_shape(grid))
    settings["sizes"] = (total, shape[-3], shape[-2], shape[-1], slice_shape[-1], window_size)
    settings["parameters"] = (0, 0, *((0, 0) if ews is None else ews), 0, 0, cutoff_sqd)
    settings["target"] = target
    settings["options"] = (2 if volume.dtype.kind == "c" else 1, _INTERP_CODES[interp.name], layout.is_xc2xx,
                           layout.is_xx2xc, 1 if interp.window_size() > 2 else 2, flags)
    _launch(
        _kernel(xp, "extract_central_slices", real, ct, weight_in_type, weight_out_type), total,
        (data, weights_in, rotation, scaling, output, output_weight,
         xp.asarray(np.ascontiguousarray(volume_batch, dtype=np.int64)), w_offsets, w_values, settings),
    )
    return output, (output_weight if flags & WEIGHTS_OUT else None)


def rasterize_gpu(xp, layout, slices, weights, rotation, scaling, ews, fy, fx, grid, target, cutoff_sqd,
                  volume, volume_weight):
    """Add the slices ``(N, H, W // 2 + 1)`` to ``volume`` (and ``volume_weight``, or None) in place."""
    ct = np.dtype(fy.dtype).type
    data, weights_in, weight_in_type, rotation, scaling, flags = _slice_arguments(
        xp, slices, weights if volume_weight is not None else None, rotation, scaling, ct)
    if flags & SCALING:
        flags = (flags & ~SCALING) | OUTPUT_SCALING  # slice2grid reads the scaling under this flag
    if ews is not None:
        flags |= CURVATURE
    if volume_weight is None:
        weight_out_type, weight_array = _real(slices.dtype), volume  # not read
    else:
        flags |= WEIGHTS_OUT
        weight_out_type, weight_array = volume_weight.dtype, volume_weight
    ews = (0, 0) if ews is None else ews
    parameters = _parameters(xp, ct, [0, 0, ews[0], ews[1], 0, 0, cutoff_sqd])
    count, height, width = (int(s) for s in slices.shape)
    sizes = np.array([count, height, width, *(int(s) for s in volume.shape), grid[0], grid[1]], dtype=np.int64)
    total = count * height * width
    _launch(
        _kernel(xp, "rasterize_central_slices", _real(slices.dtype), ct, weight_in_type, weight_out_type), total,
        (data, weights_in, rotation, scaling, volume, weight_array,
         _contiguous(xp, fy).reshape(-1), _contiguous(xp, fx).reshape(-1),
         xp.asarray(sizes), parameters, _parameters(xp, ct, target),
         np.int64(total), np.int32(2 if slices.dtype.kind == "c" else 1), np.int32(layout.is_xx2xc),
         np.int32(flags)),
    )
