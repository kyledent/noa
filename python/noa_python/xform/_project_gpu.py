# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The real-space projections as GPU kernels: one thread per output element.

Each kernel does what the array expressions of ``project`` do, in the same order and without fused
multiply-add: the coordinates are the same left folds, the images are summed in order, and the
steps along the projection axis are summed in the blocks ``project`` uses (a partial sum per block,
the partial sums added in order). The results are therefore those of the NumPy path, bit for bit.
"""
from __future__ import annotations

import numpy as np

from ._interpolate_gpu import _INTERP_CODES, real_space_source, specialise

_ARRAY_READERS = r"""
// The 2-D or 3-D array that starts at data[base * components], read at c with zeros out of bounds.
__device__ inline void read_at(
    const REAL* data, unsigned long long, long long base, long long, const COORD* c, int n, int components,
    int interp, const long long* sizes, REAL* result)
{
    if (interp == 1 && n == 2)
        sample_linear_2d_at(data, base, c, components, (int)sizes[1], (int)sizes[2], (REAL)0, (REAL)0, result);
    else
        sample_at(data, base, c, n, components, interp, 0, sizes, (REAL)0, (REAL)0, result);
}
"""

_TEXTURE_READERS = r"""
// The layer of a hardware texture (border ZERO) read at c.
__device__ inline void read_at(
    const REAL*, unsigned long long texture, long long, long long layer, const COORD* c, int, int,
    int interp, const long long*, REAL* result)
{
    const COORD norm[3] = {(COORD)1, (COORD)1, (COORD)1};
    const Value value = sample_texture((cudaTextureObject_t)texture, c, norm, (int)layer, interp == 3, 0);
    result[0] = value.re;
    result[1] = value.im;
}
"""

_SOURCE = r"""
#if KERNEL_RANK == 2
// Sum over the images of one batch of each image interpolated at rows @ (z, y, x, 1).
// matrices: (Bm, N, 2, 4), the y and x rows. The first image starts the sum.
__device__ inline void backproject_at(
    const REAL* images, unsigned long long texture, long long first_image, const COORD* matrices,
    long long n_images, const COORD* point, int components, int interp, const long long* image_sizes,
    REAL* value)
{
    const long long image_elements = image_sizes[1] * image_sizes[2];
    for (long long i = 0; i < n_images; ++i) {
        const COORD* m = matrices + i * 8;
        COORD c[2];
        for (int r = 0; r < 2; ++r) {
            COORD acc = m[r * 4] * point[0];
            acc = acc + m[r * 4 + 1] * point[1];
            acc = acc + m[r * 4 + 2] * point[2];
            c[r] = acc + m[r * 4 + 3];
        }
        REAL sampled[2];
        read_at(images, texture, (first_image + i) * image_elements, first_image + i, c, 2, components, interp,
                image_sizes, sampled);
        for (int part = 0; part < components; ++part)
            value[part] = i == 0 ? sampled[part] : value[part] + sampled[part];
    }
}

extern "C" __global__ void backward_project(
    const REAL* images, unsigned long long texture, const COORD* matrices, const REAL* existing, REAL* output,
    const long long* image_batch, const long long* matrix_batch,
    long long total, long long n_images, int components, int interp, int add,
    long long image_height, long long image_width, long long depth, long long height, long long width)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long voxels = depth * height * width;
    const long long b = e / voxels;
    const long long p = e % voxels;
    const COORD point[3] = {(COORD)(p / (height * width)), (COORD)((p / width) % height), (COORD)(p % width)};
    const long long image_sizes[3] = {1, image_height, image_width};
    REAL value[2];
    backproject_at(images, texture, image_batch[b] * n_images, matrices + matrix_batch[b] * n_images * 8,
                   n_images, point, components, interp, image_sizes, value);
    for (int part = 0; part < components; ++part)
        output[e * components + part] = add ? existing[e * components + part] + value[part] : value[part];
}

#endif

// The volume coordinate of step k of the ray through the pixel (y, x) of an image.
// ray: axis[3], centre of the selected plane, index of that plane (as a COORD), then the 3x4 matrix.
__device__ inline void ray_point(const COORD* ray, COORD y, COORD x, COORD step, COORD* c)
{
    const COORD* axis = ray;
    const COORD* m = ray + 5;
    COORD plane[3];
    for (int r = 0; r < 3; ++r)
        plane[r] = (m[r * 4 + 1] * y + m[r * 4 + 2] * x) + m[r * 4 + 3];
    const int selected = (int)ray[4];
    const COORD distance = (ray[3] - plane[selected]) / axis[selected];
    for (int r = 0; r < 3; ++r)
        c[r] = (plane[r] + axis[r] * step) + axis[r] * distance;
}

#if KERNEL_RANK == 3
extern "C" __global__ void forward_project(
    const REAL* volume, unsigned long long texture, const COORD* rays, const REAL* existing, REAL* output, const long long* volume_batch,
    long long total, int components, int interp, long long window, long long radius, long long block,
    long long depth, long long height, long long width, long long image_height, long long image_width)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long pixels = image_height * image_width;
    const long long b = e / pixels;
    const long long p = e % pixels;
    const COORD y = (COORD)(p / image_width), x = (COORD)(p % image_width);
    const long long sizes[3] = {depth, height, width};
    const long long base = volume_batch[b] * depth * height * width;
    const int size = interp < 2 ? 2 : 4;  // samples along an axis; nearest counts as linear, as in noa
    const int first = -((size - 1) / 2), last = size / 2;

    REAL image[2] = {(REAL)0, (REAL)0};
    for (long long k0 = 0; k0 < window; k0 += block) {
        REAL partial[2];
        for (long long k = k0; k < k0 + block && k < window; ++k) {
            COORD c[3];
            ray_point(rays + b * 17, y, x, (COORD)(k - radius), c);
            bool outside = false;
            for (int j = 0; j < 3; ++j) {
                const long long index = (long long)COORD_FLOOR(c[j]);
                outside = outside || index + last < 0 || index + first >= sizes[j];
            }
            REAL sampled[2] = {(REAL)0, (REAL)0};
            if (!outside)
                read_at(volume, texture, base, 0, c, 3, components, interp, sizes, sampled);
            for (int part = 0; part < components; ++part)
                partial[part] = k == k0 ? sampled[part] : partial[part] + sampled[part];
        }
        for (int part = 0; part < components; ++part)
            image[part] = image[part] + partial[part];
    }
    for (int part = 0; part < components; ++part)
        output[e * components + part] = existing[e * components + part] + image[part];
}

#endif

#if KERNEL_RANK == 2
extern "C" __global__ void backward_and_forward_project(
    const REAL* images, unsigned long long texture, const COORD* matrices, const COORD* rays, const REAL* existing, REAL* output,
    const long long* image_batch, const long long* matrix_batch,
    long long total, long long n_images, int components, int interp,
    long long window, long long radius, long long block,
    long long depth, long long height, long long width,
    long long input_height, long long input_width, long long image_height, long long image_width)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long pixels = image_height * image_width;
    const long long b = e / pixels;
    const long long p = e % pixels;
    const COORD y = (COORD)(p / image_width), x = (COORD)(p % image_width);
    const COORD sizes[3] = {(COORD)depth, (COORD)height, (COORD)width};
    const long long image_sizes[3] = {1, input_height, input_width};
    const COORD one = (COORD)1;

    REAL image[2] = {(REAL)0, (REAL)0};
    for (long long k0 = 0; k0 < window; k0 += block) {
        REAL partial[2];
        for (long long k = k0; k < k0 + block && k < window; ++k) {
            COORD c[3];
            ray_point(rays + b * 17, y, x, (COORD)(k - radius), c);
            bool keep = true;
            for (int j = 0; j < 3; ++j)
                keep = keep && !(c[j] < -one || c[j] > sizes[j]);
            REAL value[2] = {(REAL)0, (REAL)0};
            if (keep) {
                backproject_at(images, texture, image_batch[b] * n_images,
                               matrices + matrix_batch[b] * n_images * 8, n_images, c, components, interp,
                               image_sizes, value);
                for (int j = 0; j < 3; ++j) {  // the edges of the virtual volume, weighted linearly
                    const COORD weight = c[j] < (COORD)0 ? c[j] + one
                        : (c[j] > sizes[j] - one ? one - (c[j] - sizes[j] + one) : one);
                    for (int part = 0; part < components; ++part)
                        value[part] = value[part] * (REAL)weight;
                }
            }
            for (int part = 0; part < components; ++part)
                partial[part] = k == k0 ? value[part] : partial[part] + value[part];
        }
        for (int part = 0; part < components; ++part)
            image[part] = image[part] + partial[part];
    }
    for (int part = 0; part < components; ++part)
        output[e * components + part] = existing[e * components + part] + image[part];
}
#endif
"""

_MODULES: dict = {}
_THREADS = 256
_RANKS = {"backward_project": 2, "forward_project": 3, "backward_and_forward_project": 2}
#: The interpolation code a hardware texture stands for (the kernels read the window size from it).
_TEXTURE_CODES = {"NEAREST_FAST": 0, "LINEAR_FAST": 1, "CUBIC_BSPLINE_FAST": 3}


def _kernel(xp, name: str, real: np.dtype, coord: np.dtype, texture_components: int = 0):
    """The kernel for arrays, or (``texture_components`` 1 or 2) for a hardware texture."""
    rank = _RANKS[name]
    key = (rank, np.dtype(real).name, np.dtype(coord).name, texture_components)
    module = _MODULES.get(key)
    if module is None:
        if texture_components:
            from .texture import texture_source

            readers = texture_source(rank, texture_components, coord) + specialise(_TEXTURE_READERS, real, coord)
        else:
            readers = specialise(real_space_source() + _ARRAY_READERS, real, coord)
        code = readers + specialise(_SOURCE, real, coord).replace("KERNEL_RANK", str(rank))
        module = xp.RawModule(code=code, options=("--fmad=false",))
        _MODULES[key] = module
    return module.get_function(name)


def _source_of(xp, data, placeholder):
    """(array, texture object, interpolation code or None, texture components) of an array or a texture."""
    if getattr(data, "_is_texture", False):
        return placeholder, data._object, _TEXTURE_CODES[data.interp.name], 2 if data.dtype.kind == "c" else 1
    return xp.ascontiguousarray(data), np.uint64(0), None, 0


def _launch(kernel, total: int, arguments) -> None:
    if total:
        kernel(((total + _THREADS - 1) // _THREADS,), (_THREADS,), arguments)


def _real(dtype) -> np.dtype:
    return np.dtype(np.float32 if np.dtype(dtype) in (np.float32, np.complex64) else np.float64)


def _components(dtype) -> int:
    return 2 if np.dtype(dtype).kind == "c" else 1


def _flat_index(xp, batch) -> "object":
    return xp.ascontiguousarray(batch, dtype=xp.int64).reshape(-1)


def ray_parameters(matrix: np.ndarray, volume_shape) -> np.ndarray:
    """The 17 parameters of the rays of one forward matrix (host, ``(3 or 4, 4)``): the projection
    axis, the centre along the selected plane, the index of that plane, and the first three rows.
    The selection of the plane is that of ``project._Rays``."""
    t = matrix.dtype.type
    axis = [matrix[r, 0] for r in range(3)]
    center = [t(s // 2) for s in volume_shape]
    plane_index, distance = 0, np.finfo(matrix.dtype).max
    with np.errstate(all="ignore"):
        for j in range(3):
            if abs(axis[j]) > 0:
                tmp = abs(center[j] / axis[j])
                if tmp < distance:
                    plane_index, distance = j, tmp
    if not any(abs(a) > 0 for a in axis):
        raise ValueError("the projection axis (first column of a forward matrix) is zero")
    out = np.empty(17, dtype=matrix.dtype)
    out[0:3] = axis
    out[3] = center[plane_index]
    out[4] = plane_index
    out[5:17] = matrix[:3].reshape(-1)
    return out


def backward_project_gpu(xp, images, rows, image_batch, matrix_batch, volume_shape, interp, existing):
    """``images`` ``(Bi.., N, Hi, Wi)``; ``rows`` ``(Bm, N, 2, 4)``; ``image_batch`` and
    ``matrix_batch``: for every output batch element, the index of its images and of its matrices."""
    out_batch = tuple(image_batch.shape)
    output = xp.empty(out_batch + tuple(volume_shape), dtype=images.dtype)
    total = int(output.size)
    add = existing is not None
    data, texture, code, texture_components = _source_of(xp, images, output)
    interp_code = _INTERP_CODES[interp.name] if code is None else code
    _launch(
        _kernel(xp, "backward_project", _real(images.dtype), rows.dtype, texture_components), total,
        (data, texture, xp.ascontiguousarray(rows),
         xp.ascontiguousarray(existing) if add else output, output,
         _flat_index(xp, image_batch), _flat_index(xp, matrix_batch),
         np.int64(total), np.int64(images.shape[-3]), np.int32(_components(images.dtype)),
         np.int32(interp_code), np.int32(add),
         np.int64(images.shape[-2]), np.int64(images.shape[-1]),
         np.int64(volume_shape[0]), np.int64(volume_shape[1]), np.int64(volume_shape[2])),
    )
    return output


def forward_project_gpu(xp, volume, rays, volume_batch, image_shape, interp, window, radius, block, existing):
    """``volume`` ``(Bi.., D, H, W)``; ``rays`` ``(lead.., 17)`` on the host; ``volume_batch``
    ``lead``: the index of the volume of every image; ``existing`` ``(lead.., Ho, Wo)``."""
    output = xp.empty_like(existing)
    total = int(output.size)
    data, texture, code, texture_components = _source_of(xp, volume, output)
    interp_code = _INTERP_CODES[interp.name] if code is None else code
    _launch(
        _kernel(xp, "forward_project", _real(volume.dtype), rays.dtype, texture_components), total,
        (data, texture, xp.asarray(np.ascontiguousarray(rays)), xp.ascontiguousarray(existing),
         output, _flat_index(xp, volume_batch),
         np.int64(total), np.int32(_components(volume.dtype)), np.int32(interp_code),
         np.int64(window), np.int64(radius), np.int64(block),
         np.int64(volume.shape[-3]), np.int64(volume.shape[-2]), np.int64(volume.shape[-1]),
         np.int64(image_shape[0]), np.int64(image_shape[1])),
    )
    return output


def backward_and_forward_project_gpu(xp, images, rows, rays, image_batch, matrix_batch, volume_shape, image_shape,
                                     interp, window, radius, block, existing):
    """The fused projection: arguments as in the two functions above, per output image."""
    output = xp.empty_like(existing)
    total = int(output.size)
    data, texture, code, texture_components = _source_of(xp, images, output)
    interp_code = _INTERP_CODES[interp.name] if code is None else code
    _launch(
        _kernel(xp, "backward_and_forward_project", _real(images.dtype), rays.dtype, texture_components), total,
        (data, texture, xp.asarray(np.ascontiguousarray(rows)),
         xp.asarray(np.ascontiguousarray(rays)), xp.ascontiguousarray(existing), output,
         _flat_index(xp, image_batch), _flat_index(xp, matrix_batch),
         np.int64(total), np.int64(images.shape[-3]), np.int32(_components(images.dtype)),
         np.int32(interp_code), np.int64(window), np.int64(radius), np.int64(block),
         np.int64(volume_shape[0]), np.int64(volume_shape[1]), np.int64(volume_shape[2]),
         np.int64(images.shape[-2]), np.int64(images.shape[-1]),
         np.int64(image_shape[0]), np.int64(image_shape[1])),
    )
    return output
