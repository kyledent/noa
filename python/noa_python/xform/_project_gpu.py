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

_SOURCE = r"""
// Sum over the images of one batch of each image interpolated at rows @ (z, y, x, 1).
// matrices: (Bm, N, 2, 4), the y and x rows. The first image starts the sum.
__device__ inline void backproject_at(
    const REAL* images, long long image_base, const COORD* matrices, long long n_images,
    const COORD* point, int components, int interp, const long long* image_sizes, REAL* value)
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
        sample_at(images, image_base + i * image_elements, c, 2, components, interp, 0, image_sizes,
                  (REAL)0, (REAL)0, sampled);
        for (int part = 0; part < components; ++part)
            value[part] = i == 0 ? sampled[part] : value[part] + sampled[part];
    }
}

extern "C" __global__ void backward_project(
    const REAL* images, const COORD* matrices, const REAL* existing, REAL* output,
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
    backproject_at(images, image_batch[b] * n_images * image_height * image_width,
                   matrices + matrix_batch[b] * n_images * 8, n_images, point, components, interp,
                   image_sizes, value);
    for (int part = 0; part < components; ++part)
        output[e * components + part] = add ? existing[e * components + part] + value[part] : value[part];
}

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

extern "C" __global__ void forward_project(
    const REAL* volume, const COORD* rays, const REAL* existing, REAL* output, const long long* volume_batch,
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
                sample_at(volume, base, c, 3, components, interp, 0, sizes, (REAL)0, (REAL)0, sampled);
            for (int part = 0; part < components; ++part)
                partial[part] = k == k0 ? sampled[part] : partial[part] + sampled[part];
        }
        for (int part = 0; part < components; ++part)
            image[part] = image[part] + partial[part];
    }
    for (int part = 0; part < components; ++part)
        output[e * components + part] = existing[e * components + part] + image[part];
}

extern "C" __global__ void backward_and_forward_project(
    const REAL* images, const COORD* matrices, const COORD* rays, const REAL* existing, REAL* output,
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
                backproject_at(images, image_batch[b] * n_images * input_height * input_width,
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
"""

_MODULES: dict = {}
_THREADS = 256


def _kernel(xp, name: str, real: np.dtype, coord: np.dtype):
    key = (np.dtype(real).name, np.dtype(coord).name)
    module = _MODULES.get(key)
    if module is None:
        module = xp.RawModule(code=specialise(real_space_source() + _SOURCE, real, coord), options=("--fmad=false",))
        _MODULES[key] = module
    return module.get_function(name)


def _launch(kernel, total: int, arguments) -> None:
    kernel(((total + _THREADS - 1) // _THREADS,), (_THREADS,), arguments)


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
    _launch(
        _kernel(xp, "backward_project", np.dtype(images.real.dtype), rows.dtype), total,
        (xp.ascontiguousarray(images), xp.ascontiguousarray(rows),
         xp.ascontiguousarray(existing) if add else output, output,
         _flat_index(xp, image_batch), _flat_index(xp, matrix_batch),
         np.int64(total), np.int64(images.shape[-3]), np.int32(_components(images.dtype)),
         np.int32(_INTERP_CODES[interp.name]), np.int32(add),
         np.int64(images.shape[-2]), np.int64(images.shape[-1]),
         np.int64(volume_shape[0]), np.int64(volume_shape[1]), np.int64(volume_shape[2])),
    )
    return output


def forward_project_gpu(xp, volume, rays, volume_batch, image_shape, interp, window, radius, block, existing):
    """``volume`` ``(Bi.., D, H, W)``; ``rays`` ``(lead.., 17)`` on the host; ``volume_batch``
    ``lead``: the index of the volume of every image; ``existing`` ``(lead.., Ho, Wo)``."""
    output = xp.empty_like(existing)
    total = int(output.size)
    _launch(
        _kernel(xp, "forward_project", np.dtype(volume.real.dtype), rays.dtype), total,
        (xp.ascontiguousarray(volume), xp.asarray(np.ascontiguousarray(rays)), xp.ascontiguousarray(existing),
         output, _flat_index(xp, volume_batch),
         np.int64(total), np.int32(_components(volume.dtype)), np.int32(_INTERP_CODES[interp.name]),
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
    _launch(
        _kernel(xp, "backward_and_forward_project", np.dtype(images.real.dtype), rays.dtype), total,
        (xp.ascontiguousarray(images), xp.asarray(np.ascontiguousarray(rows)),
         xp.asarray(np.ascontiguousarray(rays)), xp.ascontiguousarray(existing), output,
         _flat_index(xp, image_batch), _flat_index(xp, matrix_batch),
         np.int64(total), np.int64(images.shape[-3]), np.int32(_components(images.dtype)),
         np.int32(_INTERP_CODES[interp.name]), np.int64(window), np.int64(radius), np.int64(block),
         np.int64(volume_shape[0]), np.int64(volume_shape[1]), np.int64(volume_shape[2]),
         np.int64(images.shape[-2]), np.int64(images.shape[-1]),
         np.int64(image_shape[0]), np.int64(image_shape[1])),
    )
    return output
