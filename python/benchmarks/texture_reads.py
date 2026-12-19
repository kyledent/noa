# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Array reads against hardware-texture reads from a user kernel (CuPy), at the shapes of a
subvolume reconstruction.

    python benchmarks/texture_reads.py [--repeats 20]

Two kernels, each in three versions that differ only in how they read:
  back-projection: every voxel of a volume adds one linear read of each of `tiles` real images;
  gather: every voxel of a half volume adds one linear read of each of `tiles` centred half
  spectra (hc; a texture cannot interpolate a non-centred layout across its seams).
The array versions call ``sample_at`` / ``sample_spectrum_at`` (the method a kernel argument) and their
LINEAR specialisations
``sample_linear_at`` / ``sample_spectrum_linear_at``, the texture version
``sample_texture`` / ``sample_spectrum_texture`` on a layered texture. Also timed: making the
texture and refreshing it with ``update``. Prints the best time of each in ms and the largest
difference between the two versions relative to the largest value.
"""
from __future__ import annotations

import argparse
import time

import cupy as cp
import numpy as np

from noa_python import cuda, fft
from noa_python.fft.frequency import frequency_bounds

KERNELS = r"""
// Coordinates: a fixed pseudo-rotation per tile, so that reads are spread and sub-pixel.
__device__ inline void tile_coordinate(long long e, int tile, long long d1, long long d2, float h, float w, float* c)
{
    const float z = (float)(e / (d1 * d2)), y = (float)((e / d2) % d1), x = (float)(e % d2);
    const float angle = 0.07f * (float)(tile + 1);
    c[0] = 0.93f * y + 0.11f * z * sinf(angle) + 0.3f;
    c[1] = cosf(angle) * x + sinf(angle) * z * 0.5f + 0.7f;
    c[0] = c[0] * (h / (float)d1);
    c[1] = c[1] * (w / (float)d2);
}

extern "C" __global__ void backproject_arrays(const float* tiles, float* volume, long long total, int count,
                                               long long d1, long long d2, long long h, long long w, int interp)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const long long sizes[3] = {1, h, w};
    float sum = 0.0f;
    for (int t = 0; t < count; ++t) {
        float c[2], r[2];
        tile_coordinate(e, t, d1, d2, (float)h, (float)w, c);
        sample_at(tiles, (long long)t * h * w, c, 2, 1, interp, ZERO, sizes, 0.0f, 0.0f, r);
        sum += r[0];
    }
    volume[e] = sum;
}

extern "C" __global__ void backproject_linear(const float* tiles, float* volume, long long total, int count,
                                               long long d1, long long d2, long long h, long long w)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const long long sizes[3] = {1, h, w};
    float sum = 0.0f;
    for (int t = 0; t < count; ++t) {
        float c[2], r[2];
        tile_coordinate(e, t, d1, d2, (float)h, (float)w, c);
        sample_linear_at(tiles, (long long)t * h * w, c, 2, 1, sizes, 0.0f, 0.0f, r);
        sum += r[0];
    }
    volume[e] = sum;
}

extern "C" __global__ void backproject_texture(cudaTextureObject_t tiles, float* volume, long long total, int count,
                                                long long d1, long long d2, long long h, long long w)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const float norm[2] = {0.0f, 0.0f};
    float sum = 0.0f;
    for (int t = 0; t < count; ++t) {
        float c[2];
        tile_coordinate(e, t, d1, d2, (float)h, (float)w, c);
        sum += real_tiles::sample_texture(tiles, c, norm, t, 0, 0).re;
    }
    volume[e] = sum;
}

__device__ inline void tile_frequency(long long e, int tile, long long d1, long long d2, float* f)
{
    const float z = (float)(e / (d1 * d2)) - (float)(d1 / 2), y = (float)((e / d2) % d1) - (float)(d1 / 2);
    const float x = (float)(e % d2);
    const float angle = 0.07f * (float)(tile + 1);
    f[0] = 0.45f * (0.93f * y + 0.11f * z * sinf(angle));
    f[1] = 0.45f * (cosf(angle) * x + sinf(angle) * z);
}

extern "C" __global__ void gather_arrays(const float* spectra, float* volume, const long long* geometry,
                                          long long total, int count, long long d1, long long d2,
                                          long long h, long long half, int interp)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    float re = 0.0f, im = 0.0f;
    for (int t = 0; t < count; ++t) {
        float f[2], r[2];
        tile_frequency(e, t, d1, d2, f);
        sample_spectrum_at(spectra, (long long)t * h * half, f, 2, 2, interp, geometry, 1, 1, 2, r);
        re += r[0];
        im += r[1];
    }
    volume[2 * e] = re;
    volume[2 * e + 1] = im;
}

extern "C" __global__ void gather_linear(const float* spectra, float* volume, const long long* geometry,
                                          long long total, int count, long long d1, long long d2,
                                          long long h, long long half)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    float re = 0.0f, im = 0.0f;
    for (int t = 0; t < count; ++t) {
        float f[2], r[2];
        tile_frequency(e, t, d1, d2, f);
        sample_spectrum_linear_at(spectra, (long long)t * h * half, f, 2, 2, geometry, 1, 1, 2, r);
        re += r[0];
        im += r[1];
    }
    volume[2 * e] = re;
    volume[2 * e + 1] = im;
}

extern "C" __global__ void gather_texture(cudaTextureObject_t spectra, float* volume, long long total, int count,
                                           long long d1, long long d2, long long h, long long w)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const long long sizes[3] = {1, h, w};
    float re = 0.0f, im = 0.0f;
    for (int t = 0; t < count; ++t) {
        float f[2];
        tile_frequency(e, t, d1, d2, f);
        const complex_tiles::Value v = complex_tiles::sample_spectrum_texture(spectra, f, sizes, t, 1, 1, 1, 0);
        re += v.re;
        im += v.im;
    }
    volume[2 * e] = re;
    volume[2 * e + 1] = im;
}
"""


def best_time(function, repeats: int) -> float:
    function()
    cp.cuda.get_current_stream().synchronize()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        cp.cuda.get_current_stream().synchronize()
        times.append(time.perf_counter() - start)
    return 1e3 * min(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--tiles", type=int, default=41)
    args = parser.parse_args()
    count = args.tiles
    code = (cuda.device_source("real_space", "spectrum")
            + cuda.texture_source(2, 1, namespace="real_tiles")
            + cuda.texture_source(2, 2, namespace="complex_tiles")
            + KERNELS.replace("LINEAR", str(cuda.INTERP_CODES["LINEAR"])).replace("ZERO", str(cuda.BORDER_CODES["ZERO"])))
    module = cp.RawModule(code=code, options=cuda.COMPILE_OPTIONS)
    rng = np.random.default_rng(1)
    linear = np.int32(cuda.INTERP_CODES["LINEAR"])  # a kernel argument, as in a kernel that offers every method
    print(f"{count} tiles; best of {args.repeats}, in ms")

    # Back-projection: tiles of 128 x 128 float32 into about 1.2 million voxels.
    h = w = 128
    depth, d1, d2 = 72, 128, 128
    total = depth * d1 * d2
    tiles = cp.asarray(rng.standard_normal((count, h, w), dtype=np.float32))
    texture = cuda.layered_texture(tiles)
    from_arrays = cp.empty(total, dtype=np.float32)
    from_texture = cp.empty(total, dtype=np.float32)
    sizes = (np.int64(d1), np.int64(d2), np.int64(h), np.int64(w))
    t_arrays = best_time(lambda: cuda.launch(
        module.get_function("backproject_arrays"), total,
        (tiles, from_arrays, np.int64(total), np.int32(count), *sizes, linear)),
        args.repeats)
    from_linear = cp.empty(total, dtype=np.float32)
    t_linear = best_time(lambda: cuda.launch(
        module.get_function("backproject_linear"), total, (tiles, from_linear, np.int64(total), np.int32(count), *sizes)),
        args.repeats)
    same = bool((from_arrays == from_linear).all())
    t_texture = best_time(lambda: cuda.launch(
        module.get_function("backproject_texture"), total,
        (texture.handle, from_texture, np.int64(total), np.int32(count), *sizes)), args.repeats)
    t_make = best_time(lambda: cuda.layered_texture(tiles), args.repeats)
    t_update = best_time(lambda: texture.update(tiles), args.repeats)
    difference = float(abs(from_arrays - from_texture).max() / abs(from_arrays).max())
    print(f"back-projection, {total} voxels x {count} reads of ({h}, {w}) f32")
    print(f"{t_arrays:10.3f}  sample_at\n{t_linear:10.3f}  sample_linear_at (same values: {same})"
          f"\n{t_texture:10.3f}  sample_texture\n{t_make:10.3f}  make the texture"
          f"\n{t_update:10.3f}  update the texture\n{difference:10.2e}  largest difference / largest value")

    # Gather: centred half spectra (256, 129) complex64 into a half volume of about 8.5 million voxels.
    n = 256
    half = n // 2 + 1
    total = n * n * half
    spectra = fft.rfft2(cp.asarray(rng.standard_normal((count, n, n), dtype=np.float32)))
    spectra = cp.ascontiguousarray(fft.remap("h2hc", spectra, (count, n, n), rank=2))
    texture = cuda.layered_texture(spectra)
    lowest, highest = frequency_bounds((n, n), rfft=True)
    geometry = cp.asarray(cuda.spectrum_geometry(lowest, highest, (n, n), (n, half)))
    from_arrays = cp.empty(total, dtype=np.complex64)
    from_texture = cp.empty(total, dtype=np.complex64)
    t_arrays = best_time(lambda: cuda.launch(
        module.get_function("gather_arrays"), total,
        (spectra, from_arrays, geometry, np.int64(total), np.int32(count), np.int64(n), np.int64(half),
         np.int64(n), np.int64(half), linear)), args.repeats)
    from_linear = cp.empty(total, dtype=np.complex64)
    t_linear = best_time(lambda: cuda.launch(
        module.get_function("gather_linear"), total,
        (spectra, from_linear, geometry, np.int64(total), np.int32(count), np.int64(n), np.int64(half),
         np.int64(n), np.int64(half))), args.repeats)
    same = bool((from_arrays == from_linear).all())
    t_texture = best_time(lambda: cuda.launch(
        module.get_function("gather_texture"), total,
        (texture.handle, from_texture, np.int64(total), np.int32(count), np.int64(n), np.int64(half),
         np.int64(n), np.int64(n))), args.repeats)
    t_make = best_time(lambda: cuda.layered_texture(spectra), args.repeats)
    t_update = best_time(lambda: texture.update(spectra), args.repeats)
    difference = float(abs(from_arrays - from_texture).max() / abs(from_arrays).max())
    print(f"gather, {total} voxels x {count} reads of ({n}, {half}) c64, centred")
    print(f"{t_arrays:10.3f}  sample_spectrum_at\n{t_linear:10.3f}  sample_spectrum_linear_at (same values: {same})"
          f"\n{t_texture:10.3f}  sample_spectrum_texture"
          f"\n{t_make:10.3f}  make the texture\n{t_update:10.3f}  update the texture"
          f"\n{difference:10.2e}  largest difference / largest value")


if __name__ == "__main__":
    main()
