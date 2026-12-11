# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Textures: inputs that a GPU reads through its texture hardware (noa ``Texture``).

A :class:`Texture` wraps an array together with an interpolation method, a border mode and
the constant of ``Border.VALUE``. It is what gives the ``_FAST`` interpolation methods their
meaning: with a plain array they are the plain methods, as in noa.

What a texture changes
----------------------
On a GPU, for float32 or complex64 data, a border mode the hardware addresses (ZERO, CLAMP,
PERIODIC, MIRROR) and one of three methods, the samples are read by the texture unit:

- ``NEAREST_FAST``: one point fetch at ``coordinate + 0.5``. A coordinate exactly on a half is
  rounded up, where the plain NEAREST rounds away from zero.
- ``LINEAR_FAST``: one hardware lerp. The texture unit keeps the fraction between two samples
  in fixed point with 8 fractional bits, so a weight is off by up to 1/512 per axis.
- ``CUBIC_BSPLINE_FAST``: 4 (2-D) or 8 (3-D) hardware lerps in place of 16 or 64 reads, with
  the same 8-bit fractions (Ruijters' method, as in noa).

Everything else gives the result of the plain method on the wrapped array, to the bit: the
other methods (noa computes their weights in software and uses the texture only to read
samples), the borders VALUE and REFLECT, and any texture on the CPU.

Differences from noa
--------------------
- noa prefilters the array it is given in place; here the array is left as it is and the
  texture holds a prefiltered copy.
- noa always allocates a CUDA array on a GPU. Here one is allocated only in the hardware cases
  above; in the others the texture keeps the array, since the result is the same.
- Only ``transform_2d`` and ``transform_3d`` take a texture.

As in noa, a GPU texture refuses double precision, and a 3-D GPU texture refuses batches.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import array_namespace
from .interpolation import Border, Interp
from .prefilter import cubic_bspline_prefilter

_HARDWARE_BORDERS = (Border.ZERO, Border.CLAMP, Border.PERIODIC, Border.MIRROR)
_HARDWARE_INTERPS = (Interp.NEAREST_FAST, Interp.LINEAR_FAST, Interp.CUBIC_BSPLINE_FAST)

# Values of the CUDA runtime enumerations (cudaTextureAddressMode and so on).
_ADDRESS_MODES = {Border.PERIODIC: 0, Border.CLAMP: 1, Border.MIRROR: 2, Border.ZERO: 3}
_FILTER_POINT, _FILTER_LINEAR = 0, 1
_READ_ELEMENT_TYPE = 0
_CHANNEL_FLOAT = 2
_RESOURCE_ARRAY = 0
_ARRAY_DEFAULT, _ARRAY_LAYERED = 0, 1

_SOURCE = r"""
struct Value { float re; float im; };

// The sample at texture coordinates v, in (z, y, x) order (noa AccessorTexture::fetch_raw).
__device__ inline Value fetch_raw(cudaTextureObject_t texture, const float* v, int layer)
{
    Value out;
    out.im = 0.0f;
#if RANK == 2 && COMPONENTS == 1
    out.re = tex2DLayered<float>(texture, v[1], v[0], layer);
#elif RANK == 2
    const float2 both = tex2DLayered<float2>(texture, v[1], v[0], layer);
    out.re = both.x;
    out.im = both.y;
#elif COMPONENTS == 1
    out.re = tex3D<float>(texture, v[2], v[1], v[0]);
#else
    const float2 both = tex3D<float2>(texture, v[2], v[1], v[0]);
    out.re = both.x;
    out.im = both.y;
#endif
    return out;
}

// To the texture coordinate system: sample i is at i + 0.5, over the size if normalized.
__device__ inline float preprocess(COORD coordinate, COORD norm, int normalized)
{
    COORD shifted = coordinate + (COORD)0.5;
    if (normalized)
        shifted = shifted * norm;
    return (float)shifted;
}

// mode: 0 one fetch (NEAREST_FAST or LINEAR_FAST, the texture does the rest), 1 CUBIC_BSPLINE_FAST.
extern "C" __global__ void transform_texture(
    cudaTextureObject_t texture, const COORD* matrices, float* output,
    const int* layers, const long long* matrix_batch,
    long long total, long long points, int mode, int normalized,
    long long size0, long long size1, long long size2, long long out1, long long out2)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long b = e / points;
    const int n = RANK;
    const COORD* m = matrices + matrix_batch[b] * n * (n + 1);
    const long long p = e % points;
    const long long index[3] = {p / (out1 * out2), (p / out2) % out1, p % out2};
    const long long sizes[3] = {size0, size1, size2};
    COORD c[3];
    COORD norm[3];
    for (int r = 0; r < n; ++r) {
        COORD sum = m[r * (n + 1)] * (COORD)index[3 - n];
        for (int column = 1; column < n; ++column)
            sum = sum + m[r * (n + 1) + column] * (COORD)index[3 - n + column];
        c[r] = sum + m[r * (n + 1) + n];
        norm[r] = (COORD)1 / (COORD)sizes[3 - n + r];
    }
    const int layer = layers[b];

    Value value;
    value.re = 0.0f;
    value.im = 0.0f;
    if (mode == 0) {
        float v[3];
        for (int r = 0; r < n; ++r)
            v[r] = preprocess(c[r], norm[r], normalized);
        value = fetch_raw(texture, v, layer);
    } else {
        // Two lerps per axis stand for the four samples of the window: the lerp between samples
        // 2i and 2i + 1 at the fraction w[2i + 1] / (w[2i] + w[2i + 1]), times the sum of the two.
        float lerp_weight[3][2];
        float lerp_coord[3][2];
        for (int r = 0; r < n; ++r) {
            const COORD floored = COORD_FLOOR(c[r]);
            const float f = (float)(c[r] - floored);
            const float one_sixth = 1.0f / 6.0f;
            const float two_third = 2.0f / 3.0f;
            const float one_minus = 1.0f - f;
            const float one_squared = one_minus * one_minus;
            const float squared = f * f;
            float w[4];
            w[0] = one_sixth * one_squared * one_minus;
            w[1] = two_third - 0.5f * squared * (2.0f - f);
            w[2] = two_third - 0.5f * one_squared * (2.0f - one_minus);
            w[3] = one_sixth * squared * f;
            for (int i = 0; i < 2; ++i) {
                const COORD offset = i == 0 ? (COORD)-1 : (COORD)1;
                lerp_weight[r][i] = w[2 * i] + w[2 * i + 1];
                const COORD at = (COORD)(w[2 * i + 1] / lerp_weight[r][i]) + floored + offset;
                lerp_coord[r][i] = preprocess(at, norm[r], normalized);
            }
        }
        float v[3];
#if RANK == 2
        for (int y = 0; y < 2; ++y) {
            Value value_y;
            value_y.re = 0.0f;
            value_y.im = 0.0f;
            for (int x = 0; x < 2; ++x) {
                v[0] = lerp_coord[0][y];
                v[1] = lerp_coord[1][x];
                const Value fetched = fetch_raw(texture, v, layer);
                value_y.re = value_y.re + fetched.re * lerp_weight[1][x];
                value_y.im = value_y.im + fetched.im * lerp_weight[1][x];
            }
            value.re = value.re + value_y.re * lerp_weight[0][y];
            value.im = value.im + value_y.im * lerp_weight[0][y];
        }
#else
        for (int z = 0; z < 2; ++z) {
            Value value_z;
            value_z.re = 0.0f;
            value_z.im = 0.0f;
            for (int y = 0; y < 2; ++y) {
                Value value_y;
                value_y.re = 0.0f;
                value_y.im = 0.0f;
                for (int x = 0; x < 2; ++x) {
                    v[0] = lerp_coord[0][z];
                    v[1] = lerp_coord[1][y];
                    v[2] = lerp_coord[2][x];
                    const Value fetched = fetch_raw(texture, v, layer);
                    value_y.re = value_y.re + fetched.re * lerp_weight[2][x];
                    value_y.im = value_y.im + fetched.im * lerp_weight[2][x];
                }
                value_z.re = value_z.re + value_y.re * lerp_weight[1][y];
                value_z.im = value_z.im + value_y.im * lerp_weight[1][y];
            }
            value.re = value.re + value_z.re * lerp_weight[0][z];
            value.im = value.im + value_z.im * lerp_weight[0][z];
        }
#endif
    }
    output[e * COMPONENTS] = value.re;
#if COMPONENTS == 2
    output[e * COMPONENTS + 1] = value.im;
#endif
}
"""

_KERNELS: dict = {}


def _kernel(xp, rank: int, components: int, coord: np.dtype):
    key = (rank, components, coord.name)
    kernel = _KERNELS.get(key)
    if kernel is None:
        single = coord == np.float32
        source = (
            _SOURCE.replace("COORD_FLOOR", "floorf" if single else "floor")
            .replace("COORD", "float" if single else "double")
            .replace("COMPONENTS", str(components))
            .replace("RANK", str(rank))
        )
        kernel = xp.RawKernel(source, "transform_texture", options=("--fmad=false",))
        _KERNELS[key] = kernel
    return kernel


class Texture:
    """An array to interpolate, with its method and border (noa ``Texture``).

    Parameters
    ----------
    array:
        ``(B.., H, W)`` for ``rank=2`` or ``(B.., D, H, W)`` for ``rank=3``; float32, float64,
        complex64 or complex128, NumPy or CuPy. A GPU texture takes single precision only, and a
        3-D one takes no batch (batch axes must have size 1).
    interp:
        Interpolation method. See the module docstring for what the ``_FAST`` methods do.
    rank:
        2 or 3.
    border, cvalue:
        Border mode (default ZERO; NOTHING is not supported) and the constant of ``Border.VALUE``.
    prefilter:
        With a cubic B-spline method, prefilter the data (default). Pass False for data that
        are B-spline coefficients already. The array given is never modified.

    The texture keeps the values the array has now: later changes to the array may or may not
    show. Pass a texture to ``transform_2d`` or ``transform_3d`` in place of the array; the
    method, border and constant are then the texture's.
    """

    def __init__(self, array, interp: Interp | str, *, rank: int, border: Border | str = Border.ZERO,
                 cvalue=0, prefilter: bool = True):
        if rank not in (2, 3):
            raise ValueError(f"rank should be 2 or 3, but got {rank}")
        xp = array_namespace(array)
        if array.ndim < rank:
            raise ValueError(f"a {rank}-D texture needs an array with {rank} or more axes, got {array.ndim}")
        if array.size == 0:
            raise ValueError("empty array detected")
        if array.dtype not in (np.float32, np.float64, np.complex64, np.complex128):
            raise TypeError(f"a texture takes float32, float64, complex64 or complex128, but got {array.dtype}")
        self.interp = Interp.parse(interp)
        self.border = Border.parse(border)
        if self.border is Border.NOTHING:
            raise ValueError("Border.NOTHING is not supported by the interpolators")
        self.cvalue = cvalue
        self.rank = rank
        self.shape = tuple(int(s) for s in array.shape)
        self.dtype = array.dtype
        self.is_gpu = xp is not np
        first = array.ndim - rank
        if self.is_gpu:
            if array.dtype in (np.float64, np.complex128):
                raise TypeError("double-precision textures are not supported on a GPU")
            if rank == 3 and any(s != 1 for s in self.shape[:first]):
                raise ValueError(f"3-D GPU textures do not support batches, but got shape {self.shape}")
        if prefilter and self.interp.is_almost_any(Interp.CUBIC_BSPLINE):
            array = cubic_bspline_prefilter(array, rank=rank)

        self._object = None  # the CUDA texture object, in the hardware cases
        self._array = None  # the data, in the others
        if self.is_gpu and self.border in _HARDWARE_BORDERS and self.interp in _HARDWARE_INTERPS:
            self._object = self._allocate(xp, array)
        else:
            self._array = array

    @property
    def is_hardware(self) -> bool:
        """Whether the samples are read and interpolated by the texture hardware."""
        return self._object is not None

    def _allocate(self, xp, array):
        from cupy.cuda import texture as cuda_texture

        complex_data = array.dtype.kind == "c"
        spatial = self.shape[len(self.shape) - self.rank:]
        layers = math.prod(self.shape[: len(self.shape) - self.rank])
        channels = cuda_texture.ChannelFormatDescriptor(32, 32 if complex_data else 0, 0, 0, _CHANNEL_FLOAT)
        if self.rank == 2:  # a layered 2-D array: one layer per batch element
            cuda_array = cuda_texture.CUDAarray(channels, spatial[1], spatial[0], layers, _ARRAY_LAYERED)
            depth = layers
        else:
            cuda_array = cuda_texture.CUDAarray(channels, spatial[2], spatial[1], spatial[0], _ARRAY_DEFAULT)
            depth = spatial[0]
        data = xp.ascontiguousarray(array)
        if complex_data:
            data = data.view(np.float32)  # interleaved real and imaginary parts: two channels
        cuda_array.copy_from(data.reshape(depth, spatial[-2], -1))
        linear = self.interp in (Interp.LINEAR_FAST, Interp.CUBIC_BSPLINE_FAST)
        address = _ADDRESS_MODES[self.border]
        description = cuda_texture.TextureDescriptor(
            (address, address, address), _FILTER_LINEAR if linear else _FILTER_POINT, _READ_ELEMENT_TYPE,
            normalizedCoords=int(self.border in (Border.PERIODIC, Border.MIRROR)),
        )
        resource = cuda_texture.ResourceDescriptor(_RESOURCE_ARRAY, cuArr=cuda_array)
        return cuda_texture.TextureObject(resource, description)


def transform_texture(xp, texture: Texture, matrices, matrix_batch, in_batch, out_batch, output_shape):
    """Transform a hardware texture: ``matrices`` is ``(Bm, R, R + 1)`` and ``matrix_batch`` says,
    for every output batch element, which one it uses. Returns ``out_batch + output_shape``."""
    rank = texture.rank
    components = 2 if texture.dtype.kind == "c" else 1
    spatial = texture.shape[len(texture.shape) - rank:]
    # The layer every output batch element reads: an input batch axis of size 1 is broadcast.
    layers = xp.zeros(out_batch, dtype=xp.int64)
    stride = 1
    for axis in range(len(out_batch) - 1, -1, -1):
        n_in = in_batch[axis]
        if n_in != 1:
            shape = [1] * len(out_batch)
            shape[axis] = n_in
            layers = layers + (xp.arange(n_in, dtype=xp.int64) * stride).reshape(shape)
        stride *= n_in
    layers = xp.ascontiguousarray(layers.astype(xp.int32)).reshape(-1)
    matrix_batch = xp.ascontiguousarray(xp.broadcast_to(matrix_batch, out_batch), dtype=xp.int64).reshape(-1)
    matrices = xp.ascontiguousarray(matrices)
    n_points = math.prod(output_shape)
    total = int(layers.size) * n_points
    output = xp.empty(tuple(out_batch) + tuple(output_shape), dtype=texture.dtype)
    sizes = (1,) * (3 - rank) + tuple(spatial)
    threads = 256
    _kernel(xp, rank, components, matrices.dtype)(
        ((total + threads - 1) // threads,), (threads,),
        (texture._object, matrices, output, layers, matrix_batch,
         np.int64(total), np.int64(n_points),
         np.int32(texture.interp is Interp.CUBIC_BSPLINE_FAST),
         np.int32(texture.border in (Border.PERIODIC, Border.MIRROR)),
         np.int64(sizes[0]), np.int64(sizes[1]), np.int64(sizes[2]),
         np.int64(output_shape[-2]), np.int64(output_shape[-1])),
    )
    return output
