# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The texture reads given to other packages (noa_python.cuda): a kernel written on top of them reads
what the library's own texture functions read, and close to what the plain methods compute. Needs a GPU."""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import cuda
from noa_python import fft as nf
from noa_python.xform.interpolation import interpolate
from noa_python.xform.interpolation_spectrum import interpolate_spectrum

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

USER_KERNELS = r"""
// points: (layer, y, x) per element.
extern "C" __global__ void read_tiles(cudaTextureObject_t tiles, const float* points, float* output, long long total)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const float norm[2] = {0.0f, 0.0f};
    const Value value = real_tiles::sample_texture(
        tiles, points + e * 3 + 1, norm, (int)points[e * 3], 0, 0);
    output[e] = value.re;
}

extern "C" __global__ void read_spectra(cudaTextureObject_t spectra, const float* points, float* output,
                                         long long total, long long height, long long width, int centered)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long sizes[3] = {1, height, width};
    const complex_tiles::Value value = complex_tiles::sample_spectrum_texture(
        spectra, points + e * 3 + 1, sizes, (int)points[e * 3], 1, 1, centered, 0);
    output[2 * e] = value.re;
    output[2 * e + 1] = value.im;
}
"""


def module():
    code = (cuda.texture_source(2, 1, "float32", namespace="real_tiles")
            + cuda.texture_source(2, 2, "float32", namespace="complex_tiles")
            + "using real_tiles::Value;\n" + USER_KERNELS)
    return _CUPY.RawModule(code=code, options=cuda.COMPILE_OPTIONS)


def test_sources_and_refusals(rng):
    source = cuda.texture_source(2, 2, "float64")
    assert "sample_texture(" in source and "sample_spectrum_texture(" in source
    assert "__global__" not in source and "COORD" not in source and "RANK" not in source
    with pytest.raises(ValueError):
        cuda.texture_source(1, 1)
    with pytest.raises(TypeError):
        cuda.texture_source(2, 1, "int32")
    with pytest.raises(ValueError, match="hardware"):
        cuda.layered_texture(rng.normal(size=(3, 8, 8)).astype(np.float32))  # a NumPy array
    with pytest.raises(ValueError, match="hardware"):
        cuda.layered_texture(_CUPY.zeros((3, 8, 8), dtype=np.float32), interp="linear")


def test_a_kernel_reads_layers_of_real_tiles(rng):
    tiles = rng.normal(size=(5, 24, 28)).astype(np.float32)
    texture = cuda.layered_texture(_CUPY.asarray(tiles))
    assert texture.is_hardware and texture.handle is not None
    n = 4000
    points = np.concatenate([
        rng.integers(0, 5, size=(n, 1)).astype(np.float32),
        rng.uniform(-3, 27, size=(n, 1)).astype(np.float32),
        rng.uniform(-3, 31, size=(n, 1)).astype(np.float32)], axis=1)
    output = _CUPY.empty(n, dtype=np.float32)
    kernel = module().get_function("read_tiles")
    cuda.launch(kernel, n, (texture.handle, _CUPY.asarray(points), output, np.int64(n)))
    got = to_np(output)
    plain = np.empty(n, dtype=np.float32)
    library = np.empty(n, dtype=np.float32)
    for layer in range(5):
        chosen = points[:, 0] == layer
        coordinates = _CUPY.asarray(points[chosen, 1:])
        plain[chosen] = to_np(interpolate(_CUPY.asarray(tiles[layer]), coordinates, "linear", "zero"))
        one = cuda.layered_texture(_CUPY.asarray(tiles[layer]))
        library[chosen] = to_np(interpolate(one, coordinates, "linear", "zero"))
    np.testing.assert_array_equal(got, library)  # the same device function
    # 8 fractional bits per axis: two axes, each off by at most a step of the lerp.
    assert abs(got - plain).max() <= 2 * 2 * abs(tiles).max() / 256
    assert abs(got - plain).mean() < 0.01 * abs(tiles).std()
    # Control: the layers are not mixed up.
    assert abs(got - np.roll(library, 1)).mean() > 0.1


@pytest.mark.parametrize("centered", [False, True])
def test_a_kernel_reads_layers_of_half_spectra(rng, centered):
    shape = (4, 32, 36)
    layout = "hc" if centered else "h"
    spectra = to_np(nf.r2c(rng.normal(size=shape).astype(np.float32), rank=2))
    if centered:
        spectra = to_np(nf.remap("h2hc", spectra, shape, rank=2))
    texture = cuda.layered_texture(_CUPY.asarray(spectra))
    n = 4000
    # Away from the highest frequencies along y, where a non-centred lerp does not wrap.
    points = np.concatenate([
        rng.integers(0, 4, size=(n, 1)).astype(np.float32),
        rng.uniform(-14, 14, size=(n, 1)).astype(np.float32),
        rng.uniform(-17, 17, size=(n, 1)).astype(np.float32)], axis=1)
    if not centered:  # nor across zero, between the first and the last row
        points[:, 1] = np.where(abs(points[:, 1]) < 1, points[:, 1] + 2, points[:, 1])
        flipped = points[:, 2] < 0
        points[:, 1] = np.where(flipped & (abs(points[:, 1]) < 1.01), points[:, 1] + 3, points[:, 1])
    output = _CUPY.empty(n, dtype=np.complex64)
    kernel = module().get_function("read_spectra")
    cuda.launch(kernel, n, (texture.handle, _CUPY.asarray(points), output, np.int64(n),
                            np.int64(shape[1]), np.int64(shape[2]), np.int32(centered)))
    got = to_np(output)
    plain = np.empty(n, dtype=np.complex64)
    library = np.empty(n, dtype=np.complex64)
    for layer in range(shape[0]):
        chosen = points[:, 0] == layer
        frequency = _CUPY.asarray(points[chosen, 1:])
        plain[chosen] = to_np(interpolate_spectrum(layout, _CUPY.asarray(spectra[layer]), frequency, shape[1:], "linear"))
        one = cuda.layered_texture(_CUPY.asarray(spectra[layer]))
        library[chosen] = to_np(interpolate_spectrum(layout, one, frequency, shape[1:], "linear"))
    np.testing.assert_array_equal(got, library)
    scale = abs(spectra).max()
    assert abs(got - plain).max() <= 2 * 2 * 2 * scale / 256
    assert abs(got - plain).mean() < 0.01 * abs(spectra).std()


def test_update_replaces_the_data_in_place(rng):
    first = rng.normal(size=(3, 16, 16)).astype(np.float32)
    second = rng.normal(size=(3, 16, 16)).astype(np.float32)
    texture = cuda.layered_texture(_CUPY.asarray(first), interp="nearest_fast")
    handle = texture.handle
    points = _CUPY.asarray(np.array([[0, 3, 4], [2, 15, 0], [1, 7, 9]], dtype=np.float32))
    output = _CUPY.empty(3, dtype=np.float32)
    kernel = module().get_function("read_tiles")
    cuda.launch(kernel, 3, (texture.handle, points, output, np.int64(3)))
    np.testing.assert_array_equal(to_np(output), [first[0, 3, 4], first[2, 15, 0], first[1, 7, 9]])
    texture.update(_CUPY.asarray(second))
    assert texture.handle is handle
    cuda.launch(kernel, 3, (texture.handle, points, output, np.int64(3)))
    np.testing.assert_array_equal(to_np(output), [second[0, 3, 4], second[2, 15, 0], second[1, 7, 9]])
    with pytest.raises(ValueError):
        texture.update(_CUPY.zeros((3, 16, 17), dtype=np.float32))
    with pytest.raises(TypeError):
        texture.update(second)
