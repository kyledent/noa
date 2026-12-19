# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The device functions given to other packages (noa_python.cuda) do what the library does."""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import cuda
from noa_python.fft import frequency as nf
from noa_python.xform import fourier_project as fp
from noa_python.xform.interpolation import interpolate
from noa_python.xform.interpolation_spectrum import interpolate_spectrum

gpu = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

USER_KERNELS = r"""
extern "C" __global__ void read_image(const float* image, const float* points, float* output, long long total,
                                       int interp, int border, long long height, long long width)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long sizes[3] = {1, height, width};
    float result[2];
    sample_at(image, 0, points + e * 2, 2, 1, interp, border, sizes, 0.0f, 0.0f, result);
    output[e] = result[0];
}

extern "C" __global__ void read_spectrum(const float* spectrum, const float* frequencies, float* output,
                                          const long long* geometry, long long total, int interp, int centered,
                                          int flip)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    sample_spectrum_at(spectrum, 0, frequencies + e * 2, 2, 2, interp, geometry, 1, centered, flip, output + e * 2);
}

extern "C" __global__ void helpers(const float* x, float* sinc, float* rounded, long long* indices, long long total,
                                    long long size, int centered)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    sinc[e] = windowed_sinc(x[e], 0.07f, 0.2f);
    rounded[e] = round_half_away(x[e] * 40.0f);
    indices[e] = frequency2index(index2frequency(e % size, size, centered), size, centered);
    indices[total + e] = index2frequency(e % size, size, centered);
}
"""


def test_sources_and_refusals():
    both = cuda.device_source("real_space", "spectrum")
    assert both.count("void axis_weights(") == 1 and "sample_at(" in both and "sample_spectrum_at(" in both
    assert "REAL" not in both and "COORD" not in both
    assert "double" in cuda.device_source("frequency", coord="float64")
    assert cuda.device_source("frequency", namespace="wide").startswith("namespace wide {")
    with pytest.raises(ValueError):
        cuda.device_source("shapes")
    with pytest.raises(TypeError):
        cuda.device_source("real_space", real="int32")
    assert (cuda.spectrum_flip("linear", is_rfft=True), cuda.spectrum_flip("cubic", is_rfft=True),
            cuda.spectrum_flip("linear", is_rfft=False),
            cuda.spectrum_flip("linear", is_rfft=True, always_flip_per_index=True)) == (2, 1, 0, 1)


@gpu
def test_a_kernel_written_on_the_device_functions_is_the_library(rng):
    code = cuda.device_source("real_space", "spectrum", "windowed_sinc", "frequency") + USER_KERNELS
    module = _CUPY.RawModule(code=code, options=cuda.COMPILE_OPTIONS)

    image = _CUPY.asarray(rng.normal(size=(21, 23)).astype(np.float32))
    points = _CUPY.asarray(rng.uniform(-3, 26, size=(500, 2)).astype(np.float32))
    for interp in ("nearest", "linear", "cubic", "cubic_bspline"):
        for border in ("zero", "clamp", "periodic", "mirror", "reflect"):
            output = _CUPY.empty(500, dtype=np.float32)
            cuda.launch(module.get_function("read_image"), 500,
                        (image, points, output, np.int64(500), np.int32(cuda.INTERP_CODES[interp.upper()]),
                         np.int32(cuda.BORDER_CODES[border.upper()]), np.int64(21), np.int64(23)))
            np.testing.assert_array_equal(to_np(output), to_np(interpolate(image, points, interp, border)))

    shape = (20, 22)
    spectrum = rng.normal(size=(20, 12)) + 1j * rng.normal(size=(20, 12))
    spectrum = _CUPY.asarray(spectrum.astype(np.complex64))
    frequencies = _CUPY.asarray(rng.uniform(-12, 12, size=(400, 2)).astype(np.float32))
    lowest, highest = nf.frequency_bounds(shape, rfft=True)
    geometry = _CUPY.asarray(cuda.spectrum_geometry(lowest, highest, shape, (20, 12)))
    for layout in ("h", "hc"):
        for interp in ("nearest", "linear", "cubic"):
            output = _CUPY.empty(400, dtype=np.complex64)
            cuda.launch(module.get_function("read_spectrum"), 400,
                        (spectrum, frequencies, output, geometry, np.int64(400),
                         np.int32(cuda.INTERP_CODES[interp.upper()]), np.int32(layout == "hc"),
                         np.int32(cuda.spectrum_flip(interp, is_rfft=True))))
            np.testing.assert_array_equal(
                to_np(output), to_np(interpolate_spectrum(layout, spectrum, frequencies, shape, interp)))

    x = _CUPY.asarray(np.concatenate([np.linspace(-0.2, 0.2, 61), [0.0125, -0.0375, 0.0625]]).astype(np.float32))
    n = int(x.size)
    for size, centered in ((9, 0), (9, 1), (10, 0), (10, 1)):
        sinc, rounded = _CUPY.empty(n, dtype=np.float32), _CUPY.empty(n, dtype=np.float32)
        indices = _CUPY.empty(2 * n, dtype=np.int64)
        cuda.launch(module.get_function("helpers"), n, (x, sinc, rounded, indices, np.int64(n), np.int64(size),
                                                         np.int32(centered)))
        expected = fp._windowed_sinc(_CUPY, x, np.float32(0.07), np.float32(0.2))
        np.testing.assert_array_equal(to_np(sinc), to_np(expected))
        scaled = to_np(x) * np.float32(40)
        away = np.where(scaled >= 0, np.floor(scaled + np.float32(0.5)), np.ceil(scaled - np.float32(0.5)))
        np.testing.assert_array_equal(to_np(rounded), away)
        host = np.arange(n) % size
        np.testing.assert_array_equal(to_np(indices)[:n], host)  # there and back
        np.testing.assert_array_equal(to_np(indices)[n:], nf.index2frequency(host, size, centered=bool(centered)))


LINEAR_KERNELS = r"""
extern "C" __global__ void both_real(const REAL* input, const COORD* points, REAL* general, REAL* linear,
                                      long long total, long long s0, long long s1, long long s2, REAL fill_real,
                                      REAL fill_imag)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long sizes[3] = {s0, s1, s2};
    sample_at(input, 0, points + e * RANK, RANK, PARTS, 1, 0, sizes, fill_real, fill_imag, general + e * PARTS);
    sample_linear_at(input, 0, points + e * RANK, RANK, PARTS, sizes, fill_real, fill_imag, linear + e * PARTS);
}

extern "C" __global__ void both_spectrum(const REAL* input, const COORD* frequencies, REAL* general, REAL* linear,
                                          const long long* geometry, long long total, int is_rfft, int centered,
                                          int flip)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    sample_spectrum_at(input, 0, frequencies + e * RANK, RANK, PARTS, 1, geometry, is_rfft, centered, flip,
                       general + e * PARTS);
    sample_spectrum_linear_at(input, 0, frequencies + e * RANK, RANK, PARTS, geometry, is_rfft, centered, flip,
                              linear + e * PARTS);
}
"""


@gpu
@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("real,coord", [("float32", "float32"), ("float64", "float64"), ("float32", "float64")])
def test_the_linear_readers_give_the_bits_of_the_general_ones(rng, rank, complex_data, real, coord):
    parts = 2 if complex_data else 1
    names = {"float32": "float", "float64": "double"}
    user = (LINEAR_KERNELS.replace("RANK", str(rank)).replace("PARTS", str(parts))
            .replace("REAL", names[real]).replace("COORD", names[coord]))
    module = _CUPY.RawModule(code=cuda.device_source("real_space", "spectrum", real=real, coord=coord) + user,
                             options=cuda.COMPILE_OPTIONS)
    dtype = np.dtype({"float32": np.complex64, "float64": np.complex128}[real] if complex_data else real)
    n = 3000

    def data(shape):
        values = rng.normal(size=shape) + (1j * rng.normal(size=shape) if complex_data else 0)
        return _CUPY.asarray(values.astype(dtype))

    def points(sizes):
        # Inside, outside, on the samples, and just below zero.
        drawn = np.stack([rng.uniform(-s - 2, s + 2, size=n) for s in sizes], axis=1)
        drawn[: n // 10] = np.round(drawn[: n // 10])
        drawn[n // 10: n // 8] *= 1e-6
        return _CUPY.asarray(drawn.astype(coord))

    def identical(general, linear):
        general, linear = to_np(general), to_np(linear)
        assert general.tobytes() == linear.tobytes()
        assert np.count_nonzero(general) > general.size // 4  # control: not all border

    shape = (9, 14, 17)[3 - rank:]
    sizes = (1,) * (3 - rank) + shape
    image = data(shape)
    general, linear = _CUPY.empty(n, dtype=dtype), _CUPY.empty(n, dtype=dtype)
    scalar = np.dtype(real).type
    for fill in ((0.0, 0.0), (1.5, -0.25)):
        cuda.launch(module.get_function("both_real"), n,
                    (image, points([s / 2 for s in shape]) + _CUPY.asarray(np.array(shape, dtype=coord) / 2),
                     general, linear, np.int64(n), *(np.int64(s) for s in sizes), scalar(fill[0]), scalar(fill[1])))
        identical(general, linear)

    for logical in ((10, 12, 16)[3 - rank:], (9, 11, 15)[3 - rank:]):
        for is_rfft in (False, True):
            physical = logical[:-1] + (logical[-1] // 2 + 1,) if is_rfft else logical
            lowest, highest = nf.frequency_bounds(logical, rfft=is_rfft)
            geometry = _CUPY.asarray(cuda.spectrum_geometry(lowest, highest, logical, physical))
            spectrum = data(physical)
            frequencies = points([s / 2 for s in logical])
            for centered in (0, 1):
                for flip in ((1, 2) if is_rfft else (0,)):
                    cuda.launch(module.get_function("both_spectrum"), n,
                                (spectrum, frequencies, general, linear, geometry, np.int64(n), np.int32(is_rfft),
                                 np.int32(centered), np.int32(flip)))
                    identical(general, linear)
