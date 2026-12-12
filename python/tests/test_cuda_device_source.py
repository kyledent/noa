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
