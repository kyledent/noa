# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernel of the spectrum interpolator against the NumPy array expressions. Needs a GPU.

Every method but Lanczos has to give the same array on both backends; the Lanczos weights take a
sine and a cosine, which the device may round differently.
"""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import xform as nx

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

INTERPS = ["nearest", "linear", "cubic", "cubic_bspline", "lanczos4", "lanczos6", "lanczos8"]
LAYOUTS = ["h", "hc", "f", "fc"]


def compare(on_gpu, on_cpu, interp, peak):
    assert on_gpu.dtype == on_cpu.dtype and on_gpu.shape == on_cpu.shape
    if interp.startswith("lanczos"):
        eps = np.finfo(on_cpu.real.dtype).eps
        np.testing.assert_allclose(to_np(on_gpu), on_cpu, rtol=0, atol=256 * eps * peak)
    else:
        np.testing.assert_array_equal(to_np(on_gpu), on_cpu)


def spectrum(rng, batch, shape, layout, dtype):
    physical = tuple(shape[:-1]) + (shape[-1] // 2 + 1,) if layout.startswith("h") else tuple(shape)
    x = rng.normal(size=batch + physical)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=batch + physical)
    return x.astype(dtype)


@pytest.mark.parametrize("always_flip_per_index", [False, True])
@pytest.mark.parametrize("coord_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("interp", INTERPS)
@pytest.mark.parametrize("batch,shape", [((), (24,)), ((3,), (17,)), ((), (14, 19)), ((2,), (16, 16)), ((), (9, 12, 11)),
                                         ((2,), (8, 1, 10))])
def test_spectrum_is_the_same_on_both_backends(rng, batch, shape, layout, interp, dtype, coord_dtype,
                                               always_flip_per_index):
    x = spectrum(rng, batch, shape, layout, dtype)
    sizes = np.array(shape)
    # Frequencies inside, on the samples, on half samples, at the edges and several windows outside.
    frequency = rng.uniform(-0.5 * sizes - 6, 0.5 * sizes + 6, size=(5, 41, len(shape)))
    frequency[0, :20] = np.round(frequency[0, :20])
    frequency[1, :20] = np.round(frequency[1, :20] * 2) / 2
    frequency[2] = rng.uniform(-0.5 * sizes, 0.5 * sizes, size=(41, len(shape)))
    frequency = frequency.astype(coord_dtype)
    options = dict(interp=interp, always_flip_per_index=always_flip_per_index)
    on_cpu = nx.interpolate_spectrum(layout, x, frequency, shape, **options)
    on_gpu = nx.interpolate_spectrum(layout, _CUPY.asarray(x), _CUPY.asarray(frequency), shape, **options)
    compare(on_gpu, on_cpu, interp, abs(x).max())


@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "lanczos6"])
@pytest.mark.parametrize("layout", ["h", "fc"])
@pytest.mark.parametrize("in_batch,frequency_batch", [((3,), (3,)), ((1,), (4,)), ((4,), (1,)), ((2, 3), (1, 3))])
def test_per_batch_frequencies(rng, in_batch, frequency_batch, layout, interp):
    shape = (12, 15)
    x = spectrum(rng, in_batch, shape, layout, np.complex64)
    frequency = rng.uniform(-9, 9, size=frequency_batch + (6, 7, 2)).astype(np.float32)
    on_cpu = nx.interpolate_spectrum(layout, x, frequency, shape, interp, per_batch=True)
    on_gpu = nx.interpolate_spectrum(layout, _CUPY.asarray(x), _CUPY.asarray(frequency), shape, interp,
                                     per_batch=True)
    compare(on_gpu, on_cpu, interp, abs(x).max())


@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_custom_bounds_views_and_many_blocks(rng, interp):
    shape = (40, 64, 50)
    x = spectrum(rng, (), shape, "hc", np.complex64)
    frequency = rng.uniform(-30, 30, size=(130, 110, 100, 3)).astype(np.float32)  # more than one block
    bounds = ((-10, -20, 0), (9, 21, 17))
    on_cpu = nx.interpolate_spectrum("hc", x, frequency[:, ::-1], shape, interp, bounds=bounds)
    on_gpu = nx.interpolate_spectrum("hc", _CUPY.asarray(x), _CUPY.asarray(frequency)[:, ::-1], shape, interp,
                                     bounds=bounds)
    compare(on_gpu, on_cpu, interp, abs(x).max())
