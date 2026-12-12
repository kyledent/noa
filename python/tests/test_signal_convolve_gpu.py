# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernel of the convolution gives the array the NumPy expressions give. Needs a GPU."""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import signal

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

CASES = [  # input shape, filter shape, rank
    ((40,), (5,), 1), ((3, 41), (7,), 1), ((3, 41), (3, 9), 1),
    ((17, 19), (3, 5), 2), ((2, 16, 15), (5, 1), 2), ((2, 16, 15), (2, 3, 3), 2), ((1, 9, 8), (4, 1, 7), 2),
    ((9, 10, 11), (3, 3, 3), 3), ((2, 8, 9, 7), (1, 5, 3), 3), ((2, 8, 9, 7), (2, 3, 1, 3), 3),
]


@pytest.mark.parametrize("border", ["zero", "reflect"])
@pytest.mark.parametrize("filter_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_convolve_is_the_same_on_both_backends(rng, dtype, filter_dtype, border):
    for shape, filter_shape, rank in CASES:
        x = (10 * rng.normal(size=shape)).astype(dtype)
        k = rng.normal(size=filter_shape).astype(filter_dtype)
        on_cpu = signal.convolve(x, k, rank=rank, border=border)
        on_gpu = signal.convolve(_CUPY.asarray(x), _CUPY.asarray(k), rank=rank, border=border)
        assert on_gpu.dtype == on_cpu.dtype and on_gpu.shape == on_cpu.shape
        np.testing.assert_array_equal(to_np(on_gpu), on_cpu)


@pytest.mark.parametrize("border", ["zero", "reflect"])
def test_separable_convolution_is_the_same_on_both_backends(rng, border):
    x = rng.normal(size=(2, 12, 13, 14)).astype(np.float32)
    filters = [rng.normal(size=n).astype(np.float32) for n in (3, 5, 7)]
    on_cpu = signal.convolve_separable_3d(x, *filters, border=border)
    on_gpu = signal.convolve_separable_3d(_CUPY.asarray(x), *[_CUPY.asarray(f) for f in filters], border=border)
    np.testing.assert_array_equal(to_np(on_gpu), on_cpu)


def test_control_the_comparison_sees_one_unit_in_the_last_place(rng):
    x = rng.normal(size=(17, 19)).astype(np.float32)
    k = rng.normal(size=(3, 3)).astype(np.float32)
    on_gpu = to_np(signal.convolve_2d(_CUPY.asarray(x), _CUPY.asarray(k)))
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(np.nextafter(on_gpu, np.float32(np.inf)), signal.convolve_2d(x, k))
