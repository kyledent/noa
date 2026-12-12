# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernel of the median filter selects the element the array expressions select. Needs a GPU."""
import importlib

import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import signal

module = importlib.import_module("noa_python.signal.median_filter")  # the name is also the function's

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

DTYPES = [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64, np.float32, np.float64]
CASES = [  # shape, rank, window
    ((40,), 1, 3), ((3, 41), 1, 21), ((1,), 1, 5), ((2, 7), 1, 9),
    ((17, 19), 2, 3), ((2, 3, 16, 15), 2, 5), ((9, 1), 2, 7), ((4, 30, 31), 2, 11),
    ((9, 10, 11), 3, 3), ((2, 8, 9, 7), 3, 5), ((1, 4, 6), 3, 5),
]


def data(rng, shape, dtype):
    if np.dtype(dtype).kind == "f":
        return rng.normal(size=shape).astype(dtype)
    info = np.iinfo(dtype)
    return rng.integers(max(info.min, -1000), min(info.max, 1000), size=shape, endpoint=True).astype(dtype)


@pytest.mark.parametrize("border", ["reflect", "zero"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_the_kernel_selects_the_same_element(rng, dtype, border):
    for shape, rank, window in CASES:
        x = data(rng, shape, dtype)
        on_cpu = signal.median_filter(x, window, rank=rank, border=border)
        on_gpu = signal.median_filter(_CUPY.asarray(x), window, rank=rank, border=border)
        assert on_gpu.dtype == on_cpu.dtype and on_gpu.shape == on_cpu.shape
        np.testing.assert_array_equal(to_np(on_gpu), on_cpu)


def test_the_kernel_and_the_array_expressions_agree_on_the_device(rng, monkeypatch):
    """The same input through both GPU paths, NaN included (it sorts last in both)."""
    x = rng.normal(size=(3, 20, 21)).astype(np.float32)
    x[rng.random(x.shape) < 0.5] = np.nan
    with_kernel = to_np(signal.median_filter_2d(_CUPY.asarray(x), 5))
    monkeypatch.setattr(module, "_GPU_MAX_WINDOW", 0)
    without = to_np(signal.median_filter_2d(_CUPY.asarray(x), 5))
    np.testing.assert_array_equal(with_kernel, without)
    assert np.isnan(with_kernel).any() and not np.isnan(with_kernel).all()


def test_a_window_beyond_the_limit_of_the_kernel_still_works(rng):
    x = rng.normal(size=(12, 13, 14)).astype(np.float32)
    assert 7**3 > module._GPU_MAX_WINDOW
    np.testing.assert_array_equal(to_np(signal.median_filter_3d(_CUPY.asarray(x), 7)), signal.median_filter_3d(x, 7))


def test_control_the_comparison_sees_another_window(rng):
    x = rng.normal(size=(20, 21)).astype(np.float32)
    assert np.any(to_np(signal.median_filter_2d(_CUPY.asarray(x), 3)) != signal.median_filter_2d(x, 5))
