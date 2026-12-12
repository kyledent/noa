# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernel of the peak search finds the peak the array expressions find. Needs a GPU."""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import signal

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

CASES = [  # shape, rank, maximum_lag
    ((5, 64), 1, -1.0), ((5, 65), 1, 7.5), ((3, 1), 1, -1.0),
    ((4, 40, 41), 2, -1.0), ((4, 40, 41), 2, (6.0, 9.0)), ((2, 3, 33, 32), 2, (-1.0, 5.0)),
    ((40, 300, 301), 2, (20.0, 20.0)), ((2, 31, 30), 2, 100.0), ((3, 300, 301), 2, (128.0, 128.0)),
    ((3, 12, 13, 14), 3, -1.0), ((3, 12, 13, 14), 3, (3.0, 2.2, 4.0)), ((2, 9, 8, 7), 3, (0.0, 2.0, 0.0)),
]


@pytest.mark.parametrize("radius", [0, 1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["f", "fc"])
def test_peaks_are_the_same_on_both_backends(rng, layout, dtype, radius):
    for shape, rank, lag in CASES:
        maps = rng.normal(size=shape).astype(dtype)
        options = dict(rank=rank, registration_radius=radius, maximum_lag=lag)
        cpu_coordinates, cpu_values = signal.cross_correlation_peaks(layout, maps, **options)
        gpu_coordinates, gpu_values = signal.cross_correlation_peaks(layout, _CUPY.asarray(maps), **options)
        assert type(gpu_coordinates) is _CUPY.ndarray and gpu_coordinates.dtype == np.float64
        assert gpu_values.dtype == np.dtype(dtype) and gpu_values.shape == cpu_values.shape
        np.testing.assert_array_equal(to_np(gpu_coordinates), cpu_coordinates)
        np.testing.assert_array_equal(to_np(gpu_values), cpu_values)


def test_the_kernel_and_the_array_expressions_agree_on_the_device(rng, monkeypatch):
    """Regions beyond the limit of the kernel go through the array expressions: the same peaks."""
    import importlib

    module = importlib.import_module("noa_python.signal.correlate")
    for shape, rank, lag in CASES:
        maps = _CUPY.asarray(rng.normal(size=shape).astype(np.float32))
        for radius in (0, 1):
            options = dict(rank=rank, registration_radius=radius, maximum_lag=lag)
            with_kernel = signal.cross_correlation_peaks("fc", maps, **options)
            with monkeypatch.context() as patch:
                patch.setattr(module, "_SEARCH_KERNEL_POSITIONS", 0)
                without = signal.cross_correlation_peaks("fc", maps, **options)
            np.testing.assert_array_equal(to_np(with_kernel[0]), to_np(without[0]))
            np.testing.assert_array_equal(to_np(with_kernel[1]), to_np(without[1]))
    big = _CUPY.asarray(rng.normal(size=(2, 400, 401)).astype(np.float32))  # beyond the limit as it is
    assert 400 * 401 > module._SEARCH_KERNEL_POSITIONS
    np.testing.assert_array_equal(to_np(signal.cross_correlation_peaks_2d("f", big)[0]),
                                  signal.cross_correlation_peaks_2d("f", to_np(big))[0])


def test_negative_maps_take_a_position_outside_the_ellipse(rng):
    """Values outside the ellipse are multiplied by zero, not left out: zero wins over negatives."""
    maps = -np.abs(rng.normal(size=(3, 20, 21))).astype(np.float32) - 1
    cpu = signal.cross_correlation_peaks_2d("fc", maps, registration_radius=0, maximum_lag=(4.0, 4.0))
    gpu = signal.cross_correlation_peaks_2d("fc", _CUPY.asarray(maps), registration_radius=0, maximum_lag=(4.0, 4.0))
    np.testing.assert_array_equal(to_np(gpu[0]), cpu[0])  # the first such position, on both
    np.testing.assert_array_equal(to_np(gpu[1]), cpu[1])
    assert np.all(cpu[1] == 0)


def test_equal_maxima_give_the_first_position(rng):
    maps = np.zeros((2, 16, 17), dtype=np.float32)
    maps[:, 3, 4] = maps[:, 9, 2] = maps[:, 9, 12] = 5
    for layout in ("f", "fc"):
        cpu = signal.cross_correlation_peaks_2d(layout, maps, registration_radius=0)
        gpu = signal.cross_correlation_peaks_2d(layout, _CUPY.asarray(maps), registration_radius=0)
        np.testing.assert_array_equal(to_np(gpu[0]), cpu[0])


def test_control_the_comparison_sees_another_lag(rng):
    maps = rng.normal(size=(8, 40, 41)).astype(np.float32)
    wide = signal.cross_correlation_peaks_2d("fc", _CUPY.asarray(maps), registration_radius=0)
    narrow = signal.cross_correlation_peaks_2d("fc", maps, registration_radius=0, maximum_lag=(3.0, 3.0))
    assert np.any(to_np(wide[0]) != narrow[0])
