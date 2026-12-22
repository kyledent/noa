# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernels of the peak search give the peaks of the array expressions, exactly. Needs a GPU."""
import importlib

import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import signal

correlate = importlib.import_module("noa_python.signal.correlate")  # `signal.correlate` may be a function
kernels = importlib.import_module("noa_python.signal._correlate_gpu")

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

CASES = [  # shape, rank, maximum_lag
    ((5, 64), 1, -1.0), ((5, 65), 1, 7.5), ((3, 1), 1, -1.0),
    ((4, 40, 41), 2, -1.0), ((4, 40, 41), 2, (6.0, 9.0)), ((2, 3, 33, 32), 2, (-1.0, 5.0)),
    ((40, 300, 301), 2, (20.0, 20.0)), ((2, 31, 30), 2, 100.0), ((3, 300, 301), 2, (128.0, 128.0)),
    ((2, 210, 211), 2, -1.0), ((1, 40, 41, 42), 3, -1.0), ((1, 40, 41, 42), 3, 18.0),  # several blocks per map
    ((3, 40, 41), 2, 0.0), ((3, 12, 13, 14), 3, -1.0), ((3, 12, 13, 14), 3, (3.0, 2.2, 4.0)), ((2, 9, 8, 7), 3, (0.0, 2.0, 0.0)),
]


@pytest.mark.parametrize("radius", [0, 1, 2, 3, 4])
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


def _array_expressions(layout, maps, rank, radius, lag):
    shape_r = maps.shape[-rank:]
    flat, centered, lags = maps.reshape((-1,) + shape_r), layout == "fc", [lag] * rank
    indices, values = correlate._search(_CUPY, flat, shape_r, centered, lags)
    coordinates, values = correlate._register(_CUPY, flat, shape_r, centered, [radius] * rank, indices, values)
    return to_np(coordinates), to_np(values)


@pytest.mark.parametrize("settings", [
    dict(), dict(_ONE_BLOCK_POSITIONS=1 << 62), dict(_ONE_BLOCK_POSITIONS=0, _POSITIONS_PER_BLOCK=256),
    dict(_ONE_BLOCK_POSITIONS=0, _POSITIONS_PER_BLOCK=256, _MOST_BLOCKS=300), dict(_WIDE_POSITIONS=0),
    dict(_ONE_BLOCK_POSITIONS=0, _WIDE_POSITIONS=0),
], ids=["default", "one block", "many blocks", "more than 256 blocks", "64-bit", "64-bit, many blocks"])
@pytest.mark.parametrize("layout", ["f", "fc"])
def test_the_split_into_blocks_does_not_change_the_peaks(rng, monkeypatch, layout, settings):
    for name, value in settings.items():
        monkeypatch.setattr(kernels, name, value)
    for shape, rank, lag in [((3, 65), 1, -1.0), ((2, 400, 401), 2, -1.0), ((2, 400, 401), 2, 130.0),
                             ((2, 30, 31, 32), 3, -1.0), ((2, 30, 31, 32), 3, 11.0)]:
        maps = _CUPY.asarray(rng.normal(size=shape).astype(np.float32))
        for radius in (0, 1, 2):
            got = signal.cross_correlation_peaks(
                layout, maps, rank=rank, registration_radius=radius, maximum_lag=lag)
            expected = _array_expressions(layout, maps, rank, radius, lag)
            np.testing.assert_array_equal(to_np(got[0]), expected[0])
            np.testing.assert_array_equal(to_np(got[1]), expected[1])


@pytest.mark.parametrize("blocks", [False, True])
def test_a_peak_anywhere_is_found_and_fitted(rng, monkeypatch, blocks):
    """The peak at every position in turn, so at every edge and corner and in every block."""
    if blocks:
        monkeypatch.setattr(kernels, "_ONE_BLOCK_POSITIONS", 0)
        monkeypatch.setattr(kernels, "_POSITIONS_PER_BLOCK", 256)
    n = 18 * 19
    maps = rng.normal(size=(n, 18, 19)).astype(np.float32)
    maps.reshape(n, -1)[np.arange(n), np.arange(n)] = 50
    for layout in ("f", "fc"):
        for radius in (1, (2, 0), (0, 3)):  # one radius per axis too
            cpu = signal.cross_correlation_peaks_2d(layout, maps, registration_radius=radius)
            gpu = signal.cross_correlation_peaks_2d(layout, _CUPY.asarray(maps), registration_radius=radius)
            np.testing.assert_array_equal(to_np(gpu[0]), cpu[0])
            np.testing.assert_array_equal(to_np(gpu[1]), cpu[1])


def test_flat_nan_and_non_contiguous_maps(rng):
    flat = np.full((2, 20, 21), 3, dtype=np.float32)
    nan = rng.normal(size=(3, 200, 201)).astype(np.float32)
    nan[0, 7, 9] = nan[0, 150, 3] = nan[2, 199, 200] = np.nan  # the first NaN is the peak, as for argmax
    for maps in (flat, nan):
        for radius in (0, 1, 2):
            cpu = signal.cross_correlation_peaks_2d("fc", maps, registration_radius=radius)
            gpu = signal.cross_correlation_peaks_2d("fc", _CUPY.asarray(maps), registration_radius=radius)
            np.testing.assert_array_equal(to_np(gpu[0]), cpu[0])
            np.testing.assert_array_equal(to_np(gpu[1]), cpu[1])
    maps = rng.normal(size=(4, 40, 41)).astype(np.float32)
    cpu = signal.cross_correlation_peaks_2d("f", maps[::2, ::-1, ::3])
    gpu = signal.cross_correlation_peaks_2d("f", _CUPY.asarray(maps)[::2, ::-1, ::3])
    np.testing.assert_array_equal(to_np(gpu[0]), cpu[0])
    np.testing.assert_array_equal(to_np(gpu[1]), cpu[1])


def test_negative_maps_take_a_position_outside_the_ellipse(rng):
    """Values outside the ellipse are multiplied by zero, not left out: zero wins over negatives."""
    maps = -np.abs(rng.normal(size=(3, 20, 21))).astype(np.float32) - 1
    cpu = signal.cross_correlation_peaks_2d("fc", maps, registration_radius=0, maximum_lag=(4.0, 4.0))
    gpu = signal.cross_correlation_peaks_2d("fc", _CUPY.asarray(maps), registration_radius=0, maximum_lag=(4.0, 4.0))
    np.testing.assert_array_equal(to_np(gpu[0]), cpu[0])  # the first such position, on both
    np.testing.assert_array_equal(to_np(gpu[1]), cpu[1])
    assert np.all(cpu[1] == 0)


@pytest.mark.parametrize("shape", [(2, 16, 17), (2, 300, 301)])  # one and several blocks per map
def test_equal_maxima_give_the_first_position(shape):
    maps = np.zeros(shape, dtype=np.float32)
    maps[:, 3, 4] = maps[:, 9, 2] = maps[:, 9, 12] = maps[:, -1, -1] = 5
    for layout in ("f", "fc"):
        cpu = signal.cross_correlation_peaks_2d(layout, maps, registration_radius=0)
        gpu = signal.cross_correlation_peaks_2d(layout, _CUPY.asarray(maps), registration_radius=0)
        np.testing.assert_array_equal(to_np(gpu[0]), cpu[0])


def test_control_the_comparison_sees_another_lag(rng):
    maps = rng.normal(size=(8, 40, 41)).astype(np.float32)
    wide = signal.cross_correlation_peaks_2d("fc", _CUPY.asarray(maps), registration_radius=0)
    narrow = signal.cross_correlation_peaks_2d("fc", maps, registration_radius=0, maximum_lag=(3.0, 3.0))
    assert np.any(to_np(wide[0]) != narrow[0])
