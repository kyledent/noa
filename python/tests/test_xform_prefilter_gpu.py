# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernel of the cubic B-spline prefilter gives the array the NumPy expressions give. Needs a GPU."""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import xform as nx

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

SHAPES = [
    ((5,), 1), ((1,), 1), ((300,), 1), ((4, 37), 1),
    ((33, 64), 2), ((1, 50), 2), ((50, 1), 2), ((3, 2, 31, 18), 2),
    ((20, 21, 22), 3), ((2, 9, 1, 40), 3), ((2, 3, 12, 11, 10), 3), ((96, 128, 80), 3),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("shape,rank", SHAPES)
def test_prefilter_is_the_same_on_both_backends(rng, shape, rank, dtype):
    x = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=shape)
    x = x.astype(dtype)
    on_cpu = nx.cubic_bspline_prefilter(x, rank=rank)
    on_gpu = nx.cubic_bspline_prefilter(_CUPY.asarray(x), rank=rank)
    assert on_gpu.dtype == on_cpu.dtype and on_gpu.shape == on_cpu.shape
    np.testing.assert_array_equal(to_np(on_gpu), on_cpu)


def test_prefilter_of_a_view_leaves_the_input_alone(rng):
    x = _CUPY.asarray(rng.normal(size=(12, 40, 30)).astype(np.float32))
    view = x[::2, ::-1, 3:25]
    before = to_np(x).copy()
    got = nx.cubic_bspline_prefilter(view, rank=2)
    np.testing.assert_array_equal(to_np(x), before)
    np.testing.assert_array_equal(to_np(got), nx.cubic_bspline_prefilter(before[::2, ::-1, 3:25], rank=2))
