# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/FourierInterpolationCorrection.hpp.
"""fourier_interpolation_correction against a loop-built definition and against the Fourier
transforms of the interpolation kernels, integrated numerically in the test.

noa's own test of this function (tests/noa/xform/TestXformFourierInterpolationCorrection.cpp) is
hidden, writes images for inspection and has its calls to the function commented out: there is
no assertion to port.
"""
import importlib
import math

import numpy as np
import pytest
from conftest import to_np

from noa_python.xform.interpolation import Interp

# By its full path: a re-export of the function of the same name would hide the sub-module.
nc = importlib.import_module("noa_python.xform.fourier_interpolation_correction")

POWER = {"NEAREST": 1, "LINEAR": 2, "CUBIC_BSPLINE": 4}


def loop_response(sizes, centers, extents, power):
    """prod_axis sinc(pi * (i - c) / n) ** power, one element at a time, in double precision."""
    out = np.empty(sizes, dtype=np.float64)
    for index in np.ndindex(*sizes):
        value = 1.0
        for i, c, n in zip(index, centers, extents):
            x = math.pi * (i - c) / n
            value *= 1.0 if x == 0 else math.sin(x) / x
        out[index] = value ** power
    return out


def tolerance(dtype):
    # The response is between (2 / pi) ** 12 and 1; the float32 path does about ten roundings.
    return 2e-5 if dtype == np.float32 else 1e-12


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("interp", ["NEAREST", "LINEAR", "CUBIC_BSPLINE", "LINEAR_FAST", "CUBIC_BSPLINE_FAST"])
@pytest.mark.parametrize("shape, rank", [
    ((9,), 1), ((8,), 1), ((3, 7), 1),
    ((8, 9), 2), ((2, 7, 6), 2), ((1, 5), 2), ((2, 3, 5, 4), 2),
    ((6, 7, 8), 3), ((2, 5, 4, 6), 3), ((1, 1, 6), 3),
])
def test_matches_the_loop_definition(xp, rng, interp, shape, rank, dtype):
    data = rng.uniform(1, 2, shape).astype(dtype)
    sizes = shape[-rank:]
    centers = [s // 2 for s in sizes]
    got = nc.fourier_interpolation_correction(xp.asarray(data), interp=interp, rank=rank, center=centers)
    assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == shape
    response = loop_response(sizes, centers, sizes, POWER[interp.replace("_FAST", "")])
    np.testing.assert_allclose(to_np(got), data.astype(np.float64) / response, rtol=tolerance(dtype), atol=0)
    if rank == 2:
        again = nc.fourier_interpolation_correction_2d(xp.asarray(data), interp=interp, center=centers)
        np.testing.assert_array_equal(to_np(again), to_np(got))
    if rank == 3:
        again = nc.fourier_interpolation_correction_3d(xp.asarray(data), interp=interp, center=centers)
        np.testing.assert_array_equal(to_np(again), to_np(got))


def test_float64_default_centre_is_n_floor_2(xp, rng):
    data = rng.uniform(1, 2, (2, 8, 9))
    got = nc.fourier_interpolation_correction_2d(xp.asarray(data), interp="LINEAR")
    explicit = nc.fourier_interpolation_correction_2d(xp.asarray(data), interp="LINEAR", center=(4, 4))
    np.testing.assert_array_equal(to_np(got), to_np(explicit))
    # The value at the centre is untouched, and the correction only ever amplifies.
    np.testing.assert_array_equal(to_np(got)[:, 4, 4], data[:, 4, 4])
    assert (to_np(got) >= data).all() and (to_np(got)[:, 0, 0] > 1.5 * data[:, 0, 0]).all()
    # Control: the geometric middle (n - 1) / 2 is another function on an even axis.
    middle = nc.fourier_interpolation_correction_2d(xp.asarray(data), interp="LINEAR", center=(3.5, 4))
    assert abs(to_np(middle) - to_np(got)).max() > 0.05


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_default_centre_is_half_the_size(xp, dtype):
    data = xp.ones((4, 6), dtype=dtype)
    default = nc.fourier_interpolation_correction_2d(data, interp="LINEAR")
    explicit = nc.fourier_interpolation_correction_2d(data, interp="LINEAR", center=(2, 3))
    assert default.dtype == dtype and np.isfinite(to_np(default)).all()
    np.testing.assert_array_equal(to_np(default), to_np(explicit))


def test_center_and_shape_options(xp, rng):
    data = rng.uniform(1, 2, (2, 6, 7))
    centers, extents = (2.25, 4.5), (12, 7)
    got = nc.fourier_interpolation_correction(
        xp.asarray(data), interp="CUBIC_BSPLINE", rank=2, center=centers, shape=(12, 0)  # 0: the array's size
    )
    response = loop_response((6, 7), centers, extents, 4)
    np.testing.assert_allclose(to_np(got), data / response, rtol=1e-12, atol=0)
    same = nc.fourier_interpolation_correction(
        xp.asarray(data), interp="CUBIC_BSPLINE", rank=2, center=centers, shape=(12, -3)
    )
    np.testing.assert_array_equal(to_np(same), to_np(got))
    # A larger logical shape is a flatter response.
    plain = nc.fourier_interpolation_correction(xp.asarray(data), interp="CUBIC_BSPLINE", rank=2, center=centers)
    assert (to_np(plain) >= to_np(got)).all() and (to_np(plain) > to_np(got)).any()


def test_rank_is_deduced_as_in_rank_checked(xp, rng):
    data = rng.uniform(1, 2, (2, 1, 6, 7))  # B, D=1, H, W: rank 2
    got = nc.fourier_interpolation_correction(xp.asarray(data), interp="NEAREST")
    expected = nc.fourier_interpolation_correction(xp.asarray(data), interp="NEAREST", rank=2)
    np.testing.assert_array_equal(to_np(got), to_np(expected))
    line = rng.uniform(1, 2, (9,))
    got = nc.fourier_interpolation_correction(xp.asarray(line), interp="NEAREST")
    np.testing.assert_allclose(to_np(got), line / loop_response((9,), (4,), (9,), 1), rtol=1e-12)
    with pytest.raises(ValueError, match="ambiguous"):
        nc.fourier_interpolation_correction(xp.asarray(data[0, 0]), interp="NEAREST")
    with pytest.raises(ValueError, match="ambiguous"):
        nc.fourier_interpolation_correction(xp.asarray(data[0]), interp="NEAREST")


def test_input_is_broadcast_to_the_output_shape(xp, rng):
    data = rng.uniform(1, 2, (1, 6, 7))
    got = nc.fourier_interpolation_correction_2d(xp.asarray(data), interp="LINEAR", output_shape=(3, 6, 7))
    one = to_np(nc.fourier_interpolation_correction_2d(xp.asarray(data), interp="LINEAR"))
    assert got.shape == (3, 6, 7)
    np.testing.assert_array_equal(to_np(got), np.broadcast_to(one, (3, 6, 7)))


def test_argument_checks(xp):
    data = xp.ones((4, 5), dtype=np.float64)
    for interp in ("CUBIC", "LANCZOS4", "LANCZOS8_FAST", "CUBIC_FAST"):
        with pytest.raises(ValueError, match="not supported"):
            nc.fourier_interpolation_correction_2d(data, interp=interp)
    with pytest.raises(TypeError):
        nc.fourier_interpolation_correction_2d(data.astype(np.complex128), interp="LINEAR")
    with pytest.raises(TypeError):
        nc.fourier_interpolation_correction_2d(xp.ones((4, 5), dtype=np.int32), interp="LINEAR")
    with pytest.raises(ValueError):
        nc.fourier_interpolation_correction_2d(data, interp="LINEAR", center=(1, 2, 3))
    with pytest.raises(ValueError):
        nc.fourier_interpolation_correction_2d(data, interp="LINEAR", shape=(4,))
    with pytest.raises(ValueError):
        nc.fourier_interpolation_correction_3d(data, interp="LINEAR")
    assert nc.fourier_interpolation_correction_2d(data, interp=Interp.LINEAR).shape == (4, 5)


# -- the response is the Fourier transform of the interpolation kernel ----------------------------
def kernel(name, t):
    """The interpolation kernel as a function of the distance t, in samples."""
    t = abs(t)
    if name == "NEAREST":
        return np.where(t < 0.5, 1.0, 0.0)
    if name == "LINEAR":
        return np.where(t < 1, 1 - t, 0.0)
    return np.where(t < 1, 2 / 3 - t ** 2 + t ** 3 / 2, np.where(t < 2, (2 - t) ** 3 / 6, 0.0))  # cubic B-spline


@pytest.mark.parametrize("name", ["NEAREST", "LINEAR", "CUBIC_BSPLINE"])
@pytest.mark.parametrize("n", [16, 17])
def test_response_is_the_transform_of_the_kernel(xp, name, n):
    # Interpolating a spectrum convolves it with the kernel k(t), t in frequency samples of 1 / n,
    # which multiplies the image at pixel i (u = (i - c) / n cycles per sample) by
    # K(u) = integral k(t) cos(2 pi t u) dt. Correcting an image of ones gives 1 / K.
    # The integral is a midpoint sum on a grid that puts the kernel's breakpoints on cell edges;
    # 400 cells per sample: error ~ (1 / 400) ** 2 = 6e-6 at most, hence 2e-5.
    centre = n // 2
    got = nc.fourier_interpolation_correction(
        xp.ones((n,), dtype=np.float64), interp=name, rank=1, center=(centre,)
    )
    h = 1 / 400
    t = (np.arange(-2 * 400, 2 * 400) + 0.5) * h
    expected = np.array([
        (kernel(name, t) * np.cos(2 * np.pi * t * (i - centre) / n)).sum() * h for i in range(n)
    ])
    np.testing.assert_allclose(1 / to_np(got), expected, rtol=0, atol=2e-5)
    # Control: the response of another kernel is clearly different at the edge of the image.
    other = {"NEAREST": "LINEAR", "LINEAR": "CUBIC_BSPLINE", "CUBIC_BSPLINE": "NEAREST"}[name]
    wrong = nc.fourier_interpolation_correction(
        xp.ones((n,), dtype=np.float64), interp=other, rank=1, center=(centre,)
    )
    assert abs(1 / to_np(wrong)[0] - expected[0]) > 0.1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic_bspline"])
def test_the_kernel_is_the_array_expressions(rng, interp, dtype):
    """On the device one kernel does the work: the same operations in the same order, so the same bits."""
    from conftest import _CUPY

    if _CUPY is None:
        pytest.skip("needs CuPy and a device")
    import importlib

    module = importlib.import_module("noa_python.xform.fourier_interpolation_correction")
    from noa_python.xform.interpolation import Interp

    for shape, rank, centre, extents in (
        ((3, 33), 1, [16.0], [40]),
        ((2, 20, 21), 2, [9.5, 10.0], [20, 64]),
        ((15, 64, 64), 3, [7.0, 32.0, 32.0], [256, 256, 256]),
        ((2, 9, 10, 11), 3, [4.0, 5.0, 5.25], [9, 10, 11]),
    ):
        x = _CUPY.asarray(rng.normal(size=shape).astype(dtype))
        got = module.fourier_interpolation_correction(x, interp=interp, rank=rank, center=centre, shape=extents)
        expected = module._correct_arrays(
            _CUPY, x, rank, list(shape[len(shape) - rank:]), [np.dtype(dtype).type(c) for c in centre], extents,
            Interp.parse(interp))
        assert got.dtype == np.dtype(dtype) and got.shape == x.shape
        np.testing.assert_array_equal(_CUPY.asnumpy(got), _CUPY.asnumpy(expected))
