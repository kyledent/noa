# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Polar coordinates and cartesian <-> polar transforms.

What is established here, from known answers:

- a polar array is (phi, rho): the angle runs along the height, the radius along the width;
- phi = 0 is the +x direction (increasing last index of the cartesian array) and phi increases
  towards +y (increasing second to last index);
- the centre is the given (y, x), and the ranges are (start, stop, endpoint) with
  step = (stop - start) / max(1, size - endpoint).

The loop references are written from that definition with bilinear interpolation and zeros
outside, and share no code with the library.
"""
import math

import numpy as np
import pytest
from conftest import to_np

from noa_python.xform import polar as npolar
from noa_python.xform.interpolation import Interp
from noa_python.xform.prefilter import cubic_bspline_prefilter_2d

TWO_PI = 2 * math.pi


# ---------------------------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------------------------
def bilinear_zero(image, y, x):
    """Bilinear interpolation of a 2-D array at (y, x); samples outside the array are zero."""
    y0, x0 = math.floor(y), math.floor(x)
    fy, fx = y - y0, x - x0
    total = 0.0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            yy, xx = y0 + dy, x0 + dx
            if 0 <= yy < image.shape[0] and 0 <= xx < image.shape[1]:
                total += wy * wx * image[yy, xx]
    return total


def linspace_step(start, stop, endpoint, size):
    return (stop - start) / max(1, size - (1 if endpoint else 0))


def reference_cartesian2polar(image, polar_shape, centre, rho_range, phi_range):
    out = np.zeros(polar_shape, dtype=image.dtype)
    phi_step = linspace_step(*phi_range, polar_shape[0])
    rho_step = linspace_step(*rho_range, polar_shape[1])
    for h in range(polar_shape[0]):
        phi = phi_range[0] + h * phi_step
        for w in range(polar_shape[1]):
            rho = rho_range[0] + w * rho_step
            out[h, w] = bilinear_zero(image, centre[0] + rho * math.sin(phi), centre[1] + rho * math.cos(phi))
    return out


def reference_polar2cartesian(polar, cartesian_shape, centre, rho_range, phi_range):
    out = np.zeros(cartesian_shape, dtype=polar.dtype)
    phi_step = linspace_step(*phi_range, polar.shape[0])
    rho_step = linspace_step(*rho_range, polar.shape[1])
    for iy in range(cartesian_shape[0]):
        for ix in range(cartesian_shape[1]):
            y, x = iy - centre[0], ix - centre[1]
            phi = math.atan2(y, x)
            if phi < 0:
                phi += TWO_PI
            rho = math.hypot(y, x)
            out[iy, ix] = bilinear_zero(polar, (phi - phi_range[0]) / phi_step, (rho - rho_range[0]) / rho_step)
    return out


# cartesian shape, polar shape (angles, radii), centre (y, x), rho range, phi range
CASES = [
    ((16, 16), (12, 9), (8.0, 8.0), (0.0, 8.0, False), (0.0, TWO_PI, False)),
    ((15, 18), (7, 10), (7.3, 8.6), (2.0, 7.0, True), (0.3, 2.5, True)),
    ((9, 12), (1, 5), (4.0, 6.0), (1.0, 4.0, False), (0.7, 2.0, False)),  # one angle
    ((12, 9), (6, 1), (6.0, 4.0), (3.0, 5.0, False), (0.0, TWO_PI, False)),  # one radius
    ((13, 13), (16, 12), (6.0, 6.0), (0.0, 12.0, False), (0.0, TWO_PI, True)),  # reaches out of the image
    ((1, 9), (5, 4), (0.0, 4.0), (0.0, 4.0, False), (0.0, math.pi, True)),  # a single row
]


# ---------------------------------------------------------------------------------------------
# The array transforms
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", range(len(CASES)))
def test_cartesian2polar_is_the_definition(xp, rng, case):
    cartesian_shape, polar_shape, centre, rho_range, phi_range = CASES[case]
    image = rng.normal(size=cartesian_shape)
    expected = reference_cartesian2polar(image, polar_shape, centre, rho_range, phi_range)
    got = npolar.cartesian2polar(xp.asarray(image), polar_shape, centre, rho_range=rho_range, phi_range=phi_range)
    assert type(got) is xp.ndarray and got.shape == polar_shape and got.dtype == np.float64
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)
    # float32: the coordinates are float32 too (ulp 2e-6 at 16), on noise of slope ~3 per pixel.
    single = npolar.cartesian2polar(
        xp.asarray(image.astype(np.float32)), polar_shape, centre, rho_range=rho_range, phi_range=phi_range
    )
    assert type(single) is xp.ndarray and single.dtype == np.float32
    np.testing.assert_allclose(to_np(single), expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("case", range(len(CASES)))
def test_polar2cartesian_is_the_definition(xp, rng, case):
    cartesian_shape, polar_shape, centre, rho_range, phi_range = CASES[case]
    polar = rng.normal(size=polar_shape)
    expected = reference_polar2cartesian(polar, cartesian_shape, centre, rho_range, phi_range)
    got = npolar.polar2cartesian(xp.asarray(polar), cartesian_shape, centre, rho_range=rho_range, phi_range=phi_range)
    assert type(got) is xp.ndarray and got.shape == cartesian_shape and got.dtype == np.float64
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)
    single = npolar.polar2cartesian(
        xp.asarray(polar.astype(np.float32)), cartesian_shape, centre, rho_range=rho_range, phi_range=phi_range
    )
    assert type(single) is xp.ndarray and single.dtype == np.float32
    # A float32 polar coordinate that should be exactly an integer may fall just below it, which
    # moves the window but not the value; elsewhere the error is slope x 1e-5.
    np.testing.assert_allclose(to_np(single), expected, rtol=0, atol=2e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "offset,row",
    [((0, 10), 0), ((10, 0), 2), ((0, -10), 4), ((-10, 0), 6)],  # (dy, dx) from the centre -> angle row
)
def test_a_point_lands_on_its_angle_row_and_radius_column(xp, dtype, offset, row):
    """A delta 10 pixels from the centre, with 8 angles (45 degrees apart) and 16 radii (1 pixel apart).

    +x is row 0, +y is row 2 (90 degrees), -x is row 4, -y is row 6: the angle is the first
    polar axis, starts on +x and turns towards +y. The radius is the second axis: column 10.
    """
    image = np.zeros((64, 64), dtype=dtype)
    image[32 + offset[0], 32 + offset[1]] = 1
    polar = npolar.cartesian2polar(xp.asarray(image), (8, 16), (32, 32), rho_range=(0, 16, False))
    assert polar.shape == (8, 16) and polar.dtype == dtype
    polar = to_np(polar)
    assert np.unravel_index(np.argmax(polar), polar.shape) == (row, 10)
    assert polar[row, 10] > 1 - 1e-4
    rest = polar.copy()
    rest[row, 10] = 0
    assert abs(rest).max() < 1e-4
    # Control (covered by `rest`): the clockwise reading, row 8 - row for +-y, is empty; and
    # column 10 cannot be an angle, there are only 8 of them.
    if row in (2, 6):
        assert polar[8 - row, 10] < 1e-4
    # And back: the point returns to where it was (linear interpolation of a delta: exact here,
    # because the pixel sits on a polar sample).
    back = to_np(npolar.polar2cartesian(xp.asarray(polar), (64, 64), (32, 32), rho_range=(0, 16, False)))
    assert np.unravel_index(np.argmax(back), back.shape) == (32 + offset[0], 32 + offset[1])
    assert back[32 + offset[0], 32 + offset[1]] > 1 - 1e-4


def gaussian(shape, centre, sigma):
    y = np.arange(shape[0])[:, None] - centre[0]
    x = np.arange(shape[1])[None, :] - centre[1]
    return np.exp(-(y * y + x * x) / (2 * sigma * sigma))


@pytest.mark.parametrize("shape", [(64, 64), (65, 65), (48, 65), (65, 48)])
def test_radially_symmetric_image_gives_constant_columns(xp, shape):
    """exp(-r^2 / 2 sigma^2) about the centre n // 2: every column (radius) is constant over the angles."""
    sigma = 8.0
    centre = (shape[0] // 2, shape[1] // 2)
    image = gaussian(shape, centre, sigma)
    polar = npolar.cartesian2polar(xp.asarray(image), (36, 20), centre, rho_range=(0, 20, False))
    polar = to_np(polar)
    radii = np.arange(20.0)
    # Bilinear interpolation errs by at most (max|f_yy| + max|f_xx|) / 8 = 1 / (4 sigma^2) = 3.9e-3.
    bound = 1 / (4 * sigma * sigma)
    np.testing.assert_allclose(polar, np.broadcast_to(np.exp(-radii**2 / (2 * sigma**2)), (36, 20)), rtol=0,
                               atol=bound)
    assert np.ptp(polar, axis=0).max() < 2 * bound
    # Control: 3 pixels off centre, the columns are far from constant.
    wrong = to_np(npolar.cartesian2polar(xp.asarray(image), (36, 20), (centre[0] + 3, centre[1]),
                                         rho_range=(0, 20, False)))
    assert np.ptp(wrong, axis=0).max() > 0.2
    # Control: the default centre is not assumed to be (n - 1) / 2.
    half = to_np(npolar.cartesian2polar(xp.asarray(image), (36, 20), ((shape[0] - 1) / 2, (shape[1] - 1) / 2),
                                        rho_range=(0, 20, False)))
    if shape[0] % 2 == 0 or shape[1] % 2 == 0:
        assert np.ptp(half, axis=0).max() > 10 * bound


WAVES = [  # (ky, kx) in cycles per pixel, |k| <= 0.05, and a phase; amplitude 0.25 each
    (0.03, 0.04, 0.3),
    (-0.045, 0.02, 1.1),
    (0.01, -0.03, 2.0),
    (0.0, 0.05, 4.0),
]


def band_limited(shape):
    y = np.arange(shape[0], dtype=np.float64)[:, None]
    x = np.arange(shape[1], dtype=np.float64)[None, :]
    return sum(0.25 * np.cos(TWO_PI * (ky * y + kx * x) + p) for ky, kx, p in WAVES)


@pytest.mark.parametrize("n", [64, 65])
@pytest.mark.parametrize(
    "interp,tolerance",
    [
        # Linear, a bound: (2 pi 0.05)^2 / 8 = 1.23e-2 for the first step, plus 1.6e-3 for the
        # second on the finer polar grid (0.25 pixel in rho, 0.5 degree in phi).
        (Interp.LINEAR, 1.4e-2),
        # (Measured with linear: 3.7e-3.) Cubic (Catmull-Rom): no bound derived; measured 3.6e-5.
        (Interp.CUBIC, 1e-4),
        # Prefiltered cubic B-spline: measured 1.3e-5.
        (Interp.CUBIC_BSPLINE, 5e-5),
    ],
)
def test_round_trip_inside_the_annulus(xp, capsys, n, interp, tolerance):
    """polar2cartesian(cartesian2polar(x)) on a sum of plane waves of period >= 20 pixels.

    Compared where every sample of both interpolations is inside the data: radii 5 to 26.5 of
    the sampled 4 to 28, and away from the +x axis by 5 angle steps (the angle axis does not wrap).
    """
    centre = (n // 2, n // 2)
    image = band_limited((n, n))
    options = dict(rho_range=(4.0, 28.0, False), interp=interp)
    x = xp.asarray(image)
    polar = npolar.cartesian2polar(cubic_bspline_prefilter_2d(x) if interp == Interp.CUBIC_BSPLINE else x,
                                   (720, 96), centre, **options)
    assert polar.shape == (720, 96)
    back = npolar.polar2cartesian(cubic_bspline_prefilter_2d(polar) if interp == Interp.CUBIC_BSPLINE else polar,
                                  (n, n), centre, **options)
    assert type(back) is xp.ndarray and back.shape == (n, n) and back.dtype == np.float64
    yy = np.arange(n)[:, None] - centre[0]
    xx = np.arange(n)[None, :] - centre[1]
    rho = np.hypot(yy, xx)
    phi = np.mod(np.arctan2(yy, xx), TWO_PI)
    step = TWO_PI / 720
    inside = (rho >= 5) & (rho <= 26.5) & (phi >= 5 * step) & (phi <= TWO_PI - 5 * step)
    assert inside.sum() > 1900
    error = abs(to_np(back) - image)[inside].max()
    # Control: the same polar array put back about a centre 2 pixels away is far off.
    wrong = npolar.polar2cartesian(cubic_bspline_prefilter_2d(polar) if interp == Interp.CUBIC_BSPLINE else polar,
                                   (n, n), (centre[0] + 2, centre[1]), **options)
    wrong_error = abs(to_np(wrong) - image)[inside & (rho <= 24)].max()
    with capsys.disabled():
        print(f"\nround trip n={n} {interp.name} {xp.__name__}: max |error| = {error:.3e} "
              f"(wrong centre: {wrong_error:.3e})", end="")
    assert error < tolerance
    assert wrong_error > 0.05


def test_the_angle_axis_does_not_wrap(xp):
    """noa reads zeros past the last angle row: pixels just below the +x axis fade out."""
    polar = xp.ones((8, 16))
    back = to_np(npolar.polar2cartesian(polar, (32, 32), (16, 16), rho_range=(0, 16, False)))
    # (dy, dx) = (+1, +3): phi = 0.32 rad, between rows 0 and 1: the full value.
    assert back[17, 19] == pytest.approx(1.0, abs=1e-12)
    # (dy, dx) = (-1, +3): phi = 2 pi - 0.32, at row coordinate 7.59 of 8 rows: row 8 is read as zero.
    coordinate = (math.atan2(-1.0, 3.0) + TWO_PI) / (TWO_PI / 8)
    assert 7.5 < coordinate < 7.7
    assert back[15, 19] == pytest.approx(1.0 - (coordinate - 7), abs=1e-12)
    # With the end point included, row 7 is 2 pi and nothing is lost there.
    closed = to_np(npolar.polar2cartesian(polar, (32, 32), (16, 16), rho_range=(0, 16, False),
                                          phi_range=(0, TWO_PI, True)))
    assert closed[15, 19] == pytest.approx(1.0, abs=1e-12)


def test_a_phi_range_starting_below_zero_does_not_map_back(xp):
    """noa moves phi to [0, 2 pi) before mapping it: with [-pi, pi) the lower half plane is lost."""
    polar = xp.ones((8, 16))
    back = to_np(npolar.polar2cartesian(polar, (32, 32), (16, 16), rho_range=(0, 16, False),
                                        phi_range=(-math.pi, math.pi, False)))
    assert back[19, 16] == pytest.approx(1.0, abs=1e-12)  # +y: phi = pi / 2, row 6
    assert back[13, 16] == 0  # -y: phi = 3 pi / 2, row coordinate 10 of 8 rows
    # cartesian2polar has no such restriction: row h is the angle -pi + h pi / 4.
    image = np.zeros((32, 32))
    image[13, 16] = 1  # -y, phi = -pi / 2: row 2
    forward = to_np(npolar.cartesian2polar(xp.asarray(image), (8, 16), (16, 16), rho_range=(0, 16, False),
                                           phi_range=(-math.pi, math.pi, False)))
    assert np.unravel_index(np.argmax(forward), forward.shape) == (2, 3)


def test_default_ranges(xp, rng):
    """rho: [0, min(H - cy, W - cx)); phi: [0, 2 pi). Both without the end point."""
    image = xp.asarray(rng.normal(size=(40, 60)))
    centre = (10.0, 25.0)
    default = to_np(npolar.cartesian2polar(image, (30, 20), centre))
    explicit = npolar.cartesian2polar(image, (30, 20), centre, rho_range=(0, 30, False),
                                      phi_range=(0, TWO_PI, False))
    np.testing.assert_array_equal(default, to_np(explicit))
    # Controls: not the largest circle inside the image (radius 10), not with the end point.
    for other in ((0, 10, False), (0, 30, True)):
        assert abs(default - to_np(npolar.cartesian2polar(image, (30, 20), centre, rho_range=other))).max() > 0.1
    assert abs(default - to_np(npolar.cartesian2polar(image, (30, 20), centre, phi_range=(0, TWO_PI, True)))).max() > 0.1
    # polar2cartesian takes the default from the shape of the cartesian output.
    polar = xp.asarray(rng.normal(size=(30, 20)))
    np.testing.assert_array_equal(
        to_np(npolar.polar2cartesian(polar, (40, 60), centre)),
        to_np(npolar.polar2cartesian(polar, (40, 60), centre, rho_range=(0, 30, False),
                                     phi_range=(0, TWO_PI, False))),
    )
    # A range object with start, stop and endpoint is accepted like the tuple.
    class Range:
        start, stop, endpoint = 0.0, 30.0, False

    np.testing.assert_array_equal(default, to_np(npolar.cartesian2polar(image, (30, 20), centre, rho_range=Range())))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batches_and_complex(xp, rng, dtype):
    images = rng.normal(size=(2, 3, 20, 24)).astype(dtype)
    options = dict(rho_range=(1.0, 9.0, False), interp=Interp.CUBIC)
    polar = npolar.cartesian2polar(xp.asarray(images), (16, 8), (10, 12), **options)
    assert type(polar) is xp.ndarray and polar.shape == (2, 3, 16, 8) and polar.dtype == dtype
    for i in range(2):
        for j in range(3):
            one = npolar.cartesian2polar(xp.asarray(images[i, j]), (16, 8), (10, 12), **options)
            np.testing.assert_array_equal(to_np(polar)[i, j], to_np(one))
    back = npolar.polar2cartesian(polar, (20, 24), (10, 12), **options)
    assert back.shape == (2, 3, 20, 24) and back.dtype == dtype
    np.testing.assert_array_equal(to_np(back)[1, 2],
                                  to_np(npolar.polar2cartesian(polar[1, 2], (20, 24), (10, 12), **options)))
    # Complex data: the real and imaginary parts are transformed separately.
    complex_dtype = np.complex64 if dtype == np.float32 else np.complex128
    z = (images[0, 0] + 1j * images[1, 1]).astype(complex_dtype)
    got = npolar.cartesian2polar(xp.asarray(z), (16, 8), (10, 12), **options)
    assert got.dtype == complex_dtype
    tolerance = 1e-5 if dtype == np.float32 else 1e-13
    np.testing.assert_allclose(to_np(got), to_np(polar)[0, 0] + 1j * to_np(polar)[1, 1], rtol=0, atol=tolerance)
    got = npolar.polar2cartesian(xp.asarray(z[:16, :8]), (20, 24), (10, 12), **options)
    assert got.dtype == complex_dtype and got.shape == (20, 24)


def test_interpolation_methods(xp):
    """Every method of the interpolator is reachable; on a linear ramp they all return the ramp."""
    y = np.arange(40.0)[:, None]
    x = np.arange(40.0)[None, :]
    ramp = 0.02 * y - 0.01 * x + 0.5
    phi = (np.arange(24) * TWO_PI / 24)[:, None]
    rho = (2 + np.arange(10) * 1.0)[None, :]
    expected = 0.02 * (20 + rho * np.sin(phi)) - 0.01 * (20 + rho * np.cos(phi)) + 0.5
    for interp in ("nearest", Interp.LINEAR, Interp.CUBIC, Interp.LANCZOS4, Interp.LANCZOS6, Interp.LANCZOS8,
                   Interp.LINEAR_FAST):
        got = to_np(npolar.cartesian2polar(xp.asarray(ramp), (24, 10), (20, 20), rho_range=(2, 12, False),
                                           interp=interp))
        # nearest is off by at most half a pixel in each direction: 0.5 * (0.02 + 0.01);
        # the Lanczos windows of noa do not sum to exactly one (a few 1e-3 on values of order 1).
        tolerance = {"nearest": 0.0151, Interp.LINEAR: 1e-13, Interp.CUBIC: 1e-13, Interp.LINEAR_FAST: 1e-13}.get(
            interp, 2e-2)
        np.testing.assert_allclose(got, expected, rtol=0, atol=tolerance, err_msg=str(interp))


def test_errors(xp):
    image = xp.zeros((8, 8))
    with pytest.raises(ValueError):
        npolar.cartesian2polar(xp.zeros(8), (4, 4), (4, 4))
    with pytest.raises(ValueError):
        npolar.cartesian2polar(image, (4,), (4, 4))
    with pytest.raises(ValueError):
        npolar.cartesian2polar(image, (4, 0), (4, 4))
    with pytest.raises(ValueError):
        npolar.cartesian2polar(image, (4, 4), (4, 4, 4))
    with pytest.raises(ValueError):
        npolar.cartesian2polar(image, (4, 4), (4, 4), rho_range=(0, 4))  # the end point must be stated
    with pytest.raises(ValueError):
        npolar.cartesian2polar(image, (4, 4), (4, 4), rho_range=(3, 1, False))
    with pytest.raises(ValueError):
        npolar.polar2cartesian(image, (8, 8, 8), (4, 4))
    with pytest.raises(ValueError):
        npolar.polar2cartesian(xp.zeros((0, 8)), (8, 8), (4, 4))


# ---------------------------------------------------------------------------------------------
# core/Polar.hpp
# ---------------------------------------------------------------------------------------------
def test_coordinate_conventions(xp):
    """(y, x) = rho (sin phi, cos phi); phi from +x towards +y; theta from +z."""
    np.testing.assert_allclose(to_np(npolar.rho_phi2cartesian(xp.asarray(2.0), xp.asarray(0.0))), [0, 2], atol=4e-15)
    np.testing.assert_allclose(to_np(npolar.rho_phi2cartesian(xp.asarray(2.0), xp.asarray(math.pi / 2))), [2, 0],
                               atol=4e-15)
    yx = xp.asarray([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(to_np(npolar.cartesian2phi(yx)), [0, math.pi / 2, math.pi, 3 * math.pi / 2, math.pi / 4],
                               rtol=0, atol=4e-15)
    np.testing.assert_allclose(to_np(npolar.cartesian2phi(yx, offset=False)),
                               [0, math.pi / 2, math.pi, -math.pi / 2, math.pi / 4], rtol=0, atol=4e-15)
    np.testing.assert_allclose(to_np(npolar.cartesian2rho(yx)), [1, 1, 1, 1, math.sqrt(2)], rtol=0, atol=4e-15)
    # Control: read as (x, y), the quarter turn would be at the first vector, not the second.
    assert abs(to_np(npolar.cartesian2phi(yx[:, ::-1]))[0] - math.pi / 2) < 1e-15
    # 3-D, (z, y, x): phi from the last two components, theta from z.
    zyx = xp.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 1.0],
                      [5.0, -1.0, 0.0]])
    np.testing.assert_allclose(to_np(npolar.cartesian2theta(zyx)),
                               [0, math.pi / 2, math.pi / 2, math.pi, math.pi / 4, math.atan2(1, 5)], rtol=0,
                               atol=4e-15)
    np.testing.assert_allclose(to_np(npolar.cartesian2phi(zyx))[[1, 2, 5]], [0, math.pi / 2, 3 * math.pi / 2],
                               rtol=0, atol=4e-15)
    np.testing.assert_allclose(to_np(npolar.cartesian2rho(zyx)), [1, 1, 1, 1, math.sqrt(2), math.sqrt(26)], rtol=0,
                               atol=4e-15)
    np.testing.assert_allclose(to_np(npolar.spherical2cartesian(xp.asarray(3.0), xp.asarray(0.4), xp.asarray(0.0))),
                               [3, 0, 0], rtol=0, atol=4e-15)
    np.testing.assert_allclose(
        to_np(npolar.spherical2cartesian(xp.asarray(3.0), xp.asarray(math.pi / 2), xp.asarray(math.pi / 2))),
        [0, 3, 0], rtol=0, atol=4e-15)


def test_spherical_round_trip(xp, rng):
    zyx = rng.normal(size=(50, 3))
    v = xp.asarray(zyx)
    back = npolar.spherical2cartesian(npolar.cartesian2rho(v), npolar.cartesian2phi(v), npolar.cartesian2theta(v))
    assert type(back) is xp.ndarray and back.shape == (50, 3)
    np.testing.assert_allclose(to_np(back), zyx, rtol=0, atol=1e-13)
    yx = xp.asarray(zyx[:, 1:])
    np.testing.assert_allclose(to_np(npolar.rho_phi2cartesian(npolar.cartesian2rho(yx), npolar.cartesian2phi(yx))),
                               zyx[:, 1:], rtol=0, atol=1e-13)
    single = npolar.spherical2cartesian(*(f(xp.asarray(zyx.astype(np.float32)))
                                          for f in (npolar.cartesian2rho, npolar.cartesian2phi, npolar.cartesian2theta)))
    assert single.dtype == np.float32
    np.testing.assert_allclose(to_np(single), zyx, rtol=0, atol=1e-5)


@pytest.mark.parametrize("log_polar", [False, True])
def test_grid_index_helpers(xp, log_polar):
    """core/Polar.hpp: index 0 is the start of a range and index size - 1 its end (both included)."""
    radius_range, angle_range = (3.0, 19.0), (0.5, 2.5)
    index = xp.asarray([0.0, 4.0, 8.0])
    rho = npolar.polar2rho(index, 9, radius_range, log_polar)
    if log_polar:
        # exp(i log(end - start) / (size - 1)) - 1 + start: 16^(i / 8) + 2; the last one is end - 1.
        np.testing.assert_allclose(to_np(rho), [3.0, 6.0, 18.0], rtol=0, atol=1e-13)
    else:
        np.testing.assert_allclose(to_np(rho), [3.0, 11.0, 19.0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(to_np(npolar.rho2polar(rho, 9, radius_range, log_polar)), [0, 4, 8], rtol=0, atol=1e-13)
    phi = npolar.polar2phi(index, 9, angle_range)
    np.testing.assert_allclose(to_np(phi), [0.5, 1.5, 2.5], rtol=0, atol=1e-14)
    np.testing.assert_allclose(to_np(npolar.phi2polar(phi, 9, angle_range)), [0, 4, 8], rtol=0, atol=1e-13)
    # Both together: polar (phi index, rho index) <-> cartesian (y, x) about a centre.
    polar = xp.asarray([[0.0, 0.0], [4.0, 8.0], [8.0, 4.0], [2.5, 6.25]])
    shape, centre = (9, 9), (20.0, 30.0)
    yx = npolar.polar2cartesian_coordinates(polar, shape, centre, radius_range, angle_range, log_polar)
    assert type(yx) is xp.ndarray and yx.shape == (4, 2) and yx.dtype == np.float64
    last = 18.0 if log_polar else 19.0
    np.testing.assert_allclose(to_np(yx)[:2], [[20 + 3 * math.sin(0.5), 30 + 3 * math.cos(0.5)],
                                               [20 + last * math.sin(1.5), 30 + last * math.cos(1.5)]],
                               rtol=0, atol=1e-13)
    back = npolar.cartesian2polar_coordinates(yx, centre, shape, radius_range, angle_range, log_polar)
    np.testing.assert_allclose(to_np(back), to_np(polar), rtol=0, atol=1e-12)
    # float32 stays float32.
    single = npolar.polar2cartesian_coordinates(polar.astype(np.float32), shape, centre, radius_range, angle_range,
                                                log_polar)
    assert single.dtype == np.float32
    np.testing.assert_allclose(to_np(single), to_np(yx), rtol=0, atol=5e-5)
    assert npolar.polar2rho(index.astype(np.float32), 9, radius_range, log_polar).dtype == np.float32
    assert npolar.rho2polar(rho.astype(np.float32), 9, radius_range, log_polar).dtype == np.float32
    assert npolar.phi2polar(phi.astype(np.float32), 9, angle_range).dtype == np.float32


def test_core_helpers_differ_from_the_transform_ranges(xp):
    """The helpers include the end point; the transforms' default ranges do not. Shown, not hidden."""
    image = np.zeros((64, 64))
    image[32, 42] = 1  # +x, radius 10
    polar = to_np(npolar.cartesian2polar(xp.asarray(image), (8, 16), (32, 32), rho_range=(0, 16, False)))
    assert polar[0, 10] == pytest.approx(1.0, abs=1e-12)
    # Transform grid: column 10 is radius 10 (step 16 / 16). Helper grid: step 16 / 15.
    assert float(npolar.polar2rho(xp.asarray(10.0), 16, (0.0, 16.0), False)) == pytest.approx(160 / 15, abs=1e-13)
    # With the end point requested, the transform uses the helpers' rule.
    closed = to_np(npolar.cartesian2polar(xp.asarray(image), (8, 16), (32, 32), rho_range=(0, 15, True)))
    assert closed[0, 10] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cartesian2polar_coordinates_known_answers(xp, dtype):
    """noa's six-argument cartesian2polar (coordinate by value), from closed-form answers.

    Grid: 9 angles over [0, 2 pi] (step pi / 4) and 9 radii over [0, 8] (step 1), both ends included.
    """
    centre, shape, radius_range, angle_range = (20.0, 30.0), (9, 9), (0.0, 8.0), (0.0, TWO_PI)
    r = math.sqrt(0.5)
    yx = np.array([
        [20.0, 35.0],  # +x, radius 5: phi = 0
        [23.0, 30.0],  # +y, radius 3: phi = pi / 2, index 2
        [20.0, 23.0],  # -x, radius 7: phi = pi, index 4
        [15.0, 30.0],  # -y, radius 5: atan2 = -pi / 2, moved to 3 pi / 2, index 6
        [20.0 - 4 * r, 30.0 + 4 * r],  # radius 4, atan2 = -pi / 4, moved to 7 pi / 4, index 7
        [20.0 + 2 * r, 30.0 - 2 * r],  # radius 2, phi = 3 pi / 4, index 3
    ], dtype=dtype)
    expected = np.array([[0.0, 5.0], [2.0, 3.0], [4.0, 7.0], [6.0, 5.0], [7.0, 4.0], [3.0, 2.0]])
    points = xp.asarray(yx)
    got = npolar.cartesian2polar_coordinates(points, centre, shape, radius_range, angle_range, False)
    assert type(got) is xp.ndarray and got.shape == (6, 2) and got.dtype == dtype
    # Coordinates of order 30 and indices of order 8: a few ulp of 30 through atan2 and sqrt.
    tolerance = 1e-13 if dtype == np.float64 else 2e-5
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=tolerance)
    # The coordinates are taken by value: the input is not modified.
    np.testing.assert_array_equal(to_np(points), yx)
    # Log-polar: index = log(rho + 1 - start) / (log(end - start) / (size - 1)); 8^(i / 8) - 1 at i = 4, 8.
    log_yx = xp.asarray(np.array([[20.0, 30.0 + math.sqrt(8.0) - 1], [20.0 + 7.0, 30.0]], dtype=dtype))
    log_got = npolar.cartesian2polar_coordinates(log_yx, centre, shape, radius_range, angle_range, True)
    np.testing.assert_allclose(to_np(log_got), [[0.0, 4.0], [2.0, 8.0]], rtol=0, atol=tolerance)
    # One point, given as a list, and a batch of shape (2, 3).
    np.testing.assert_allclose(
        npolar.cartesian2polar_coordinates([15.0, 30.0], centre, shape, radius_range, angle_range, False),
        [6.0, 5.0], rtol=0, atol=1e-13)
    batched = npolar.cartesian2polar_coordinates(points.reshape(2, 3, 2), centre, shape, radius_range, angle_range,
                                                 False)
    assert batched.shape == (2, 3, 2)
    np.testing.assert_array_equal(to_np(batched).reshape(6, 2), to_np(got))
    # Controls: the centre read as (x, y), or left out, gives other coordinates.
    swapped = npolar.cartesian2polar_coordinates(points, centre[::-1], shape, radius_range, angle_range, False)
    assert abs(to_np(swapped) - expected).max() > 1
    no_centre = npolar.cartesian2polar_coordinates(points, (0.0, 0.0), shape, radius_range, angle_range, False)
    assert abs(to_np(no_centre) - expected).max() > 1
