# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Interp.hpp, src/noa/xform/core/Interpolation.hpp
# and src/noa/xform/CubicBSplinePrefilter.hpp; tests/noa/xform/TestXformCoreInterpolation.cpp.
"""The interpolators and the cubic B-spline prefilter against definitions written here.

References, none of which shares code with the library:

1. a scalar, loop-based interpolator in double precision built from the closed forms of the
   kernels (Keys' cubic, the cubic B-spline basis, sinc(t) sinc(t / 4)) and from the border
   patterns written out as periodic sequences;
2. ``numpy.pad`` for the index mapping of the border modes;
3. ``scipy.ndimage.map_coordinates`` where its definition coincides with noa's (stated at
   each test);
4. the recursion of the prefilter written sample by sample, the identity a prefilter has to
   satisfy, and ``scipy.ndimage.spline_filter``.
"""
import itertools
import math

import numpy as np
import pytest
import scipy.ndimage
from conftest import to_np

from noa_python.xform import interpolation as ni
from noa_python.xform import prefilter as npf
from noa_python.xform.interpolation import Border, Interp

INTERPS = ["NEAREST", "LINEAR", "CUBIC", "CUBIC_BSPLINE", "LANCZOS4", "LANCZOS6", "LANCZOS8"]
BORDERS = ["ZERO", "VALUE", "CLAMP", "PERIODIC", "MIRROR", "REFLECT"]
WINDOW = {
    "NEAREST": 2, "LINEAR": 2, "CUBIC": 4, "CUBIC_BSPLINE": 4, "LANCZOS4": 4, "LANCZOS6": 6, "LANCZOS8": 8,
}
SHAPES = {1: (7,), 2: (5, 6), 3: (4, 5, 3)}


# -- reference: kernels ---------------------------------------------------------------------------
def keys_cubic(t, a=-0.5):
    """Keys' cubic convolution kernel."""
    t = abs(t)
    if t <= 1:
        return (a + 2) * t**3 - (a + 3) * t**2 + 1
    if t < 2:
        return a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a
    return 0.0


def bspline3(t):
    """The cubic B-spline basis function."""
    t = abs(t)
    if t < 1:
        return 2 / 3 - t**2 + t**3 / 2
    if t < 2:
        return (2 - t) ** 3 / 6
    return 0.0


def reference_weights(interp, fraction, lanczos_a=4):
    """Weights of the taps at offsets start..start+size-1 from floor(coordinate)."""
    size = WINDOW[interp]
    start = -((size - 1) // 2)
    distances = [fraction - (start + k) for k in range(size)]
    if interp == "LINEAR":
        return [max(0.0, 1 - abs(t)) for t in distances]
    if interp == "CUBIC":
        return [keys_cubic(t) for t in distances]
    if interp == "CUBIC_BSPLINE":
        return [bspline3(t) for t in distances]
    weights = [float(np.sinc(t) * np.sinc(t / lanczos_a)) for t in distances]
    total = sum(weights)
    return [w / total for w in weights]


# -- reference: borders ---------------------------------------------------------------------------
def reference_index(border, n, i):
    """Index of the sample read at index ``i`` of an axis of size ``n``; None reads the constant."""
    if 0 <= i < n:
        return i
    if border in ("ZERO", "VALUE"):
        return None
    if border == "CLAMP":
        return 0 if i < 0 else n - 1
    if border == "PERIODIC":  # a b c d | a b c d
        return i % n
    if border == "MIRROR":  # one period: a b c d d c b a
        return (list(range(n)) + list(range(n - 1, -1, -1)))[i % (2 * n)]
    if border == "REFLECT":  # one period: a b c d c b; a single sample is its own reflection
        return 0 if n == 1 else (list(range(n)) + list(range(n - 2, 0, -1)))[i % (2 * n - 2)]
    raise AssertionError(border)


def reference_round(c):
    """Nearest integer, halves away from zero (std::round)."""
    return int(math.copysign(math.floor(abs(c) + 0.5), c))


def reference_interpolate(data, coordinate, interp, border, cvalue):
    def read(indices):
        mapped = [reference_index(border, n, i) for n, i in zip(data.shape, indices)]
        if any(m is None for m in mapped):
            return cvalue if border == "VALUE" else 0.0
        return data[tuple(mapped)]

    if interp == "NEAREST":
        return read([reference_round(c) for c in coordinate])
    size = WINDOW[interp]
    start = -((size - 1) // 2)
    base = [math.floor(c) for c in coordinate]
    weights = [reference_weights(interp, c - b) for c, b in zip(coordinate, base)]
    total = 0.0
    for taps in itertools.product(range(size), repeat=len(coordinate)):
        weight = math.prod(weights[axis][k] for axis, k in enumerate(taps))
        total += weight * read([b + start + k for b, k in zip(base, taps)])
    return total


def random_coordinates(rng, shape, count, dtype):
    """Random points from more than one period outside to the same on the other side, plus exact
    integers and exact halves, in and out of bounds."""
    n = len(shape)
    lo = [-s - 2.5 for s in shape]
    hi = [2 * s + 2.5 for s in shape]
    special = rng.integers(-3, max(shape) + 3, (6, n)).astype(np.float64)
    special[3:] += 0.5
    return np.concatenate([rng.uniform(lo, hi, (count, n)), special]).astype(dtype)


# -- enums ----------------------------------------------------------------------------------------
def test_enum_values_and_helpers_are_noas():
    assert {i.name: int(i) for i in Interp} == {
        "NEAREST": 0, "LINEAR": 1, "CUBIC": 2, "CUBIC_BSPLINE": 3,
        "LANCZOS4": 4, "LANCZOS6": 5, "LANCZOS8": 6,
        "NEAREST_FAST": 100, "LINEAR_FAST": 101, "CUBIC_FAST": 102, "CUBIC_BSPLINE_FAST": 103,
        "LANCZOS4_FAST": 104, "LANCZOS6_FAST": 105, "LANCZOS8_FAST": 106,
    }
    assert {b.name: int(b) for b in Border} == {
        "PERIODIC": 0, "CLAMP": 1, "MIRROR": 2, "ZERO": 3, "VALUE": 4, "REFLECT": 5, "NOTHING": 6,
    }
    for name, size in WINDOW.items():
        assert Interp[name].window_size() == size
        fast = Interp[name + "_FAST"]
        assert fast.window_size() == size and fast.is_fast() and not Interp[name].is_fast()
        assert fast.erase_fast() is Interp[name] and Interp[name].erase_fast() is Interp[name]
        assert fast.is_almost_any(Interp[name]) and not fast.is_any(Interp[name])
        assert not Interp[name].is_almost_any(fast)  # only the method itself has its _FAST erased
    assert Interp.parse("lanczos6_fast") is Interp.LANCZOS6_FAST and Interp.parse(3) is Interp.CUBIC_BSPLINE
    assert Border.parse("mirror") is Border.MIRROR and Border.parse(5) is Border.REFLECT
    assert [b.name for b in Border if b.is_finite()] == ["ZERO", "VALUE", "NOTHING"]
    assert Border.CLAMP.is_any(Border.ZERO, Border.CLAMP) and not Border.CLAMP.is_any(Border.ZERO)


# -- index_at -------------------------------------------------------------------------------------
@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize(
    "border,pad_mode",
    [("CLAMP", "edge"), ("PERIODIC", "wrap"), ("MIRROR", "symmetric"), ("REFLECT", "reflect")],
)
def test_index_at_is_numpy_pad(xp, border, pad_mode, size):
    pad = 3 * size + 1  # more than one period on each side
    expected = np.pad(np.arange(size), pad, mode=pad_mode)
    got = ni.index_at(border, size, xp.arange(-pad, size + pad))
    assert type(got) is xp.ndarray
    np.testing.assert_array_equal(to_np(got), expected)
    # The reference used by the interpolation tests below says the same.
    assert [reference_index(border, size, i) for i in range(-pad, size + pad)] == list(expected)


def test_index_at_patterns_of_the_header():
    # noa's Border.hpp: MIRROR (d c b a | a b c d | d c b a), REFLECT (d c b | a b c d | c b a).
    letters = np.array(list("abcd"))
    around = np.arange(-4, 8)
    assert "".join(letters[ni.index_at("MIRROR", 4, around)]) == "dcba" + "abcd" + "dcba"
    assert "".join(letters[ni.index_at("REFLECT", 4, around[1:-1])]) == "dcb" + "abcd" + "cba"
    assert "".join(letters[ni.index_at("PERIODIC", 4, around)]) == "abcd" * 3
    assert "".join(letters[ni.index_at("CLAMP", 4, around)]) == "aaaa" + "abcd" + "dddd"
    assert int(ni.index_at(Border.PERIODIC, 4, -1)) == 3  # scalars too
    for border in ("ZERO", "VALUE", "NOTHING"):
        with pytest.raises(ValueError):
            ni.index_at(border, 4, around)


# -- weights --------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("interp", INTERPS[1:])
def test_weights_match_the_closed_form_kernels(xp, rng, interp, dtype):
    fractions = np.concatenate([[0.0, 0.25, 0.5, 0.75], rng.uniform(0, 1, 40)]).astype(dtype)
    got = ni.interpolation_weights(Interp[interp], xp.asarray(fractions))
    assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == (WINDOW[interp], len(fractions))
    expected = np.array([reference_weights(interp, float(f)) for f in fractions]).T
    # float32: a few ulp of weights of order 1, and for Lanczos a fraction known to ~2e-7 only
    # (it is added to 1, 2 or 3 before the sine and cosine are taken).
    atol = 3e-6 if dtype == np.float32 else 1e-13
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=atol)
    np.testing.assert_allclose(to_np(got).sum(axis=0), 1.0, rtol=0, atol=atol)
    # The same through the _FAST name, a batch shape, and a dtype given apart from the fractions'.
    again = ni.interpolation_weights(Interp[interp + "_FAST"], xp.asarray(fractions.reshape(4, 11)))
    np.testing.assert_array_equal(to_np(again).reshape(got.shape), to_np(got))
    as_double = ni.interpolation_weights(interp, xp.asarray(fractions), dtype=np.float64)
    assert as_double.dtype == np.float64
    np.testing.assert_allclose(to_np(as_double), expected, rtol=0, atol=1e-13)


def test_weights_known_answers(xp):
    zero = xp.zeros(1)
    half = xp.full(1, 0.5)
    w = lambda interp, f: to_np(ni.interpolation_weights(interp, f))[:, 0]  # noqa: E731
    np.testing.assert_array_equal(w("LINEAR", zero), [1, 0])
    np.testing.assert_array_equal(w("LINEAR", half), [0.5, 0.5])
    # Keys with A = -0.5 (Catmull-Rom): interpolating, and (-1, 9, 9, -1) / 16 midway.
    np.testing.assert_array_equal(w("CUBIC", zero), [0, 1, 0, 0])
    np.testing.assert_array_equal(w("CUBIC", half), np.array([-1, 9, 9, -1]) / 16)
    # Control: A = -0.75 (the other common choice) gives (-3, 19, 19, -3) / 32 midway.
    assert abs(keys_cubic(1.5, a=-0.75) - (-3 / 32)) < 1e-15
    assert abs(w("CUBIC", half)[0] - keys_cubic(1.5, a=-0.75)) > 0.03
    # Cubic B-spline: not interpolating, (1, 4, 1, 0) / 6 on the sample and (1, 23, 23, 1) / 48 midway.
    np.testing.assert_allclose(w("CUBIC_BSPLINE", zero), np.array([1, 4, 1, 0]) / 6, rtol=0, atol=1e-15)
    np.testing.assert_allclose(w("CUBIC_BSPLINE", half), np.array([1, 23, 23, 1]) / 48, rtol=0, atol=1e-15)
    # Lanczos: exactly one-hot on the sample.
    np.testing.assert_array_equal(w("LANCZOS4", zero), [0, 1, 0, 0])
    np.testing.assert_array_equal(w("LANCZOS6", zero), [0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(w("LANCZOS8", zero), [0, 0, 0, 1, 0, 0, 0, 0])
    with pytest.raises(NotImplementedError):
        ni.interpolation_weights("NEAREST", zero)
    with pytest.raises(TypeError):
        ni.interpolation_weights("LINEAR", zero, dtype=np.int32)


def test_lanczos_window_is_the_8_tap_one_for_every_size(xp, rng):
    """LANCZOS4 and LANCZOS6 are sinc(t) sinc(t / 4) cut to 4 and 6 taps, not Lanczos-2 and -3."""
    fractions = rng.uniform(0.05, 0.95, 20)
    for interp, lobes in (("LANCZOS4", 2), ("LANCZOS6", 3), ("LANCZOS8", 4)):
        got = to_np(ni.interpolation_weights(interp, xp.asarray(fractions)))
        as_ported = np.array([reference_weights(interp, f, lanczos_a=4) for f in fractions]).T
        textbook = np.array([reference_weights(interp, f, lanczos_a=lobes) for f in fractions]).T
        np.testing.assert_allclose(got, as_ported, rtol=0, atol=1e-13)
        if lobes == 4:
            np.testing.assert_allclose(got, textbook, rtol=0, atol=1e-13)
        else:  # control: the textbook window of that size is clearly something else
            assert np.abs(got - textbook).max() > 0.02


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lanczos_weights_are_finite_next_to_zero_and_one(xp, dtype):
    # Port of TEST_CASE("xform::interpolation_weight<LANCZOS>"): ten floats up from epsilon,
    # ten down from one.
    up = [dtype(np.finfo(dtype).eps)]
    down = [dtype(1)]
    for _ in range(9):
        up.append(np.nextafter(up[-1], dtype(1)))
        down.append(np.nextafter(down[-1], dtype(0)))
    fractions = np.array(up + down, dtype=dtype)
    for interp in ("LANCZOS4", "LANCZOS6", "LANCZOS8"):
        got = to_np(ni.interpolation_weights(interp, xp.asarray(fractions)))
        assert np.isfinite(got).all()
        center = WINDOW[interp] // 2 - 1
        # The weights there are one on the nearest sample, to within the fraction itself.
        np.testing.assert_allclose(got[center, :10], 1.0, rtol=0, atol=1e-5)
        np.testing.assert_allclose(got[center + 1, 10:], 1.0, rtol=0, atol=1e-5)
        np.testing.assert_allclose(got.sum(axis=0), 1.0, rtol=0, atol=1e-5)
        # Exactly one-hot within one epsilon of the ends.
        np.testing.assert_array_equal(got[:, 0], np.eye(WINDOW[interp])[center])
        np.testing.assert_array_equal(got[:, 10], np.eye(WINDOW[interp])[center + 1])
        np.testing.assert_array_equal(got[:, 11], np.eye(WINDOW[interp])[center + 1])


# -- interpolate ----------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("interp", INTERPS)
def test_interpolate_matches_the_loop_definition(xp, rng, interp, border, rank, dtype):
    shape = SHAPES[rank]
    data = rng.uniform(-5, 5, shape).astype(dtype)
    coordinates = random_coordinates(rng, shape, 24 if rank < 3 else 10, dtype)
    cvalue = 1.5
    got = ni.interpolate(xp.asarray(data), xp.asarray(coordinates), Interp[interp], Border[border], cvalue)
    assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == (len(coordinates),)
    data64 = data.astype(np.float64)
    expected = [
        reference_interpolate(data64, [float(c) for c in point], interp, border, cvalue)
        for point in coordinates
    ]
    if interp == "NEAREST":
        np.testing.assert_array_equal(to_np(got), expected)
    else:
        # float32: weights good to a few 1e-7, their absolute sum below 4, data below 5.
        # float64: the same with 1e-16.
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=5e-5 if dtype == np.float32 else 1e-11)


@pytest.mark.parametrize("border", ["ZERO", "VALUE", "CLAMP", "PERIODIC", "MIRROR"])
@pytest.mark.parametrize("interp", INTERPS)
def test_interpolate_with_axes_of_size_one_and_two(xp, rng, interp, border):
    for shape in ((1, 6), (2, 1, 3), (1,)):
        data = rng.uniform(-5, 5, shape)
        coordinates = random_coordinates(rng, shape, 12, np.float64)
        got = ni.interpolate(xp.asarray(data), xp.asarray(coordinates), interp, border, -2.0)
        expected = [reference_interpolate(data, list(point), interp, border, -2.0) for point in coordinates]
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-11)


def test_reflect_on_an_axis_of_size_one_reads_its_only_sample(xp, rng):
    # The period of REFLECT, 2 * size - 2, is 0 there: every index maps to the one sample, as CLAMP does.
    data = xp.asarray(rng.normal(size=(1, 5)).astype(np.float32))
    coordinates = xp.asarray(rng.uniform(-3, 7, size=(40, 2)).astype(np.float32))
    for interp in ("NEAREST", "LINEAR", "CUBIC"):
        reflect = to_np(ni.interpolate(data, coordinates * xp.asarray([1, 0], dtype=np.float32), interp, "REFLECT"))
        clamp = to_np(ni.interpolate(data, coordinates * xp.asarray([1, 0], dtype=np.float32), interp, "CLAMP"))
        np.testing.assert_allclose(reflect, clamp, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(to_np(ni.index_at("REFLECT", 1, xp.arange(-3, 4))), np.zeros(7, dtype=int))


def test_nearest_rounds_halves_away_from_zero(xp):
    f32 = np.float32
    below = lambda v: np.nextafter(f32(v), f32(0))  # noqa: E731, the float32 just under v
    coordinates = np.array(
        [0.5, 1.5, 2.5, 3.5, below(0.5), below(2.5), -0.5, -below(0.5), 4.5, 5.5, below(5.5)], dtype=f32
    )
    data = np.arange(10, 16, dtype=f32)  # value = 10 + index
    rounded = [1, 2, 3, 4, 0, 2, -1, 0, 5, 6, 5]
    c = xp.asarray(coordinates[:, None])
    got = ni.interpolate(xp.asarray(data), c, Interp.NEAREST, Border.CLAMP)
    np.testing.assert_array_equal(to_np(got), [10 + min(max(i, 0), 5) for i in rounded])
    got = ni.interpolate(xp.asarray(data), c, Interp.NEAREST_FAST, Border.ZERO)
    np.testing.assert_array_equal(to_np(got), [10 + i if 0 <= i <= 5 else 0 for i in rounded])
    got = ni.interpolate(xp.asarray(data), c, Interp.NEAREST, Border.VALUE, 7)
    np.testing.assert_array_equal(to_np(got), [10 + i if 0 <= i <= 5 else 7 for i in rounded])
    # Controls: the two usual shortcuts disagree with std::round on these coordinates.
    assert np.rint(coordinates[0]) == 0 and np.rint(coordinates[2]) == 2  # halves to even
    assert np.floor(coordinates[4] + f32(0.5)) == 1  # the sum rounds up to 1 in float32
    assert np.floor(coordinates[6] + f32(0.5)) == 0  # -0.5 goes to 0, not to -1


def test_the_window_starts_at_the_floor_for_negative_coordinates(xp):
    data = xp.asarray(np.array([8.0, 4.0, 2.0]))
    at = lambda *c: xp.asarray(np.array(c)[:, None])  # noqa: E731
    # -0.25: floor -1, fraction 0.75, so 0.25 * outside + 0.75 * data[0].
    np.testing.assert_array_equal(
        to_np(ni.interpolate(data, at(-0.25, -0.75, -1.25), "LINEAR", "ZERO")), [6, 2, 0]
    )
    np.testing.assert_array_equal(
        to_np(ni.interpolate(data, at(-0.25, -0.75, -1.25), "LINEAR", "VALUE", 4.0)), [7, 5, 4]
    )
    np.testing.assert_array_equal(to_np(ni.interpolate(data, at(-0.25, -7.5), "LINEAR", "CLAMP")), [8, 8])
    # Control: truncating towards zero would give 1.25 * data[0] - 0.25 * data[1] = 9 at -0.25.
    assert 1.25 * 8 - 0.25 * 4 == 9
    # The far side: at 2.5 half the window is outside.
    np.testing.assert_array_equal(to_np(ni.interpolate(data, at(2.5, 3.0), "LINEAR", "ZERO")), [1, 0])
    np.testing.assert_array_equal(to_np(ni.interpolate(data, at(2.5), "LINEAR", "PERIODIC")), [5])
    np.testing.assert_array_equal(to_np(ni.interpolate(data, at(2.5), "LINEAR", "MIRROR")), [2])
    np.testing.assert_array_equal(to_np(ni.interpolate(data, at(2.5), "LINEAR", "REFLECT")), [3])


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_a_linear_ramp_is_reproduced(xp, rng, rank):
    shape = (12, 11, 13)[:rank]
    slopes = np.array([2.0, -5.0, 3.0])[:rank]
    grid = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape], indexing="ij"), axis=-1)
    ramp = 3.0 + grid @ slopes
    # Points whose 4-tap window is inside the data.
    points = rng.uniform(1.0, np.array(shape) - 2.001, (50, rank))
    expected = 3.0 + points @ slopes
    for interp in ("LINEAR", "CUBIC", "CUBIC_BSPLINE"):  # all three have linear precision
        got = ni.interpolate(xp.asarray(ramp), xp.asarray(points), interp, "ZERO")
        # 1e-12: sums of at most 64 products of values below 100, in double precision.
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)
    # Control: the windowed sinc reproduces constants only, so the same check fails for it.
    points = rng.uniform(3.0, np.array(shape) - 5.0, (50, rank))
    expected = 3.0 + points @ slopes
    got = to_np(ni.interpolate(xp.asarray(ramp), xp.asarray(points), "LANCZOS4", "ZERO"))
    assert np.abs(got - expected).max() > 1e-2
    flat = ni.interpolate(xp.full(shape, 4.25), xp.asarray(points), "LANCZOS8", "ZERO")
    np.testing.assert_allclose(to_np(flat), 4.25, rtol=0, atol=1e-13)


SCIPY_MODE = {
    "ZERO": "grid-constant", "VALUE": "grid-constant", "CLAMP": "nearest",
    "PERIODIC": "grid-wrap", "MIRROR": "reflect", "REFLECT": "mirror",
}


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("order,interp", [(0, "NEAREST"), (1, "LINEAR")])
def test_orders_0_and_1_match_scipy_map_coordinates(xp, rng, order, interp, border, rank):
    """Where they coincide: orders 0 and 1, without prefilter, with SciPy's mode that extends the
    samples in the same pattern (note the names: noa MIRROR is SciPy 'reflect' and noa REFLECT is
    SciPy 'mirror'; noa ZERO/VALUE interpolate into the constant, which is SciPy 'grid-constant',
    not 'constant'). Random coordinates, so no exact halves, where the rounding rules differ."""
    shape = SHAPES[rank]
    data = rng.uniform(-5, 5, shape)
    coordinates = rng.uniform([-s - 2.5 for s in shape], [2 * s + 2.5 for s in shape], (60, rank))
    cvalue = 1.5 if border == "VALUE" else 0.0
    expected = scipy.ndimage.map_coordinates(
        data, coordinates.T, order=order, mode=SCIPY_MODE[border], cval=cvalue, prefilter=False
    )
    got = ni.interpolate(xp.asarray(data), xp.asarray(coordinates), interp, border, cvalue)
    # 1e-12: both are double-precision sums of at most 8 products of values below 5.
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)
    # Control: SciPy's mode of the same *name* is the other pattern.
    if border in ("MIRROR", "REFLECT") and order == 1:
        wrong = scipy.ndimage.map_coordinates(
            data, coordinates.T, order=order, mode=border.lower(), cval=cvalue, prefilter=False
        )
        assert np.abs(to_np(got) - wrong).max() > 1e-2


def test_complex_data_are_interpolated_part_by_part(xp, rng):
    real, imag = rng.normal(size=(2, 6, 7)).astype(np.float32)
    data = (real + 1j * imag).astype(np.complex64)
    coordinates = random_coordinates(rng, (6, 7), 30, np.float32)
    cvalue = 0.5 - 2j
    for interp, border in itertools.product(("NEAREST", "LINEAR", "CUBIC", "LANCZOS6"), ("VALUE", "MIRROR")):
        got = ni.interpolate_2d(xp.asarray(data), xp.asarray(coordinates), interp, border, cvalue)
        assert got.dtype == np.complex64
        re = ni.interpolate_2d(xp.asarray(real), xp.asarray(coordinates), interp, border, cvalue.real)
        im = ni.interpolate_2d(xp.asarray(imag), xp.asarray(coordinates), interp, border, cvalue.imag)
        np.testing.assert_allclose(to_np(got), to_np(re) + 1j * to_np(im), rtol=0, atol=1e-6)
    data128 = data.astype(np.complex128)
    got = ni.interpolate_2d(xp.asarray(data128), xp.asarray(coordinates), "CUBIC_BSPLINE", "PERIODIC")
    assert got.dtype == np.complex128


@pytest.mark.parametrize("interp", INTERPS)
def test_fast_methods_are_the_plain_ones(xp, rng, interp):
    data = xp.asarray(rng.normal(size=(6, 7)).astype(np.float32))
    coordinates = xp.asarray(random_coordinates(rng, (6, 7), 30, np.float32))
    for border in ("ZERO", "PERIODIC"):
        plain = ni.interpolate(data, coordinates, Interp[interp], border)
        fast = ni.interpolate(data, coordinates, Interp[interp + "_FAST"], border)
        np.testing.assert_array_equal(to_np(fast), to_np(plain))


def test_coordinate_precision_is_the_precision_of_the_floor_and_fraction(xp, rng):
    data = rng.normal(size=(9, 8))
    coordinates = rng.uniform(0, 7, (30, 2))
    # float32 coordinates with float64 data: exactly the float64 result at the rounded coordinates.
    c32 = coordinates.astype(np.float32)
    got = ni.interpolate(xp.asarray(data), xp.asarray(c32), "CUBIC", "ZERO")
    assert got.dtype == np.float64
    same = ni.interpolate(xp.asarray(data), xp.asarray(c32.astype(np.float64)), "CUBIC", "ZERO")
    np.testing.assert_allclose(to_np(got), to_np(same), rtol=0, atol=1e-13)
    # Integer coordinates are converted to float64.
    integers = rng.integers(0, 8, (10, 2))
    got = ni.interpolate(xp.asarray(data), xp.asarray(integers), "LINEAR", "ZERO")
    np.testing.assert_array_equal(to_np(got), data[integers[:, 0], integers[:, 1]])


def test_batches_share_the_coordinates_or_bring_their_own(xp, rng):
    data = rng.normal(size=(2, 3, 6, 7)).astype(np.float32)
    d = xp.asarray(data)
    shared = xp.asarray(rng.uniform(-2, 8, (4, 5, 2)).astype(np.float32))
    for interp, border in (("NEAREST", "ZERO"), ("CUBIC", "MIRROR"), ("LINEAR", "VALUE")):
        got = ni.interpolate_2d(d, shared, interp, border, 3.0)
        assert got.shape == (2, 3, 4, 5)
        for b in np.ndindex(2, 3):
            one = ni.interpolate_2d(d[b], shared, interp, border, 3.0)
            assert one.shape == (4, 5)
            np.testing.assert_array_equal(to_np(got[b]), to_np(one))

        own = xp.asarray(rng.uniform(-2, 8, (2, 3, 4, 5, 2)).astype(np.float32))
        got = ni.interpolate_2d(d, own, interp, border, 3.0, per_batch=True)
        assert got.shape == (2, 3, 4, 5)
        for b in np.ndindex(2, 3):
            np.testing.assert_array_equal(
                to_np(got[b]), to_np(ni.interpolate_2d(d[b], own[b], interp, border, 3.0))
            )

        # Batch axes of size one are broadcast, on either side.
        got = ni.interpolate_2d(d[:1], own[:, :1], interp, border, 3.0, per_batch=True)
        assert got.shape == (2, 3, 4, 5)
        for i, j in np.ndindex(2, 3):
            np.testing.assert_array_equal(
                to_np(got[i, j]), to_np(ni.interpolate_2d(d[0, j], own[i, 0], interp, border, 3.0))
            )
    # A single point, no batch.
    point = ni.interpolate_2d(d[0, 0], xp.asarray(np.array([2.0, 3.0], dtype=np.float32)))
    assert type(point) is xp.ndarray and point.shape == () and float(point) == data[0, 0, 2, 3]


def test_arguments_are_checked(xp):
    data = xp.zeros((4, 5), dtype=np.float32)
    coordinates = xp.zeros((3, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        ni.interpolate(data, coordinates, "LINEAR", "NOTHING")
    with pytest.raises(ValueError):
        ni.interpolate(data, xp.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        ni.interpolate(data, xp.zeros((3, 3), dtype=np.float32))  # 3-D points in 2-D data
    with pytest.raises(ValueError):
        ni.interpolate_3d(xp.zeros((4, 5, 6), dtype=np.float32), coordinates)
    with pytest.raises(ValueError):
        ni.interpolate(xp.zeros((0, 5), dtype=np.float32), coordinates)
    with pytest.raises(TypeError):
        ni.interpolate(xp.zeros((4, 5), dtype=np.int32), coordinates)
    with pytest.raises(ValueError):
        ni.interpolate(xp.zeros((2, 4, 5), dtype=np.float32), coordinates, per_batch=True)
    with pytest.raises(KeyError):
        ni.interpolate(data, coordinates, "QUINTIC")
    if xp is not np:
        with pytest.raises(TypeError):
            ni.interpolate(data, np.zeros((3, 2), dtype=np.float32))


@pytest.mark.parametrize("interp", ["NEAREST", "LINEAR", "CUBIC", "LANCZOS6", "LANCZOS8_FAST"])
def test_window_inbound_and_outbound(xp, rng, interp):
    shape = (5, 9)
    size = Interp[interp].window_size()
    start, end = -((size - 1) // 2), size // 2
    coordinates = random_coordinates(rng, shape, 200, np.float64)
    inbound = to_np(ni.is_interpolation_window_inbound(interp, shape, xp.asarray(coordinates)))
    outbound = to_np(ni.is_interpolation_window_outbound(interp, shape, xp.asarray(coordinates)))
    for point, is_in, is_out in zip(coordinates, inbound, outbound):
        windows = [range(math.floor(c) + start, math.floor(c) + end + 1) for c in point]
        assert is_in == all(0 <= i < n for w, n in zip(windows, shape) for i in w)
        assert is_out == any(all(not 0 <= i < n for i in w) for w, n in zip(windows, shape))
    # Integer indices are taken as they are.
    indices = np.floor(coordinates).astype(np.int64)
    again = to_np(ni.is_interpolation_window_inbound(interp, shape, xp.asarray(indices)))
    np.testing.assert_array_equal(again, inbound)


def test_window_inbound_known_answers(xp):
    c = xp.asarray(np.array([3.5, 4.0, 4.5, 5.0, -0.5, -1.5])[:, None])
    # Size 5, two taps at floor and floor + 1: 4.0 reads index 5 (with a weight of zero).
    inbound = ni.is_interpolation_window_inbound("LINEAR", (5,), c)
    np.testing.assert_array_equal(to_np(inbound), [1, 0, 0, 0, 0, 0])
    outbound = ni.is_interpolation_window_outbound("LINEAR", (5,), c)
    np.testing.assert_array_equal(to_np(outbound), [0, 0, 0, 1, 0, 1])


# -- cubic B-spline prefilter ---------------------------------------------------------------------
POLE = math.sqrt(3.0) - 2.0


def reference_prefilter_1d(samples):
    """The recursion of D. Ruijters' prefilter, sample by sample."""
    gain = (1 - POLE) * (1 - 1 / POLE)
    n = len(samples)
    if n == 1:
        return np.array(samples)  # a single sample is left as it is
    total = samples[0]
    zn = POLE
    for k in range(min(12, n)):
        total = total + zn * samples[k]
        zn *= POLE
    c = [gain * total]
    for k in range(1, n):
        c.append(gain * samples[k] + POLE * c[k - 1])
    c[n - 1] = POLE / (POLE - 1) * c[n - 1]
    for k in range(n - 2, -1, -1):
        c[k] = POLE * (c[k + 1] - c[k])
    return np.array(c)


def reference_prefilter(data, rank):
    out = data
    for axis in range(1, rank + 1):
        out = np.apply_along_axis(reference_prefilter_1d, -axis, out)
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize(
    "shape,rank",
    [((1,), 1), ((2,), 1), ((5,), 1), ((12,), 1), ((13,), 1), ((40,), 1), ((3, 17), 1),
     ((9, 14), 2), ((2, 16, 15), 2), ((6, 7, 8), 3), ((2, 13, 5, 16), 3), ((1, 9), 2)],
)
def test_prefilter_matches_the_recursion(xp, rng, shape, rank, dtype):
    data = rng.uniform(-5, 5, shape)
    if np.issubdtype(dtype, np.complexfloating):
        data = data + 1j * rng.uniform(-5, 5, shape)
    data = data.astype(dtype)
    source = xp.asarray(data)
    got = npf.cubic_bspline_prefilter(source, rank=rank)
    assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == shape
    np.testing.assert_array_equal(to_np(source), data)  # the input is left alone
    wide = np.complex128 if np.issubdtype(dtype, np.complexfloating) else np.float64
    expected = reference_prefilter(data.astype(wide), rank)
    # The recursion contracts (|pole| = 0.27): the rounding error stays at a few ulp of the
    # intermediate values (below 41 = 6 * 5 / (1 - 0.27)) per filtered axis, and each later axis
    # amplifies what it is given by at most sqrt(3).
    single = dtype in (np.float32, np.complex64)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=5e-5 if single else 1e-12)
    if rank == 1 and len(shape) == 1:
        assert to_np(npf.cubic_bspline_prefilter(source)).tolist() == to_np(got).tolist()  # rank deduced
    wrapper = getattr(npf, f"cubic_bspline_prefilter_{rank}d")
    np.testing.assert_array_equal(to_np(wrapper(source)), to_np(got))


@pytest.mark.parametrize("n", [3, 4, 11, 12, 13, 50])
def test_prefiltered_coefficients_reproduce_the_samples(xp, rng, n):
    """What a prefilter is for: (c[k-1] + 4 c[k] + c[k+1]) / 6 == sample[k]."""
    samples = rng.uniform(-5, 5, n)
    c = to_np(npf.cubic_bspline_prefilter(xp.asarray(samples), rank=1))
    # Exact for the interior samples, whatever the edges do: 1e-13 is rounding.
    np.testing.assert_allclose((c[:-2] + 4 * c[1:-1] + c[2:]) / 6, samples[1:-1], rtol=0, atol=1e-13)
    # The last sample too, with the coefficients mirrored (c[n] = c[n - 1]).
    np.testing.assert_allclose((c[-2] + 5 * c[-1]) / 6, samples[-1], rtol=0, atol=1e-13)
    # The first sample only up to the truncation of the initial sum after min(12, n) terms:
    # its tail is below gain * |pole|^(min(12, n) + 1) / (1 - |pole|) * max|sample|.
    bound = 6 * abs(POLE) ** (min(12, n) + 1) / (1 - abs(POLE)) * 5
    error = abs((5 * c[0] + c[1]) / 6 - samples[0])
    assert error <= bound
    if n < 12:
        assert error > 1e-12  # control: it is not exact, the truncation is real


def test_prefilter_then_bspline_interpolation_returns_the_samples(xp, rng):
    for shape in ((40,), (16, 18), (13, 14, 15)):
        rank = len(shape)
        data = rng.uniform(-5, 5, shape)
        coefficients = npf.cubic_bspline_prefilter(xp.asarray(data), rank=rank)
        grid = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape], indexing="ij"), axis=-1)
        interior = tuple(slice(1, -1) for _ in shape)
        for border in ("ZERO", "CLAMP", "MIRROR"):
            got = to_np(ni.interpolate(coefficients, xp.asarray(grid), "CUBIC_BSPLINE", border))
            # Away from the edges the border mode does not matter, and the result is the data.
            np.testing.assert_allclose(got[interior], data[interior], rtol=0, atol=1e-12)
            if border == "ZERO":
                assert np.abs(got - data).max() > 1e-3  # control: the edges need the right border
            else:
                # Everywhere under MIRROR, up to the truncation after 12 terms: 6 * 0.268^13 / 0.73
                # = 3e-7 of the largest sample (5), per filtered axis. CLAMP reads the same
                # coefficient as MIRROR one sample out, which is as far as the window goes here.
                np.testing.assert_allclose(got, data, rtol=0, atol=3e-7 * 5 * rank * 2)
        # Control: without the prefilter the B-spline smooths.
        raw = to_np(ni.interpolate(xp.asarray(data), xp.asarray(grid), "CUBIC_BSPLINE", "MIRROR"))
        assert np.abs(raw - data)[interior].max() > 0.1


@pytest.mark.parametrize("shape", [(40,), (16, 18), (13, 14, 15)])
def test_prefilter_is_scipy_spline_filter_with_reflect_mode(xp, rng, shape):
    """SciPy's order-3 spline filter with mode='reflect' (d c b a | a b c d) solves the same
    system with the exact initial sum; noa's stops after 12 terms."""
    data = rng.uniform(-5, 5, shape)
    got = to_np(npf.cubic_bspline_prefilter(xp.asarray(data), rank=len(shape)))
    expected = scipy.ndimage.spline_filter(data, order=3, mode="reflect")
    # Truncation: 3e-7 of the largest sample per axis (see above), times the gain of the other axes.
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-5)
    # Control: the default mode of SciPy ('mirror', d c b | a b c d | c b a) is another filter.
    assert np.abs(got - scipy.ndimage.spline_filter(data, order=3, mode="mirror")).max() > 1e-2


@pytest.mark.parametrize("rank,shape", [(1, (40,)), (2, (16, 18)), (3, (13, 14, 15))])
def test_prefiltered_bspline_matches_scipy_order_3(xp, rng, rank, shape):
    """Where they coincide: order 3 with prefilter=True and mode='reflect' against
    cubic_bspline_prefilter + CUBIC_BSPLINE under Border.MIRROR, at coordinates within the data,
    to the truncation of noa's initial sum (largest at the first edge of each axis)."""
    data = rng.uniform(-5, 5, shape)
    coordinates = rng.uniform(0, np.array(shape) - 1.0, (80, rank))
    expected = scipy.ndimage.map_coordinates(data, coordinates.T, order=3, mode="reflect", prefilter=True)
    coefficients = npf.cubic_bspline_prefilter(xp.asarray(data), rank=rank)
    got = to_np(ni.interpolate(coefficients, xp.asarray(coordinates), "CUBIC_BSPLINE", "MIRROR"))
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-5)
    # Away from the first edges the truncation has decayed (by 0.268 per sample): 8 samples in,
    # 2e-5 * 0.268^8 is below 1e-9.
    inside = (coordinates >= 8).all(axis=1)
    if rank == 1:
        assert inside.sum() > 10
        np.testing.assert_allclose(got[inside], expected[inside], rtol=0, atol=1e-9)
    # Control: without the prefilter on noa's side the two differ.
    raw = to_np(ni.interpolate(xp.asarray(data), xp.asarray(coordinates), "CUBIC_BSPLINE", "MIRROR"))
    assert np.abs(raw - expected).max() > 0.1


def test_prefilter_known_answers(xp):
    # A constant stays the constant (the weights of a B-spline add up to one), to the truncation.
    flat = to_np(npf.cubic_bspline_prefilter(xp.full((20, 30), 2.5), rank=2))
    np.testing.assert_allclose(flat, 2.5, rtol=0, atol=2.5 * 2 * 3e-7)
    # The prefilter of a single sample is the identity, so a (1, n) image filtered with rank=2
    # is its rank-1 result. (The recursion alone would scale it by 4 sqrt(3) - 6 = 0.9282.)
    one = to_np(npf.cubic_bspline_prefilter(xp.asarray(np.array([3.0])), rank=1))
    np.testing.assert_array_equal(one, [3.0])
    row = np.linspace(-1, 2, 17)
    as_2d = to_np(npf.cubic_bspline_prefilter(xp.asarray(row[None, :]), rank=2))[0]
    as_1d = to_np(npf.cubic_bspline_prefilter(xp.asarray(row), rank=1))
    np.testing.assert_array_equal(as_2d, as_1d)
    # Control: the old behaviour scaled it, which a 1e-13 comparison would not have let through.
    assert abs(as_1d * (4 * math.sqrt(3.0) - 6) - as_1d).max() > 0.05
    # An impulse far from the edges: the inverse of (1, 4, 1) / 6 is sqrt(3) * pole^|k|.
    impulse = np.zeros(41)
    impulse[20] = 1.0
    response = to_np(npf.cubic_bspline_prefilter(xp.asarray(impulse), rank=1))
    expected = math.sqrt(3.0) * POLE ** np.abs(np.arange(41) - 20)
    # 1e-11: the edges, 20 samples away, come back at pole^40.
    np.testing.assert_allclose(response, expected, rtol=0, atol=1e-11)


def test_prefilter_rank_and_batches(xp, rng):
    data = rng.normal(size=(3, 14, 15)).astype(np.float32)
    d = xp.asarray(data)
    as_images = to_np(npf.cubic_bspline_prefilter(d, rank=2))
    as_rows = to_np(npf.cubic_bspline_prefilter(d, rank=1))
    as_volume = to_np(npf.cubic_bspline_prefilter(d, rank=3))
    for b in range(3):
        np.testing.assert_array_equal(as_images[b], to_np(npf.cubic_bspline_prefilter(d[b], rank=2)))
        for y in range(14):
            np.testing.assert_array_equal(as_rows[b, y], to_np(npf.cubic_bspline_prefilter(d[b, y], rank=1)))
    assert np.abs(as_images - as_rows).max() > 1e-2 and np.abs(as_volume - as_images).max() > 1e-2
    # A non-contiguous view gives the same as its contiguous copy.
    view = d[:, ::2, ::-1]
    np.testing.assert_array_equal(
        to_np(npf.cubic_bspline_prefilter(view, rank=2)),
        to_np(npf.cubic_bspline_prefilter(xp.ascontiguousarray(view), rank=2)),
    )
    with pytest.raises(ValueError):
        npf.cubic_bspline_prefilter(d)  # the rank of a 3-D array is ambiguous
    with pytest.raises(ValueError):
        npf.cubic_bspline_prefilter(xp.zeros((0, 4), dtype=np.float32), rank=1)
    with pytest.raises(TypeError):
        npf.cubic_bspline_prefilter(xp.zeros((4, 4), dtype=np.int32), rank=2)
    # Four or more axes: BDHW, the rank is read from the shape.
    stack = xp.asarray(rng.normal(size=(2, 1, 9, 10)).astype(np.float32))
    np.testing.assert_array_equal(
        to_np(npf.cubic_bspline_prefilter(stack)), to_np(npf.cubic_bspline_prefilter(stack, rank=2))
    )
