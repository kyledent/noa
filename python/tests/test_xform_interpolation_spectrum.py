# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Interpolation.hpp (the Fourier-space paths).
"""interpolate_spectrum against loop-based references written here.

Two references, neither sharing code with the library:

- ``hermitian_reference``: the mathematical definition. The spectrum of a real array is known at
  every integer frequency within the bounds (through Hermitian symmetry) and is zero outside;
  the value at a coordinate is the weighted sum over the interpolation window. Away from the
  edges of the spectrum every layout must give this.
- ``noa_reference``: the same sum, sample by sample as the C++ reads them, including what happens
  at the edges (the mate of ``-n / 2`` is out of bounds; nearest always flips where ``kx < 0``;
  linear on a half layout flips the coordinate, the others each sample). It documents the
  behaviour of noa that the port reproduces, and it is the reference at the edges.

The interpolation kernels are written from their textbook formulas, as functions of the
distance to the sample.
"""
import itertools

import numpy as np
import pytest
from conftest import to_np

from noa_python.fft.frequency import frequency_bounds
from noa_python.xform import interpolation_spectrum as nis
from noa_python.xform.interpolation import Interp

LAYOUTS = ["h", "hc", "f", "fc"]
SHAPES = [(8,), (9,), (6, 7), (7, 6), (8, 8), (4, 5, 6), (5, 6, 5)]
#: Methods that return a sample exactly when the coordinate is exactly on it.
EXACT = ["NEAREST", "LINEAR", "CUBIC", "LANCZOS4", "LANCZOS6", "LANCZOS8"]
LOOPED = ["NEAREST", "LINEAR", "CUBIC", "CUBIC_BSPLINE"]
WINDOW = {"LINEAR": 2, "CUBIC": 4, "CUBIC_BSPLINE": 4}


# -- references -----------------------------------------------------------------------------------
def hermitian_spectrum(rng, shape):
    """Full, non-centred spectrum of a real random array, of order 1."""
    image = rng.uniform(-1, 1, shape)
    return np.fft.fftn(image) / np.sqrt(image.size)


def stored(full, layout):
    """The full non-centred spectrum ``full`` stored in another layout, with NumPy only."""
    axes = tuple(range(full.ndim))
    if layout == "f":
        return full.copy()
    if layout == "fc":
        return np.fft.fftshift(full, axes=axes)
    half = full[..., : full.shape[-1] // 2 + 1].copy()
    if layout == "h" or full.ndim == 1:
        return half
    return np.fft.fftshift(half, axes=axes[:-1])


def read(full, k, half, flip):
    """One sample at the integer frequency ``k``, as the C++ reads it."""
    shape = full.shape
    conjugate = False
    if flip and k[-1] < 0:
        k = tuple(-ki for ki in k)
        conjugate = True
    lowest = [-(n // 2) for n in shape]
    highest = [(n - 1) // 2 for n in shape]
    if half:
        lowest[-1], highest[-1] = 0, shape[-1] // 2
    if any(ki < lo or ki > hi for ki, lo, hi in zip(k, lowest, highest)):
        return 0.0
    value = full[tuple(ki % n for ki, n in zip(k, shape))]
    return np.conj(value) if conjugate else value


def kernel(kind, d):
    d = abs(d)
    if kind == "LINEAR":
        return max(0.0, 1.0 - d)
    if kind == "CUBIC":  # Keys' cubic convolution, a = -0.5 (Catmull-Rom)
        if d <= 1:
            return 1.5 * d**3 - 2.5 * d**2 + 1
        return -0.5 * d**3 + 2.5 * d**2 - 4 * d + 2 if d < 2 else 0.0
    if kind == "CUBIC_BSPLINE":
        if d <= 1:
            return (4 - 6 * d**2 + 3 * d**3) / 6
        return (2 - d) ** 3 / 6 if d < 2 else 0.0
    raise AssertionError(kind)


def round_half_away(c):
    return int(np.sign(c) * np.floor(abs(c) + 0.5))


def noa_reference(full, coordinate, kind, half, per_index=False):
    coordinate = np.asarray(coordinate, dtype=np.float64)
    if kind == "NEAREST":
        return read(full, tuple(round_half_away(c) for c in coordinate), half, flip=True)
    size = WINDOW[kind]
    start = -((size - 1) // 2)
    flip_each_sample = half and (per_index or size > 2)
    conjugate = False
    if half and not flip_each_sample and coordinate[-1] < 0:
        coordinate, conjugate = -coordinate, True
    base = np.floor(coordinate).astype(int)
    fraction = coordinate - base
    total = 0.0
    for offsets in itertools.product(range(start, start + size), repeat=len(coordinate)):
        weight = np.prod([kernel(kind, t - o) for t, o in zip(fraction, offsets)])
        total = total + weight * read(full, tuple(int(b) + o for b, o in zip(base, offsets)), half, flip_each_sample)
    return np.conj(total) if conjugate else total


def hermitian_reference(full, coordinate, kind):
    """The definition: every frequency within the bounds is known, nothing is flipped."""
    if kind == "NEAREST":
        return read(full, tuple(round_half_away(c) for c in coordinate), half=False, flip=False)
    return noa_reference(full, coordinate, kind, half=False)


def interior_coordinates(rng, shape, count, margin):
    """Coordinates whose window stays ``margin`` samples away from the edges on every axis."""
    limits = np.array([(n - 1) // 2 - margin for n in shape], dtype=np.float64)
    return rng.uniform(-limits, limits, (count, len(shape)))


# -- integer frequencies ----------------------------------------------------------------------------
@pytest.mark.parametrize("interp", EXACT)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_integer_frequencies_are_read_exactly(xp, rng, layout, interp):
    half = layout in ("h", "hc")
    for shape in SHAPES:
        full = hermitian_spectrum(rng, shape)
        # Every integer frequency of the spectrum, and two rings outside it.
        ranges = [range(-(n // 2) - 2, n // 2 + 3) for n in shape]
        ks = np.array(list(itertools.product(*ranges)))
        flip = half or interp == "NEAREST"
        expected = np.array([read(full, tuple(int(v) for v in k), half, flip) for k in ks], dtype=np.complex128)
        got = nis.interpolate_spectrum(
            layout, xp.asarray(stored(full, layout)), xp.asarray(ks.astype(np.float64)), shape, interp
        )
        assert type(got) is xp.ndarray and got.dtype == np.complex128 and got.shape == (len(ks),)
        np.testing.assert_array_equal(to_np(got), expected)
        # The reference is not trivially zero, and the frequencies outside are.
        inside = np.all((ks >= [-(n // 2) for n in shape]) & (ks <= [(n - 1) // 2 for n in shape]), axis=1)
        assert np.count_nonzero(expected[inside]) > 0.6 * inside.sum()
        assert not np.any(to_np(got)[np.any(abs(ks) > [n // 2 for n in shape], axis=1)])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_integer_frequencies_away_from_the_edges_are_the_spectrum(xp, rng, layout):
    # No reference of ours here: the samples of numpy.fft themselves, at frequencies where no
    # edge rule applies (|k| < n / 2 on every axis). Negative kx in a half layout must come
    # back as the value numpy stores there, i.e. the conjugate of the stored mate.
    for shape in SHAPES:
        full = hermitian_spectrum(rng, shape)
        ranges = [range(-((n - 1) // 2), (n - 1) // 2 + 1) for n in shape]
        ks = np.array(list(itertools.product(*ranges)))
        expected = full[tuple(ks[:, a] % shape[a] for a in range(len(shape)))]
        for interp in EXACT:
            got = nis.interpolate_spectrum(
                layout, xp.asarray(stored(full, layout)), xp.asarray(ks.astype(np.float64)), shape, interp
            )
            # numpy's own two halves agree to rounding only, hence not an exact comparison.
            np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-13)


def test_hermitian_mate_is_conjugated_and_the_check_can_fail(xp, rng):
    shape = (9, 10)
    full = hermitian_spectrum(rng, shape)
    half = xp.asarray(stored(full, "hc"))
    k = np.array([[2.0, -3.0], [-1.0, -4.0], [3.0, -1.0]])
    for interp in EXACT:
        got = to_np(nis.interpolate_spectrum("hc", half, xp.asarray(k), shape, interp))
        mate = to_np(nis.interpolate_spectrum("hc", half, xp.asarray(-k), shape, interp))
        np.testing.assert_array_equal(got, np.conj(mate))
        np.testing.assert_allclose(got, full[k[:, 0].astype(int) % 9, k[:, 1].astype(int) % 10], rtol=0, atol=1e-13)
        # Control: without the conjugation the values would be wrong by twice their imaginary part.
        assert np.all(abs(got - mate) > 1e-3)
    # A real spectrum (a power spectrum) is read without conjugation: the mate is the same value.
    power = xp.asarray(abs(stored(full, "hc")) ** 2)
    np.testing.assert_array_equal(
        to_np(nis.interpolate_spectrum("hc", power, xp.asarray(k), shape)),
        to_np(nis.interpolate_spectrum("hc", power, xp.asarray(-k), shape)),
    )


# -- fractional frequencies -------------------------------------------------------------------------
@pytest.mark.parametrize("interp", LOOPED)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_interior_matches_the_definition(xp, rng, layout, interp):
    for shape in [(16,), (17,), (12, 13), (13, 12), (10, 11, 12)]:
        full = hermitian_spectrum(rng, shape)
        coordinates = interior_coordinates(rng, shape, 40, margin=2)
        expected = np.array([hermitian_reference(full, c, interp) for c in coordinates])
        got = nis.interpolate_spectrum(layout, xp.asarray(stored(full, layout)), xp.asarray(coordinates), shape, interp)
        # Double precision throughout: only the order of the sums differs.
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("interp", LOOPED)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_everywhere_matches_the_c_semantics(xp, rng, layout, interp):
    half = layout in ("h", "hc")
    for shape in [(8,), (9,), (8, 8), (7, 8), (8, 7), (6, 5, 6)]:
        full = hermitian_spectrum(rng, shape)
        # Coordinates over the whole spectrum and beyond its edges, where samples are dropped.
        limits = np.array([n / 2 + 2.5 for n in shape])
        coordinates = rng.uniform(-limits, limits, (150, len(shape)))
        expected = np.array([noa_reference(full, c, interp, half) for c in coordinates])
        got = nis.interpolate_spectrum(layout, xp.asarray(stored(full, layout)), xp.asarray(coordinates), shape, interp)
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("interp", ["LANCZOS4", "LANCZOS6", "LANCZOS8", "CUBIC_FAST", "LINEAR_FAST"])
def test_layouts_agree_in_the_interior(xp, rng, interp):
    # No loop reference for Lanczos: the four layouts of one spectrum must give one answer, and
    # the _FAST methods are the plain ones.
    for shape in [(21,), (20, 21), (21, 20), (18, 19, 20)]:
        full = hermitian_spectrum(rng, shape)
        coordinates = xp.asarray(interior_coordinates(rng, shape, 60, margin=4))
        results = [
            to_np(nis.interpolate_spectrum(layout, xp.asarray(stored(full, layout)), coordinates, shape, interp))
            for layout in LAYOUTS
        ]
        for other in results[1:]:
            np.testing.assert_allclose(other, results[0], rtol=0, atol=1e-12)
        assert abs(results[0]).max() > 0.1
        if interp.endswith("_FAST"):
            plain = nis.interpolate_spectrum("f", xp.asarray(full), coordinates, shape, interp[:-5])
            np.testing.assert_array_equal(results[2], to_np(plain))


def test_single_precision_follows_the_coordinates(xp, rng):
    for shape in [(16,), (12, 13), (10, 11, 12)]:
        full = hermitian_spectrum(rng, shape)
        coordinates = interior_coordinates(rng, shape, 40, margin=2).astype(np.float32)
        for layout in LAYOUTS:
            data = stored(full, layout).astype(np.complex64)
            for interp in LOOPED:
                got = nis.interpolate_spectrum(layout, xp.asarray(data), xp.asarray(coordinates), shape, interp)
                assert got.dtype == np.complex64
                # The reference uses the float32 coordinates, exactly: what is left is float32
                # rounding of the fraction (1e-6 of a sample) and of the weighted sum.
                expected = np.array([hermitian_reference(full, c, interp) for c in coordinates.astype(np.float64)])
                np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=5e-5)
    real = xp.asarray(rng.uniform(0, 1, (12, 7)).astype(np.float32))
    out = nis.interpolate_spectrum("h", real, xp.asarray(coordinates[:, :2] * 0.3), (12, 13))
    assert out.dtype == np.float32


# -- edges ------------------------------------------------------------------------------------------
def test_samples_out_of_bounds_count_as_zero(xp, rng):
    full = hermitian_spectrum(rng, (8,))
    # Full layout: bounds -4..3. Frequency +4 does not exist (it is not wrapped onto -4).
    got = to_np(nis.interpolate_spectrum("fc", xp.asarray(stored(full, "fc")), xp.asarray([[3.5], [-4.5], [9.0]]), (8,)))
    np.testing.assert_allclose(got, [0.5 * full[3], 0.5 * full[4], 0.0], rtol=0, atol=1e-15)
    # Half layout: bounds 0..4. -4.5 is flipped to 4.5 and conjugated.
    got = to_np(nis.interpolate_spectrum("h", xp.asarray(stored(full, "h")), xp.asarray([[4.5], [-4.5], [-0.25]]), (8,)))
    np.testing.assert_allclose(
        got, [0.5 * full[4], 0.5 * np.conj(full[4]), np.conj(0.75 * full[0] + 0.25 * full[1])], rtol=0, atol=1e-15
    )


def test_mate_of_the_lowest_frequency_of_an_even_axis_is_lost(xp, rng):
    # noa's documented limitation: (ky, kx) = (-4, -1) of an 8x8 half spectrum is the conjugate
    # of (+4, +1), which is out of bounds, so it reads zero; the same frequency of a full
    # layout is stored and is read.
    full = hermitian_spectrum(rng, (8, 8))
    k = xp.asarray([[-4.0, -1.0]])
    for interp in EXACT:
        assert to_np(nis.interpolate_spectrum("hc", xp.asarray(stored(full, "hc")), k, (8, 8), interp))[0] == 0
    for interp in EXACT[1:]:
        assert to_np(nis.interpolate_spectrum("fc", xp.asarray(stored(full, "fc")), k, (8, 8), interp))[0] == full[4, 7]
    # Nearest flips in full layouts too: there it loses the whole column kx = -4 as well.
    column = xp.asarray([[float(ky), -4.0] for ky in range(-3, 4)])
    assert not np.any(to_np(nis.interpolate_spectrum("fc", xp.asarray(stored(full, "fc")), column, (8, 8), "NEAREST")))
    assert np.all(to_np(nis.interpolate_spectrum("fc", xp.asarray(stored(full, "fc")), column, (8, 8), "LINEAR")) != 0)


def test_nearest_reads_a_non_hermitian_full_spectrum_through_its_mate(xp, rng):
    # Reproduced from the C++: nearest negates and conjugates where kx < 0 in every layout.
    data = rng.uniform(-1, 1, (7, 7)) + 1j * rng.uniform(-1, 1, (7, 7))  # "f" layout, not Hermitian
    k = np.array([[2.0, -3.0], [-1.0, -1.0], [2.0, 3.0]])
    got = to_np(nis.interpolate_spectrum("f", xp.asarray(data), xp.asarray(k), (7, 7), "NEAREST"))
    np.testing.assert_array_equal(got, [np.conj(data[-2, 3]), np.conj(data[1, 1]), data[2, 3]])
    linear = to_np(nis.interpolate_spectrum("f", xp.asarray(data), xp.asarray(k), (7, 7), "LINEAR"))
    np.testing.assert_array_equal(linear, [data[2, -3], data[-1, -1], data[2, 3]])


def test_linear_early_flip_and_per_index_flip(xp, rng):
    shape = (8, 8)
    full = hermitian_spectrum(rng, shape)
    half = xp.asarray(stored(full, "hc"))
    limits = np.array([6.0, 6.0])
    coordinates = rng.uniform(-limits, limits, (300, 2))
    coordinates[0] = (-3.6, -0.25)  # next to the lowest frequency of the even axis, kx < 0
    early = to_np(nis.interpolate_spectrum("hc", half, xp.asarray(coordinates), shape, "LINEAR"))
    each = to_np(
        nis.interpolate_spectrum("hc", half, xp.asarray(coordinates), shape, "LINEAR", always_flip_per_index=True)
    )
    np.testing.assert_allclose(
        early, [noa_reference(full, c, "LINEAR", True) for c in coordinates], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        each, [noa_reference(full, c, "LINEAR", True, per_index=True) for c in coordinates], rtol=0, atol=1e-12)
    # The early flip drops the sample (-4, 0); the per-sample flip keeps it.
    assert abs(early[0] - each[0]) > 1e-3
    # Away from the edges the two are the same.
    inside = np.all(abs(coordinates) < 2.5, axis=1)
    assert inside.sum() > 20
    np.testing.assert_allclose(early[inside], each[inside], rtol=0, atol=1e-12)
    # The option changes nothing for a wider window or for a full layout.
    for layout, interp in (("hc", "CUBIC"), ("fc", "LINEAR")):
        data = xp.asarray(stored(full, layout))
        np.testing.assert_array_equal(
            to_np(nis.interpolate_spectrum(layout, data, xp.asarray(coordinates), shape, interp)),
            to_np(nis.interpolate_spectrum(layout, data, xp.asarray(coordinates), shape, interp,
                                           always_flip_per_index=True)),
        )


# -- batches, the class, the window test ------------------------------------------------------------
def test_batches(xp, rng):
    shape = (9, 8)
    fulls = np.stack([hermitian_spectrum(rng, shape) for _ in range(6)]).reshape(2, 3, 9, 8)
    data = xp.asarray(np.stack([stored(f, "hc") for f in fulls.reshape(6, 9, 8)]).reshape(2, 3, 9, 5))
    coordinates = interior_coordinates(rng, shape, 11, margin=1)
    for interp in ("NEAREST", "LINEAR", "CUBIC"):
        got = nis.interpolate_spectrum("hc", data, xp.asarray(coordinates), shape, interp)
        assert got.shape == (2, 3, 11)
        for b in np.ndindex(2, 3):
            one = nis.interpolate_spectrum("hc", data[b], xp.asarray(coordinates), shape, interp)
            np.testing.assert_array_equal(to_np(got[b]), to_np(one))
        # One set of coordinates per batch element, broadcast over the first batch axis; the
        # logical shape may carry the batch axes.
        per_batch = np.stack([coordinates + 0.1 * i for i in range(3)])[None]  # (1, 3, 11, 2)
        got = nis.interpolate_spectrum("hc", data, xp.asarray(per_batch), (2, 3) + shape, interp, per_batch=True)
        assert got.shape == (2, 3, 11)
        for b in np.ndindex(2, 3):
            one = nis.interpolate_spectrum("hc", data[b], xp.asarray(per_batch[0, b[1]]), shape, interp)
            np.testing.assert_array_equal(to_np(got[b]), to_np(one))
        # A batch axis of size 1 in the spectrum is broadcast.
        got = nis.interpolate_spectrum("hc", data[:, :1], xp.asarray(per_batch), shape, interp, per_batch=True)
        assert got.shape == (2, 3, 11)
        np.testing.assert_array_equal(
            to_np(got[1, 2]), to_np(nis.interpolate_spectrum("hc", data[1, 0], xp.asarray(per_batch[0, 2]), shape, interp))
        )


def test_interpolator_class_and_errors(xp, rng):
    shape = (6, 7)
    full = hermitian_spectrum(rng, shape)
    coordinates = xp.asarray(interior_coordinates(rng, shape, 9, margin=0))
    interpolator = nis.InterpolatorSpectrum("h2fc", "cubic", shape)
    assert interpolator.shape == shape and interpolator.interp is Interp.CUBIC
    assert interpolator.bounds == frequency_bounds(shape, rfft=True) == ((-3, 0), (2, 3))
    assert interpolator.BORDER.name == "ZERO"
    data = xp.asarray(stored(full, "h"))
    np.testing.assert_array_equal(
        to_np(interpolator.get(data, coordinates)),
        to_np(nis.interpolate_spectrum("h", data, coordinates, shape, Interp.CUBIC)),
    )
    with pytest.raises(ValueError):
        interpolator.get(data, coordinates[:, :1])
    with pytest.raises(ValueError):  # a full array given as a half layout
        nis.interpolate_spectrum("h", xp.asarray(full), coordinates, shape)
    with pytest.raises(ValueError):
        nis.interpolate_spectrum("f", xp.asarray(full), xp.zeros((3, 4)), shape)


def window_inbound_by_definition(interp, bounds, frequency, is_flipped, is_rfft):
    """Every sample of the window, negated on its own where it has to be, against the bounds."""
    size = Interp.parse(interp).window_size()
    start, end = -((size - 1) // 2), size // 2
    lowest, highest = bounds
    n = frequency.shape[-1]
    answers = []
    for k in np.floor(frequency).astype(np.int64):
        ok = True
        for offsets in np.ndindex(*(size,) * n):
            tap = k + np.array(offsets) + start
            if is_rfft and not is_flipped and tap[-1] < 0:
                tap = -tap
            ok = ok and all(lowest[a] <= tap[a] < highest[a] for a in range(n))
        answers.append(ok)
    assert end - start + 1 == size
    return np.array(answers)


@pytest.mark.parametrize("interp", ["linear", "cubic", "lanczos6"])
@pytest.mark.parametrize("is_flipped,is_rfft", [(False, True), (True, True), (False, False)])
@pytest.mark.parametrize("shape", [(8, 8), (9, 12), (6, 7, 8)])
def test_window_inbound_test_is_the_definition(xp, rng, shape, is_flipped, is_rfft, interp):
    """The upper bound is exclusive in the source (a window ending on the highest frequency is
    refused), and so it is in the definition above."""
    bounds = frequency_bounds(shape, rfft=is_rfft)
    half = np.array(shape) / 2 + 3
    f = rng.uniform(-half, half, size=(600, len(shape)))
    if is_flipped:
        f[f[:, -1] < 0] *= -1
    got = to_np(nis.is_interpolation_spectrum_window_inbound(
        interp, bounds, xp.asarray(f), is_flipped=is_flipped, is_rfft=is_rfft))
    expected = window_inbound_by_definition(interp, bounds, f, is_flipped, is_rfft)
    np.testing.assert_array_equal(got, expected)
    assert not expected.all()
    assert expected.any() or interp == "lanczos6"


def test_window_inbound_examples(xp):
    bounds = frequency_bounds((8, 8), rfft=False)  # (-4, -4), (3, 3)
    f = xp.asarray([[0.5, 0.5], [2.2, 0.5], [1.9, 0.5], [-4.0, 0.5], [-4.5, 0.5], [3.2, -0.5], [3.2, 0.5]])
    got = to_np(nis.is_interpolation_spectrum_window_inbound("linear", bounds, f, is_rfft=False))
    # k + 1 >= 3 is "not inbound": the window ending on the highest frequency is refused (2.2).
    np.testing.assert_array_equal(got, [True, False, True, True, False, False, False])
    ints = xp.asarray([[0, 0], [-3, 0], [-4, 0], [1, 1], [0, 2]])
    np.testing.assert_array_equal(
        to_np(nis.is_interpolation_spectrum_window_inbound("cubic", bounds, ints, is_flipped=True)),
        [True, True, False, False, False],
    )
    # interpolate_spectrum does not rely on it: at (3.2, -0.5) the sample ky = 4 counts as zero.
    full = np.fft.fftn(np.random.default_rng(1).uniform(-1, 1, (8, 8)))
    value = to_np(nis.interpolate_spectrum("fc", xp.asarray(stored(full, "fc")), f[5:6], (8, 8)))[0]
    np.testing.assert_allclose(value, 0.8 * 0.5 * (full[3, -1] + full[3, 0]), rtol=1e-13)


def test_bounds_of_the_wrong_length_are_refused(xp, rng):
    x = xp.asarray(rng.normal(size=(8, 5)).astype(np.float32))
    frequency = xp.asarray(np.zeros((3, 2), dtype=np.float32))
    for bounds in [((0,), (4,)), ((-4, -4, 0), (3, 3, 4))]:
        with pytest.raises(ValueError, match="bounds"):
            nis.interpolate_spectrum("h", x, frequency, (8, 8), bounds=bounds)
