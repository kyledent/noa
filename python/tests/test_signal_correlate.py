# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Cross-correlation scores, maps and peaks against definitions and closed forms.

The references share no code with the library: spectra come from numpy.fft, the maps are compared
with the definition evaluated in double precision (and, for the conventional mode, with a loop
over lags in real space), and peaks are searched in maps whose maxima are known in closed form.

Sign convention asserted throughout: if ``rhs`` is ``lhs`` translated by ``+d``, the peak is at lag
``-d``, and peak coordinates are relative to the centre ``n // 2`` for both map layouts.
"""
import importlib
import math

import numpy as np
import pytest
from conftest import to_np

from noa_python import fft

cc = importlib.import_module("noa_python.signal.correlate")
ps = importlib.import_module("noa_python.signal.phase_shift")

MODES = ["conventional", "phase", "double_phase", "mutual"]
MAP_LAYOUTS = [("h2f", "f"), ("h2fc", "fc")]  # (map layout, layout of the resulting map)
COMPLEX_OF = {np.float32: np.complex64, np.float64: np.complex128}
EPSILON = 1e-13


def ranked_axes(ndim, rank):
    return tuple(range(ndim - rank, ndim))


def rfftn(img, rank, dtype):
    """Unnormalised half transform with numpy.fft, cast to the complex dtype of ``dtype``."""
    return np.fft.rfftn(img, axes=ranked_axes(img.ndim, rank)).astype(COMPLEX_OF[dtype])


def lag_multiplier(mode):
    return 2 if mode == "double_phase" else 1


def reference_map(lhs_rfft, rhs_rfft, shape, rank, mode, centered):
    """The definition, in double precision. Also returns the mean magnitude of the spectrum."""
    axes = ranked_axes(len(shape), rank)
    p = lhs_rfft.astype(np.complex128) * np.conj(rhs_rfft.astype(np.complex128))
    if mode == "conventional":
        s = p
    elif mode == "phase":
        s = p / (np.abs(p) + EPSILON)
    elif mode == "double_phase":
        s = p * p / (np.abs(p) + EPSILON)
    else:
        s = p / (np.sqrt(np.abs(p)) + EPSILON)
    out = np.fft.irfftn(s, s=[shape[a] for a in axes], axes=axes)
    if centered:  # the zero lag moves from index 0 to index n // 2
        out = np.roll(out, [shape[a] // 2 for a in axes], axis=axes)
    return out, np.abs(s).mean()


def find_peaks(layout, xmap, rank, **options):
    """One map through cross_correlation_peak, batches through cross_correlation_peaks."""
    if xmap.ndim == rank:
        return cc.cross_correlation_peak(layout, xmap, **options)
    return cc.cross_correlation_peaks(layout, xmap, rank=rank, **options)


# ---------------------------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------------------------
MAP_CASES = [
    ((8,), 1), ((9,), 1), ((3, 8), 1), ((2, 3, 7), 1),
    ((6, 8), 2), ((5, 7), 2), ((6, 7), 2), ((2, 5, 8), 2), ((1, 8), 2), ((2, 3, 5, 6), 2),
    ((4, 6, 8), 3), ((5, 7, 9), 3), ((2, 4, 5, 6), 3),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape,rank", MAP_CASES)
def test_map_equals_the_definition_in_double_precision(xp, rng, shape, rank, mode, dtype):
    lhs_rfft = rfftn(rng.normal(size=shape), rank, dtype)
    rhs_rfft = rfftn(rng.normal(size=shape), rank, dtype)
    for layout, _ in MAP_LAYOUTS:
        expected, scale = reference_map(lhs_rfft, rhs_rfft, shape, rank, mode, layout == "h2fc")
        got = cc.cross_correlation_map(
            layout, xp.asarray(lhs_rfft), xp.asarray(rhs_rfft), shape, mode=mode, rank=rank, ifft_norm="backward"
        )
        assert type(got) is xp.ndarray
        assert got.dtype == dtype
        assert got.shape == shape
        # A map value is a mean of spectrum values, so errors scale with their mean magnitude.
        # Double: rounding. Single: 1e-7 per product, and up to 4e-6 rad on the phase of the
        # half-size shift that centres odd-sized maps.
        atol = scale * (1e-11 if dtype is np.float64 else 1e-4)
        np.testing.assert_allclose(to_np(got), expected, atol=atol, rtol=0, err_msg=layout)


@pytest.mark.parametrize("shape", [(7,), (8,), (5, 6), (4, 7), (3, 4, 5), (4, 4, 6)])
def test_conventional_map_is_the_sum_over_lags_in_real_space(xp, rng, shape):
    """map[k] = sum_n lhs[n + k] rhs[n] / N with noa's default (FORWARD) transforms; lag k at index k (f)
    or k + n // 2 (fc)."""
    rank = len(shape)
    lhs = rng.normal(size=shape)
    rhs = rng.normal(size=shape)
    lhs_rfft = fft.r2c(xp.asarray(lhs), rank=rank)
    rhs_rfft = fft.r2c(xp.asarray(rhs), rank=rank)
    expected_f = np.empty(shape)
    expected_fc = np.empty(shape)
    for lag in np.ndindex(shape):
        value = (np.roll(lhs, [-k for k in lag], axis=tuple(range(rank))) * rhs).sum() / lhs.size
        expected_f[lag] = value
        expected_fc[tuple((k + n // 2) % n for k, n in zip(lag, shape))] = value
    got_f = cc.cross_correlation_map("h2f", lhs_rfft, rhs_rfft, shape, rank=rank)
    got_fc = cc.cross_correlation_map("h2fc", lhs_rfft, rhs_rfft, shape, rank=rank)
    np.testing.assert_allclose(to_np(got_f), expected_f, atol=1e-13)  # double precision, values of order 1
    np.testing.assert_allclose(to_np(got_fc), expected_fc, atol=1e-13)
    # The _nd names are the same call.
    named = getattr(cc, f"cross_correlation_map_{rank}d")("h2fc", lhs_rfft, rhs_rfft, shape)
    np.testing.assert_array_equal(to_np(named), to_np(got_fc))


@pytest.mark.parametrize("shape,rank", [((6, 8), 2), ((5, 7), 2), ((2, 4, 5, 6), 3), ((9,), 1)])
def test_zero_lag_of_the_auto_correlation_has_a_closed_form(xp, rng, shape, rank):
    """With unnormalised transforms: sum(x^2) (conventional and, by Parseval, double-phase), 1 (phase:
    every frequency contributes exp(0)), and the mean spectrum magnitude (mutual)."""
    img = rng.normal(size=shape)
    axes = ranked_axes(len(shape), rank)
    full = np.abs(np.fft.fftn(img, axes=axes))
    energy = (img * img).sum(axis=axes)
    expected = {
        "conventional": energy, "double_phase": energy,
        "phase": np.ones_like(energy), "mutual": full.mean(axis=axes),
    }
    spectrum = xp.asarray(rfftn(img, rank, np.float64))
    centre = tuple(shape[a] // 2 for a in axes)
    for mode in MODES:
        got_f = cc.cross_correlation_map("h2f", spectrum, spectrum, shape, mode=mode, rank=rank, ifft_norm="backward")
        got_fc = cc.cross_correlation_map("h2fc", spectrum, spectrum, shape, mode=mode, rank=rank, ifft_norm="backward")
        # 1e-13 on |p| of order N is 1e-14 relative; the rest is rounding.
        np.testing.assert_allclose(to_np(got_f)[(...,) + (0,) * rank], expected[mode], rtol=1e-10, err_msg=mode)
        np.testing.assert_allclose(to_np(got_fc)[(...,) + centre], expected[mode], rtol=1e-10, err_msg=mode)


def test_map_inputs_broadcast_over_the_batches(xp, rng):
    shape = (3, 6, 8)
    lhs_rfft = rfftn(rng.normal(size=shape), 2, np.float64)
    rhs_rfft = rfftn(rng.normal(size=(1, 6, 8)), 2, np.float64)
    got = cc.cross_correlation_map_2d("h2fc", xp.asarray(lhs_rfft), xp.asarray(rhs_rfft), shape, mode="mutual")
    assert got.shape == shape
    for b in range(3):
        one = cc.cross_correlation_map_2d(
            "h2fc", xp.asarray(lhs_rfft[b]), xp.asarray(rhs_rfft[0]), shape[1:], mode="mutual"
        )
        np.testing.assert_allclose(to_np(got)[b], to_np(one), atol=1e-13)


# ---------------------------------------------------------------------------------------------
# Maps and peaks together: integer shifts
# ---------------------------------------------------------------------------------------------
INTEGER_CASES = [
    ((8,), 1, [3]), ((9,), 1, [-4]), ((3, 8), 1, [[1], [4], [-3]]),
    ((6, 8), 2, [2, -3]), ((5, 7), 2, [-1, 3]), ((6, 7), 2, [3, 1]), ((1, 8), 2, [0, 3]),
    ((2, 5, 8), 2, [[1, 2], [-2, -4]]), ((2, 3, 5, 6), 2, None),
    ((4, 6, 8), 3, [1, -2, 3]), ((5, 7, 9), 3, [-2, 3, 4]), ((2, 4, 5, 6), 3, [[1, 0, -1], [2, 2, 3]]),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape,rank,shifts", INTEGER_CASES)
def test_integer_shift_gives_a_peak_at_exactly_minus_the_shift(xp, rng, shape, rank, shifts, mode, dtype):
    """rhs = lhs rolled by +d: the peak is at lag -d (-2d in double-phase mode), modulo the size."""
    batch, ranked = shape[: len(shape) - rank], shape[len(shape) - rank:]
    if shifts is None:
        shifts = rng.integers(-5, 6, batch + (rank,))
    shifts = np.asarray(shifts)
    lhs = rng.normal(size=shape)
    rhs = np.empty(shape)
    for b in np.ndindex(batch):
        rhs[b] = np.roll(lhs[b], tuple(int(v) for v in shifts[b]), axis=tuple(range(rank)))
    centre = np.asarray([n // 2 for n in ranked])
    expected = (centre - lag_multiplier(mode) * shifts) % np.asarray(ranked)

    lhs_rfft = xp.asarray(rfftn(lhs, rank, dtype))
    rhs_rfft = xp.asarray(rfftn(rhs, rank, dtype))
    for layout, map_layout in MAP_LAYOUTS:
        xmap = cc.cross_correlation_map(layout, lhs_rfft, rhs_rfft, shape, mode=mode, rank=rank, ifft_norm="backward")
        coordinates, values = find_peaks(map_layout, xmap, rank, registration_radius=0)
        assert type(coordinates) is xp.ndarray
        assert coordinates.dtype == np.float64
        assert coordinates.shape == batch + (rank,)
        assert values.dtype == dtype
        assert values.shape == batch
        np.testing.assert_array_equal(to_np(coordinates), expected, err_msg=layout)
        # Without registration the value is the map's maximum, averaged over the axes: (v + v + v) / 3
        # in double precision may be one unit in the last place away from v.
        highest = to_np(xmap).max(axis=ranked_axes(len(shape), rank))
        np.testing.assert_allclose(to_np(values), highest, rtol=1e-15)


def test_control_the_opposite_sign_and_the_wrong_centre_fail(xp, rng):
    """The integer-shift check can fail: +d, the swapped arguments and other centres give other answers."""
    shape, d = (8, 10), np.asarray([2, -3])
    lhs = rng.normal(size=shape)
    rhs = np.roll(lhs, tuple(d), axis=(0, 1))  # rhs is lhs translated by +d
    lhs_rfft, rhs_rfft = xp.asarray(rfftn(lhs, 2, np.float64)), xp.asarray(rfftn(rhs, 2, np.float64))
    centre = np.asarray([4, 5])
    for layout, map_layout in MAP_LAYOUTS:
        xmap = cc.cross_correlation_map_2d(layout, lhs_rfft, rhs_rfft, shape, ifft_norm="backward")
        coordinate, _ = cc.cross_correlation_peak_2d(map_layout, xmap, registration_radius=0)
        coordinate = to_np(coordinate)
        np.testing.assert_array_equal(coordinate - centre, -d)  # the convention
        assert not np.array_equal(coordinate - centre, d)  # the opposite sign
        # Wrong centres: (n - 1) // 2 (even sizes), and index 0, which the f layout might suggest.
        assert not np.array_equal(coordinate - np.asarray([3, 4]), -d)
        assert not np.array_equal(coordinate, -d % np.asarray(shape))
        # The reference is the second argument: swapping the arguments flips the lag.
        swapped = cc.cross_correlation_map_2d(layout, rhs_rfft, lhs_rfft, shape, ifft_norm="backward")
        coordinate, _ = cc.cross_correlation_peak_2d(map_layout, swapped, registration_radius=0)
        np.testing.assert_array_equal(to_np(coordinate) - centre, d)
        # The raw index of the peak does depend on the layout; only the returned coordinate does not.
        index = np.unravel_index(np.argmax(to_np(xmap)), shape)
        if map_layout == "f":
            np.testing.assert_array_equal(index, -d % np.asarray(shape))
        else:
            np.testing.assert_array_equal(index, centre - d)


# ---------------------------------------------------------------------------------------------
# Maps and peaks together: sub-pixel shifts
# ---------------------------------------------------------------------------------------------
def axis_aligned_image(ranked, rng):
    """A sum of cosines of 1 to 3 cycles, each varying along one axis only."""
    grids = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in ranked], indexing="ij")
    out = np.zeros(ranked)
    for g, n in zip(grids, ranked):
        for k in (1, 2, 3):
            out += rng.uniform(0.5, 1.5) * np.cos(2 * np.pi * k * g / n + rng.uniform(0, 2 * np.pi))
    return out


SUBPIXEL_CASES = [
    ((48,), [3.3]), ((51,), [-5.27]), ((48, 54), [2.37, -4.61]), ((53, 50), [-0.3, 5.7]),
    ((48, 50, 51), [1.2, -2.6, 3.45]),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["conventional", "double_phase", "mutual"])
@pytest.mark.parametrize("ranked,shift", SUBPIXEL_CASES)
def test_subpixel_shift_of_a_band_limited_image_is_recovered(xp, rng, ranked, shift, mode, dtype):
    """Phase correlation is left out: it gives unit weight to the empty frequencies of such an image."""
    rank = len(ranked)
    shifts = np.asarray([shift, [-0.6 * s for s in shift]])  # two batches
    shape = (2,) + ranked
    img = axis_aligned_image(ranked, rng)
    lhs_rfft = xp.asarray(np.stack([rfftn(img, rank, dtype)] * 2))
    rhs_rfft = ps.phase_shift("h", lhs_rfft, shape, xp.asarray(shifts))  # rhs = lhs translated by +shift
    centre = np.asarray([n // 2 for n in ranked], dtype=np.float64)
    for layout, map_layout in MAP_LAYOUTS:
        xmap = cc.cross_correlation_map(layout, lhs_rfft, rhs_rfft, shape, mode=mode, rank=rank, ifft_norm="backward")
        coordinates, values = cc.cross_correlation_peaks(map_layout, xmap, rank=rank)
        recovered = -(to_np(coordinates) - centre) / lag_multiplier(mode)
        # Along an axis the map is a sum of cos(w (x - p)) with positive weights and w <= 2 pi 3 / 48.
        # The 3-point parabola through such a peak sits at tan(w d) / (2 tan(w / 2)) for a true offset
        # d in [-0.5, 0.5], which is within 0.016 w^2 = 0.0025 of d.
        np.testing.assert_allclose(recovered, shifts, atol=5e-3, rtol=0, err_msg=layout)
        assert np.abs(recovered - np.rint(recovered)).max() > 0.2  # the answer is not an integer
        # The fitted height is at least the highest sample.
        assert np.all(to_np(values) >= to_np(xmap).max(axis=ranked_axes(len(shape), rank)))
        # Without registration only the integer part is found.
        integer, _ = cc.cross_correlation_peaks(map_layout, xmap, rank=rank, registration_radius=0)
        np.testing.assert_array_equal(to_np(integer), np.rint(to_np(coordinates)))


# ---------------------------------------------------------------------------------------------
# Peaks of maps with known maxima
# ---------------------------------------------------------------------------------------------
def quadratic_map(ranked, vertex, curvature, top=10.0):
    """top - sum_d curvature_d (i_d - vertex_d)^2: an exact parabola along every axis."""
    grids = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in ranked], indexing="ij")
    out = np.full(ranked, top)
    for g, v, a in zip(grids, vertex, curvature):
        out -= a * (g - v) ** 2
    return out


def quadratic_peak_value(vertex, curvature, top=10.0):
    """The average over the axes of the vertex heights of the lines through the highest sample."""
    miss = [a * (np.rint(v) - v) ** 2 for v, a in zip(vertex, curvature)]
    return np.mean([top - (sum(miss) - m) for m in miss])


def as_layout(centered_map, rank, map_layout):
    """A centred map in the layout asked for, with numpy."""
    if map_layout == "fc":
        return centered_map
    return np.fft.ifftshift(centered_map, axes=ranked_axes(centered_map.ndim, rank))


QUADRATIC_CASES = [
    # The first of each rank has its highest sample at the centre: index 0 of the f layout, where the
    # registration window spans two quadrants.
    ((16,), [8.3], [0.5]), ((15,), [3.6], [0.5]),
    ((12, 15), [6.2, 6.6], [0.5, 0.8]), ((12, 15), [4.25, 9.4], [0.5, 0.8]), ((11, 12), [8.7, 1.4], [1.1, 0.3]),
    ((9, 10, 12), [4.4, 5.3, 5.7], [0.5, 0.8, 1.1]), ((9, 10, 12), [2.6, 7.2, 3.3], [0.5, 0.8, 1.1]),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("map_layout", ["f", "fc"])
@pytest.mark.parametrize("ranked,vertex,curvature", QUADRATIC_CASES)
def test_parabola_registration_is_exact_on_a_quadratic_map(xp, ranked, vertex, curvature, map_layout, dtype):
    rank = len(ranked)
    xmap = xp.asarray(as_layout(quadratic_map(ranked, vertex, curvature), rank, map_layout).astype(dtype))
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap)
    assert type(coordinate) is xp.ndarray
    assert coordinate.shape == (rank,) and coordinate.dtype == np.float64
    assert value.shape == () and value.dtype == dtype
    # The fit is exact; in single precision the second difference of values near 10 carries ~1e-6.
    atol = 1e-12 if dtype is np.float64 else 1e-4
    np.testing.assert_allclose(to_np(coordinate), vertex, atol=atol, rtol=0)
    np.testing.assert_allclose(float(to_np(value)), quadratic_peak_value(vertex, curvature), atol=atol * 10, rtol=0)
    named, _ = getattr(cc, f"cross_correlation_peak_{rank}d")(map_layout, xmap)
    np.testing.assert_array_equal(to_np(named), to_np(coordinate))
    # Registration along some axes only.
    radii = [1] + [0] * (rank - 1)
    mixed, _ = cc.cross_correlation_peak(map_layout, xmap, registration_radius=radii)
    np.testing.assert_allclose(to_np(mixed)[0], vertex[0], atol=atol, rtol=0)
    np.testing.assert_array_equal(to_np(mixed)[1:], np.rint(vertex[1:]))


@pytest.mark.parametrize("map_layout", ["f", "fc"])
def test_peaks_of_a_batch_are_the_peaks_of_each_map(xp, rng, map_layout):
    ranked, batch = (12, 15), (3, 2)
    vertices = rng.uniform(2.0, 9.0, batch + (2,))
    vertices += np.where(np.abs(vertices - np.rint(vertices)) > 0.45, 0.2, 0.0)  # away from the half-way ties
    maps = np.empty(batch + ranked)
    for b in np.ndindex(batch):
        maps[b] = quadratic_map(ranked, vertices[b], [0.5, 0.8])
    maps = xp.asarray(as_layout(maps, 2, map_layout))
    coordinates, values = cc.cross_correlation_peaks_2d(map_layout, maps)
    assert coordinates.shape == batch + (2,) and values.shape == batch
    np.testing.assert_allclose(to_np(coordinates), vertices, atol=1e-12, rtol=0)
    for b in np.ndindex(batch):
        coordinate, value = cc.cross_correlation_peak_2d(map_layout, maps[b])
        np.testing.assert_array_equal(to_np(coordinate), to_np(coordinates)[b])
        assert float(to_np(value)) == float(to_np(values)[b])
        np.testing.assert_allclose(float(to_np(value)), quadratic_peak_value(vertices[b], [0.5, 0.8]), atol=1e-11)


# Exact parabolas whose windows of radius 4 stay inside the map along every axis.
WIDE_QUADRATIC_CASES = [
    ((33,), [16.3], [0.5]), ((32,), [11.6], [0.7]),
    ((16, 18), [8.3, 7.6], [0.5, 0.8]), ((16, 18), [6.2, 11.4], [0.5, 0.8]),
    ((12, 13, 14), [6.3, 5.6, 7.2], [0.5, 0.8, 1.1]),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("map_layout", ["f", "fc"])
@pytest.mark.parametrize("radius", [2, 3, 4])
@pytest.mark.parametrize("ranked,vertex,curvature", WIDE_QUADRATIC_CASES)
def test_radii_above_one_recover_the_vertex_of_a_parabola(xp, ranked, vertex, curvature, radius, map_layout, dtype):
    """The least-squares parabola through 2 * radius + 1 samples of an exact parabola is that parabola."""
    rank = len(ranked)
    xmap = xp.asarray(as_layout(quadratic_map(ranked, vertex, curvature), rank, map_layout).astype(dtype))
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=radius)
    assert coordinate.shape == (rank,) and coordinate.dtype == np.float64
    assert value.shape == () and value.dtype == dtype
    # Double: a 5 to 9 point fit solved in closed form, rounding only. Single: the samples, near 10,
    # carry 5e-7 each, which moves the vertex of a parabola of curvature 0.5 to 1.1 by about 1e-6.
    atol = 1e-9 if dtype is np.float64 else 1e-4
    np.testing.assert_allclose(to_np(coordinate), vertex, atol=atol, rtol=0)
    np.testing.assert_allclose(float(to_np(value)), quadratic_peak_value(vertex, curvature), atol=atol * 10, rtol=0)
    # Control: the check can fail. Without registration the integer peak is returned, 0.2 to 0.4 away.
    integer, _ = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0)
    np.testing.assert_array_equal(to_np(integer), np.rint(vertex))
    assert np.abs(to_np(integer) - np.asarray(vertex)).min() > 0.15
    # One radius per axis: the last axis is left at its integer position.
    if rank > 1:
        mixed, _ = cc.cross_correlation_peak(map_layout, xmap, registration_radius=[radius] * (rank - 1) + [0])
        np.testing.assert_allclose(to_np(mixed)[:-1], vertex[:-1], atol=atol, rtol=0)
        assert float(to_np(mixed)[-1]) == np.rint(vertex[-1])


def test_noa_parabolic_registration_with_radius_2(xp):
    """"signal::cross_correlation_peak, parabolic registration with radius 2": within 1e-6, as noa asks."""
    y0, x0 = 16.3, 15.6
    y, x = np.meshgrid(np.arange(32, dtype=np.float64), np.arange(32, dtype=np.float64), indexing="ij")
    xmap = xp.asarray(100 - (y - y0) * (y - y0) - (x - x0) * (x - x0))
    coordinate, _ = cc.cross_correlation_peak_2d("fc", xmap, registration_radius=[2, 2])
    assert abs(float(to_np(coordinate)[0]) - y0) < 1e-6
    assert abs(float(to_np(coordinate)[1]) - x0) < 1e-6
    # Control: the integer peak (16, 16), which is what an unused fit returns, fails this check.
    integer, _ = cc.cross_correlation_peak_2d("fc", xmap, registration_radius=[0, 0])
    np.testing.assert_array_equal(to_np(integer), [16.0, 16.0])


@pytest.mark.parametrize("map_layout", ["f", "fc"])
def test_radii_above_one_keep_the_integer_peak_of_a_flat_window(xp, map_layout):
    """The vertex is not used when the fitted curvature is below 1e-6 in magnitude."""
    ranked, vertex = (12, 15), [6.2, 6.6]
    flat = quadratic_map(ranked, vertex, [1e-7, 2e-7], top=0.0)
    for radius in (2, 3, 4):
        coordinate, value = cc.cross_correlation_peak(
            map_layout, xp.asarray(as_layout(flat, 2, map_layout)), registration_radius=radius
        )
        np.testing.assert_array_equal(to_np(coordinate), [6.0, 7.0])
        np.testing.assert_allclose(float(to_np(value)), flat.max(), rtol=1e-15)  # (v + v) / 2
    # A constant map: the curvature is zero, and the coordinate is the integer peak, not 0 / 0.
    constant = xp.asarray(np.full(ranked, 3.0))
    for radius in (1, 2, 4):
        coordinate, value = cc.cross_correlation_peak(map_layout, constant, registration_radius=radius, maximum_lag=0)
        np.testing.assert_array_equal(to_np(coordinate), [6.0, 7.0])
        assert float(to_np(value)) == 3.0
    # Control: the same peak with curvatures above the threshold is registered.
    curved = quadratic_map(ranked, vertex, [1e-3, 2e-3], top=0.0)
    coordinate, _ = cc.cross_correlation_peak(
        map_layout, xp.asarray(as_layout(curved, 2, map_layout)), registration_radius=2
    )
    np.testing.assert_allclose(to_np(coordinate), vertex, atol=1e-9, rtol=0)


@pytest.mark.parametrize("map_layout", ["f", "fc"])
def test_larger_radii_locate_a_noisy_peak_better_than_radius_one(xp, rng, map_layout):
    """Independent noise of standard deviation s on a parabola of curvature a, whose vertex is d away
    from the highest sample. To first order the fitted vertex has the variance
    ``s^2 / (4 a^2) * (1 / S + 4 d^2 / Q)``, with ``S = sum i^2`` and ``Q = sum (i^2 - mean(i^2))^2``
    over the window ``i = -r..r``: the slope term and the curvature term of a least-squares parabola."""
    n, batches, vertex, a, sigma = 33, 512, 16.3, 0.05, 0.002
    d = 0.3
    clean = 10.0 - a * (np.arange(n, dtype=np.float64) - vertex) ** 2
    maps = clean + sigma * rng.normal(size=(batches, n))
    xmaps = xp.asarray(as_layout(maps, 1, map_layout))
    rms = {}
    for radius in (0, 1, 2, 3, 4):
        coordinates, _ = cc.cross_correlation_peaks_1d(map_layout, xmaps, registration_radius=radius)
        assert coordinates.shape == (batches, 1)
        rms[radius] = float(np.sqrt(np.mean((to_np(coordinates)[:, 0] - vertex) ** 2)))
    # Adjacent samples differ by 0.02 near the vertex, ten times the noise: the integer peak is always 16.
    np.testing.assert_allclose(rms[0], d, atol=1e-12)
    # Predicted: 0.0204, 0.0071, 0.0040 and 0.0027 pixels. 512 maps give each to about 3 %, and the
    # first-order formula is good to a few per cent at this noise level: 20 % covers both.
    for radius in (1, 2, 3, 4):
        lags = np.arange(-radius, radius + 1, dtype=np.float64) ** 2
        s_term, q_term = lags.sum(), ((lags - lags.mean()) ** 2).sum()
        predicted = sigma / (2 * a) * math.sqrt(1 / s_term + 4 * d * d / q_term)
        np.testing.assert_allclose(rms[radius], predicted, rtol=0.2, err_msg=str(radius))
    assert rms[4] < rms[3] < rms[2] < rms[1]
    assert rms[2] < 0.6 * rms[1] and rms[3] < 0.4 * rms[1]
    # Control: on the clean parabola every radius is exact, so the errors above are the noise.
    clean_map = xp.asarray(as_layout(clean, 1, map_layout))
    for radius in (1, 2, 3, 4):
        coordinate, _ = cc.cross_correlation_peak_1d(map_layout, clean_map, registration_radius=radius)
        np.testing.assert_allclose(to_np(coordinate), [vertex], atol=1e-9, rtol=0)


def lag_map(rng, ranked=(16, 18)):
    """Low positive background and four spikes at known lags from the centre (8, 9)."""
    out = 0.1 + 0.01 * rng.uniform(size=ranked)
    spikes = {"a": ((6, -7), 5.0), "d": ((3, 3), 4.5), "b": ((3, 0), 4.0), "c": ((1, 1), 3.0)}
    for (dy, dx), value in spikes.values():
        out[8 + dy, 9 + dx] = value
    return out, spikes


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("map_layout", ["f", "fc"])
def test_maximum_lag_restricts_the_search_to_an_ellipse(xp, rng, map_layout, dtype):
    centred, spikes = lag_map(rng)
    xmap = xp.asarray(as_layout(centred, 2, map_layout).astype(dtype))
    centre = np.asarray([8, 9])
    cases = [
        (-1.0, "a"),  # no restriction: the global maximum
        ([-1.0, -1.0], "a"),
        ([8, -1], "d"),  # an ignored axis still gets a radius of n // 2: (6/8)^2 + (7/9)^2 > 1 drops "a"
        (40, "d"),  # limited to n // 2 along each axis: the same ellipse
        (3, "b"),  # "d" is in the 7 x 7 box but outside the ellipse; "b" is on its edge, which is included
        ([3, 3], "b"),
        (2.2, "b"),  # ceil
        (2, "c"),
    ]
    for lag, name in cases:
        coordinate, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0, maximum_lag=lag)
        (dy, dx), expected = spikes[name]
        np.testing.assert_array_equal(to_np(coordinate) - centre, [dy, dx], err_msg=str(lag))
        assert float(to_np(value)) == expected
    # Radii (1, 2): (1/1)^2 + (1/2)^2 > 1, so every spike is outside and the background wins.
    _, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0, maximum_lag=[1.0, 1.5])
    assert 0.1 <= float(to_np(value)) < 0.12
    # Zero along every axis: the zero lag, without a search.
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0, maximum_lag=0)
    np.testing.assert_array_equal(to_np(coordinate), centre)
    assert float(to_np(value)) == float(centred.astype(dtype)[8, 9])
    # Zero along one axis only: a search along the other one.
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0, maximum_lag=[3, 0])
    np.testing.assert_array_equal(to_np(coordinate) - centre, [3, 0])


@pytest.mark.parametrize("map_layout", ["f", "fc"])
def test_zero_maximum_lag_registers_around_the_zero_lag(xp, map_layout):
    ranked, vertex = (12, 15), [6.2, 6.6]
    centred = quadratic_map(ranked, vertex, [0.5, 0.8])
    centred[1, 2] = 100.0  # higher, and ignored
    xmap = xp.asarray(as_layout(centred, 2, map_layout))
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap, maximum_lag=0)
    # The line along x through the centre (6, 7) is 10 - 0.5 * 0.2^2 - 0.8 (x - 6.6)^2, and likewise along y.
    np.testing.assert_allclose(to_np(coordinate), vertex, atol=1e-12, rtol=0)
    np.testing.assert_allclose(float(to_np(value)), quadratic_peak_value(vertex, [0.5, 0.8]), atol=1e-11)
    everywhere, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0)
    np.testing.assert_array_equal(to_np(everywhere), [1.0, 2.0])
    assert float(to_np(value)) == 100.0


@pytest.mark.parametrize("map_layout", ["f", "fc"])
def test_values_outside_the_ellipse_count_as_zero_as_in_noa(xp, rng, map_layout):
    """With only negative values inside the ellipse, a masked position of its bounding box is returned."""
    centred = -1.0 - rng.uniform(size=(16, 18))
    xmap = xp.asarray(as_layout(centred, 2, map_layout))
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0, maximum_lag=2)
    lag = to_np(coordinate) - np.asarray([8, 9])
    assert float(to_np(value)) == 0.0
    assert np.abs(lag).max() <= 2 and (lag ** 2).sum() > 4
    # A lag of 1: the box is the ellipse's bounding box, whose corners are outside.
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0, maximum_lag=1)
    assert float(to_np(value)) == 0.0
    np.testing.assert_array_equal(np.abs(to_np(coordinate) - np.asarray([8, 9])), [1, 1])


@pytest.mark.parametrize("map_layout", ["f", "fc"])
@pytest.mark.parametrize("ranked,where", [((8, 9), (0, 4)), ((8, 9), (7, 4)), ((8, 9), (3, 0)), ((8, 9), (3, 8))])
def test_a_delta_at_the_lowest_or_highest_lag_keeps_its_integer_position(xp, map_layout, ranked, where):
    """The window does not wrap around the lowest and highest lags: no fit along that axis."""
    centred = np.zeros(ranked)
    centred[where] = 1.0
    # A second, lower spike where a window that wrapped around would read it.
    edge_axis = 0 if where[0] in (0, ranked[0] - 1) else 1
    opposite = list(where)
    opposite[edge_axis] = ranked[edge_axis] - 1 - where[edge_axis]
    centred[tuple(opposite)] = 0.5
    xmap = xp.asarray(as_layout(centred, 2, map_layout))
    # Radius 1. Edge axis: the integer peak and the map value, 1. Other axis: the parabola through
    # (0, 1, 0), whose vertex is at the peak with a height of 1.
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap)
    np.testing.assert_array_equal(to_np(coordinate), where)
    assert float(to_np(value)) == 1.0
    # Radius 2. Other axis: the least-squares parabola through (0, 0, 1, 0, 0) is
    # 17/35 - u^2 / 7 about the peak (normal equations: 5 c + 10 a = 1, 10 c + 34 a = 0).
    coordinates, values = cc.cross_correlation_peaks(map_layout, xp.stack([xmap, xmap]), rank=2, registration_radius=2)
    np.testing.assert_allclose(to_np(coordinates), [where, where], atol=1e-12, rtol=0)
    np.testing.assert_allclose(to_np(values), [(1 + 17 / 35) / 2] * 2, atol=1e-12, rtol=0)
    # Control: with the peak away from the edge the same radius gives 17/35 along both axes.
    inside = np.zeros(ranked)
    inside[3, 4] = 1.0
    _, value = cc.cross_correlation_peak(map_layout, xp.asarray(as_layout(inside, 2, map_layout)), registration_radius=2)
    np.testing.assert_allclose(float(to_np(value)), 17 / 35, atol=1e-12, rtol=0)
    # No registration, and registration along the other axis only, are unchanged.
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=0)
    np.testing.assert_array_equal(to_np(coordinate), where)
    assert float(to_np(value)) == 1.0
    radii = [1, 1]
    radii[edge_axis] = 0
    coordinate, _ = cc.cross_correlation_peak(map_layout, xmap, registration_radius=radii)
    np.testing.assert_array_equal(to_np(coordinate), where)


def edge_expectation(ranked, vertex, curvature, radii, top=10.0):
    """Closed form for a quadratic map: per axis, the vertex and its height if the window of that axis
    is inside the map, else the integer peak and the map value there. Also says which axes are outside."""
    peak = [int(min(max(np.rint(v), 0), n - 1)) for v, n in zip(vertex, ranked)]
    miss = [a * (p - v) ** 2 for p, v, a in zip(peak, vertex, curvature)]
    sample = top - sum(miss)  # the map value at the integer peak
    coordinate, heights, outside = [], [], []
    for p, v, m, n, r in zip(peak, vertex, miss, ranked, radii):
        is_outside = r > 0 and (p - r < 0 or p + r > n - 1)
        fitted = r > 0 and not is_outside
        coordinate.append(v if fitted else float(p))
        heights.append(sample + m if fitted else sample)
        outside.append(is_outside)
    return np.asarray(coordinate), float(np.mean(heights)), outside


# (ranked, vertex, curvature, smallest radius at which a window leaves the map). Index 0 is the lowest
# lag and index n - 1 the highest, for odd and even sizes; in the f layout these two are adjacent in memory.
EDGE_CASES = [
    ((16,), [0.3], [0.5], 1), ((15,), [13.8], [0.5], 1), ((16,), [2.4], [0.5], 3),
    ((12, 15), [0.3, 6.6], [0.5, 0.8], 1), ((12, 15), [10.8, 6.6], [0.5, 0.8], 1),
    ((12, 15), [5.7, 0.2], [0.5, 0.8], 1), ((12, 15), [6.2, 13.6], [0.5, 0.8], 1),
    ((12, 15), [0.3, 13.6], [0.5, 0.8], 1), ((12, 15), [1.3, 6.6], [0.5, 0.8], 2),
    ((12, 15), [10.2, 13.3], [0.5, 0.8], 2),
    ((9, 10, 12), [0.4, 5.3, 5.7], [0.5, 0.8, 1.1], 1), ((9, 10, 12), [7.7, 5.3, 5.7], [0.5, 0.8, 1.1], 1),
    ((9, 10, 12), [4.4, 0.3, 5.7], [0.5, 0.8, 1.1], 1), ((9, 10, 12), [4.4, 5.3, 10.6], [0.5, 0.8, 1.1], 1),
    ((9, 10, 12), [0.4, 8.8, 5.7], [0.5, 0.8, 1.1], 1), ((9, 10, 12), [4.4, 5.3, 1.3], [0.5, 0.8, 1.1], 2),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("map_layout", ["f", "fc"])
@pytest.mark.parametrize("radius", [1, 2, 4])
@pytest.mark.parametrize("ranked,vertex,curvature,first_radius", EDGE_CASES)
def test_a_window_leaving_the_map_keeps_the_integer_peak_along_that_axis(
    xp, ranked, vertex, curvature, first_radius, radius, map_layout, dtype
):
    """Per axis: the other axes of the same peak are still registered."""
    rank = len(ranked)
    radii = [radius] * rank
    expected, expected_value, outside = edge_expectation(ranked, vertex, curvature, radii)
    assert any(outside) == (radius >= first_radius)  # the case is what its label says
    xmap = xp.asarray(as_layout(quadratic_map(ranked, vertex, curvature), rank, map_layout).astype(dtype))
    coordinate, value = cc.cross_correlation_peak(map_layout, xmap, registration_radius=radius)
    assert coordinate.dtype == np.float64 and value.dtype == dtype
    atol = 1e-9 if dtype is np.float64 else 1e-4  # as for the parabolas above
    got = to_np(coordinate)
    np.testing.assert_allclose(got, expected, atol=atol, rtol=0)
    np.testing.assert_allclose(float(to_np(value)), expected_value, atol=atol * 10, rtol=0)
    for axis, is_outside in enumerate(outside):
        if is_outside:
            assert got[axis] == np.rint(got[axis])  # exactly the integer peak
            assert abs(got[axis] - vertex[axis]) > 0.15  # control: not the vertex
        else:
            assert abs(got[axis] - np.rint(got[axis])) > 0.15  # registered
    # A radius per axis: no registration along the axes that leave the map is the same coordinate.
    mixed = [0 if is_outside else radius for is_outside in outside]
    coordinate, _ = cc.cross_correlation_peak(map_layout, xmap, registration_radius=mixed)
    np.testing.assert_array_equal(to_np(coordinate), got)


@pytest.mark.parametrize("map_layout", ["f", "fc"])
@pytest.mark.parametrize("radius", [1, 2])
@pytest.mark.parametrize("ranked,curvature,vertices", [
    ((12, 15), [0.5, 0.8], [[0.3, 6.6], [6.2, 6.6], [5.7, 13.6], [10.8, 0.2], [4.25, 9.4]]),
    ((9, 10, 12), [0.5, 0.8, 1.1], [[4.4, 5.3, 5.7], [0.4, 5.3, 5.7], [4.4, 8.8, 5.7], [4.4, 5.3, 10.6]]),
])
def test_edge_peaks_in_a_batch_do_not_affect_the_other_maps(xp, ranked, curvature, vertices, radius, map_layout):
    """Some maps of the batch have their peak at an edge and others do not: each is treated on its own."""
    rank = len(ranked)
    maps = np.stack([quadratic_map(ranked, v, curvature) for v in vertices])
    xmaps = xp.asarray(as_layout(maps, rank, map_layout))
    coordinates, values = cc.cross_correlation_peaks(map_layout, xmaps, rank=rank, registration_radius=radius)
    assert coordinates.shape == (len(vertices), rank) and values.shape == (len(vertices),)
    n_outside = []
    for b, vertex in enumerate(vertices):
        expected, expected_value, outside = edge_expectation(ranked, vertex, curvature, [radius] * rank)
        n_outside.append(sum(outside))
        np.testing.assert_allclose(to_np(coordinates)[b], expected, atol=1e-9, rtol=0)
        np.testing.assert_allclose(float(to_np(values)[b]), expected_value, atol=1e-8, rtol=0)
        coordinate, value = cc.cross_correlation_peak(map_layout, xmaps[b], registration_radius=radius)
        np.testing.assert_array_equal(to_np(coordinate), to_np(coordinates)[b])
        assert float(to_np(value)) == float(to_np(values)[b])
    assert 0 in n_outside and max(n_outside) >= 1  # both kinds are in the batch


# ---------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------
def reference_score(x, y, center, normalize):
    """The definition, in double precision, on one pair of arrays."""
    x = x.astype(np.complex128 if np.iscomplexobj(x) else np.float64).ravel()
    y = y.astype(x.dtype).ravel()
    if center:
        x = x - x.mean()
        y = y - y.mean()
    score = np.sum(x * np.conj(y))
    if normalize:
        score = score / math.sqrt(np.sum(np.abs(x) ** 2) * np.sum(np.abs(y) ** 2))
    return score


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scores_have_closed_forms_on_a_ramp(xp, dtype):
    n = 20
    x = np.arange(1, n + 1, dtype=dtype).reshape(4, 5)
    sum_sqd = n * (n + 1) * (2 * n + 1) // 6  # 2870
    total = n * (n + 1) // 2  # 210
    xd = xp.asarray(x)
    score = cc.cross_correlation_score(xd, xd)
    assert type(score) is xp.ndarray and score.shape == () and score.dtype == dtype
    assert float(to_np(score)) == sum_sqd  # integers: exact in both precisions
    assert float(to_np(cc.cross_correlation_score(xd, xd, center=True))) == sum_sqd - total * total / n  # 665
    # An image with itself scores 1 where noa normalises: s / sqrt(s * s), exact up to the square root.
    np.testing.assert_allclose(float(to_np(cc.cross_correlation_score(xd, xd, normalize=True))), 1.0, rtol=1e-15)
    np.testing.assert_allclose(
        float(to_np(cc.cross_correlation_score(xd, xd, center=True, normalize=True))), 1.0, rtol=1e-15
    )
    # y = 2 x + 3: perfectly correlated once centred, not before; y = -x: anti-correlated.
    yd = xp.asarray(2 * x + 3)
    sum_xy = 2 * sum_sqd + 3 * total
    sum_yy = 4 * sum_sqd + 12 * total + 9 * n
    assert float(to_np(cc.cross_correlation_score(xd, yd))) == sum_xy
    ncc = float(to_np(cc.cross_correlation_score(xd, yd, normalize=True)))
    np.testing.assert_allclose(ncc, sum_xy / math.sqrt(sum_sqd * sum_yy), rtol=1e-6 if dtype is np.float32 else 1e-15)
    assert ncc < 0.999
    zncc = float(to_np(cc.cross_correlation_score(xd, yd, center=True, normalize=True)))
    np.testing.assert_allclose(zncc, 1.0, rtol=1e-6 if dtype is np.float32 else 1e-14)
    zncc = float(to_np(cc.cross_correlation_score(xd, -xd, center=True, normalize=True)))
    np.testing.assert_allclose(zncc, -1.0, rtol=1e-6 if dtype is np.float32 else 1e-14)


@pytest.mark.parametrize("center,normalize", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("shape,rank", [((3, 7), 1), ((2, 5, 6), 2), ((2, 3, 4, 5, 6), 3), ((2, 3, 4, 5, 6), 4)])
def test_scores_match_the_definition(xp, rng, shape, rank, dtype, center, normalize):
    def random(offset):
        a = rng.normal(size=shape) + offset
        if np.dtype(dtype).kind == "c":
            a = a + 1j * (rng.normal(size=shape) - offset)
        return a.astype(dtype)

    lhs, rhs = random(2.0), random(-1.0)
    batch = shape[: len(shape) - rank]
    got = cc.cross_correlation_scores(xp.asarray(lhs), xp.asarray(rhs), rank=rank, center=center, normalize=normalize)
    assert type(got) is xp.ndarray
    assert got.dtype == dtype
    assert got.shape == batch
    single = np.dtype(dtype) in (np.dtype(np.float32), np.dtype(np.complex64))
    # Single precision: each product is rounded to 6e-8 before the double-precision sum, and centring
    # subtracts sums that are several times larger than the result. Double: rounding.
    rtol, atol = (2e-5, 2e-5) if single else (1e-11, 1e-11)
    for b in np.ndindex(batch):
        expected = reference_score(lhs[b], rhs[b], center, normalize)
        np.testing.assert_allclose(to_np(got)[b], expected, rtol=rtol, atol=atol)
        one = cc.cross_correlation_score(xp.asarray(lhs[b]), xp.asarray(rhs[b]), center=center, normalize=normalize)
        np.testing.assert_allclose(to_np(one), to_np(got)[b], rtol=1e-6 if single else 1e-11, atol=atol)
    # An array with itself: the sum of |x|^2 (real, also for complex input), or 1 when normalised.
    own = to_np(cc.cross_correlation_scores(xp.asarray(lhs), xp.asarray(lhs), rank=rank, center=center, normalize=normalize))
    if normalize:
        np.testing.assert_allclose(own, np.ones(batch), atol=1e-6 if single else 1e-14)
    else:
        assert np.abs(own.imag).max() <= 1e-4 * np.abs(own.real).max()
        assert (own.real > 0).all()


def test_scores_with_a_denominator_that_is_not_positive_are_zero(xp, rng):
    x = xp.asarray(rng.normal(size=(3, 4, 5)))
    zeros = xp.zeros((3, 4, 5))
    constant = xp.full((3, 4, 5), 2.5)
    assert float(to_np(cc.cross_correlation_score(x, zeros, normalize=True))) == 0.0
    assert float(to_np(cc.cross_correlation_score(zeros, zeros, normalize=True))) == 0.0
    # A constant has no variance once centred. 2.5 and 60 elements are exact in binary.
    assert float(to_np(cc.cross_correlation_score(x, constant, center=True, normalize=True))) == 0.0
    np.testing.assert_array_equal(
        to_np(cc.cross_correlation_scores(constant, constant, rank=2, center=True, normalize=True)), np.zeros(3)
    )
    # Not centred, a constant with itself is perfectly correlated.
    np.testing.assert_allclose(to_np(cc.cross_correlation_scores(constant, constant, rank=2, normalize=True)), 1.0)


def test_single_precision_scores_are_summed_in_double_precision(xp):
    """2^24 + 1 is not a float32: a single-precision running sum of ones would stop at 2^24."""
    n = 2 ** 24 + 8
    ones = xp.ones((n,), dtype=np.float32)
    # The sum is exact in double precision and rounded once, to the nearest even float32, at the end.
    assert float(to_np(cc.cross_correlation_score(ones, ones))) == float(np.float32(n))
    half = xp.full((n,), 0.5, dtype=np.float32)
    np.testing.assert_allclose(float(to_np(cc.cross_correlation_score(ones, half, normalize=True))), 1.0, rtol=1e-7)


# ---------------------------------------------------------------------------------------------
# noa's own tests (tests/noa/signal/TestSignalCorrelate.cpp), without their random shapes
# ---------------------------------------------------------------------------------------------
def smooth_box(ranked, center, radius, smoothness):
    """A box with raised-cosine edges, separable along the axes."""
    out = np.ones(ranked)
    for axis, (n, c) in enumerate(zip(ranked, center)):
        d = np.abs(np.arange(n, dtype=np.float64) - c)
        taper = np.where(
            d <= radius, 1.0,
            np.where(d >= radius + smoothness, 0.0, 0.5 * (1 + np.cos(np.pi * (d - radius) / smoothness))),
        )
        out = out * taper.reshape((-1,) + (1,) * (len(ranked) - 1 - axis))
    return out


def smooth_disc(ranked, center, radius, smoothness):
    grids = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in ranked], indexing="ij")
    d = np.sqrt(sum((g - c) ** 2 for g, c in zip(grids, center)))
    return np.where(
        d <= radius, 1.0,
        np.where(d >= radius + smoothness, 0.0, 0.5 * (1 + np.cos(np.pi * (d - radius) / smoothness))),
    )


BOX_CASES = [
    ((160, 171), 25.0, [[17.3, -22.6], [-8.45, 3.7]]),
    ((84, 88, 91), 20.0, [[6.3, -8.6, 4.45], [-3.7, 9.2, -5.55]]),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ranked,radius,shifts", BOX_CASES)
def test_noa_map_and_peak_of_shifted_smooth_boxes(xp, ranked, radius, shifts, mode, dtype):
    """"signal::cross_correlation_map/peak" and its batched form: shifts within 5e-2, as noa asks."""
    rank = len(ranked)
    shifts = np.asarray(shifts)
    shape = (len(shifts),) + ranked
    centre = np.asarray([n // 2 for n in ranked], dtype=np.float64)
    lhs = np.stack([smooth_box(ranked, centre, radius, 7.0)] * len(shifts)).astype(dtype)
    rhs = np.stack([smooth_box(ranked, centre + s, radius, 7.0) for s in shifts]).astype(dtype)
    lhs_rfft = fft.r2c(xp.asarray(lhs), rank=rank)  # noa's default normalisation on both sides
    rhs_rfft = fft.r2c(xp.asarray(rhs), rank=rank)
    multiplier = lag_multiplier(mode)

    computed = {}
    for layout, map_layout in MAP_LAYOUTS:
        xmap = cc.cross_correlation_map(layout, lhs_rfft, rhs_rfft, shape, mode=mode, rank=rank)
        coordinates, values = cc.cross_correlation_peaks(map_layout, xmap, rank=rank)
        computed[layout] = -(to_np(coordinates) - centre) / multiplier
        np.testing.assert_allclose(computed[layout], shifts, atol=5e-2, rtol=0, err_msg=layout)
        assert np.all(to_np(xmap).max(axis=ranked_axes(len(shape), rank)) <= to_np(values))
        # A maximum lag of twice the expected one finds the same peak.
        for b, shift in enumerate(shifts):
            coordinate, _ = cc.cross_correlation_peak(map_layout, xmap[b], maximum_lag=list(np.abs(shift) * 2 * multiplier))
            limited = -(to_np(coordinate) - centre) / multiplier
            np.testing.assert_allclose(limited, computed[layout][b], atol=1e-6, rtol=0)
    np.testing.assert_allclose(computed["h2f"], computed["h2fc"], atol=1e-4, rtol=0)


def test_noa_autocorrelate(xp, rng):
    shape = (20, 22, 25)
    lhs = xp.asarray(rng.uniform(-50, 50, shape).astype(np.float32))
    lhs_rfft = fft.rfft3(lhs)
    xmap = cc.cross_correlation_map_3d("h2f", lhs_rfft, lhs_rfft.copy(), shape)
    assert xmap.dtype == np.float32
    shift, _ = cc.cross_correlation_peak_3d("f", xmap)
    np.testing.assert_allclose(to_np(shift), [10.0, 11.0, 12.0], atol=5e-2, rtol=0)
    # No search: the zero lag is taken.
    shift2, _ = cc.cross_correlation_peak_3d("f", xmap, maximum_lag=0)
    np.testing.assert_array_equal(to_np(shift2), to_np(shift))


def test_noa_cross_correlation_score(xp, rng):
    shape = (37, 41, 44)

    def mean_std(a):
        return (a - a.mean()) / a.std()

    def l2(a):
        return a / np.sqrt((a * a).sum())

    lhs = mean_std(rng.normal(size=shape)) + 2
    rhs = mean_std(rng.normal(size=shape)) + 2

    def score(a, b, **options):
        return float(to_np(cc.cross_correlation_score(xp.asarray(a), xp.asarray(b), **options)))

    np.testing.assert_allclose(score(lhs, rhs), np.dot(lhs.ravel(), rhs.ravel()), atol=1e-5, rtol=0)
    zcc = score(mean_std(lhs), mean_std(rhs))
    np.testing.assert_allclose(score(lhs, rhs, center=True), zcc, atol=1e-5, rtol=0)
    ncc = score(l2(lhs), l2(rhs))
    np.testing.assert_allclose(score(lhs, rhs, normalize=True), ncc, atol=1e-5, rtol=0)
    zncc = score(l2(mean_std(lhs)), l2(mean_std(rhs)))
    np.testing.assert_allclose(score(lhs, rhs, center=True, normalize=True), zncc, atol=1e-5, rtol=0)
    assert abs(zncc) < 0.05 and ncc > 0.7  # the offset of 2 dominates the uncentred score


def test_noa_peak_without_registration(xp):
    shape = (64, 64)

    def prepared(center):
        a = smooth_disc(shape, center, 6.0, 4.0)
        a = (a - a.mean()) / a.std()
        return xp.asarray(a / np.sqrt((a * a).sum()))

    lhs_rfft = fft.rfft2(prepared([32.0, 32.0]), norm="backward")
    rhs_rfft = fft.rfft2(prepared([35.0, 34.0]), norm="backward")
    xmap = cc.cross_correlation_map_2d("h2fc", lhs_rfft, rhs_rfft, shape, ifft_norm="backward")
    coordinate, value = cc.cross_correlation_peak_2d("fc", xmap, registration_radius=[0, 0])
    host = to_np(xmap)
    index = np.unravel_index(np.argmax(host), shape)
    np.testing.assert_allclose(float(to_np(value)), host[index], rtol=1e-15)
    np.testing.assert_array_equal(to_np(coordinate), index)
    # And what that peak is: rhs is lhs moved by (+3, +2), and the inputs were prepared for the ZNCC.
    np.testing.assert_array_equal(to_np(coordinate), [32 - 3, 32 - 2])
    np.testing.assert_allclose(float(to_np(value)), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------------------------
def test_errors(xp, rng):
    shape = (2, 6, 8)
    spectrum = xp.asarray(rfftn(rng.normal(size=shape), 2, np.float32))
    xmap = xp.asarray(rng.normal(size=shape))
    for layout in ("h", "h2hc", "f2fc", "hc2f", "f"):
        with pytest.raises(ValueError, match="h2f or h2fc"):
            cc.cross_correlation_map(layout, spectrum, spectrum, shape, rank=2)
    with pytest.raises(TypeError, match="complex"):
        cc.cross_correlation_map("h2f", spectrum.real, spectrum.real, shape, rank=2)
    with pytest.raises(TypeError, match="same dtype"):
        cc.cross_correlation_map("h2f", spectrum, spectrum.astype(np.complex128), shape, rank=2)
    with pytest.raises(ValueError, match="expected to have"):
        cc.cross_correlation_map("h2f", spectrum[0], spectrum, shape, rank=2)
    with pytest.raises(ValueError, match="broadcast"):
        cc.cross_correlation_map("h2f", spectrum[:, :, :4], spectrum[:, :, :4], shape, rank=2)
    with pytest.raises(ValueError, match="ambiguous"):
        cc.cross_correlation_map("h2f", spectrum, spectrum, shape)
    with pytest.raises(ValueError):
        cc.cross_correlation_map("h2f", spectrum, spectrum, shape, rank=2, mode="sharp")

    for layout in ("h", "hc", "h2f", "f2fc", "fc2f"):
        with pytest.raises(ValueError, match="f or fc"):
            cc.cross_correlation_peaks(layout, xmap, rank=2)
    with pytest.raises(TypeError, match="float32 or float64"):
        cc.cross_correlation_peaks("fc", spectrum, rank=2)
    with pytest.raises(ValueError, match="ambiguous"):
        cc.cross_correlation_peaks("fc", xmap)
    with pytest.raises(ValueError, match="batch axis"):
        cc.cross_correlation_peaks("fc", xmap, rank=3)
    for radius in (5, -1, [1, 7]):
        with pytest.raises(ValueError, match="registration radius"):
            cc.cross_correlation_peaks("fc", xmap, rank=2, registration_radius=radius)
    with pytest.raises(ValueError, match="integer"):
        cc.cross_correlation_peaks("fc", xmap, rank=2, registration_radius=1.5)
    with pytest.raises(ValueError, match="registration_radius should have 2"):
        cc.cross_correlation_peaks("fc", xmap, rank=2, registration_radius=[1, 1, 1])
    with pytest.raises(ValueError, match="maximum_lag should have 2"):
        cc.cross_correlation_peaks("fc", xmap, rank=2, maximum_lag=[1.0])
    with pytest.raises(ValueError, match="expects"):
        cc.cross_correlation_peaks_3d("fc", xmap)
    with pytest.raises(ValueError, match="expects"):
        cc.cross_correlation_peak_2d("fc", xmap)
    with pytest.raises(ValueError, match="1, 2 or 3 axes"):
        cc.cross_correlation_peak("fc", xmap[None, None])

    with pytest.raises(ValueError, match="same shape"):
        cc.cross_correlation_score(xmap, xmap[:1])
    with pytest.raises(TypeError, match="same dtype"):
        cc.cross_correlation_score(xmap, xmap.astype(np.float32))
    with pytest.raises(TypeError):
        cc.cross_correlation_score(xmap.astype(np.int32), xmap.astype(np.int32))
    for rank in (0, 3):
        with pytest.raises(ValueError, match="batch axis"):
            cc.cross_correlation_scores(xmap, xmap, rank=rank)
    if xp is not np:
        with pytest.raises(TypeError, match="mixed"):
            cc.cross_correlation_score(xmap, to_np(xmap))
