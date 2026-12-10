# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/FSC.hpp.
"""fsc_isotropic() and fsc_anisotropic() against the full spectrum, and known answers.

``noa_python.signal.fsc`` is deliberately not a reproduction of noa's header (which is outside
noa's build and has no test): it computes the correlation over the *full* spectrum from half
spectra. The checks are:

- ``reference`` over ``full_entries``: a loop, in double precision, over every element of the
  full complex transform (``numpy.fft.fftn`` of the real-space arrays) with its signed
  frequency. It knows nothing of half spectra, layouts or Friedel mates, and shares no code
  with the library. Its Nyquist cut-off is exact integer arithmetic.
- the same loop over the stored elements of a half spectrum (``half_entries``), with the
  Friedel multiplicities written here; without them it is the control showing that the
  comparison with the full spectrum can fail.
- closed-form answers: identical, opposite and phase-rotated inputs, single elements whose
  shell is known by hand, exact cone cases, independent noise within a bound from the shell
  populations, invariance to the scale of the inputs.

Tolerances. Double precision: 1e-10, far above the rounding of sums of a few thousand terms.
Single precision: the library converts its complex64 input to double, so it differs from the
double-precision reference by the rounding of the input (6e-8 relative per element) and of the
float32 result: 1e-5 leaves a wide margin.
"""
import importlib
import math

import numpy as np
import pytest
from conftest import to_np

fsc = importlib.import_module("noa_python.signal.fsc")

TOL = {np.dtype(np.complex64): 1e-5, np.dtype(np.complex128): 1e-10}
LAYOUTS = ("h", "hc")
# (logical shape, rank): cubes, rectangles, odd and even sizes, sizes with elements exactly at
# Nyquist off the axes (6, 10), batch axes, size-1 axes, ranks 1 to 3.
CASES = [
    ((8, 8, 8), 3), ((5, 7, 9), 3), ((6, 6, 6), 3), ((10, 10, 10), 3), ((4, 8, 16), 3),
    ((7, 5, 8), 3), ((6, 10, 9), 3), ((2, 7, 5, 8), 3), ((2, 3, 4, 4, 8), 3),
    ((1, 8, 8), 3), ((5, 1, 8), 3),
    ((8, 8), 2), ((9, 6), 2), ((7, 7), 2), ((3, 7, 8), 2), ((2, 2, 6, 10), 2),
    ((16,), 1), ((15,), 1), ((2, 9), 1), ((2, 3, 10), 1),
]
CONES3 = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.36, 0.48, 0.8], [-3.0, 0.0, 4.0], [0.0, 2.0, 0.0]]


# -- references -------------------------------------------------------------------------------------
def half_shape(shape):
    return tuple(shape[:-1]) + (shape[-1] // 2 + 1,)


def real_of(dtype):
    return np.float32 if np.dtype(dtype) == np.dtype(np.complex64) else np.float64


def signed(index, size):
    """Signed integer frequency of a non-centred index (numpy.fft.fftfreq times size)."""
    return index if 2 * index < size else index - size


def full_entries(a, b, rank):
    """Every element of the full transforms of the real arrays ``a`` and ``b`` (B.., spatial):
    (signed integer frequency, multiplicity 1, lhs values (B..), rhs values (B..))."""
    spatial = a.shape[a.ndim - rank:]
    axes = tuple(range(a.ndim - rank, a.ndim))
    fa, fb = np.fft.fftn(a, axes=axes), np.fft.fftn(b, axes=axes)
    for index in np.ndindex(*spatial):
        k = tuple(signed(i, n) for i, n in zip(index, spatial))
        yield k, 1.0, fa[(Ellipsis,) + index], fb[(Ellipsis,) + index]


def half_entries(ha, hb, spatial, layout, weighted=True):
    """Every stored element of two half spectra (B.., half spatial), with its Friedel
    multiplicity (``weighted=False``: 1, the control)."""
    width = spatial[-1]
    for index in np.ndindex(*half_shape(spatial)):
        k = [i - n // 2 if layout == "hc" else signed(i, n)
             for i, n in zip(index[:-1], spatial[:-1])]
        x = index[-1]
        doubled = weighted and x != 0 and 2 * x != width
        yield (tuple(k) + (x,), 2.0 if doubled else 1.0,
               ha[(Ellipsis,) + index], hb[(Ellipsis,) + index])


def reference(entries, spatial, batch, cones=None, aperture=None, invert=False):
    """The definition, one element at a time, in double precision.

    Returns the FSC (B.., [cones,] shells) and the smallest distance between the cosine of an
    element and the cosine of the aperture (how far the elements are from the cone surfaces).
    """
    rank = len(spatial)
    smallest = min(spatial)
    last = smallest // 2
    count = last + 1
    n_cones = 1 if cones is None else len(cones)
    sums = np.zeros(tuple(batch) + (n_cones, 3, count))
    volume = math.prod(n * n for n in spatial)
    margin = math.inf
    units = []
    if cones is not None:
        cos_aperture = math.cos(aperture)
        for cone in cones:
            cone = [0.0] * (3 - len(cone)) + [float(c) for c in cone]
            length = math.sqrt(sum(c * c for c in cone))
            units.append([c / length for c in cone])
    for k, multiplicity, le, ri in entries:
        # |f| ** 2 > 1 / 4, exactly: sum(k_i ** 2 / n_i ** 2) * prod(n_j ** 2) are integers.
        if 4 * sum(ki * ki * (volume // (n * n)) for ki, n in zip(k, spatial)) > volume:
            continue
        f = [ki / n for ki, n in zip(k, spatial)]
        norm = math.sqrt(sum(fi * fi for fi in f))
        radius = norm * smallest
        floor = math.floor(radius)
        low = min(floor, last)
        high = min(low + 1, last)
        t = radius - floor
        selected = [True] * n_cones
        if cones is not None and any(k):  # the zero frequency is in every cone
            f3 = [0.0] * (3 - rank) + f
            for c, unit in enumerate(units):
                cos = abs(sum(fi * ui for fi, ui in zip(f3, unit))) / norm
                margin = min(margin, abs(cos - cos_aperture))
                selected[c] = (cos >= cos_aperture) != invert
        triple = (multiplicity * (le * np.conj(ri)).real,
                  multiplicity * (le.real ** 2 + le.imag ** 2),
                  multiplicity * (ri.real ** 2 + ri.imag ** 2))
        for c in range(n_cones):
            if not selected[c]:
                continue
            for j, value in enumerate(triple):
                sums[..., c, j, low] += value * (1.0 - t)
                sums[..., c, j, high] += value * t
    numerator, power_l, power_r = sums[..., 0, :], sums[..., 1, :], sums[..., 2, :]
    valid = (power_l > 0) & (power_r > 0)
    out = np.where(valid, numerator / np.sqrt(np.where(valid, power_l * power_r, 1.0)), 0.0)
    return (out[..., 0, :] if cones is None else out), margin


def real_pair(rng, shape):
    """Two correlated real arrays, so that the shells are not all near zero."""
    a = rng.standard_normal(shape)
    return a, 0.7 * a + rng.standard_normal(shape)


def half_spectrum(real, rank, layout, dtype):
    """The half transform of a real array, in the ``h`` or ``hc`` layout."""
    axes = tuple(range(real.ndim - rank, real.ndim))
    out = np.fft.rfftn(real, axes=axes)
    if layout == "hc" and rank > 1:
        out = np.fft.fftshift(out, axes=axes[:-1])
    return np.ascontiguousarray(out.astype(dtype))


def noise(rng, shape, dtype, scale=1.0):
    """Complex noise of the shape of the half spectrum (not the transform of a real array)."""
    hs = half_shape(shape)
    return (scale * (rng.standard_normal(hs) + 1j * rng.standard_normal(hs))).astype(dtype)


def deltas(shape, entries, dtype=np.complex128):
    """A half spectrum of zeros, except for ``{index: value}``."""
    out = np.zeros(half_shape(shape), dtype=dtype)
    for index, value in entries.items():
        out[index] = value
    return out


def expected_shells(count, values):
    out = np.zeros(count)
    for k, v in values.items():
        out[k] = v
    return out


def split(shape, rank):
    return tuple(shape[:len(shape) - rank]), tuple(shape[len(shape) - rank:])


# -- n_shells ---------------------------------------------------------------------------------------
def test_n_shells():
    assert fsc.n_shells((8, 8, 8), rank=3) == 5
    assert fsc.n_shells((9, 9, 9), rank=3) == 5
    assert fsc.n_shells((4, 8, 16), rank=3) == 3
    assert fsc.n_shells((16, 8, 5), rank=3) == 3
    assert fsc.n_shells((3, 16, 8, 6), rank=3) == 4        # batch axes do not count
    assert fsc.n_shells((2, 3, 16, 8, 6)) == 4             # B..DHW convention
    assert fsc.n_shells((8, 6), rank=2) == 4
    assert fsc.n_shells((7, 8, 6), rank=2) == 4
    assert fsc.n_shells((2, 8, 6), rank=2) == 4            # a small batch axis does not count
    assert fsc.n_shells((16,)) == 9
    assert fsc.n_shells((5, 16), rank=1) == 9
    assert fsc.n_shells((3, 5, 16), rank=1) == 9
    # The minimum is over the spatial axes of the rank: a spatial axis of size 1 gives 1 shell.
    assert fsc.n_shells((1, 8, 6), rank=3) == 1
    with pytest.raises(ValueError):
        fsc.n_shells((8, 8, 8))  # DHW or BHW? the rank is required
    with pytest.raises(ValueError):
        fsc.n_shells((8, 8), rank=3)


# -- against the full spectrum ------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape,rank", CASES)
def test_isotropic_matches_the_full_spectrum(xp, rng, shape, rank, layout, dtype):
    a, b = real_pair(rng, shape)
    batch, spatial = split(shape, rank)
    ref, _ = reference(full_entries(a, b, rank), spatial, batch)
    lhs = xp.asarray(half_spectrum(a, rank, layout, dtype))
    rhs = xp.asarray(half_spectrum(b, rank, layout, dtype))
    out = fsc.fsc_isotropic(layout, lhs, rhs, shape, rank=rank)
    assert type(out) is type(xp.zeros(1))
    assert out.dtype == np.dtype(real_of(dtype))
    assert out.shape == batch + (min(spatial) // 2 + 1,)
    assert out.shape == ref.shape
    np.testing.assert_allclose(to_np(out), ref, rtol=0, atol=TOL[np.dtype(dtype)])
    assert np.abs(ref).max() > 0.2  # the reference is not trivially zero


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape,rank,cones", [
    ((8, 8, 8), 3, CONES3), ((5, 7, 9), 3, CONES3), ((6, 10, 9), 3, CONES3),
    ((6, 6, 6), 3, CONES3), ((2, 4, 8, 16), 3, CONES3), ((2, 3, 5, 4, 8), 3, CONES3),
    ((9, 6), 2, CONES3), ((2, 8, 8), 2, CONES3),
    ((9, 6), 2, [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [-3.0, 4.0]]),
    ((12,), 1, [[0.0, 0.0, -2.0], [0.0, 1.0, 1.0], [1.0, 0.0, 0.0]]),
])
def test_anisotropic_matches_the_full_spectrum(xp, rng, shape, rank, cones, layout, dtype):
    a, b = real_pair(rng, shape)
    batch, spatial = split(shape, rank)
    aperture = 0.7
    ref, margin = reference(full_entries(a, b, rank), spatial, batch, cones, aperture)
    assert margin > 1e-9  # no element sits on the surface of a cone: the comparison is clean
    lhs = xp.asarray(half_spectrum(a, rank, layout, dtype))
    rhs = xp.asarray(half_spectrum(b, rank, layout, dtype))
    out = fsc.fsc_anisotropic(layout, lhs, rhs, shape, xp.asarray(np.asarray(cones)), aperture,
                              rank=rank)
    assert type(out) is type(xp.zeros(1))
    assert out.dtype == np.dtype(real_of(dtype))
    assert out.shape == batch + (len(cones), min(spatial) // 2 + 1)
    assert out.shape == ref.shape
    np.testing.assert_allclose(to_np(out), ref, rtol=0, atol=TOL[np.dtype(dtype)])
    # The rows differ: the cones select different elements.
    assert np.abs(ref[..., 0, :] - ref[..., 1, :]).max() > 1e-3
    # Directions given as nested Python lists are accepted too.
    listed = fsc.fsc_anisotropic(layout, lhs, rhs, shape, cones, aperture, rank=rank)
    # Sums on a GPU are not ordered the same from one call to the next: equal to a few float64 steps.
    np.testing.assert_allclose(to_np(listed), to_np(out), rtol=0, atol=1e-14)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape,rank", [((8, 8, 8), 3), ((5, 6, 7), 3), ((2, 7, 8), 2), ((3, 11), 1)])
def test_matches_the_weighted_loop_over_stored_elements(xp, rng, shape, rank, layout):
    """Half spectra that are not transforms of real arrays: every stored element counts with
    its multiplicity, whatever it holds."""
    lhs, rhs = noise(rng, shape, np.complex128), noise(rng, shape, np.complex128)
    rhs = rhs + 0.7 * lhs
    batch, spatial = split(shape, rank)
    ref, _ = reference(half_entries(lhs, rhs, spatial, layout), spatial, batch)
    out = fsc.fsc_isotropic(layout, xp.asarray(lhs), xp.asarray(rhs), shape, rank=rank)
    np.testing.assert_allclose(to_np(out), ref, rtol=0, atol=1e-10)
    if rank == 3:
        ref, margin = reference(half_entries(lhs, rhs, spatial, layout), spatial, batch, CONES3, 0.5)
        assert margin > 1e-9
        out = fsc.fsc_anisotropic(layout, xp.asarray(lhs), xp.asarray(rhs), shape, CONES3, 0.5,
                                  rank=rank)
        np.testing.assert_allclose(to_np(out), ref, rtol=0, atol=1e-10)


# -- controls: the comparisons above can fail -----------------------------------------------------------
@pytest.mark.parametrize("shape,rank", [((8, 8, 8), 3), ((5, 7, 9), 3), ((9, 6), 2)])
def test_control_unweighted_half_spectrum_is_not_the_full_spectrum(xp, rng, shape, rank):
    """Counting every stored element once (what noa's header does) is not the FSC of the full
    spectrum; the library agrees with the full spectrum and not with the unweighted sum."""
    a, b = real_pair(rng, shape)
    batch, spatial = split(shape, rank)
    ha, hb = (half_spectrum(v, rank, "h", np.complex128) for v in (a, b))
    full, _ = reference(full_entries(a, b, rank), spatial, batch)
    weighted, _ = reference(half_entries(ha, hb, spatial, "h"), spatial, batch)
    unweighted, _ = reference(half_entries(ha, hb, spatial, "h", weighted=False), spatial, batch)
    np.testing.assert_allclose(weighted, full, rtol=0, atol=1e-10)
    assert np.abs(unweighted - full).max() > 1e-3
    out = to_np(fsc.fsc_isotropic("h", xp.asarray(ha), xp.asarray(hb), shape, rank=rank))
    np.testing.assert_allclose(out, full, rtol=0, atol=1e-10)
    assert np.abs(out - unweighted).max() > 1e-3


def test_control_inverted_cone_is_different(xp, rng):
    """Keeping what lies outside the cone (what noa's header does) gives other numbers."""
    shape = (8, 8, 8)
    a, b = real_pair(rng, shape)
    inside, _ = reference(full_entries(a, b, 3), shape, (), CONES3, 0.7)
    outside, _ = reference(full_entries(a, b, 3), shape, (), CONES3, 0.7, invert=True)
    ha, hb = (xp.asarray(half_spectrum(v, 3, "h", np.complex128)) for v in (a, b))
    out = to_np(fsc.fsc_anisotropic("h", ha, hb, shape, CONES3, 0.7, rank=3))
    np.testing.assert_allclose(out, inside, rtol=0, atol=1e-10)
    for row in range(len(CONES3)):
        assert np.abs(out[row] - outside[row]).max() > 1e-2


# -- known answers ------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape,rank", [((8, 8, 8), 3), ((5, 7, 9), 3), ((2, 4, 8, 16), 3),
                                        ((9, 6), 2), ((3, 8, 8), 2), ((16,), 1), ((2, 9), 1)])
def test_identical_opposite_and_rotated_inputs(xp, rng, shape, rank, layout, dtype):
    """Every shell is populated (shell s holds the element s along the smallest axis)."""
    spectrum = xp.asarray(noise(rng, shape, dtype))
    tol = 1e-6 if dtype is np.complex64 else 1e-12
    same = to_np(fsc.fsc_isotropic(layout, spectrum, spectrum.copy(), shape, rank=rank))
    np.testing.assert_allclose(same, 1.0, rtol=0, atol=tol)
    # The very same array is accepted too (noa refuses overlapping inputs).
    aliased = to_np(fsc.fsc_isotropic(layout, spectrum, spectrum, shape, rank=rank))
    np.testing.assert_allclose(aliased, same, rtol=0, atol=1e-14)
    opposite = to_np(fsc.fsc_isotropic(layout, spectrum, -spectrum, shape, rank=rank))
    np.testing.assert_allclose(opposite, -1.0, rtol=0, atol=tol)
    # A global phase of 60 degrees on one side: cos(60 degrees) in every shell.
    turned = (spectrum * xp.asarray(np.exp(1j * np.pi / 3), dtype=dtype)).astype(dtype)
    half = to_np(fsc.fsc_isotropic(layout, spectrum, turned, shape, rank=rank))
    np.testing.assert_allclose(half, 0.5, rtol=0, atol=tol)
    # A quarter turn: no correlation.
    quarter = (spectrum * xp.asarray(1j, dtype=dtype)).astype(dtype)
    none = to_np(fsc.fsc_isotropic(layout, spectrum, quarter, shape, rank=rank))
    np.testing.assert_allclose(none, 0.0, rtol=0, atol=tol)
    assert np.all(np.abs(same) <= 1.0 + tol)


def test_scale_invariance_double(xp, rng):
    """The guard of the denominator is relative: any positive scale leaves the result alone."""
    shape = (8, 8, 8)
    lhs, rhs = noise(rng, shape, np.complex128), noise(rng, shape, np.complex128)
    rhs = rhs + 0.5 * lhs

    def run(sl, sr):
        return to_np(fsc.fsc_isotropic("h", xp.asarray(sl * lhs), xp.asarray(sr * rhs), shape, rank=3))

    one = run(1.0, 1.0)
    assert np.abs(one).max() > 0.2 and np.all(np.abs(one) <= 1.0 + 1e-12)
    for sl, sr in ((1e-12, 1e-12), (1e12, 1e12), (1e-12, 1e12), (1e12, 1e-12), (3.0, 0.25)):
        np.testing.assert_allclose(run(sl, sr), one, rtol=0, atol=1e-12)
    cones = [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]
    plain = to_np(fsc.fsc_anisotropic("h", xp.asarray(lhs), xp.asarray(rhs), shape, cones, 0.6, rank=3))
    small = to_np(fsc.fsc_anisotropic("h", xp.asarray(1e-12 * lhs), xp.asarray(1e12 * rhs), shape,
                                      cones, 0.6, rank=3))
    np.testing.assert_allclose(small, plain, rtol=0, atol=1e-12)


def test_scale_invariance_single(xp, rng):
    shape = (8, 8, 8)
    lhs, rhs = noise(rng, shape, np.complex64), noise(rng, shape, np.complex64)
    rhs = (rhs + np.float32(0.5) * lhs).astype(np.complex64)

    def run(sl, sr):
        sl, sr = np.float32(sl), np.float32(sr)
        left, right = (sl * lhs).astype(np.complex64), (sr * rhs).astype(np.complex64)
        out = fsc.fsc_isotropic("h", xp.asarray(left), xp.asarray(right), shape, rank=3)
        assert out.dtype == np.dtype(np.float32)
        return to_np(out)

    one = run(1.0, 1.0)
    assert np.abs(one).max() > 0.2
    # The scaled inputs are rounded to float32 again: 6e-8 relative per element.
    for sl, sr in ((1e-4, 1e-4), (1e3, 1e3), (1e-4, 1e3), (1e-15, 1e10)):
        np.testing.assert_allclose(run(sl, sr), one, rtol=0, atol=1e-5)


@pytest.mark.parametrize("dtype,amplitude", [(np.complex64, 1e-4), (np.complex64, 1e-30),
                                             (np.complex64, 1e15), (np.complex128, 1e-12),
                                             (np.complex128, 1e-150), (np.complex128, 1e12)])
def test_no_absolute_floor(xp, dtype, amplitude):
    """Identical inputs give 1 at any amplitude (noa's header: 0.01 at 1e-4, and below)."""
    shape = (8, 8, 8)
    spectrum = xp.asarray(deltas(shape, {(0, 0, 2): amplitude, (1, 2, 1): 2j * amplitude}, dtype))
    out = to_np(fsc.fsc_isotropic("h", spectrum, spectrum.copy(), shape, rank=3))
    # (0, 0, 2): shell 2. (1, 2, 1): radius sqrt(6) = 2.45, shells 2 and 3.
    np.testing.assert_allclose(out, expected_shells(5, {2: 1.0, 3: 1.0}), rtol=0, atol=1e-6)


def test_shells_without_power_are_zero(xp, rng):
    shape = (8, 8, 8)
    lhs = xp.asarray(noise(rng, shape, np.complex128))
    zeros = xp.zeros_like(lhs)
    for left, right in ((lhs, zeros), (zeros, lhs), (zeros, zeros)):
        out = to_np(fsc.fsc_isotropic("h", left, right, shape, rank=3))
        np.testing.assert_array_equal(out, np.zeros(5))
        out = to_np(fsc.fsc_anisotropic("h", left, right, shape, [[0.0, 0.0, 1.0]], 0.4, rank=3))
        np.testing.assert_array_equal(out, np.zeros((1, 5)))
    # Power in one input only in shell 3: the other shells are 0, not a division by zero.
    single = xp.asarray(deltas(shape, {(0, 3, 0): 1.0, (0, 5, 0): 1.0}))
    out = to_np(fsc.fsc_isotropic("h", lhs, single, shape, rank=3))
    assert np.all(np.isfinite(out))
    assert out[3] != 0.0 and abs(out[3]) <= 1.0
    np.testing.assert_array_equal(out[[0, 1, 2, 4]], np.zeros(4))


def shell_populations(shape):
    """Per shell, over the FULL spectrum: sum of the linear weights and of their squares."""
    grids = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    radius_sqd = sum(g * g for g in grids)
    keep = radius_sqd <= 0.25
    radius = np.sqrt(radius_sqd[keep]) * min(shape)
    last = min(shape) // 2
    low = np.minimum(np.floor(radius).astype(int), last)
    t = radius - np.floor(radius)
    s1, s2 = np.zeros(last + 1), np.zeros(last + 1)
    np.add.at(s1, low, 1 - t)
    np.add.at(s1, np.minimum(low + 1, last), t)
    np.add.at(s2, low, (1 - t) ** 2)
    np.add.at(s2, np.minimum(low + 1, last), t ** 2)
    return s1, s2


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_independent_noise_is_uncorrelated(xp, rng, dtype):
    """Two independent white-noise volumes. The numerator of a shell is a sum over Friedel
    pairs of 2 w Re(a conj(b)), each term of variance 2 w ** 2 (the elements have unit power
    and Re(a conj(b)) the variance 1/2), that is sum(w ** 2) over the full spectrum; the
    denominator is sum(w). The standard deviation of the FSC is therefore 1 / sqrt(N) with the
    effective population N = (sum w) ** 2 / sum w ** 2 of the full spectrum, and the bound
    6 / sqrt(N) is six standard deviations. The first shell holds the zero frequency alone,
    which is real: it is +-1 and is left out."""
    shape = (32, 32, 32)
    a, b = rng.standard_normal(shape), rng.standard_normal(shape)
    lhs, rhs = np.fft.rfftn(a).astype(dtype), np.fft.rfftn(b).astype(dtype)
    out = to_np(fsc.fsc_isotropic("h", xp.asarray(lhs), xp.asarray(rhs), shape, rank=3))
    assert out.shape == (17,)
    s1, s2 = shell_populations(shape)
    population = s1 ** 2 / s2
    assert np.all(np.abs(out[1:]) <= np.minimum(1.0 + 1e-5, 6.0 / np.sqrt(population[1:])))
    assert population[8:].min() > 300 and np.abs(out[8:]).max() < 0.35
    assert abs(abs(out[0]) - 1.0) < 1e-5
    # Control: the same check fails for correlated inputs.
    mixed = (rhs + lhs).astype(dtype)
    correlated = to_np(fsc.fsc_isotropic("h", xp.asarray(lhs), xp.asarray(mixed), shape, rank=3))
    assert np.all(correlated[8:] > 0.5)
    # The centred layout of the same data gives the same shells.
    centred = [xp.asarray(np.fft.fftshift(s, axes=(0, 1))) for s in (lhs, rhs)]
    out_c = to_np(fsc.fsc_isotropic("hc", centred[0], centred[1], shape, rank=3))
    np.testing.assert_allclose(out_c, out, rtol=0, atol=1e-6 if dtype is np.complex64 else 1e-12)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_single_elements_land_in_their_shells(xp, dtype):
    shape, count = (8, 8, 8), 5
    tol = 1e-6 if dtype is np.complex64 else 1e-12
    value_l, value_r = 2.0, 3.0 * np.exp(1j * np.pi / 3)  # correlation: cos(60 degrees) = 0.5

    def run(layout, index, shape=shape):
        lhs = xp.asarray(deltas(shape, {index: value_l}, dtype))
        rhs = xp.asarray(deltas(shape, {index: value_r}, dtype))
        return to_np(fsc.fsc_isotropic(layout, lhs, rhs, shape, rank=len(shape)))

    # On a shell: frequency (0, 0, 3), radius 3.
    np.testing.assert_allclose(run("h", (0, 0, 3)), expected_shells(count, {3: 0.5}), atol=tol)
    # Between two shells: frequency (0, 1, 1), radius sqrt(2): both neighbours get the value.
    np.testing.assert_allclose(run("h", (0, 1, 1)), expected_shells(count, {1: 0.5, 2: 0.5}), atol=tol)
    # Nyquist on an axis is kept, in the last shell.
    np.testing.assert_allclose(run("h", (0, 0, 4)), expected_shells(count, {4: 0.5}), atol=tol)
    np.testing.assert_allclose(run("h", (4, 0, 0)), expected_shells(count, {4: 0.5}), atol=tol)
    # Past Nyquist: the corner (-4, -4, 4) is left out, as is (0, 3, 3) with radius 4.24.
    np.testing.assert_array_equal(run("h", (4, 4, 4)), np.zeros(count))
    np.testing.assert_array_equal(run("h", (0, 3, 3)), np.zeros(count))
    # Control for the layout: index 5 of 8 is the frequency -3 when not centred, +1 when centred.
    np.testing.assert_allclose(run("h", (5, 0, 0)), expected_shells(count, {3: 0.5}), atol=tol)
    np.testing.assert_allclose(run("hc", (5, 4, 0)), expected_shells(count, {1: 0.5}), atol=tol)
    np.testing.assert_allclose(run("hc", (4, 4, 0)), expected_shells(count, {0: 0.5}), atol=tol)
    np.testing.assert_allclose(run("h", (0, 0, 0)), expected_shells(count, {0: 0.5}), atol=tol)
    # Exactly at Nyquist off the axes, where the floating-point radius may round either way:
    # (1, 2, 2) / 6 has |f| = 1/2, and lands in the last shell only.
    np.testing.assert_allclose(run("h", (1, 2, 2), (6, 6, 6)), expected_shells(4, {3: 0.5}), atol=tol)
    np.testing.assert_allclose(run("h", (3, 4, 0), (10, 10, 10)), expected_shells(6, {5: 0.5}), atol=tol)
    # Exactly on an inner shell off the axes: (0, 3, 4) / 16 has the radius 5, and only shell 5.
    np.testing.assert_allclose(run("h", (0, 3, 4), (16, 16, 16)), expected_shells(9, {5: 0.5}), atol=tol)


def test_rectangular_volume_uses_normalised_frequencies(xp):
    """Shells are in units of 1 / min(shape) cycles per pixel, whatever the axis."""
    shape, count = (4, 8, 16), 3

    def run(index):
        s = xp.asarray(deltas(shape, {index: 1.0 + 1.0j}))
        return to_np(fsc.fsc_isotropic("h", s, s.copy(), shape, rank=3))

    np.testing.assert_allclose(run((0, 0, 8)), expected_shells(count, {2: 1.0}), atol=1e-12)  # 0.5
    np.testing.assert_allclose(run((0, 4, 0)), expected_shells(count, {2: 1.0}), atol=1e-12)  # 0.5
    np.testing.assert_allclose(run((2, 0, 0)), expected_shells(count, {2: 1.0}), atol=1e-12)  # 0.5
    np.testing.assert_allclose(run((0, 0, 4)), expected_shells(count, {1: 1.0}), atol=1e-12)  # 0.25
    np.testing.assert_allclose(run((0, 2, 0)), expected_shells(count, {1: 1.0}), atol=1e-12)  # 0.25
    np.testing.assert_allclose(run((1, 0, 0)), expected_shells(count, {1: 1.0}), atol=1e-12)  # 0.25
    np.testing.assert_allclose(run((0, 1, 0)), expected_shells(count, {0: 1.0, 1: 1.0}), atol=1e-12)


def test_last_shell_receives_both_halves(xp):
    """The upper shell is clamped: an element past the last shell centre, but within Nyquist,
    goes entirely to the last shell. 5 ** 3: (1, 0, 2) has the radius sqrt(5) = 2.24 <= 2.5."""
    shape = (5, 5, 5)
    s = xp.asarray(deltas(shape, {(1, 0, 2): 1.0}))
    out = to_np(fsc.fsc_isotropic("h", s, s.copy(), shape, rank=3))
    np.testing.assert_allclose(out, expected_shells(3, {2: 1.0}), atol=1e-12)


def test_friedel_multiplicity_known_answer(xp):
    """Three stored elements of radius 2: (0, 0, 2), which stands for two elements of the full
    spectrum, and (0, 2, 0) with its stored mate (0, -2, 0). lhs = 1 on all; rhs = 1, -1/2,
    -1/2. Full spectrum: (2 - 1/2 - 1/2) / sqrt(4 * (2 + 1/4 + 1/4)) = 1 / sqrt(10). Counting
    every stored element once would give (1 - 1/2 - 1/2) = 0."""
    shape = (8, 8, 8)
    lhs = xp.asarray(deltas(shape, {(0, 0, 2): 1.0, (0, 2, 0): 1.0, (0, 6, 0): 1.0}))
    rhs = xp.asarray(deltas(shape, {(0, 0, 2): 1.0, (0, 2, 0): -0.5, (0, 6, 0): -0.5}))
    out = to_np(fsc.fsc_isotropic("h", lhs, rhs, shape, rank=3))
    np.testing.assert_allclose(out, expected_shells(5, {2: 1.0 / math.sqrt(10.0)}), atol=1e-12)
    # Even width: the Nyquist column x = W / 2 is stored with its mates and counts once.
    lhs = xp.asarray(deltas(shape, {(0, 0, 4): 1.0, (0, 4, 0): 1.0}))
    rhs = xp.asarray(deltas(shape, {(0, 0, 4): 1.0, (0, 4, 0): -0.5}))
    out = to_np(fsc.fsc_isotropic("h", lhs, rhs, shape, rank=3))
    np.testing.assert_allclose(out, expected_shells(5, {4: 0.5 / math.sqrt(2.0 * 1.25)}), atol=1e-12)


def test_rank_2_and_rank_1_known_answers(xp):
    """Images and lines have shells of their own (noa's header puts everything in shell 0)."""
    shape = (8, 8)
    lhs = xp.asarray(deltas(shape, {(0, 3): 1.0, (2, 1): 2.0}))
    rhs = xp.asarray(deltas(shape, {(0, 3): 1.0, (2, 1): -2.0}))
    out = to_np(fsc.fsc_isotropic("h", lhs, rhs, shape, rank=2))
    # (0, 3): radius 3. (2, 1): radius sqrt(5), shells 2 (weight 1 - t) and 3 (weight t).
    # Both columns are doubled, which cancels. Shell 3: (1 - 4 t) / (1 + 4 t).
    t = math.sqrt(5.0) - 2.0
    np.testing.assert_allclose(
        out, expected_shells(5, {2: -1.0, 3: (1.0 - 4.0 * t) / (1.0 + 4.0 * t)}), atol=1e-12)
    # The same in the centred layout: row 2 is at index 2 + 4.
    lhs = xp.asarray(deltas(shape, {(4, 3): 1.0, (6, 1): 2.0}))
    rhs = xp.asarray(deltas(shape, {(4, 3): 1.0, (6, 1): -2.0}))
    out_c = to_np(fsc.fsc_isotropic("hc", lhs, rhs, shape, rank=2))
    np.testing.assert_allclose(out_c, out, atol=1e-12)
    # A line: shell s holds the element s.
    line_l = xp.asarray(deltas((16,), {(3,): 2.0, (5,): 1.0, (7,): 1.0j, (8,): 1.0}))
    line_r = xp.asarray(deltas((16,), {(3,): -1.0, (5,): np.exp(1j * np.pi / 3), (7,): 1.0, (8,): 3.0}))
    out = to_np(fsc.fsc_isotropic("h", line_l, line_r, (16,)))  # rank read from the shape
    np.testing.assert_allclose(out, expected_shells(9, {3: -1.0, 5: 0.5, 7: 0.0, 8: 1.0}), atol=1e-12)
    np.testing.assert_array_equal(to_np(fsc.fsc_isotropic("hc", line_l, line_r, (16,), rank=1)), out)


def test_batches_are_independent(xp, rng):
    shape = (3, 2, 8, 8, 8)
    lhs, rhs = noise(rng, shape, np.complex128), noise(rng, shape, np.complex128)
    out = to_np(fsc.fsc_isotropic("h", xp.asarray(lhs), xp.asarray(rhs), shape))
    assert out.shape == (3, 2, 5)
    for i in range(3):
        for j in range(2):
            one = fsc.fsc_isotropic("h", xp.asarray(lhs[i, j]), xp.asarray(rhs[i, j]), (8, 8, 8), rank=3)
            np.testing.assert_allclose(out[i, j], to_np(one), rtol=0, atol=1e-12)
    cones = np.asarray([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    out = to_np(fsc.fsc_anisotropic("h", xp.asarray(lhs), xp.asarray(rhs), shape, xp.asarray(cones), 0.5))
    assert out.shape == (3, 2, 2, 5)
    one = fsc.fsc_anisotropic("h", xp.asarray(lhs[2, 1]), xp.asarray(rhs[2, 1]), (8, 8, 8),
                              xp.asarray(cones), 0.5, rank=3)
    np.testing.assert_allclose(out[2, 1], to_np(one), rtol=0, atol=1e-12)
    # One cone given as a single vector keeps the cone axis.
    single = fsc.fsc_anisotropic("h", xp.asarray(lhs[2, 1]), xp.asarray(rhs[2, 1]), (8, 8, 8),
                                 [0.0, 1.0, 0.0], 0.5, rank=3)
    assert single.shape == (1, 5)
    np.testing.assert_allclose(to_np(single)[0], out[2, 1, 1], rtol=0, atol=1e-12)


# -- cones: exact cases -----------------------------------------------------------------------------------
CONE_CASE = {
    # layout: indices of the zero frequency, of +-2 along z, of 2 and 3 along x (8 ** 3).
    "h": ((0, 0, 0), (2, 0, 0), (6, 0, 0), (0, 0, 2), (0, 0, 3)),
    "hc": ((4, 4, 0), (6, 4, 0), (2, 4, 0), (4, 4, 2), (4, 4, 3)),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_signal_confined_to_a_cone(xp, layout):
    """The two inputs agree along z (and at the zero frequency) and are opposite along x.

    Shell 2 holds the z pair (stored with its mate, 1 + 1) and the x element at 2 (doubled, 2):
    over all directions they cancel exactly. A cone around z sees only the agreement, a cone
    around x only the disagreement, a cone around y only the zero frequency."""
    shape = (8, 8, 8)
    dc, z_plus, z_minus, x2, x3 = CONE_CASE[layout]
    lhs = xp.asarray(deltas(shape, {dc: 2.0, z_plus: 1.0j, z_minus: -1.0j, x2: 1.0, x3: 1.0}))
    rhs = xp.asarray(deltas(shape, {dc: 2.0, z_plus: 1.0j, z_minus: -1.0j, x2: -1.0, x3: -1.0}))
    isotropic = to_np(fsc.fsc_isotropic(layout, lhs, rhs, shape, rank=3))
    np.testing.assert_allclose(isotropic, [1.0, 0.0, 0.0, -1.0, 0.0], rtol=0, atol=1e-12)
    # Directions are normalised internally; their sign does not matter.
    cones = [[3.0, 0.0, 0.0], [0.0, 0.0, -0.5], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]
    out = to_np(fsc.fsc_anisotropic(layout, lhs, rhs, shape, cones, 0.3, rank=3))
    expected = np.asarray([
        [1.0, 0.0, 1.0, 0.0, 0.0],    # around z: the agreeing pair
        [1.0, 0.0, -1.0, -1.0, 0.0],  # around x: the opposite elements
        [1.0, 0.0, 0.0, 0.0, 0.0],    # around y: the zero frequency only
        [1.0, 0.0, 0.0, 0.0, 0.0],    # around the diagonal, 45 degrees from both axes
    ])
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)
    # A wider cone around the diagonal (1 rad > 45 degrees) holds both axes: the isotropic FSC.
    wide = to_np(fsc.fsc_anisotropic(layout, lhs, rhs, shape, [[1.0, 0.0, 1.0]], 1.0, rank=3))
    np.testing.assert_allclose(wide[0], isotropic, rtol=0, atol=1e-12)
    # An aperture of pi / 2 or more keeps everything.
    for aperture in (np.pi / 2, 2.0):
        everything = to_np(fsc.fsc_anisotropic(layout, lhs, rhs, shape, cones, aperture, rank=3))
        for row in everything:
            np.testing.assert_allclose(row, isotropic, rtol=0, atol=1e-12)


@pytest.mark.parametrize("layout,positive,negative", [("h", (1, 0, 1), (7, 0, 1)),
                                                      ("hc", (5, 4, 1), (3, 4, 1))])
def test_cone_uses_signed_frequencies(xp, layout, positive, negative):
    """The frequencies (1, 0, 1) and (-1, 0, 1) are both at 45 degrees from z, but only the
    first one is along the direction (1, 0, 1); the second one is perpendicular to it. (A
    direction built from the array index, as in noa's header, cannot tell.)"""
    shape = (8, 8, 8)
    both = expected_shells(5, {1: 1.0, 2: 1.0})  # radius sqrt(2)
    none = np.zeros(5)
    plus = xp.asarray(deltas(shape, {positive: 1.0}))
    minus = xp.asarray(deltas(shape, {negative: 1.0}))

    def run(spectrum, direction, aperture):
        out = fsc.fsc_anisotropic(layout, spectrum, spectrum.copy(), shape, direction, aperture, rank=3)
        return to_np(out)[0]

    for spectrum in (plus, minus):
        np.testing.assert_array_equal(run(spectrum, [1.0, 0.0, 0.0], 0.3), none)
        np.testing.assert_allclose(run(spectrum, [1.0, 0.0, 0.0], 0.9), both, atol=1e-12)
    np.testing.assert_allclose(run(plus, [1.0, 0.0, 1.0], 0.3), both, atol=1e-12)
    np.testing.assert_array_equal(run(minus, [1.0, 0.0, 1.0], 0.3), none)
    np.testing.assert_array_equal(run(plus, [-1.0, 0.0, 1.0], 0.3), none)
    np.testing.assert_allclose(run(minus, [-1.0, 0.0, 1.0], 0.3), both, atol=1e-12)
    np.testing.assert_allclose(run(minus, [2.0, 0.0, -2.0], 0.3), both, atol=1e-12)


def test_cone_in_a_rectangular_volume(xp):
    """Directions are compared with frequencies in cycles per pixel, not with indices: in a
    (4, 8, 16) volume the index (1, 0, 4) is the frequency (1/4, 0, 1/4), at 45 degrees."""
    shape = (4, 8, 16)
    s = xp.asarray(deltas(shape, {(1, 0, 4): 1.0}))
    populated = to_np(fsc.fsc_isotropic("h", s, s.copy(), shape, rank=3))
    assert populated.max() == pytest.approx(1.0)  # radius sqrt(2), shells 1 and 2

    def run(direction, aperture):
        return to_np(fsc.fsc_anisotropic("h", s, s.copy(), shape, direction, aperture, rank=3))[0]

    np.testing.assert_allclose(run([1.0, 0.0, 1.0], 0.05), populated, atol=1e-12)
    np.testing.assert_array_equal(run([1.0, 0.0, 4.0], 0.05), np.zeros(3))  # the index direction
    np.testing.assert_array_equal(run([1.0, 0.0, 0.0], 0.7), np.zeros(3))   # 0.7 rad < 45 degrees
    np.testing.assert_allclose(run([1.0, 0.0, 0.0], 0.8), populated, atol=1e-12)


def test_zero_aperture_keeps_the_axis(xp):
    shape = (8, 8, 8)
    on_axis = xp.asarray(deltas(shape, {(0, 0, 3): 1.0}))
    off_axis = xp.asarray(deltas(shape, {(0, 1, 3): 1.0}))
    diagonal = xp.asarray(deltas(shape, {(2, 2, 2): 1.0}))  # radius sqrt(12) = 3.46

    def run(spectrum, direction):
        return to_np(fsc.fsc_anisotropic("h", spectrum, spectrum.copy(), shape, direction, 0.0, rank=3))[0]

    np.testing.assert_allclose(run(on_axis, [0.0, 0.0, 7.3]), expected_shells(5, {3: 1.0}), atol=1e-12)
    np.testing.assert_array_equal(run(off_axis, [0.0, 0.0, 7.3]), np.zeros(5))
    np.testing.assert_allclose(run(diagonal, [1.0, 1.0, 1.0]), expected_shells(5, {3: 1.0, 4: 1.0}),
                               atol=1e-12)
    np.testing.assert_array_equal(run(diagonal, [1.0, 1.0, 0.9]), np.zeros(5))


@pytest.mark.parametrize("layout,index", [("h", (0, 0, 0)), ("hc", (4, 4, 0))])
def test_zero_frequency_is_in_every_cone(xp, layout, index):
    shape = (8, 8, 8)
    cones = xp.asarray(np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0]]))
    dc = xp.asarray(deltas(shape, {index: 2.0}))
    for aperture in (0.0, 0.3):
        out = to_np(fsc.fsc_anisotropic(layout, dc, dc.copy(), shape, cones, aperture, rank=3))
        for row in out:
            np.testing.assert_allclose(row, expected_shells(5, {0: 1.0}), atol=1e-12)


def test_cones_of_images_and_lines(xp, rng):
    """Rank 2: directions of two components (y, x), or of three with z out of the image."""
    shape = (8, 8)
    along_x = xp.asarray(deltas(shape, {(0, 3): 1.0}))
    along_y = xp.asarray(deltas(shape, {(3, 0): 1.0, (5, 0): 1.0}))
    shell = expected_shells(5, {3: 1.0})

    def run(spectrum, direction, aperture=0.3):
        return to_np(fsc.fsc_anisotropic("h", spectrum, spectrum.copy(), shape, direction, aperture,
                                         rank=2))[0]

    np.testing.assert_allclose(run(along_x, [0.0, 1.0]), shell, atol=1e-12)
    np.testing.assert_array_equal(run(along_x, [1.0, 0.0]), np.zeros(5))
    np.testing.assert_allclose(run(along_y, [1.0, 0.0]), shell, atol=1e-12)
    np.testing.assert_allclose(run(along_y, [0.0, 5.0, 0.0]), shell, atol=1e-12)
    # A cone axis tilted 45 degrees out of the image: the image is outside at 0.7 rad, inside at 0.9.
    np.testing.assert_array_equal(run(along_x, [1.0, 0.0, 1.0], 0.7), np.zeros(5))
    np.testing.assert_allclose(run(along_x, [1.0, 0.0, 1.0], 0.9), shell, atol=1e-12)
    # Rank 1: every element is along x.
    line = (16,)
    lhs, rhs = xp.asarray(noise(rng, line, np.complex128)), xp.asarray(noise(rng, line, np.complex128))
    plain = to_np(fsc.fsc_isotropic("h", lhs, rhs, line))
    for directions in ([[1.0], [-3.0]], [[0.0, 0.0, -2.0], [0.0, 0.0, 1.0]]):
        out = to_np(fsc.fsc_anisotropic("h", lhs, rhs, line, directions, 0.1))
        assert out.shape == (2, 9)
        np.testing.assert_allclose(out[0], plain, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out[1], plain, rtol=0, atol=1e-12)


# -- arguments ----------------------------------------------------------------------------------------
def test_argument_checks(xp, rng):
    shape = (8, 8, 8)
    a = xp.asarray(noise(rng, shape, np.complex64))
    b = xp.asarray(noise(rng, shape, np.complex64))
    for layout in ("f", "fc", "h2hc", "hc2h", "f2f"):
        with pytest.raises(ValueError):
            fsc.fsc_isotropic(layout, a, b, shape, rank=3)
    with pytest.raises(ValueError):  # the rank of a 3-D shape is ambiguous
        fsc.fsc_isotropic("h", a, b, shape)
    with pytest.raises(ValueError):  # not the half shape of the logical shape
        fsc.fsc_isotropic("h", a, b, (8, 8, 6), rank=3)
    with pytest.raises(ValueError):
        fsc.fsc_isotropic("h", a[:, :4], b, shape, rank=3)
    with pytest.raises(TypeError):  # real input
        fsc.fsc_isotropic("h", a.real, b.real, shape, rank=3)
    with pytest.raises(TypeError):  # mixed precisions
        fsc.fsc_isotropic("h", a, b.astype(np.complex128), shape, rank=3)
    with pytest.raises(ValueError):  # two components for a volume
        fsc.fsc_anisotropic("h", a, b, shape, [[1.0, 0.0]], 0.3, rank=3)
    with pytest.raises(ValueError):
        fsc.fsc_anisotropic("h", a, b, shape, np.zeros((2, 2, 3)), 0.3, rank=3)
    with pytest.raises(ValueError):  # a direction of zero length
        fsc.fsc_anisotropic("h", a, b, shape, [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], 0.3, rank=3)
    with pytest.raises(ValueError):
        fsc.fsc_anisotropic("h", a, b, shape, [[0.0, np.nan, 1.0]], 0.3, rank=3)
    with pytest.raises(ValueError):  # a negative aperture
        fsc.fsc_anisotropic("h", a, b, shape, [[0.0, 0.0, 1.0]], -0.1, rank=3)
    with pytest.raises(TypeError):
        fsc.fsc_anisotropic("h", a, b, shape, None, 0.3, rank=3)
    # Layouts are accepted by name or as h2h / hc2hc, in either case.
    one = to_np(fsc.fsc_isotropic("H2H", a, b, shape, rank=3))
    np.testing.assert_array_equal(to_np(fsc.fsc_isotropic("h", a, b, shape, rank=3)), one)
    np.testing.assert_array_equal(
        to_np(fsc.fsc_isotropic("hc2hc", a, b, shape, rank=3)),
        to_np(fsc.fsc_isotropic("hc", a, b, shape, rank=3)))
