# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/FSC.hpp.
"""fsc_isotropic() and fsc_anisotropic() against a loop written here, and known answers.

noa has no test for this header (it is excluded from noa's build), so there are no assertions to
port and no reference files. Three kinds of check are used:

- a loop over every stored element of the half spectra, written from the source of the header
  with NumPy scalars of the same precision (``ref_fsc``); it shares no code with the library;
- closed-form answers: single elements whose shell and correlation are known by hand, identical
  inputs (1), opposite inputs (-1), independent noise (0 within a bound from the shell
  populations);
- pins of the behaviours of the header that look unintended (the module docstring of
  ``noa_python.signal.fsc`` lists them). A pin states what the source does, not what is right.

Tolerances. Double precision: 1e-10, far above the rounding of sums of a few thousand terms.
Single precision: the library and the loop do the same float32 arithmetic per element and add
in double precision, so they differ only by the order of the additions and by one rounding to
float32: 2e-5 leaves room for a fused multiply-add on a GPU, which moves a weight by one unit
in the last place. The sizes are chosen so that no element sits on the Nyquist cut-off
(``|f| ** 2 > 0.25``) other than exactly: powers of two, where the arithmetic is exact, and
odd sizes, which have no element there. Sizes such as 6 or 10 have elements at exactly Nyquist
off the axes (1-2-2 and 3-4-5 triples) whose inclusion depends on rounding.
"""
import importlib
import math

import numpy as np
import pytest
from conftest import to_np

fsc = importlib.import_module("noa_python.signal.fsc")

TOL = {np.dtype(np.complex64): 2e-5, np.dtype(np.complex128): 1e-10}
LAYOUTS = ("h", "hc")
# (logical shape, rank): cubes, rectangles, odd and even sizes, batch axes, size-1 axes.
CASES = [
    ((8, 8, 8), 3), ((5, 7, 9), 3), ((4, 8, 16), 3), ((7, 5, 8), 3),
    ((2, 7, 5, 8), 3), ((2, 3, 4, 4, 8), 3), ((1, 8, 8), 3), ((5, 1, 8), 3),
    ((8, 8), 2), ((3, 7, 8), 2), ((16,), 1), ((2, 9), 1),
]


# -- references -------------------------------------------------------------------------------------
def half_shape(shape):
    return tuple(shape[:-1]) + (shape[-1] // 2 + 1,)


def real_of(dtype):
    return np.float32 if np.dtype(dtype) == np.dtype(np.complex64) else np.float64


def ref_n_shells(dhw):
    """noa n_shells, with the dimensionality read from the sizes."""
    d, h, w = dhw
    if d > 1:
        return min(d, h, w) // 2 + 1
    if h > 1:
        return min(h, w) // 2 + 1
    return w // 2 + 1


def axis_frequency(index, size, centered):
    if centered:
        return index - size // 2
    return index if index < (size + 1) // 2 else index - size


def ref_fsc(lhs, rhs, shape, rank, layout, cones=None, aperture=None, ct=None):
    """The reductions of FSC.hpp, one element at a time. NumPy arrays in, NumPy array out."""
    real = real_of(lhs.dtype)
    ct = real if ct is None else ct
    centered = layout == "hc"
    nb = len(shape) - rank
    batch = tuple(shape[:nb])
    d, h, w = dhw = (1,) * (3 - rank) + tuple(shape[nb:])
    smallest = min(dhw)
    last = smallest // 2
    count = ref_n_shells(dhw)
    n_cones = 1 if cones is None else len(cones)
    a = lhs.reshape(batch + (d, h, w // 2 + 1))
    b = rhs.reshape(batch + (d, h, w // 2 + 1))
    sums = np.zeros(batch + (n_cones, 3, count), dtype=np.float64)
    if cones is not None:
        cos_aperture = np.cos(ct(np.float32(aperture)))
    with np.errstate(all="ignore"):
        for z in range(d):
            fz = ct(axis_frequency(z, d, centered)) * (ct(1) / ct(d))
            for y in range(h):
                fy = ct(axis_frequency(y, h, centered)) * (ct(1) / ct(h))
                for x in range(w // 2 + 1):
                    fx = ct(x) * (ct(1) / ct(w))
                    radius_sqd = fz * fz + fy * fy + fx * fx
                    if radius_sqd > ct(0.25):
                        continue
                    radius = np.sqrt(radius_sqd) * ct(smallest)
                    low = int(math.floor(radius))
                    high = min(last, low + 1)
                    t_high = real(radius - np.floor(radius))
                    t_low = real(1) - t_high
                    selected = [True] * n_cones
                    if cones is not None:
                        direction = (ct(z) / radius, ct(y) / radius, ct(x) / radius)
                        for c, cone in enumerate(cones):
                            cos_angle = (direction[0] * ct(cone[0]) + direction[1] * ct(cone[1])
                                         + direction[2] * ct(cone[2]))
                            selected[c] = not (abs(cos_angle) > cos_aperture)
                    for bi in np.ndindex(*batch):
                        le, ri = a[bi + (z, y, x)], b[bi + (z, y, x)]
                        triple = (le.real * ri.real + le.imag * ri.imag,
                                  le.real * le.real + le.imag * le.imag,
                                  ri.real * ri.real + ri.imag * ri.imag)
                        for c in range(n_cones):
                            if not selected[c]:
                                continue
                            for k, value in enumerate(triple):
                                sums[bi + (c, k, low)] += float(value * t_low)
                                sums[bi + (c, k, high)] += float(value * t_high)
    numerator = sums[..., 0, :].astype(real)
    denominator = np.sqrt(sums[..., 1, :].astype(real) * sums[..., 2, :].astype(real))
    out = numerator / np.maximum(real(1e-6), denominator)
    return out[..., 0, :] if cones is None else out


def noise(rng, shape, dtype, scale=10.0):
    """Complex noise of the shape of the half spectrum, large enough to stay above noa's floor."""
    hs = half_shape(shape)
    return (scale * (rng.standard_normal(hs) + 1j * rng.standard_normal(hs))).astype(dtype)


def deltas(shape, entries, dtype=np.complex64):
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
    assert fsc.n_shells((16,)) == 9
    assert fsc.n_shells((5, 16), rank=1) == 9
    # As in noa, the dimensionality is read from the sizes: a volume of depth 1 is an image.
    assert fsc.n_shells((1, 8, 6), rank=3) == 4
    assert fsc.n_shells((1, 1, 16), rank=3) == 9
    with pytest.raises(ValueError):
        fsc.n_shells((8, 8, 8))  # DHW or BHW? the rank is required


def test_number_of_shells_comes_from_the_logical_shape(xp):
    """Pin: noa sizes its output from the half shape, (8, 8, 5) -> 3 shells, and then writes up
    to shell 4. Here there are min(shape) // 2 + 1 = 5 shells, and the last one is used."""
    shape = (8, 8, 8)
    spectrum = xp.asarray(deltas(shape, {(0, 0, 4): 1.0}))
    out = to_np(fsc.fsc_isotropic("h", spectrum, spectrum.copy(), shape, rank=3))
    assert out.shape == (5,)
    np.testing.assert_allclose(out, expected_shells(5, {4: 1.0}), atol=1e-6)


# -- against the loop ---------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape,rank", CASES)
def test_isotropic_matches_the_loop(xp, rng, shape, rank, layout, dtype):
    lhs, rhs = noise(rng, shape, dtype), noise(rng, shape, dtype)
    # Correlate the two, so that the shells are not all near zero.
    rhs = (rhs + np.asarray(0.7, dtype=real_of(dtype)) * lhs).astype(dtype)
    out = fsc.fsc_isotropic(layout, xp.asarray(lhs), xp.asarray(rhs), shape, rank=rank)
    ref = ref_fsc(lhs, rhs, shape, rank, layout)
    assert type(out) is type(xp.zeros(1))
    assert out.dtype == np.dtype(real_of(dtype))
    assert out.shape == ref.shape
    np.testing.assert_allclose(to_np(out), ref, rtol=0, atol=TOL[np.dtype(dtype)])


@pytest.mark.parametrize("cone_dtype", [np.float32, np.float64, None])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape,rank", [((8, 8, 8), 3), ((5, 7, 9), 3), ((2, 4, 8, 16), 3),
                                        ((2, 3, 5, 4, 8), 3), ((8, 8), 2)])
def test_anisotropic_matches_the_loop(xp, rng, shape, rank, layout, dtype, cone_dtype):
    lhs, rhs = noise(rng, shape, dtype), noise(rng, shape, dtype)
    rhs = (rhs + np.asarray(0.7, dtype=real_of(dtype)) * lhs).astype(dtype)
    cones = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.36, 0.48, 0.8], [-0.6, 0.0, 0.8]]
    aperture = 0.7
    if cone_dtype is None:  # Python numbers count as double
        given, ct = cones, np.float64
    else:
        given, ct = xp.asarray(np.asarray(cones, dtype=cone_dtype)), cone_dtype
    out = fsc.fsc_anisotropic(layout, xp.asarray(lhs), xp.asarray(rhs), shape, given, aperture,
                              rank=rank)
    ref = ref_fsc(lhs, rhs, shape, rank, layout, cones=cones, aperture=aperture, ct=ct)
    assert type(out) is type(xp.zeros(1))
    assert out.dtype == np.dtype(real_of(dtype))
    assert out.shape == tuple(shape[:len(shape) - rank]) + (4, fsc.n_shells(shape, rank=rank))
    assert out.shape == ref.shape
    np.testing.assert_allclose(to_np(out), ref, rtol=0, atol=TOL[np.dtype(dtype)])
    # The rows differ: the cones select different elements.
    assert np.abs(ref[..., 0, :] - ref[..., 1, :]).max() > 1e-3


# -- known answers ------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", [(8, 8, 8), (5, 7, 9), (2, 4, 8, 16)])
def test_identical_and_opposite_inputs(xp, rng, shape, layout, dtype):
    spectrum = xp.asarray(noise(rng, shape, dtype))
    tol = 1e-5 if dtype is np.complex64 else 1e-12
    same = to_np(fsc.fsc_isotropic(layout, spectrum, spectrum.copy(), shape, rank=3))
    np.testing.assert_allclose(same, 1.0, rtol=0, atol=tol)
    # The very same array is accepted too (noa refuses overlapping inputs).
    aliased = to_np(fsc.fsc_isotropic(layout, spectrum, spectrum, shape, rank=3))
    np.testing.assert_array_equal(aliased, same)
    opposite = to_np(fsc.fsc_isotropic(layout, spectrum, -spectrum, shape, rank=3))
    np.testing.assert_allclose(opposite, -1.0, rtol=0, atol=tol)
    # A global phase of 60 degrees on one side: cos(60 degrees) in every shell.
    turned = (spectrum * xp.asarray(np.exp(1j * np.pi / 3), dtype=dtype)).astype(dtype)
    half = to_np(fsc.fsc_isotropic(layout, spectrum, turned, shape, rank=3))
    np.testing.assert_allclose(half, 0.5, rtol=0, atol=tol)


def test_scale_invariance_above_the_floor(xp, rng):
    shape = (8, 8, 8)
    lhs, rhs = noise(rng, shape, np.complex128), noise(rng, shape, np.complex128)
    one = to_np(fsc.fsc_isotropic("h", xp.asarray(lhs), xp.asarray(rhs), shape, rank=3))
    two = to_np(fsc.fsc_isotropic("h", xp.asarray(3.0 * lhs), xp.asarray(0.25 * rhs), shape, rank=3))
    np.testing.assert_allclose(two, one, rtol=0, atol=1e-12)
    assert np.all(np.abs(one) <= 1.0 + 1e-12)


def shell_populations(shape):
    """Per shell: sum of the linear weights and sum of their squares (half spectrum, h layout)."""
    d, h, w = shape
    kz = np.fft.fftfreq(d)[:, None, None]
    ky = np.fft.fftfreq(h)[None, :, None]
    kx = (np.arange(w // 2 + 1) / w)[None, None, :]
    radius_sqd = np.broadcast_to(kz ** 2 + ky ** 2 + kx ** 2, half_shape(shape))
    keep = radius_sqd <= 0.25
    radius = np.sqrt(radius_sqd[keep]) * min(shape)
    last = min(shape) // 2
    low = np.floor(radius).astype(int)
    t = radius - low
    s1, s2 = np.zeros(last + 1), np.zeros(last + 1)
    np.add.at(s1, low, 1 - t)
    np.add.at(s1, np.minimum(low + 1, last), t)
    np.add.at(s2, low, (1 - t) ** 2)
    np.add.at(s2, np.minimum(low + 1, last), t ** 2)
    return s1, s2


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_independent_noise_is_uncorrelated(xp, rng, dtype):
    """Two independent white-noise volumes. In a shell of effective population
    N = (sum w) ** 2 / sum w ** 2, the FSC is a mean of N terms Re(a conj(b)) of variance 1/2
    over unit powers: its standard deviation is about 1 / sqrt(2 N). The half spectrum stores
    the kx = 0 plane with its mates, which at worst doubles the variance there, so the bound
    6 / sqrt(N) is at least six standard deviations. The first shell holds the zero frequency
    alone and is +-1: it is left out."""
    shape = (32, 32, 32)
    lhs = np.fft.rfftn(rng.standard_normal(shape)).astype(dtype)
    rhs = np.fft.rfftn(rng.standard_normal(shape)).astype(dtype)
    out = to_np(fsc.fsc_isotropic("h", xp.asarray(lhs), xp.asarray(rhs), shape, rank=3))
    assert out.shape == (17,)
    s1, s2 = shell_populations(shape)
    population = s1 ** 2 / s2
    assert np.all(np.abs(out[1:]) <= np.minimum(1.0 + 1e-5, 6.0 / np.sqrt(population[1:])))
    assert population[8:].min() > 300 and np.abs(out[8:]).max() < 0.3
    assert abs(abs(out[0]) - 1.0) < 1e-5
    # Control: the same check fails for correlated inputs.
    mixed = (rhs + lhs).astype(dtype)
    correlated = to_np(fsc.fsc_isotropic("h", xp.asarray(lhs), xp.asarray(mixed), shape, rank=3))
    assert np.all(correlated[8:] > 0.5)
    # The centred layout of the same data gives the same shells.
    centred = [xp.asarray(np.fft.fftshift(s, axes=(0, 1))) for s in (lhs, rhs)]
    out_c = to_np(fsc.fsc_isotropic("hc", centred[0], centred[1], shape, rank=3))
    np.testing.assert_allclose(out_c, out, rtol=0, atol=2e-5 if dtype is np.complex64 else 1e-10)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_single_elements_land_in_their_shells(xp, dtype):
    shape, count = (8, 8, 8), 5
    tol = 1e-6 if dtype is np.complex64 else 1e-12
    value_l, value_r = 2.0, 3.0 * np.exp(1j * np.pi / 3)  # correlation: cos(60 degrees) = 0.5

    def run(layout, index):
        lhs = xp.asarray(deltas(shape, {index: value_l}, dtype))
        rhs = xp.asarray(deltas(shape, {index: value_r}, dtype))
        return to_np(fsc.fsc_isotropic(layout, lhs, rhs, shape, rank=3))

    # On a shell: frequency (0, 0, 3), radius 3.
    np.testing.assert_allclose(run("h", (0, 0, 3)), expected_shells(count, {3: 0.5}), atol=tol)
    # Between two shells: frequency (0, 1, 1), radius sqrt(2): both neighbours get the value.
    np.testing.assert_allclose(run("h", (0, 1, 1)), expected_shells(count, {1: 0.5, 2: 0.5}), atol=tol)
    # Nyquist on an axis is kept (the cut-off is "> 0.25"), in the last shell.
    np.testing.assert_allclose(run("h", (0, 0, 4)), expected_shells(count, {4: 0.5}), atol=tol)
    np.testing.assert_allclose(run("h", (4, 0, 0)), expected_shells(count, {4: 0.5}), atol=tol)
    # Past Nyquist: the corner (-4, -4, 4) is skipped, as is (0, 3, 3) with radius 4.24.
    np.testing.assert_array_equal(run("h", (4, 4, 4)), np.zeros(count))
    np.testing.assert_array_equal(run("h", (0, 3, 3)), np.zeros(count))
    # Control for the layout: index 5 of 8 is the frequency -3 when not centred, +1 when centred.
    np.testing.assert_allclose(run("h", (5, 0, 0)), expected_shells(count, {3: 0.5}), atol=tol)
    np.testing.assert_allclose(run("hc", (5, 4, 0)), expected_shells(count, {1: 0.5}), atol=tol)
    np.testing.assert_allclose(run("hc", (4, 4, 0)), expected_shells(count, {0: 0.5}), atol=tol)
    np.testing.assert_allclose(run("h", (0, 0, 0)), expected_shells(count, {0: 0.5}), atol=tol)


def test_rectangular_volume_uses_normalised_frequencies(xp):
    """Shells are in units of 1 / min(shape) cycles per pixel, whatever the axis."""
    shape, count = (4, 8, 16), 3

    def run(index):
        s = xp.asarray(deltas(shape, {index: 1.0 + 1.0j}))
        return to_np(fsc.fsc_isotropic("h", s, s.copy(), shape, rank=3))

    np.testing.assert_allclose(run((0, 0, 8)), expected_shells(count, {2: 1.0}), atol=1e-6)  # 0.5
    np.testing.assert_allclose(run((0, 4, 0)), expected_shells(count, {2: 1.0}), atol=1e-6)  # 0.5
    np.testing.assert_allclose(run((2, 0, 0)), expected_shells(count, {2: 1.0}), atol=1e-6)  # 0.5
    np.testing.assert_allclose(run((0, 0, 4)), expected_shells(count, {1: 1.0}), atol=1e-6)  # 0.25
    np.testing.assert_allclose(run((0, 2, 0)), expected_shells(count, {1: 1.0}), atol=1e-6)  # 0.25
    np.testing.assert_allclose(run((1, 0, 0)), expected_shells(count, {1: 1.0}), atol=1e-6)  # 0.25
    np.testing.assert_allclose(run((0, 1, 0)), expected_shells(count, {0: 1.0, 1: 1.0}), atol=1e-6)


def test_last_shell_receives_both_halves(xp):
    """The upper shell is clamped: an element past the last shell centre, but within Nyquist,
    goes entirely to the last shell. 5 ** 3: (1, 0, 2) has the radius sqrt(5) = 2.24 <= 2.5."""
    shape = (5, 5, 5)
    s = xp.asarray(deltas(shape, {(1, 0, 2): 1.0}, np.complex128))
    out = to_np(fsc.fsc_isotropic("h", s, s.copy(), shape, rank=3))
    np.testing.assert_allclose(out, expected_shells(3, {2: 1.0}), atol=1e-12)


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


# -- pins of the behaviours inherited from the header ---------------------------------------------------
def test_pin_no_friedel_weighting(xp):
    """Three stored elements of radius 2: (0, 0, 2), which stands for two elements of the full
    spectrum, and (0, 2, 0) with its stored mate (0, -2, 0). lhs = 1 on all, rhs = +1, -1, -1.
    Every stored element counts once: (1 - 1 - 1) / 3. Over the full spectrum, where the first
    one counts twice, it would be (2 - 2) / 4 = 0."""
    shape = (8, 8, 8)
    lhs = xp.asarray(deltas(shape, {(0, 0, 2): 1.0, (0, 2, 0): 1.0, (0, 6, 0): 1.0}))
    rhs = xp.asarray(deltas(shape, {(0, 0, 2): 1.0, (0, 2, 0): -1.0, (0, 6, 0): -1.0}))
    out = to_np(fsc.fsc_isotropic("h", lhs, rhs, shape, rank=3))
    np.testing.assert_allclose(out, expected_shells(5, {2: -1.0 / 3.0}), atol=1e-6)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_pin_absolute_floor_of_the_denominator(xp, dtype):
    """The denominator is max(1e-6, sqrt(P_lhs * P_rhs)): identical inputs of amplitude 1e-4
    have a shell power of 1e-8 and an "FSC" of 1e-8 / 1e-6 = 0.01, not 1."""
    shape = (8, 8, 8)
    small = xp.asarray(deltas(shape, {(0, 0, 2): 1e-4}, dtype))
    out = to_np(fsc.fsc_isotropic("h", small, small.copy(), shape, rank=3))
    np.testing.assert_allclose(out, expected_shells(5, {2: 0.01}), rtol=1e-4, atol=1e-9)
    # Control: above the floor the same element gives 1.
    large = xp.asarray(deltas(shape, {(0, 0, 2): 1.0}, dtype))
    out = to_np(fsc.fsc_isotropic("h", large, large.copy(), shape, rank=3))
    np.testing.assert_allclose(out, expected_shells(5, {2: 1.0}), atol=1e-6)


def test_pin_rank_1_and_2_collapse_into_the_first_shell(xp):
    """The radius is scaled by min(D, H, W) with the missing axes counted as 1, so every element
    of an image or of a line lands in shell 0; the other shells are empty."""
    shape = (8, 8)
    lhs = xp.asarray(deltas(shape, {(0, 3): 1.0, (2, 1): 2.0}))
    rhs = xp.asarray(deltas(shape, {(0, 3): 1.0, (2, 1): -2.0}))
    out = to_np(fsc.fsc_isotropic("h", lhs, rhs, shape, rank=2))
    # Shell 0: (1 * 1 - 2 * 2) / (1 + 4) = -0.6, whatever the radii (3 and 2.24) are.
    np.testing.assert_allclose(out, expected_shells(5, {0: -0.6}), atol=1e-6)
    line = xp.asarray(deltas((16,), {(5,): 1.0, (7,): 1.0j}))
    out = to_np(fsc.fsc_isotropic("h", line, line.copy(), (16,)))
    np.testing.assert_allclose(out, expected_shells(9, {0: 1.0}), atol=1e-6)


def test_pin_cone_test_is_inverted(xp):
    """An element is skipped when |cos(angle to the cone axis)| > cos(aperture): a row holds
    the elements outside its cone."""
    shape = (8, 8, 8)
    cone_x = xp.asarray(np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32))
    on_axis = xp.asarray(deltas(shape, {(0, 0, 3): 1.0}))        # frequency along x
    perpendicular = xp.asarray(deltas(shape, {(0, 3, 0): 1.0}))  # frequency along y
    out = to_np(fsc.fsc_anisotropic("h", on_axis, on_axis.copy(), shape, cone_x, 0.3, rank=3))
    assert out.shape == (1, 5)
    np.testing.assert_array_equal(out[0], np.zeros(5))
    out = to_np(fsc.fsc_anisotropic("h", perpendicular, perpendicular.copy(), shape, cone_x, 0.3, rank=3))
    np.testing.assert_allclose(out[0], expected_shells(5, {3: 1.0}), atol=1e-6)


def test_pin_cone_direction_is_built_from_the_array_index(xp):
    """The frequencies (1, 0, 1) and (-1, 0, 1) are both at 45 degrees from the z axis, outside
    a cone of 0.3 rad around it, so both would be kept. The second one is stored at the index
    (7, 0, 1): its "direction" is (7, 0, 1) / sqrt(2), its cosine 4.95, and it is skipped."""
    shape = (8, 8, 8)
    cone_z = xp.asarray(np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))
    positive = xp.asarray(deltas(shape, {(1, 0, 1): 1.0}))
    negative = xp.asarray(deltas(shape, {(7, 0, 1): 1.0}))
    out = to_np(fsc.fsc_anisotropic("h", positive, positive.copy(), shape, cone_z, 0.3, rank=3))
    np.testing.assert_allclose(out[0], expected_shells(5, {1: 1.0, 2: 1.0}), atol=1e-6)
    out = to_np(fsc.fsc_anisotropic("h", negative, negative.copy(), shape, cone_z, 0.3, rank=3))
    np.testing.assert_array_equal(out[0], np.zeros(5))
    # The isotropic FSC sees both the same way.
    out = to_np(fsc.fsc_isotropic("h", negative, negative.copy(), shape, rank=3))
    np.testing.assert_allclose(out, expected_shells(5, {1: 1.0, 2: 1.0}), atol=1e-6)


@pytest.mark.parametrize("layout,index", [("h", (0, 0, 0)), ("hc", (4, 4, 0))])
def test_pin_zero_frequency_is_kept_in_every_cone(xp, layout, index):
    """At a zero radius the direction is not a number, the comparison is false and the element
    is not skipped, whatever the cone."""
    shape = (8, 8, 8)
    cones = xp.asarray(np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32))
    dc = xp.asarray(deltas(shape, {index: 2.0}))
    out = to_np(fsc.fsc_anisotropic(layout, dc, dc.copy(), shape, cones, 0.3, rank=3))
    for row in out:
        np.testing.assert_allclose(row, expected_shells(5, {0: 1.0}), atol=1e-6)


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
    with pytest.raises(ValueError):
        fsc.fsc_anisotropic("h", a, b, shape, [[1.0, 0.0]], 0.3, rank=3)
    with pytest.raises(ValueError):
        fsc.fsc_anisotropic("h", a, b, shape, np.zeros((2, 2, 3)), 0.3, rank=3)
    with pytest.raises(TypeError):
        fsc.fsc_anisotropic("h", a, b, shape, None, 0.3, rank=3)
    # Layouts are accepted by name or as h2h / hc2hc, in either case.
    one = to_np(fsc.fsc_isotropic("H2H", a, b, shape, rank=3))
    np.testing.assert_array_equal(to_np(fsc.fsc_isotropic("h", a, b, shape, rank=3)), one)
    np.testing.assert_array_equal(
        to_np(fsc.fsc_isotropic("hc2hc", a, b, shape, rank=3)),
        to_np(fsc.fsc_isotropic("hc", a, b, shape, rank=3)))
