# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""phase_shift() against numpy.roll, closed-form shifted images and a loop over frequencies.

The references share no code with the library: spectra and layouts are made with numpy.fft, and
the per-element reference is written here from the definition, exp(-2 pi i dot(shift, fftfreq)).
"""
import cmath
import importlib
import itertools
import math

import numpy as np
import pytest
from conftest import to_np

# The module and its main function share a name: import the module by its full path.
ps = importlib.import_module("noa_python.signal.phase_shift")

NAMES = ["h", "hc", "f", "fc"]
PAIRS = [(a, b) for a, b in itertools.product(NAMES, NAMES) if a[0] == b[0]]  # hx2hx and fx2fx
REAL_OF = {np.complex64: np.float32, np.complex128: np.float64}


def ranked_axes(ndim, rank):
    return tuple(range(ndim - rank, ndim))


def shifted(a, axes, inverse=False):
    if not axes:
        return a
    return np.fft.ifftshift(a, axes=axes) if inverse else np.fft.fftshift(a, axes=axes)


def spectrum(img, rank, name):
    """Unnormalised spectrum of a real array in the layout ``name``, with numpy.fft alone."""
    axes = ranked_axes(img.ndim, rank)
    if name[0] == "f":
        s = np.fft.fftn(img, axes=axes)
        return shifted(s, axes) if name == "fc" else s
    s = np.fft.rfftn(img, axes=axes)
    return shifted(s, axes[:-1]) if name == "hc" else s


def image(spec, shape, rank, name):
    """Inverse of :func:`spectrum`. The full layouts return the real part."""
    axes = ranked_axes(len(shape), rank)
    if name[0] == "f":
        s = shifted(spec, axes, inverse=True) if name == "fc" else spec
        return np.fft.ifftn(s, axes=axes).real
    s = shifted(spec, axes[:-1], inverse=True) if name == "hc" else spec
    return np.fft.irfftn(s, s=[shape[a] for a in axes], axes=axes)


def relayout(spec, rank, src, dst):
    """Move a spectrum between the centred and non-centred layout of the same kind, with numpy."""
    axes = ranked_axes(spec.ndim, rank)
    axes = axes if src[0] == "f" else axes[:-1]
    if src.endswith("c") == dst.endswith("c"):
        return spec
    return shifted(spec, axes, inverse=src.endswith("c"))


def random_complex(rng, shape, dtype):
    return (rng.uniform(-1, 2, shape) + 1j * rng.uniform(-1, 2, shape)).astype(dtype)


def physical_shape(shape, name):
    return tuple(shape) if name[0] == "f" else tuple(shape[:-1]) + (shape[-1] // 2 + 1,)


def loop_reference(x, shape, rank, src, dst, shifts, cutoff):
    """The definition, one element at a time, in double precision.

    Returns the expected output and a mask of the elements that are not within 1e-6 of the
    cutoff, where single and double precision may legitimately disagree on which side they are.
    """
    nb = len(shape) - rank
    ranked = shape[nb:]
    half = src[0] == "h"
    out = np.empty(x.shape, np.complex128)
    safe = np.ones(x.shape, bool)
    shifts = np.asarray(shifts, np.float64)
    for index in np.ndindex(x.shape):
        batch, idx = index[:nb], index[nb:]
        s = shifts[batch] if shifts.ndim > 1 else shifts
        freq = []
        for a, (i, n) in enumerate(zip(idx, ranked)):
            if half and a == rank - 1:
                freq.append(i)
            elif src.endswith("c"):
                freq.append(i - n // 2)
            else:
                freq.append(i if i < (n + 1) // 2 else i - n)
        f = [k / n for k, n in zip(freq, ranked)]
        sqd = sum(v * v for v in f)
        value = complex(x[index])
        if sqd <= cutoff * cutoff:
            value *= cmath.exp(-2j * math.pi * sum(float(si) * fi for si, fi in zip(s, f)))
        where = []
        for a, (k, n) in enumerate(zip(freq, ranked)):
            if half and a == rank - 1:
                where.append(k)
            elif dst.endswith("c"):
                where.append(k + n // 2)
            else:
                where.append(k % n)
        out[batch + tuple(where)] = value
        safe[batch + tuple(where)] = abs(sqd - cutoff * cutoff) > 1e-6
    return out, safe


# (logical shape, rank, integer shift): odd, even and size-1 axes, with and without batch axes.
ROLL_CASES = [
    ((8,), 1, [3]), ((9,), 1, [-2]), ((3, 8), 1, [5]), ((2, 3, 7), 1, [-11]),
    ((6, 8), 2, [2, -3]), ((5, 7), 2, [-1, 4]), ((6, 7), 2, [3, 1]), ((2, 5, 8), 2, [1, 2]),
    ((1, 8), 2, [0, 3]), ((2, 3, 5, 6), 2, [-2, 7]),
    ((4, 6, 8), 3, [1, -2, 3]), ((5, 7, 9), 3, [-2, 3, 4]), ((2, 4, 5, 6), 3, [3, 0, -1]),
    ((2, 1, 6, 8), 3, [0, 2, 5]),
]


@pytest.mark.parametrize("shift_kind", ["list", "float64", "float32"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape,rank,shift", ROLL_CASES)
def test_integer_shift_is_a_roll_through_every_layout_pair(xp, rng, shape, rank, shift, dtype, shift_kind):
    img = rng.normal(size=shape)
    expected = np.roll(img, shift, axis=ranked_axes(len(shape), rank))
    shifts = shift if shift_kind == "list" else np.asarray(shift, dtype=shift_kind)
    # Double precision throughout: rounding only. Otherwise the phase, up to ~50 rad here, is
    # rounded to single precision (4e-6 rad) and multiplies spectrum values of up to ~50.
    exact = dtype is np.complex128 and shift_kind != "float32"
    atol = 1e-11 if exact else 2e-4
    for src, dst in PAIRS:
        x = xp.asarray(spectrum(img, rank, src).astype(dtype))
        got = ps.phase_shift(f"{src}2{dst}", x, shape, shifts)
        assert type(got) is xp.ndarray
        assert got.dtype == dtype
        assert got.shape == physical_shape(shape, dst)
        back = image(to_np(got).astype(np.complex128), shape, rank, dst)
        np.testing.assert_allclose(back, expected, atol=atol, err_msg=f"{src}2{dst}")


def test_control_wrong_sign_or_axis_order_is_not_the_roll(xp, rng):
    """The roll test can fail: the opposite shift and the swapped axes give other images."""
    shape, shift = (6, 8), [2, -3]
    img = rng.normal(size=shape)
    x = xp.asarray(spectrum(img, 2, "h"))
    back = image(to_np(ps.phase_shift("h", x, shape, shift)), shape, 2, "h")
    np.testing.assert_allclose(back, np.roll(img, shift, axis=(0, 1)), atol=1e-11)
    assert np.abs(back - np.roll(img, [-2, 3], axis=(0, 1))).max() > 0.5
    assert np.abs(back - np.roll(img, [-3, 2], axis=(0, 1))).max() > 0.5


LOOP_CASES = [
    ((8,), 1), ((9,), 1), ((3, 6), 1),
    ((6, 8), 2), ((5, 7), 2), ((2, 6, 7), 2), ((2, 3, 5, 6), 2), ((1, 8), 2),
    ((4, 6, 8), 3), ((3, 5, 7), 3), ((2, 4, 5, 6), 3),
]


@pytest.mark.parametrize("cutoff", [1.0, 0.3])
@pytest.mark.parametrize("per_batch", [False, True])
@pytest.mark.parametrize("dtype,shift_dtype", [
    (np.complex128, np.float64), (np.complex64, np.float32), (np.complex64, np.float64),
    (np.complex128, np.float32),
])
@pytest.mark.parametrize("shape,rank", LOOP_CASES)
def test_matches_the_definition_per_element(xp, rng, shape, rank, dtype, shift_dtype, per_batch, cutoff):
    batch = shape[: len(shape) - rank]
    shifts = rng.uniform(-4, 4, (batch + (rank,)) if per_batch else (rank,)).astype(shift_dtype)
    # Double: rounding. Single: the phase (up to ~40 rad) is rounded to 4e-6 rad, values are <= 3.
    atol = 1e-11 if (dtype is np.complex128 and shift_dtype is np.float64) else 1e-4
    for src, dst in PAIRS:
        x = random_complex(rng, physical_shape(shape, src), dtype)
        expected, safe = loop_reference(x, shape, rank, src, dst, shifts, cutoff)
        given = xp.asarray(shifts) if per_batch else shifts
        got = ps.phase_shift(f"{src}2{dst}", xp.asarray(x), shape, given, cutoff)
        assert got.dtype == dtype
        assert safe.mean() > 0.9
        np.testing.assert_allclose(to_np(got)[safe], expected[safe], atol=atol, err_msg=f"{src}2{dst}")


def band_limited(shape, components, offset):
    """A sum of cosines of whole frequencies, evaluated at positions moved by ``offset``."""
    grids = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    out = np.full(shape, 0.7)
    for amplitude, phase, ks in components:
        arg = sum(2 * np.pi * k * (g - o) / n for k, g, o, n in zip(ks, grids, offset, shape))
        out += amplitude * np.cos(arg + phase)
    return out


BAND_LIMITED_CASES = [
    ((16,), [(1.0, 0.3, (1,)), (0.5, 1.1, (5,)), (0.8, -2.0, (7,))], [2.37]),
    ((15,), [(1.0, 0.3, (2,)), (0.6, 0.9, (7,))], [-0.41]),
    ((12, 15), [(1.0, 0.2, (1, 2)), (0.7, 1.0, (-3, 1)), (0.4, -0.5, (0, 4)), (0.9, 2.0, (2, 0)),
                (0.3, 0.1, (5, -6))], [1.37, -2.61]),
    ((6, 8, 9), [(1.0, 0.4, (1, 2, 3)), (0.6, -1.2, (-2, 3, -4)), (0.5, 0.8, (0, -1, 2))], [0.25, -1.6, 3.3]),
]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape,components,shift", BAND_LIMITED_CASES)
def test_subpixel_shift_of_a_band_limited_image_is_the_shifted_image(xp, shape, components, shift, dtype):
    rank = len(shape)
    img = band_limited(shape, components, [0.0] * rank)
    expected = band_limited(shape, components, shift)
    assert np.abs(expected - img).max() > 0.1
    # No Nyquist content, so the shift is exact: rounding in double, 1e-4 in single (as above).
    atol = 1e-11 if dtype is np.complex128 else 1e-4
    for src, dst in PAIRS:
        x = xp.asarray(spectrum(img, rank, src).astype(dtype))
        got = ps.phase_shift(f"{src}2{dst}", x, shape, shift)
        back = image(to_np(got).astype(np.complex128), shape, rank, dst)
        np.testing.assert_allclose(back, expected, atol=atol, err_msg=f"{src}2{dst}")


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape,shift", [
    ((8,), [2.3]), ((2, 9), [-0.7]), ((6, 8), [1.25, -3.6]), ((2, 5, 6), [0.4, 2.9]),
    ((4, 6, 8), [-1.1, 0.6, 2.2]),
])
def test_shift_then_opposite_shift_is_the_identity(xp, rng, shape, shift, dtype):
    for name in NAMES:
        other = name + "c" if not name.endswith("c") else name[:-1]
        x = random_complex(rng, physical_shape(shape, name), dtype)
        negated = [-s for s in shift]
        there = ps.phase_shift(name, xp.asarray(x), shape, shift)
        back = ps.phase_shift(name, there, shape, negated)
        # |factor|^2 = cos^2 + sin^2 = 1 to two ULPs, and cos/sin of -p are exact mirrors of p.
        atol = 1e-13 if dtype is np.complex128 else 1e-5
        np.testing.assert_allclose(to_np(back), x, atol=atol)
        assert np.abs(to_np(there) - x).max() > 0.1
        # The same through the other layout and back.
        there = ps.phase_shift(f"{name}2{other}", xp.asarray(x), shape, shift)
        back = ps.phase_shift(f"{other}2{name}", there, shape, negated)
        np.testing.assert_allclose(to_np(back), x, atol=atol)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape,rank", [
    ((2, 3, 6, 7), 2), ((4, 8), 1), ((3, 4, 5, 6), 3), ((2, 3, 4, 5, 6), 3),
])
def test_an_array_of_shifts_is_one_call_per_batch(xp, rng, shape, rank, dtype):
    """noa's "batch" tests: per-batch shifts against a loop of single shifts."""
    batch = shape[: len(shape) - rank]
    real = REAL_OF[dtype]
    shifts = rng.uniform(-30, 30, batch + (rank,)).astype(real)
    for layout in ("h", "h2hc", "fc2f"):
        src = layout.split("2")[0]
        x = random_complex(rng, physical_shape(shape, src), dtype)
        got = ps.phase_shift(layout, xp.asarray(x), shape, xp.asarray(shifts))
        for b in np.ndindex(batch):
            one = ps.phase_shift(layout, xp.asarray(x[b]), shape[len(batch):], shifts[b])
            # The same arithmetic; only sin/cos may differ by an ULP between the two array shapes.
            np.testing.assert_allclose(to_np(got)[b], to_np(one), atol=1e-5 if real is np.float32 else 1e-12)
        # Nested sequences are accepted as an array of shifts too (double-precision frequencies).
        listed = ps.phase_shift(layout, xp.asarray(x), shape, shifts.tolist())
        # Single-precision frequencies put ~1e-4 rad on a phase of up to ~280 rad; values are <= 3.
        np.testing.assert_allclose(to_np(listed), to_np(got), atol=2e-3 if real is np.float32 else 1e-12)


def test_the_input_is_broadcast_over_the_batches(xp, rng):
    shape = (3, 6, 8)
    x = random_complex(rng, (1, 6, 5), np.complex128)
    shifts = rng.uniform(-3, 3, (3, 2))
    got = ps.phase_shift_2d("h", xp.asarray(x), shape, xp.asarray(shifts))
    assert got.shape == (3, 6, 5)
    for b in range(3):
        one = ps.phase_shift_2d("h", xp.asarray(x[0]), shape[1:], shifts[b])
        np.testing.assert_allclose(to_np(got)[b], to_np(one), atol=1e-13)
    with pytest.raises(ValueError, match="broadcast"):
        ps.phase_shift_2d("h", xp.asarray(x[:, :, :4]), shape, xp.asarray(shifts))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_remap_agrees_with_shifting_then_remapping(xp, rng, dtype):
    """noa's "remap" tests: shift (31.5, -15.2), cutoff 0.5, even sizes."""
    for shape, shift in (((3, 32, 36), [31.5, -15.2]), ((2, 8, 10, 12), [31.5, -15.2, 25.8])):
        rank = len(shift)
        axes = ranked_axes(len(shape), rank)[:-1]
        x = random_complex(rng, physical_shape(shape, "h"), dtype)
        plain = to_np(ps.phase_shift("h2h", xp.asarray(x), shape, shift, 0.5))
        centred = to_np(ps.phase_shift("h2hc", xp.asarray(x), shape, shift, 0.5))
        np.testing.assert_allclose(centred, np.fft.fftshift(plain, axes=axes), atol=1e-5)
        from_centred = ps.phase_shift("hc2h", xp.asarray(np.fft.fftshift(x, axes=axes)), shape, shift, 0.5)
        np.testing.assert_allclose(to_np(from_centred), plain, atol=1e-5)
        assert np.abs(plain - x).max() > 0.1


@pytest.mark.parametrize("shape,rank", [
    ((8,), 1), ((9,), 1), ((6, 8), 2), ((5, 7), 2), ((2, 6, 7), 2), ((4, 6, 8), 3), ((3, 5, 4), 3),
])
def test_half_size_shift_multiplies_by_plus_or_minus_one_exactly(xp, rng, shape, rank):
    ranked = shape[len(shape) - rank:]
    half_shift = [n / 2 for n in ranked]
    for src, dst in PAIRS:
        x = random_complex(rng, physical_shape(shape, src), np.complex64)
        # (-1) ** (sum of the frequencies), built by the same loop as the general reference.
        ones = np.ones(x.shape, np.complex128)
        expected_sign, _ = loop_reference(ones, shape, rank, src, dst, half_shift, 1.0)
        expected_sign = np.rint(expected_sign.real)
        assert set(np.unique(expected_sign)) <= {-1.0, 1.0}
        moved = relayout(x, rank, src, dst)
        for sign_of_shift in (1, -1):
            signed = [sign_of_shift * s for s in half_shift]
            got = ps.phase_shift(f"{src}2{dst}", xp.asarray(x), shape, signed)
            np.testing.assert_array_equal(to_np(got), moved * expected_sign.astype(np.float32))
        factors = ps.phase_shift(f"{src}2{dst}", None, shape, half_shift, xp=xp)
        np.testing.assert_array_equal(to_np(factors), expected_sign.astype(np.complex64))


def test_half_size_shortcut_ignores_cutoffs_of_at_least_sqrt_half_as_in_noa(xp, rng):
    """In 3-D, frequencies beyond a cutoff in [sqrt(0.5), sqrt(0.75)) are still shifted by the shortcut."""
    shape, shift = (4, 4, 6), [2.0, 2.0, 3.0]
    x = random_complex(rng, physical_shape(shape, "h"), np.complex128)
    corner = (2, 2, 3)  # fftfreq (0.5, 0.5, 0.5), norm 0.866; the sum of the frequencies is odd
    shortcut = to_np(ps.phase_shift("h", xp.asarray(x), shape, shift, 0.75))
    assert shortcut[corner] == -x[corner]
    general = to_np(ps.phase_shift("h", xp.asarray(x), shape, shift, 0.70))
    assert general[corner] == x[corner]
    inside = (1, 0, 0)  # fftfreq (0.25, 0, 0): shifted either way
    np.testing.assert_allclose(general[inside], -x[inside], atol=1e-13)
    assert shortcut[inside] == -x[inside]


def test_zero_shift_returns_an_unmodified_copy(xp, rng):
    shape = (2, 6, 8)
    x = random_complex(rng, physical_shape(shape, "h"), np.complex64)
    xd = xp.asarray(x)
    for shift in ([0.0, 0.0], np.zeros(2, np.float32), [5e-7, -5e-7]):
        got = ps.phase_shift("h", xd, shape, shift, 0.1)
        np.testing.assert_array_equal(to_np(got), x)
        got[...] = 0
        np.testing.assert_array_equal(to_np(xd), x)
    got = ps.phase_shift("h2hc", xd, shape, [0.0, 0.0])
    np.testing.assert_array_equal(to_np(got), np.fft.fftshift(x, axes=(1,)))
    ones = ps.phase_shift("f2fc", None, shape, [0.0, 0.0], xp=xp)
    assert ones.dtype == np.complex64 and ones.shape == shape
    np.testing.assert_array_equal(to_np(ones), np.ones(shape, np.complex64))
    # A cutoff of zero leaves everything but the zero frequency alone, whose factor is 1.
    got = ps.phase_shift("h", xd, shape, [1.5, -2.5], 0.0)
    np.testing.assert_array_equal(to_np(got), x)


@pytest.mark.parametrize("dtype", [None, np.complex64, np.complex128])
def test_without_input_the_phase_factors_are_returned(xp, rng, dtype):
    shape, shift = (2, 5, 8), [1.3, -0.6]
    expected_dtype = np.complex64 if dtype is None else dtype
    for src, dst in PAIRS:
        layout = f"{src}2{dst}"
        options = {} if dtype is None else {"dtype": dtype}
        got = ps.phase_shift(layout, None, shape, shift, 0.4, xp=xp, **options)
        assert type(got) is xp.ndarray
        assert got.dtype == expected_dtype
        assert got.shape == physical_shape(shape, dst)
        ones = xp.ones(physical_shape(shape, src), dtype=expected_dtype)
        np.testing.assert_array_equal(to_np(got), to_np(ps.phase_shift(layout, ones, shape, shift, 0.4)))
        expected, safe = loop_reference(np.ones(physical_shape(shape, src)), shape, 2, src, dst, shift, 0.4)
        np.testing.assert_allclose(to_np(got)[safe], expected[safe], atol=1e-5)
    # Per-batch shifts without an input: the backend is the one of the shifts.
    shifts = xp.asarray(rng.uniform(-2, 2, (2, 2)))
    got = ps.phase_shift("h", None, shape, shifts, dtype=np.complex128)
    assert type(got) is xp.ndarray
    expected, _ = loop_reference(np.ones(physical_shape(shape, "h")), shape, 2, "h", "h", to_np(shifts), 1.0)
    np.testing.assert_allclose(to_np(got), expected, atol=1e-12)


def test_the_shifts_set_the_rank(xp, rng):
    """A DHW array with 2-D shifts is a stack of HW transforms; with a number, of W transforms."""
    shape = (4, 6, 8)
    img = rng.normal(size=shape)
    x = xp.asarray(spectrum(img, 2, "h"))
    back = image(to_np(ps.phase_shift("h", x, shape, [1, 2])), shape, 2, "h")
    np.testing.assert_allclose(back, np.roll(img, [1, 2], axis=(1, 2)), atol=1e-11)
    x = xp.asarray(spectrum(img, 1, "h"))
    for one_d in (3, 3.0, [3], np.float64(3)):
        back = image(to_np(ps.phase_shift("h", x, shape, one_d)), shape, 1, "h")
        np.testing.assert_allclose(back, np.roll(img, 3, axis=2), atol=1e-11)
    back = image(to_np(ps.phase_shift_1d("h", x, shape, 3)), shape, 1, "h")
    np.testing.assert_allclose(back, np.roll(img, 3, axis=2), atol=1e-11)
    x = xp.asarray(spectrum(img, 3, "f"))
    back = image(to_np(ps.phase_shift_3d("f", x, shape, [1, 2, 3])), shape, 3, "f")
    np.testing.assert_allclose(back, np.roll(img, [1, 2, 3], axis=(0, 1, 2)), atol=1e-11)


def test_errors(xp, rng):
    shape = (2, 6, 8)
    x = xp.asarray(random_complex(rng, (2, 6, 5), np.complex64))
    with pytest.raises(ValueError, match="hx2hx or fx2fx"):
        ps.phase_shift("h2f", x, shape, [1.0, 2.0])
    with pytest.raises(TypeError, match="complex"):
        ps.phase_shift("h", x.real, shape, [1.0, 2.0])
    with pytest.raises(ValueError, match="expected to have"):
        ps.phase_shift("h", x[0], shape, [1.0, 2.0])
    with pytest.raises(ValueError, match="broadcast"):
        ps.phase_shift("f", x, shape, [1.0, 2.0])
    with pytest.raises(ValueError, match="expected shape of the shifts"):
        ps.phase_shift("h", x, shape, xp.zeros((3, 2)))
    with pytest.raises(ValueError, match="1, 2 or 3 values"):
        ps.phase_shift("h", x, shape, [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="need at least"):
        ps.phase_shift("h", x[0, 0], (8,), [1.0, 2.0])
    with pytest.raises(ValueError, match="expects 2"):
        ps.phase_shift_2d("h", x, shape, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="expects 3"):
        ps.phase_shift_3d("h", x, shape, [1.0, 2.0])
    with pytest.raises(ValueError, match="dtype="):
        ps.phase_shift("h", x, shape, [1.0, 2.0], dtype=np.complex64)
    with pytest.raises(TypeError, match="complex"):
        ps.phase_shift("h", None, shape, [1.0, 2.0], dtype=np.float32, xp=xp)
    if xp is not np:
        with pytest.raises(TypeError, match="same backend"):
            ps.phase_shift("h", x, shape, np.zeros((2, 2)))
