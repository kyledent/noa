# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""lowpass(), highpass() and bandpass() against filters built here, one frequency at a time.

The reference loops over the elements of each layout, takes the norm of the normalised frequency
and evaluates the window definition with plain Python numbers. It shares no code with the library.
"""
import importlib
import itertools
import math

import numpy as np
import pytest
from conftest import to_np

# The module and one of its functions share a name: import the module by its full path.
bp = importlib.import_module("noa_python.signal.bandpass")

NAMES = ["h", "hc", "f", "fc"]
PAIRS = [(a, b) for a, b in itertools.product(NAMES, NAMES) if a[0] == b[0]]  # hx2hx and fx2fx
# (logical shape, rank): odd, even and size-1 axes, with and without batch axes.
CASES = [
    ((8,), 1), ((9,), 1), ((2, 8), 1),
    ((6, 8), 2), ((5, 7), 2), ((2, 6, 7), 2), ((1, 8), 2),
    ((4, 6, 8), 3), ((3, 5, 7), 3), ((2, 4, 5, 6), 3),
]
FILTERS = [
    ("lowpass", (0.4, 0.1)), ("lowpass", (0.25, 0.2)), ("lowpass", (0.3, 0.0)),
    ("highpass", (0.4, 0.1)), ("highpass", (0.2, 0.15)), ("highpass", (0.3, 0.0)),
    ("bandpass", (0.1, 0.1, 0.4, 0.1)), ("bandpass", (0.1, 0.1, 0.45, 0.05)),
    ("bandpass", (0.15, 0.0, 0.35, 0.0)), ("bandpass", (0.2, 0.0, 0.3, 0.1)),
]


def physical_shape(shape, name):
    return tuple(shape) if name[0] == "f" else tuple(shape[:-1]) + (shape[-1] // 2 + 1,)


def fftfreq_norms(shape, rank, src, dst):
    """|fftfreq| of every element of the ``src`` layout, stored where the ``dst`` layout keeps it."""
    nb = len(shape) - rank
    ranked = shape[nb:]
    half = src[0] == "h"
    out = np.empty(physical_shape(shape, dst))
    for index in np.ndindex(physical_shape(shape, src)):
        batch, idx = index[:nb], index[nb:]
        freq = []
        for a, (i, n) in enumerate(zip(idx, ranked)):
            if half and a == rank - 1:
                freq.append(i)
            elif src.endswith("c"):
                freq.append(i - n // 2)
            else:
                freq.append(i if i < (n + 1) // 2 else i - n)
        where = []
        for a, (k, n) in enumerate(zip(freq, ranked)):
            if half and a == rank - 1:
                where.append(k)
            elif dst.endswith("c"):
                where.append(k + n // 2)
            else:
                where.append(k % n)
        out[batch + tuple(where)] = math.sqrt(sum((k / n) ** 2 for k, n in zip(freq, ranked)))
    return out


# -- the definitions -----------------------------------------------------------------------------
def lowpass_window(f, cutoff, width):
    """1 up to the cutoff, a raised cosine down to 0 at cutoff + width; a step if there is no width."""
    if f <= cutoff:
        return 1.0
    if width <= 1e-6 or f >= cutoff + width:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (f - cutoff) / width))


def highpass_window(f, cutoff, width):
    """0 up to cutoff - width, a raised cosine up to 1 at the cutoff; a step if there is no width."""
    if f >= cutoff:
        return 1.0
    if width <= 1e-6 or f <= cutoff - width:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (cutoff - f) / width))


def definition(kind, params):
    """The window as a function of |fftfreq|, and the cutoffs at which it jumps."""
    if kind == "lowpass":
        return (lambda f: lowpass_window(f, *params)), ([params[0]] if params[1] <= 1e-6 else [])
    if kind == "highpass":
        return (lambda f: highpass_window(f, *params)), ([params[0]] if params[1] <= 1e-6 else [])
    h_cutoff, h_width, l_cutoff, l_width = params
    jumps = ([h_cutoff] if h_width <= 1e-6 else []) + ([l_cutoff] if l_width <= 1e-6 else [])
    return (lambda f: highpass_window(f, h_cutoff, h_width) * lowpass_window(f, l_cutoff, l_width)), jumps


def reference(kind, params, shape, rank, src, dst):
    """The expected filter, and a mask of the elements further than 1e-6 from a jump."""
    window, jumps = definition(kind, params)
    norms = fftfreq_norms(shape, rank, src, dst)
    expected = np.array([window(f) for f in norms.ravel()]).reshape(norms.shape)
    safe = np.ones(norms.shape, bool)
    for cutoff in jumps:
        safe &= np.abs(norms - cutoff) > 1e-6
    return expected, safe


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind,params", FILTERS)
@pytest.mark.parametrize("shape,rank", CASES)
def test_filter_matches_the_definition_in_every_layout(xp, shape, rank, kind, params, dtype):
    # Double: rounding, times the slope of the edge (at most pi / (2 * 0.05) here). Single: the
    # frequency carries ~1.5e-7, which the same slope turns into ~5e-6.
    atol = 1e-12 if dtype is np.float64 else 2e-5
    for src, dst in PAIRS:
        expected, safe = reference(kind, params, shape, rank, src, dst)
        got = getattr(bp, kind)(f"{src}2{dst}", None, shape, params, rank=rank, dtype=dtype, xp=xp)
        assert type(got) is xp.ndarray
        assert got.dtype == dtype
        assert got.shape == physical_shape(shape, dst)
        assert safe.mean() > 0.8
        np.testing.assert_allclose(to_np(got)[safe], expected[safe], atol=atol, err_msg=f"{src}2{dst}")
        assert to_np(got).min() >= 0 and to_np(got).max() <= 1


def test_control_another_edge_convention_is_detected(xp):
    """The comparison can fail: an edge centred on the cutoff, or falling from it, is another filter."""
    shape, cutoff, width = (64,), 0.25, 0.2
    got = to_np(bp.lowpass_1d("h", None, shape, (cutoff, width), dtype=np.float64, xp=xp))
    norms = fftfreq_norms(shape, 1, "h", "h")
    good = np.array([lowpass_window(f, cutoff, width) for f in norms])
    centred = np.array([lowpass_window(f, cutoff - width / 2, width) for f in norms])
    ending_at_cutoff = np.array([lowpass_window(f, cutoff - width, width) for f in norms])
    np.testing.assert_allclose(got, good, atol=1e-12)
    assert np.abs(got - centred).max() > 0.1
    assert np.abs(got - ending_at_cutoff).max() > 0.1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_edge_values_in_1d(xp, dtype):
    """Frequencies k / 8 and k / 16 are exact in binary, so pass band, stop band and midpoint are known."""
    mid = 1e-15 if dtype is np.float64 else 1e-7  # cos(pi / 2) in the working precision
    options = {"dtype": dtype, "xp": xp}

    def check(got, expected):
        got = to_np(got)
        assert got.dtype == dtype
        expected = np.asarray(expected, np.float64)
        exact = (expected == 0) | (expected == 1)
        np.testing.assert_array_equal(got[exact], expected[exact])  # pass band 1 and stop band 0, exactly
        np.testing.assert_allclose(got[~exact], expected[~exact], atol=mid)

    # fftfreq = [0, 0.125, 0.25, 0.375, 0.5]
    check(bp.lowpass_1d("h", None, (8,), (0.125, 0.25), **options), [1, 1, 0.5, 0, 0])
    check(bp.highpass_1d("h", None, (8,), (0.375, 0.25), **options), [0, 0, 0.5, 1, 1])
    # Hard edges: the cutoff itself is passed by both.
    check(bp.lowpass_1d("h", None, (8,), (0.25, 0.0), **options), [1, 1, 1, 0, 0])
    check(bp.highpass_1d("h", None, (8,), (0.25, 0.0), **options), [0, 0, 1, 1, 1])
    check(bp.bandpass_1d("h", None, (8,), (0.125, 0.125, 0.375, 0.125), **options), [0, 1, 1, 1, 0])
    check(bp.bandpass_1d("h", None, (8,), (0.125, 0.0, 0.375, 0.0), **options), [0, 1, 1, 1, 0])
    # fftfreq = k / 16. Highpass (cutoff 0.25, width 0.125) and lowpass (cutoff 0.375, width 0.125):
    # the midpoints of the edges fall on k = 3 and k = 7. Swapped parameters would not give this.
    got = bp.bandpass_1d("h", None, (16,), (0.25, 0.125, 0.375, 0.125), **options)
    check(got, [0, 0, 0, 0.5, 1, 1, 1, 0.5, 0])
    # Both edges 0.25 wide around a cutoff of 0.25: quarter points of the raised cosine.
    low, high = (1 - math.sqrt(0.5)) / 2, (1 + math.sqrt(0.5)) / 2
    got = to_np(bp.bandpass_1d("h", None, (16,), (0.25, 0.25, 0.25, 0.25), **options))
    assert got[0] == 0 and got[4] == 1 and got[8] == 0
    quarter_points = [0, low, 0.5, high, 1, high, 0.5, low, 0]
    np.testing.assert_allclose(got, quarter_points, atol=1e-6 if dtype is np.float32 else 1e-15)
    # The full layouts mirror it.
    full = to_np(bp.lowpass_1d("f", None, (8,), (0.125, 0.25), **options))
    check(full, [1, 1, 0.5, 0, 0, 0, 0.5, 1])
    centred = to_np(bp.lowpass_1d("fc", None, (8,), (0.125, 0.25), **options))
    check(centred, [0, 0, 0.5, 1, 1, 1, 0.5, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_edge_values_in_2d_on_a_3_4_5_triangle(xp, dtype):
    """At (ky, kx) = (3, 4) of a 16 x 16 transform the norm of the frequency is exactly 5 / 16."""
    shape = (16, 16)
    options = {"dtype": dtype, "xp": xp}
    low = to_np(bp.lowpass_2d("h", None, shape, (0.3125, 0.0), **options))
    assert low[3, 4] == 1 and low[13, 4] == 1 and low[4, 3] == 1 and low[0, 5] == 1 and low[5, 0] == 1
    assert low[4, 4] == 0 and low[3, 5] == 0 and low[0, 6] == 0
    high = to_np(bp.highpass_2d("h", None, shape, (0.3125, 0.0), **options))
    assert high[3, 4] == 1 and high[13, 4] == 1 and high[4, 4] == 1
    assert high[3, 3] == 0 and high[0, 4] == 0 and high[0, 0] == 0
    soft = to_np(bp.lowpass_2d("h", None, shape, (0.25, 0.125), **options))
    assert soft[0, 4] == 1 and soft[4, 0] == 1 and soft[0, 6] == 0 and soft[6, 0] == 0
    np.testing.assert_allclose(soft[[3, 13, 4], [4, 4, 3]], 0.5, atol=1e-15 if dtype is np.float64 else 1e-7)
    # In the centred half layout the same frequencies are at rows 8 + ky.
    centred = to_np(bp.lowpass_2d("hc", None, shape, (0.3125, 0.0), **options))
    assert centred[11, 4] == 1 and centred[5, 4] == 1 and centred[12, 4] == 0 and centred[8, 5] == 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("kind,params", [FILTERS[0], FILTERS[4], FILTERS[6], FILTERS[8]])
def test_filtering_an_input_multiplies_it_by_the_filter(xp, rng, kind, params, dtype):
    """noa's "on-the-fly" tests: input * filter, here in every layout that keeps its place."""
    real = np.float32 if dtype in (np.float32, np.complex64) else np.float64
    for shape, rank in (((2, 6, 8), 2), ((3, 9), 1), ((4, 5, 6), 3)):
        for name in NAMES:
            x = rng.uniform(-5, 5, physical_shape(shape, name))
            if np.issubdtype(dtype, np.complexfloating):
                x = x + 1j * rng.uniform(-5, 5, x.shape)
            x = x.astype(dtype)
            flt = to_np(getattr(bp, kind)(name, None, shape, params, rank=rank, dtype=real, xp=xp))
            got = getattr(bp, kind)(name, xp.asarray(x), shape, params, rank=rank)
            assert type(got) is xp.ndarray
            assert got.dtype == dtype
            np.testing.assert_allclose(to_np(got), x * flt, atol=1e-6)
            assert 0 < flt.sum() < flt.size


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_remapped_filters_agree(xp, dtype):
    """noa's "remap" tests, with numpy.fft.ifftshift as the remap."""
    runs = [
        (bp.lowpass_2d, (3, 12, 13), (0.4, 0.1), (1,)),
        (bp.highpass_1d, (2, 3, 9), (0.4, 0.1), ()),
        (bp.highpass_2d, (2, 8, 8), (0.4, 0.1), (1,)),
        (bp.bandpass_3d, (2, 6, 7, 8), bp.Bandpass(0.1, 0.1, 0.4, 0.1), (1, 2)),
    ]
    for function, shape, params, axes in runs:
        def back(a):
            return np.fft.ifftshift(a, axes=axes) if axes else a

        def filter_in(layout):
            return to_np(function(layout, None, shape, params, dtype=dtype, xp=xp))

        plain = filter_in("h2h")
        np.testing.assert_allclose(back(filter_in("h2hc")), plain, atol=1e-6)
        np.testing.assert_allclose(back(filter_in("hc2hc")), plain, atol=1e-6)
        np.testing.assert_allclose(filter_in("hc2h"), plain, atol=1e-6)
        assert 0 < plain.sum() < plain.size


def test_soft_or_hard_is_decided_as_in_noa(xp):
    options = {"dtype": np.float64, "xp": xp}
    # A width of at most 1e-6 is a hard edge.
    hard = to_np(bp.lowpass_1d("h", None, (64,), (0.3, 0.0), **options))
    np.testing.assert_array_equal(to_np(bp.lowpass_1d("h", None, (64,), (0.3, 1e-6), **options)), hard)
    # No frequency k / 64 is at 0.3, so the hard highpass is the complement of the hard lowpass.
    np.testing.assert_array_equal(to_np(bp.highpass_1d("h", None, (64,), (0.3, 5e-7), **options)), 1 - hard)
    soft = to_np(bp.lowpass_1d("h", None, (64,), (0.3, 0.1), **options))
    assert np.abs(soft - hard).max() > 0.1
    # bandpass() looks at the cutoffs, not at the widths: with both cutoffs at zero the widths are
    # ignored and only the zero frequency passes, where the soft windows would roll off from it.
    got = to_np(bp.bandpass_1d("h", None, (8,), (0.0, 0.1, 0.0, 0.3), **options))
    np.testing.assert_array_equal(got, [1, 0, 0, 0, 0])
    rolled_off = np.array([lowpass_window(k / 8, 0.0, 0.3) for k in range(5)])
    assert rolled_off[1] > 0.5 and rolled_off[2] > 0.05


def test_fftfreq_range_is_passed_on(xp):
    # Indices 0..4 now span [0, 0.25]: fftfreq = [0, 0.0625, 0.125, 0.1875, 0.25].
    got = bp.lowpass_1d("h", None, (8,), (0.125, 0.0), fftfreq_range=(0.0, 0.25, True), xp=xp)
    np.testing.assert_array_equal(to_np(got), [1, 1, 1, 0, 0])
    got = bp.bandpass_1d("h", None, (8,), (0.0625, 0.0, 0.1875, 0.0), fftfreq_range=(0.0, 0.25, True), xp=xp)
    np.testing.assert_array_equal(to_np(got), [0, 1, 1, 1, 0])


def test_parameter_types_defaults_and_named_ranks(xp, rng):
    shape = (2, 1, 6, 8)  # B, D, H, W: rank 2 under the BDHW convention
    got = bp.lowpass("h", None, shape, bp.Lowpass(0.3, 0.1), xp=xp)
    assert got.dtype == np.float32 and type(got) is xp.ndarray
    np.testing.assert_array_equal(to_np(got), to_np(bp.lowpass_2d("h", None, shape, (0.3, 0.1), xp=xp)))
    assert np.abs(to_np(got) - to_np(bp.lowpass_1d("h", None, shape, (0.3, 0.1), xp=xp))).max() > 0.1
    assert bp.Highpass is bp.Lowpass
    np.testing.assert_array_equal(
        to_np(bp.bandpass("h", None, shape, bp.Bandpass(0.1, 0.05, 0.3, 0.1), xp=xp)),
        to_np(bp.highpass("h", None, shape, bp.Highpass(0.1, 0.05), xp=xp))
        * to_np(bp.lowpass("h", None, shape, bp.Lowpass(0.3, 0.1), xp=xp)),
    )
    assert type(bp.lowpass_3d("h", None, shape, (0.3, 0.1))) is np.ndarray  # the default backend
    x = xp.asarray(rng.normal(size=(6, 5)) + 1j * rng.normal(size=(6, 5)))
    out = bp.highpass_2d("h", x, (6, 8), (0.2, 0.1))
    assert out.dtype == np.complex128
    assert to_np(out)[0, 0] == 0
    out[...] = 0
    assert float(abs(x).sum()) > 0


def test_errors(xp):
    x = xp.zeros((6, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="hx2hx or fx2fx"):
        bp.lowpass("f2h", x, (6, 8), (0.3, 0.1), rank=2)
    with pytest.raises(ValueError, match="ambiguous"):
        bp.lowpass("f", x, (6, 8), (0.3, 0.1))
    with pytest.raises(ValueError, match="expected to have"):
        bp.bandpass_2d("h", x, (6, 8), (0.1, 0.1, 0.3, 0.1))
    with pytest.raises(TypeError):
        bp.lowpass_2d("f", x, (6, 8), (0.1, 0.1, 0.3))
    with pytest.raises(TypeError):
        bp.bandpass_2d("f", x, (6, 8), (0.1, 0.1))
