# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""filter_spectrum() against a loop over the elements of each layout, written from the definition.

The reference finds the frequency of every input element, evaluates the filter there with plain
Python numbers and writes the product where the output layout keeps that frequency. It shares no
code with the library.
"""
import importlib
import itertools

import numpy as np
import pytest
from conftest import to_np

# The module and its main function share a name: import the module by its full path.
fs = importlib.import_module("noa_python.signal.filter_spectrum")

NAMES = ["h", "hc", "f", "fc"]
PAIRS = [(a, b) for a, b in itertools.product(NAMES, NAMES) if a[0] == b[0]]  # hx2hx and fx2fx
# (logical shape, rank): odd, even and size-1 axes, with and without batch axes.
CASES = [
    ((8,), 1), ((9,), 1), ((3, 8), 1),
    ((6, 8), 2), ((5, 7), 2), ((2, 6, 7), 2), ((1, 8), 2),
    ((4, 6, 8), 3), ((3, 5, 7), 3), ((2, 4, 5, 6), 3),
]
WEIGHTS = (2.0, -3.0, 5.0)


def ramp(fftfreq):
    """A filter that tells the axes apart and is odd in each: works on numbers and on arrays."""
    out = 1.0 + 0.5 * fftfreq[-1] * fftfreq[-1]
    for weight, component in zip(WEIGHTS, fftfreq):
        out = out + weight * component
    return out


def physical_shape(shape, name):
    return tuple(shape) if name[0] == "f" else tuple(shape[:-1]) + (shape[-1] // 2 + 1,)


def random_array(rng, shape, dtype):
    x = rng.uniform(-1, 1, shape)
    if np.issubdtype(dtype, np.complexfloating):
        x = x + 1j * rng.uniform(-1, 1, shape)
    return x.astype(dtype)


def loop_reference(
    x, shape, rank, src, dst, value_of, fftfreq_range=(0.0, -1.0, True), centre=lambda n: n // 2
):
    """out[where the output keeps the frequency] = x[index] * value_of(fftfreq, batch indices).

    The frequency along an axis of size n is ``k * step (+ start if rank 1)``, with
    ``step = (stop - start) / max(1, n // 2 + 1 - endpoint)`` and ``stop = (n // 2) / n`` when it
    is given as <= 0: ``k / n`` for the default range.
    """
    nb = len(shape) - rank
    ranked = shape[nb:]
    half = src[0] == "h"
    start, stop, endpoint = fftfreq_range
    steps = []
    for n in ranked:
        end = (n // 2) / n if stop <= 0 else stop
        steps.append((end - start) / max(1, n // 2 + 1 - int(endpoint)))
    out = np.empty(x.shape, np.complex128)
    for index in np.ndindex(x.shape):
        batch, idx = index[:nb], index[nb:]
        freq = []
        for a, (i, n) in enumerate(zip(idx, ranked)):
            if half and a == rank - 1:
                freq.append(i)
            elif src.endswith("c"):
                freq.append(i - centre(n))
            else:
                freq.append(i if i < (n + 1) // 2 else i - n)
        fftfreq = [k * step for k, step in zip(freq, steps)]
        if rank == 1:
            fftfreq[0] += start
        where = []
        for a, (k, n) in enumerate(zip(freq, ranked)):
            if half and a == rank - 1:
                where.append(k)
            elif dst.endswith("c"):
                where.append(k + centre(n))
            else:
                where.append(k % n)
        out[batch + tuple(where)] = complex(x[index]) * value_of(fftfreq, batch)
    return out


def assert_matches(got, expected, atol, err_msg=""):
    got = to_np(got)
    if got.dtype.kind != "c":
        assert np.abs(expected.imag).max() == 0
        expected = expected.real
    np.testing.assert_allclose(got, expected, atol=atol, err_msg=err_msg)


def tolerance(dtype):
    # Values are below ~10. Double: rounding. Single: frequencies and products carry a few ULPs
    # (1e-7 relative).
    return 1e-12 if np.dtype(dtype) in (np.dtype(np.float64), np.dtype(np.complex128)) else 1e-4


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("shape,rank", CASES)
def test_filter_is_applied_at_the_frequency_of_each_element(xp, rng, shape, rank, dtype):
    for src, dst in PAIRS:
        x = random_array(rng, physical_shape(shape, src), dtype)
        got = fs.filter_spectrum(f"{src}2{dst}", xp.asarray(x), shape, ramp, rank=rank)
        assert type(got) is xp.ndarray
        assert got.dtype == dtype
        assert got.shape == physical_shape(shape, dst)
        expected = loop_reference(x, shape, rank, src, dst, lambda f, b: ramp(f))
        assert_matches(got, expected, tolerance(dtype), f"{src}2{dst}")


def test_control_wrong_centre_or_layout_is_detected(xp, rng):
    """The comparison can fail: a centre of (n - 1) // 2, or the wrong layout, gives another array."""
    shape, rank = (4, 8), 2
    x = random_array(rng, shape, np.float64)
    got = fs.filter_spectrum("fc", xp.asarray(x), shape, ramp, rank=rank)
    good = loop_reference(x, shape, rank, "fc", "fc", lambda f, b: ramp(f))
    bad = loop_reference(x, shape, rank, "fc", "fc", lambda f, b: ramp(f), centre=lambda n: (n - 1) // 2)
    assert_matches(got, good, 1e-12)
    # One index off, the filter changes by 2/4 - 3/8 + (fx + 1/16) / 8 >= 0.07 everywhere.
    assert np.abs(to_np(got) - bad.real).max() > 0.02
    as_if_not_centred = fs.filter_spectrum("f", xp.asarray(x), shape, ramp, rank=rank)
    assert np.abs(to_np(got) - to_np(as_if_not_centred)).max() > 0.1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout,shape,rank", [
    ("hc", (2, 4, 6, 9), 3), ("h", (2, 4, 6, 9), 3), ("f", (4, 6, 9), 3), ("fc", (2, 4, 6, 9), 3),
    ("fc2f", (5, 8), 2), ("h2hc", (3, 5, 8), 2), ("f", (2, 7), 1), ("hc", (8,), 1),
])
def test_filter_receives_one_fftfreq_array_per_axis_in_zyx_order(xp, rng, layout, shape, rank, dtype):
    src = layout.split("2")[0]
    ranked = shape[len(shape) - rank:]
    seen = {}

    def spy(fftfreq):
        seen["fftfreq"] = fftfreq
        return fftfreq[0] * 0 + 2

    x = random_array(rng, physical_shape(shape, src), dtype)
    got = fs.filter_spectrum(layout, xp.asarray(x), shape, spy, rank=rank)
    assert got.dtype == dtype
    fftfreq = seen["fftfreq"]
    assert isinstance(fftfreq, tuple) and len(fftfreq) == rank
    for axis, (f, n) in enumerate(zip(fftfreq, ranked)):
        assert type(f) is xp.ndarray
        assert f.dtype == dtype
        if src[0] == "h" and axis == rank - 1:
            expected = np.arange(n // 2 + 1) / n
        else:
            expected = np.fft.fftfreq(n)  # numpy's own definition of the non-centred order
            if src.endswith("c"):
                expected = np.fft.fftshift(expected)
        assert f.shape == (1,) * axis + (expected.size,) + (1,) * (rank - 1 - axis)
        # Single precision: (n // 2) / n / (n // 2) * k is within two ULPs of k / n.
        np.testing.assert_allclose(to_np(f).ravel(), expected, atol=1e-15 if dtype is np.float64 else 2e-7)
    # fftfreq_dtype overrides the precision of the frequencies, not of the result.
    got = fs.filter_spectrum(layout, xp.asarray(x), shape, spy, rank=rank, fftfreq_dtype=np.float64)
    assert seen["fftfreq"][0].dtype == np.float64
    assert got.dtype == dtype


def test_batch_indices_are_passed_in_the_form_the_filter_asks_for(xp, rng):
    def scale(batch):
        return 1 + batch[0] + 10 * batch[1]

    def with_vector(fftfreq, batch):
        assert isinstance(batch, tuple) and len(batch) == 2
        return (1.0 + fftfreq[-1]) * scale(batch)

    def with_indices(fftfreq, b0, b1):
        return (1.0 + fftfreq[-1]) * scale((b0, b1))

    def with_varargs(fftfreq, *batch):
        assert len(batch) == 2
        return (1.0 + fftfreq[-1]) * scale(batch)

    for shape, rank in (((2, 3, 6, 8), 2), ((2, 3, 7), 1)):
        for layout in ("h2hc", "fc2f"):
            src, dst = layout.split("2")
            x = random_array(rng, physical_shape(shape, src), np.float32)
            expected = loop_reference(x, shape, rank, src, dst, lambda f, b: (1.0 + f[-1]) * scale(b))
            for flt in (with_vector, with_indices, with_varargs):
                got = fs.filter_spectrum(layout, xp.asarray(x), shape, flt, rank=rank)
                assert got.dtype == np.float32
                assert_matches(got, expected, 1e-4, f"{layout} {flt.__name__}")

    # One batch axis: the two-parameter form receives a tuple of one index array, as noa's Vec<Index, 1>.
    shape = (3, 8)
    x = random_array(rng, shape, np.float64)

    def one_batch_axis(fftfreq, batch):
        assert isinstance(batch, tuple) and len(batch) == 1
        assert batch[0].shape == (3, 1) and batch[0].dtype == np.int64
        return fftfreq[0] + batch[0]

    got = fs.filter_spectrum_1d("f", xp.asarray(x), shape, one_batch_axis)
    assert_matches(got, loop_reference(x, shape, 1, "f", "f", lambda f, b: f[0] + b[0]), 1e-12)

    # No batch axis: an empty tuple.
    got = fs.filter_spectrum_1d("f", xp.asarray(x[0]), (8,), lambda f, batch: f[0] + 1 + len(batch))
    assert_matches(got, loop_reference(x[0], (8,), 1, "f", "f", lambda f, b: f[0] + 1), 1e-12)

    with pytest.raises(TypeError, match="batch indices"):
        fs.filter_spectrum_1d("f", xp.asarray(x), shape, lambda fftfreq, a, b, c: fftfreq[0])


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
@pytest.mark.parametrize("fftfreq_range", [
    (0.1, 0.4, True), (0.0, 0.25, False), (0.05, -1.0, True), (0.0, 0.5, True),
])
def test_fftfreq_range_rank_1(xp, rng, fftfreq_range, dtype):
    def flt(fftfreq):
        return 1.0 + 3.0 * fftfreq[0]

    for shape in ((8,), (2, 9), (1,)):
        for src, dst in PAIRS:
            x = random_array(rng, physical_shape(shape, src), dtype)
            options = {"rank": 1, "fftfreq_range": fftfreq_range}
            got = fs.filter_spectrum(f"{src}2{dst}", xp.asarray(x), shape, flt, **options)
            expected = loop_reference(x, shape, 1, src, dst, lambda f, b: flt(f), fftfreq_range)
            assert_matches(got, expected, tolerance(dtype), f"{src}2{dst} {shape}")


def test_fftfreq_range_is_a_linspace_over_the_half_axis(xp):
    """Closed form: indices 0 .. n // 2 span [start, stop], like numpy.linspace."""
    seen = {}

    def spy(fftfreq):
        seen["fftfreq"] = fftfreq
        return fftfreq[0] * 0 + 1

    ranges = ((0.0, 0.25, True), (0.1, 0.4, True), (0.0, 0.25, False), (0.2, 0.3, False))
    for n in (8, 9):
        for start, stop, endpoint in ranges:
            options = {"fftfreq_range": (start, stop, endpoint), "dtype": np.float64, "xp": xp}
            fs.filter_spectrum_1d("h", None, (n,), spy, **options)
            expected = np.linspace(start, stop, n // 2 + 1, endpoint=endpoint)
            np.testing.assert_allclose(to_np(seen["fftfreq"][0]), expected, atol=1e-15)
    # The default: up to the highest frequency of the axis, 0.5 if even, (n // 2) / n if odd.
    for n in (8, 9):
        fs.filter_spectrum_1d("h", None, (n,), spy, dtype=np.float64, xp=xp)
        np.testing.assert_allclose(to_np(seen["fftfreq"][0]), np.arange(n // 2 + 1) / n, atol=1e-15)


@pytest.mark.parametrize("fftfreq_range", [(0.0, 0.3, True), (0.0, 0.3, False), (0.0, 0.5, True)])
def test_fftfreq_range_rank_2_and_3(xp, rng, fftfreq_range):
    for shape, rank in (((6, 9), 2), ((2, 5, 8), 2), ((4, 5, 6), 3)):
        for src, dst in PAIRS:
            x = random_array(rng, physical_shape(shape, src), np.float64)
            options = {"rank": rank, "fftfreq_range": fftfreq_range}
            got = fs.filter_spectrum(f"{src}2{dst}", xp.asarray(x), shape, ramp, **options)
            expected = loop_reference(x, shape, rank, src, dst, lambda f, b: ramp(f), fftfreq_range)
            assert_matches(got, expected, 1e-12, f"{src}2{dst} {shape}")
    with pytest.raises(ValueError, match="starting fftfreq"):
        fs.filter_spectrum_2d("h", None, (6, 9), ramp, fftfreq_range=(0.1, 0.3, True), xp=xp)


def test_without_input_the_filter_is_returned(xp):
    shape, rank = (2, 5, 8), 2
    for src, dst in PAIRS:
        layout = f"{src}2{dst}"
        ones = np.ones(physical_shape(shape, src))
        expected = loop_reference(ones, shape, rank, src, dst, lambda f, b: ramp(f))
        got = fs.filter_spectrum(layout, None, shape, ramp, rank=rank, xp=xp)
        assert type(got) is xp.ndarray
        assert got.dtype == np.float32
        assert got.shape == physical_shape(shape, dst)
        assert_matches(got, expected, 1e-5, layout)
        got = fs.filter_spectrum(layout, None, shape, ramp, rank=rank, dtype=np.float64, xp=xp)
        assert got.dtype == np.float64
        assert_matches(got, expected, 1e-12, layout)
        got = fs.filter_spectrum(layout, None, shape, ramp, rank=rank, dtype=np.complex128, xp=xp)
        assert got.dtype == np.complex128
        assert_matches(got, expected, 1e-12, layout)
        got[...] = 0  # writable, although it was broadcast over the batch
    # The default backend is NumPy.
    assert type(fs.filter_spectrum_2d("h", None, shape, ramp)) is np.ndarray


def test_kinds_of_values_a_filter_may_return(xp, rng):
    shape = (4, 8)
    x = random_array(rng, shape, np.float32)
    xd = xp.asarray(x)
    # A complex filter makes the result complex, in the precision of the input.
    got = fs.filter_spectrum_2d("f", xd, shape, lambda f: (1.0 + f[0] + f[1]) * 1j)
    assert got.dtype == np.complex64
    assert_matches(got, loop_reference(x, shape, 2, "f", "f", lambda f, b: (1.0 + f[0] + f[1]) * 1j), 1e-5)
    got = fs.filter_spectrum_2d("f", None, shape, lambda f: (1.0 + f[0] + f[1]) * 1j, xp=xp)
    assert got.dtype == np.complex64
    with pytest.raises(TypeError, match="power spectrum"):
        fs.filter_spectrum_2d("f", None, shape, lambda f: f[0] * 1j, dtype=np.float32, xp=xp)
    # A double-precision filter on single-precision input: single-precision result.
    got = fs.filter_spectrum_2d("f", xd, shape, lambda f: 1.0 + f[1].astype(np.float64))
    assert got.dtype == np.float32
    assert_matches(got, loop_reference(x, shape, 2, "f", "f", lambda f, b: 1.0 + f[1]), 1e-5)
    # Python numbers and booleans.
    np.testing.assert_array_equal(to_np(fs.filter_spectrum_2d("f", xd, shape, lambda f: 2)), 2 * x)
    got = fs.filter_spectrum_2d("f", xd, shape, lambda f: 2j)
    assert got.dtype == np.complex64
    np.testing.assert_array_equal(to_np(got), 2j * x.astype(np.complex64))
    got = fs.filter_spectrum_2d("f", None, shape, lambda f: (abs(f[0]) <= 0.25) & (abs(f[1]) <= 0.25), xp=xp)
    assert got.dtype == np.float32
    inside = loop_reference(
        np.ones(shape), shape, 2, "f", "f", lambda f, b: abs(f[0]) <= 0.25 and abs(f[1]) <= 0.25
    )
    assert_matches(got, inside, 0)
    assert 0 < to_np(got).sum() < got.size
    if xp is not np:
        with pytest.raises(TypeError):
            fs.filter_spectrum_2d("f", xd, shape, lambda f: np.ones(shape, np.float32))


def test_result_does_not_alias_the_input(xp, rng):
    shape = (6, 8)
    x = random_array(rng, shape, np.float32)
    xd = xp.asarray(x)
    for layout in ("f", "f2fc", "fc2f"):
        out = fs.filter_spectrum_2d(layout, xd, shape, lambda f: 1)
        out[...] = 0
        np.testing.assert_array_equal(to_np(xd), x)


def test_named_ranks_and_rank_deduction(xp, rng):
    shape = (2, 1, 6, 8)  # B, D, H, W: rank 2 under the BDHW convention
    x = xp.asarray(random_array(rng, shape, np.float32))
    deduced = to_np(fs.filter_spectrum("f", x, shape, ramp))
    np.testing.assert_array_equal(deduced, to_np(fs.filter_spectrum_2d("f", x, shape, ramp)))
    assert np.abs(deduced - to_np(fs.filter_spectrum_3d("f", x, shape, ramp))).max() > 0.1
    assert np.abs(deduced - to_np(fs.filter_spectrum_1d("f", x, shape, ramp))).max() > 0.1


def test_errors(xp):
    x = xp.zeros((6, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="hx2hx or fx2fx"):
        fs.filter_spectrum("h2f", x, (6, 8), ramp, rank=2)
    with pytest.raises(ValueError, match="ambiguous"):
        fs.filter_spectrum("f", x, (6, 8), ramp)
    with pytest.raises(ValueError, match="expected to have"):
        fs.filter_spectrum("h", x, (6, 8), ramp, rank=2)
    with pytest.raises(ValueError, match="needs at least"):
        fs.filter_spectrum("f", x, (6, 8), ramp, rank=3)
    with pytest.raises(ValueError, match="dtype="):
        fs.filter_spectrum("f", x, (6, 8), ramp, rank=2, dtype=np.float64)
    with pytest.raises(TypeError):
        fs.filter_spectrum("f", [[1.0, 2.0]], (1, 2), ramp, rank=1)
