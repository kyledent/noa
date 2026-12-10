# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""median_filter() against the definition, one output element at a time.

The reference loops over the output elements and the window elements with plain Python numbers:
the window of ``window_size`` elements per filtered axis is centred on the output element,
elements outside the array are zeros that take part in the median (ZERO) or are read at the index
reflected about the edge element (REFLECT), and the median is the element of rank ``n // 2`` of
the sorted window. It shares no code with the library. A median selects one of its inputs, so
every comparison is exact.

SciPy is a second reference where its definitions coincide with noa's:
``scipy.ndimage.median_filter`` with ``mode="constant", cval=0`` is ZERO and ``mode="mirror"`` is
REFLECT, with a window of 1 on the batch axes. SciPy's ``mode="reflect"`` repeats the edge element
(noa's MIRROR) and is not noa's REFLECT; a control below shows that the two differ.

The cases of noa's own tests (TestSignalMedian.cpp): the asset test is at the end and is skipped
without the files; the CPU-against-GPU test (random batched shapes, i32/f16/f32/f64, uniform in
[-128, 128], random odd windows) is run here against SciPy instead of against the other device.
"""
import importlib

import numpy as np
import pytest
import scipy.ndimage
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

mf = importlib.import_module("noa_python.signal.median_filter")


def reflect(i, n):
    """Bounce an index off the first and last elements until it is in bounds."""
    if n == 1:
        return 0
    while i < 0 or i >= n:
        i = -i if i < 0 else 2 * (n - 1) - i
    return i


def ref_median(x, window, rank, border):
    """Definition. Returns an array of the dtype of ``x``."""
    nb = x.ndim - rank
    ranked = x.shape[nb:]
    halo = window // 2
    out = np.empty_like(x)
    zero = x.dtype.type(0)
    for idx in np.ndindex(*x.shape):
        b, r = idx[:nb], idx[nb:]
        values = []
        for w in np.ndindex(*((window,) * rank)):
            src = []
            for a in range(rank):
                i = r[a] - halo + w[a]
                if border == "zero":
                    if i < 0 or i >= ranked[a]:
                        break
                else:
                    i = reflect(i, ranked[a])
                src.append(i)
            else:
                values.append(x[b + tuple(src)])
                continue
            values.append(zero)
        assert len(values) == window**rank
        out[idx] = sorted(values)[len(values) // 2]
    return out


def scipy_median(x, window, rank, border):
    size = (1,) * (x.ndim - rank) + (window,) * rank
    if border == "zero":
        return scipy.ndimage.median_filter(x, size=size, mode="constant", cval=0)
    return scipy.ndimage.median_filter(x, size=size, mode="mirror")


def noise(rng, shape, dtype):
    """Uniform in [-128, 128) as noa's test; unsigned types get [0, 200). Many distinct values."""
    dtype = np.dtype(dtype)
    if dtype.kind == "u":
        return rng.integers(0, 200, size=shape).astype(dtype)
    if dtype.kind == "i":
        lo, hi = (-128, 128) if dtype.itemsize > 1 else (-128, 127)
        return rng.integers(lo, hi, size=shape).astype(dtype)
    return rng.uniform(-128, 128, size=shape).astype(dtype)


# (shape, rank, window): odd and even sizes, size-1 axes, batch axes, windows larger than the axis
# (several reflections), every rank.
CASES = [
    ((9,), 1, 3), ((8,), 1, 5), ((3,), 1, 9), ((1,), 1, 5), ((2,), 1, 7), ((2, 3, 7), 1, 7), ((4, 1), 1, 3),
    ((6, 7), 2, 3), ((7, 6), 2, 5), ((1, 6), 2, 3), ((5, 1), 2, 5), ((3, 2), 2, 7), ((2, 4, 5), 2, 3),
    ((2, 1, 3, 4), 2, 5),
    ((4, 5, 6), 3, 3), ((3, 4, 5), 3, 5), ((1, 4, 5), 3, 3), ((2, 2, 3), 3, 7), ((2, 3, 4, 3), 3, 3),
    ((1, 1, 1), 3, 3),
]
DTYPES = [
    np.float32, np.float64, np.float16, np.int32, np.int64, np.int16, np.int8, np.uint8, np.uint16, np.uint32,
]


@pytest.mark.parametrize("border", ["zero", "reflect"])
@pytest.mark.parametrize("shape,rank,window", CASES)
def test_definition(xp, rng, shape, rank, window, border):
    for dtype in (np.float32, np.int32):
        x = noise(rng, shape, dtype)
        X = xp.asarray(x)
        got = mf.median_filter(X, window, rank=rank, border=border)
        assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == shape
        np.testing.assert_array_equal(to_np(got), ref_median(x, window, rank, border))
        np.testing.assert_array_equal(to_np(X), x)  # the input is not modified
        by_name = {1: mf.median_filter_1d, 2: mf.median_filter_2d, 3: mf.median_filter_3d}[rank]
        np.testing.assert_array_equal(to_np(by_name(X, window, border=border)), to_np(got))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("border", ["zero", "reflect"])
def test_dtypes_are_preserved(xp, rng, dtype, border):
    for shape, rank, window in (((11,), 1, 5), ((2, 5, 6), 2, 3), ((3, 4, 4), 3, 3)):
        x = noise(rng, shape, dtype)
        got = mf.median_filter(xp.asarray(x), window, rank=rank, border=border)
        assert type(got) is xp.ndarray and got.dtype == np.dtype(dtype) and got.shape == shape
        np.testing.assert_array_equal(to_np(got), ref_median(x, window, rank, border))


def test_large_integers_are_exact(xp):
    # 2^53 + 1 and its neighbours are not float64 numbers: the selection must not go through floats.
    base = 2**53
    x = np.array([base + 1, base + 3, base + 2, base, base + 5, base + 4, base + 1], dtype=np.int64)
    got = to_np(mf.median_filter_1d(xp.asarray(x), 3, border="reflect"))
    np.testing.assert_array_equal(got, ref_median(x, 3, 1, "reflect"))
    assert got[1] == base + 2
    big = np.array([2**64 - 1, 2**64 - 3, 2**64 - 2, 5, 2**63], dtype=np.uint64)
    np.testing.assert_array_equal(
        to_np(mf.median_filter_1d(xp.asarray(big), 3, border="zero")), ref_median(big, 3, 1, "zero")
    )


# SciPy as a second reference. Shapes in the range of noa's CPU-against-GPU test, scaled down in
# rank 3 to keep the test short; windows up to noa's GPU limits (21, 11, 5).
SCIPY_CASES = [
    ((47,), 1, 21), ((3, 40), 1, 9), ((2, 3, 33), 1, 3), ((2, 1, 3, 2, 36), 1, 13),
    ((33, 38), 2, 11), ((3, 35, 32), 2, 5), ((2, 2, 1, 20, 23), 2, 7),
    ((20, 22, 21), 3, 5), ((2, 16, 15, 17), 3, 3), ((2, 1, 2, 12, 13, 14), 3, 5),
]


@pytest.mark.parametrize("dtype", [np.int32, np.float16, np.float32, np.float64])
@pytest.mark.parametrize("border", ["zero", "reflect"])
@pytest.mark.parametrize("shape,rank,window", SCIPY_CASES)
def test_against_scipy(xp, rng, shape, rank, window, border, dtype):
    x = noise(rng, shape, dtype)
    got = mf.median_filter(xp.asarray(x), window, rank=rank, border=border)
    assert got.dtype == np.dtype(dtype) and got.shape == shape
    # SciPy has no float16: every float16 is a float32, and a median selects, so the cast is exact.
    reference = scipy_median(x.astype(np.float32) if dtype is np.float16 else x, window, rank, border)
    np.testing.assert_array_equal(to_np(got).astype(reference.dtype), reference)


def test_control_scipy_reflect_is_not_noa_reflect(xp, rng):
    # SciPy's "reflect" repeats the edge element (noa's MIRROR). On noise it differs from noa's
    # REFLECT at the edges and only there, which shows that the comparisons above can fail.
    x = noise(rng, (4, 31), np.float32)
    got = to_np(mf.median_filter(xp.asarray(x), 5, rank=1, border="reflect"))
    wrong = scipy.ndimage.median_filter(x, size=(1, 5), mode="reflect")
    assert np.count_nonzero(got != wrong) > 0
    np.testing.assert_array_equal(got[:, 2:-2], wrong[:, 2:-2])
    # And ZERO is not REFLECT.
    zero = to_np(mf.median_filter(xp.asarray(x), 5, rank=1, border="zero"))
    assert np.count_nonzero(got != zero) > 0
    np.testing.assert_array_equal(got[:, 2:-2], zero[:, 2:-2])


def test_known_answers_ramp(xp):
    # A ramp is its own median in the interior. At the edges the border decides:
    # REFLECT reads (1 | 0 1), median 1; MIRROR would read (0 | 0 1), median 0; ZERO reads (0 | 0 1).
    n = 9
    x = np.arange(n, dtype=np.float32)
    reflect_ = to_np(mf.median_filter_1d(xp.asarray(x), 3, border="reflect"))
    np.testing.assert_array_equal(reflect_, [1, 1, 2, 3, 4, 5, 6, 7, 7])
    zero = to_np(mf.median_filter_1d(xp.asarray(x), 3, border="zero"))
    np.testing.assert_array_equal(zero, [0, 1, 2, 3, 4, 5, 6, 7, 7])  # the last window is (7 8 | 0)
    # The default border is REFLECT, as in noa's MedianFilterOptions.
    np.testing.assert_array_equal(to_np(mf.median_filter_1d(xp.asarray(x), 3)), reflect_)
    np.testing.assert_array_equal(to_np(mf.median_filter(xp.asarray(x), 3)), reflect_)


def test_known_answers_zero_border_counts_the_zeros(xp):
    # Ones, window 3 x 3: a corner window holds 5 zeros of 9, an edge window 3. The zeros take part
    # in the median, so the corners become 0 and nothing else does. Leaving the zeros out of the
    # window would keep the corners at 1.
    x = np.ones((5, 6), dtype=np.float64)
    got = to_np(mf.median_filter_2d(xp.asarray(x), 3, border="zero"))
    expected = np.ones((5, 6))
    expected[[0, 0, -1, -1], [0, -1, 0, -1]] = 0
    np.testing.assert_array_equal(got, expected)
    # Rank 3, window 3: a corner holds 19 zeros of 27, an edge 15, a face 9: corners and edges become 0.
    got = to_np(mf.median_filter_3d(xp.asarray(np.ones((4, 5, 6), dtype=np.int32)), 3, border="zero"))
    expected = np.zeros((4, 5, 6), dtype=np.int32)
    expected[1:-1, 1:-1, :] = 1
    expected[1:-1, :, 1:-1] = 1
    expected[:, 1:-1, 1:-1] = 1
    np.testing.assert_array_equal(got, expected)
    # A constant is unchanged by REFLECT, at every rank and for windows larger than the array.
    for rank, window in ((1, 9), (2, 7), (3, 5)):
        got = to_np(mf.median_filter(xp.asarray(np.full((4, 5, 6), 7, dtype=np.int16)), window, rank=rank))
        np.testing.assert_array_equal(got, np.full((4, 5, 6), 7))


def test_delta_is_removed_and_step_is_kept(xp):
    x = np.zeros((7, 8), dtype=np.float32)
    x[3, 4] = 5
    for border in ("zero", "reflect"):
        np.testing.assert_array_equal(to_np(mf.median_filter_2d(xp.asarray(x), 3, border=border)), 0)
        np.testing.assert_array_equal(to_np(mf.median_filter_1d(xp.asarray(x), 3, border=border)), 0)
    step = np.zeros((6, 10), dtype=np.float32)
    step[:, 5:] = 1
    np.testing.assert_array_equal(to_np(mf.median_filter_2d(xp.asarray(step), 5, border="reflect")), step)


def test_which_axes_are_filtered(xp, rng):
    # Rank 1 filters the last axis of each row, rank 2 each image, rank 3 each volume; the axes in
    # front are batches.
    x = noise(rng, (3, 4, 5, 6), np.float32)
    X = xp.asarray(x)
    for border in ("zero", "reflect"):
        got1 = to_np(mf.median_filter_1d(X, 3, border=border))
        got2 = to_np(mf.median_filter_2d(X, 3, border=border))
        got3 = to_np(mf.median_filter_3d(X, 3, border=border))
        for b in np.ndindex(3, 4, 5):
            one = mf.median_filter_1d(xp.asarray(x[b]), 3, border=border)
            np.testing.assert_array_equal(got1[b], to_np(one))
        for b in np.ndindex(3, 4):
            one = mf.median_filter_2d(xp.asarray(x[b]), 3, border=border)
            np.testing.assert_array_equal(got2[b], to_np(one))
        for b in range(3):
            one = mf.median_filter_3d(xp.asarray(x[b]), 3, border=border)
            np.testing.assert_array_equal(got3[b], to_np(one))
        # Control: the three ranks differ, and rank 1 is not a filter along another axis.
        assert np.count_nonzero(got1 != got2) > 0 and np.count_nonzero(got2 != got3) > 0
        along_height = scipy_median(x.swapaxes(-1, -2), 3, 1, border).swapaxes(-1, -2)
        assert np.count_nonzero(got1 != along_height) > 0
        np.testing.assert_array_equal(got1, scipy_median(x, 3, 1, border))
    # A size-1 axis in front of the filtered ones changes nothing; one among them does under ZERO
    # (two thirds of a 3 x 3 window are then zeros) and does not under REFLECT.
    row = noise(rng, (1, 12), np.float32)
    R = xp.asarray(row)
    np.testing.assert_array_equal(
        to_np(mf.median_filter(R, 3, rank=2, border="reflect")),
        to_np(mf.median_filter(R, 3, rank=1, border="reflect")),
    )
    np.testing.assert_array_equal(to_np(mf.median_filter(R, 3, rank=2, border="zero")), 0)


def test_rank_deduction(xp, rng):
    x = noise(rng, (1, 1, 6, 7), np.float32)
    X = xp.asarray(x)
    np.testing.assert_array_equal(to_np(mf.median_filter(X, 3)), to_np(mf.median_filter(X, 3, rank=2)))
    x = noise(rng, (2, 3, 4, 5), np.float32)
    X = xp.asarray(x)
    np.testing.assert_array_equal(to_np(mf.median_filter(X, 3)), to_np(mf.median_filter(X, 3, rank=3)))
    with pytest.raises(ValueError):
        mf.median_filter(xp.zeros((4, 5), dtype=np.float32), 3)  # HW or BW?
    with pytest.raises(ValueError):
        mf.median_filter(xp.zeros((4, 5), dtype=np.float32), 3, rank=3)  # noa: refused at compile time
    with pytest.raises(ValueError):
        mf.median_filter(xp.zeros((4, 5), dtype=np.float32), 3, rank=4)


def test_window_of_one_or_less_copies(xp, rng):
    x = noise(rng, (3, 5), np.float32)
    X = xp.asarray(x)
    for window in (1, 0, -1, -4):
        got = mf.median_filter(X, window, rank=2)
        assert got is not X and type(got) is xp.ndarray and got.dtype == x.dtype
        np.testing.assert_array_equal(to_np(got), x)
        got[0, 0] += 1  # a copy, not a view
        np.testing.assert_array_equal(to_np(X), x)
    # noa returns the copy before it looks at the border or at the arrays.
    np.testing.assert_array_equal(to_np(mf.median_filter(X, 1, rank=2, border="clamp")), x)
    empty = mf.median_filter(xp.zeros((0, 4), dtype=np.float32), 1, rank=1)
    assert empty.shape == (0, 4)


def test_refusals(xp):
    x = xp.zeros((4, 6), dtype=np.float32)
    for window in (2, 4, 10):
        with pytest.raises(ValueError, match="odd"):
            mf.median_filter(x, window, rank=2)
    with pytest.raises(ValueError, match="Empty"):
        mf.median_filter(xp.zeros((0, 4), dtype=np.float32), 3, rank=1)
    with pytest.raises(TypeError):
        mf.median_filter(xp.zeros((4, 6), dtype=np.complex64), 3, rank=2)
    with pytest.raises(TypeError):
        mf.median_filter(xp.zeros((4, 6), dtype=bool), 3, rank=2)
    with pytest.raises(TypeError):
        mf.median_filter(x, 3.0, rank=2)  # the window is an integer (i32 in noa)
    with pytest.raises(TypeError):
        mf.median_filter([[1.0, 2.0, 3.0]], 3, rank=1)  # not an array


@pytest.mark.parametrize("border", ["clamp", "periodic", "mirror", "value", "nothing"])
def test_other_borders_are_refused(xp, border):
    # Pins a finding about MedianFilter.hpp: with such a border noa returns without writing its
    # output and without the error its last line means to raise. The port refuses instead.
    with pytest.raises(NotImplementedError, match="border"):
        mf.median_filter(xp.zeros((4, 6), dtype=np.float32), 3, rank=2, border=border)


@pytest.mark.parametrize("budget", [1, 7, 60, 500, 4000])
def test_chunking_does_not_change_the_result(xp, rng, monkeypatch, budget):
    cases = (
        ((2, 3, 17), 1, 5), ((3, 9, 8), 2, 3), ((2, 5, 6, 7), 3, 3), ((5, 6, 7), 3, 5), ((1, 1, 9), 1, 3),
    )
    for shape, rank, window in cases:
        for border in ("zero", "reflect"):
            x = noise(rng, shape, np.float32)
            whole = to_np(mf.median_filter(xp.asarray(x), window, rank=rank, border=border))
            with monkeypatch.context() as m:
                m.setattr(mf, "_CHUNK_ELEMENTS", budget)
                chunked = to_np(mf.median_filter(xp.asarray(x), window, rank=rank, border=border))
            np.testing.assert_array_equal(chunked, whole)
            np.testing.assert_array_equal(chunked, scipy_median(x, window, rank, border))


def test_chunk_plan_is_bounded():
    # A 5^3 window on a 256^3 volume: one plane needs 125 * 256^2 = 8.2 million window elements,
    # so the default budget gathers two planes at a time, never the 2.1 billion of the whole volume.
    per_cell = 125 * 256 * 256
    lead, first = mf._chunk_steps(1, 256, per_cell, mf._CHUNK_ELEMENTS)
    assert (lead, first) == (1, 2)
    assert lead * first * per_cell <= mf._CHUNK_ELEMENTS < 125 * 256**3
    plans = ((1, 1, 1, 1), (7, 5, 9, 100), (7, 5, 9, 10**6), (3, 400, 27, 1000), (4, 6, 5000, 100))
    for n_lead, n_first, cell, budget in plans:
        lead, first = mf._chunk_steps(n_lead, n_first, cell, budget)
        assert 1 <= lead <= n_lead and 1 <= first <= n_first
        assert lead * first * cell <= max(budget, cell)  # never more than the budget, or one cell
        assert lead == 1 or first == n_first  # several batches only with whole first axes


def test_non_contiguous_input(xp, rng):
    x = noise(rng, (6, 10, 12), np.float32)
    view = xp.asarray(x)[::2, ::-1, 1::3]
    got = to_np(mf.median_filter(view, 3, rank=2, border="reflect"))
    reference = scipy_median(np.ascontiguousarray(x[::2, ::-1, 1::3]), 3, 2, "reflect")
    np.testing.assert_array_equal(got, reference)


# -- noa's own test files ------------------------------------------------------------------------
def asset_cases():
    if assets_path("signal") is None:
        return []
    return sorted(load_asset_index("signal")["median"]["tests"], key=int)


@pytest.mark.assets
@requires_assets("signal")
@pytest.mark.parametrize("case", asset_cases())
def test_median_files(xp, case):
    """TestSignalMedian.cpp, "signal::median_filter()": the files of noa-data, at noa's 1e-5 absolute.

    As there, the arrays are used with their four ``BDHW`` axes and ``dim`` is the rank. The
    files are written by noa-data's generator and are not all shipped: a missing file is a skip.
    """
    test = load_asset_index("signal")["median"]["tests"][case]
    folder = assets_path("signal")
    for name in (test["input"], test["expected"]):
        if not (folder / name).exists():
            pytest.skip(f"{name} was not shipped")
    x = read_mrc(folder / test["input"])
    expected = read_mrc(folder / test["expected"])
    assert x.dtype == np.float32 and expected.shape == x.shape
    border = {"BORDER_REFLECT": "reflect", "BORDER_ZERO": "zero"}[test["border"]]
    rank, window = int(test["dim"]), int(test["window"])
    got = mf.median_filter(xp.asarray(x), window, rank=rank, border=border)
    assert type(got) is xp.ndarray and got.dtype == np.float32 and got.shape == x.shape
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-5)
    # Control: the other border changes the result by far more than the tolerance.
    other = "zero" if border == "reflect" else "reflect"
    control = to_np(mf.median_filter(xp.asarray(x), window, rank=rank, border=other))
    assert float(abs(control - expected).max()) > 1e-2
