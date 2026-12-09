# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""convolve() and convolve_separable() against the definition, one output element at a time.

The reference loops over the output elements and the kernel elements with plain Python numbers:
``output[i] = sum_w input[i - k // 2 + w] * filter[w]``, terms outside the array skipped
(ZERO) or read at the index reflected about the edge element (REFLECT). It shares no code with
the library. SciPy is used as a second, double-precision reference where its definitions coincide
with noa's: ``scipy.ndimage.correlate`` with ``mode="constant"`` (ZERO) and ``mode="mirror"``
(REFLECT), for kernels of odd size.
"""
import importlib

import numpy as np
import pytest
from conftest import to_np

cv = importlib.import_module("noa_python.signal.convolve")


def reflect(i, n):
    """Bounce an index off the first and last elements until it is in bounds."""
    if n == 1:
        return 0
    while i < 0 or i >= n:
        i = -i if i < 0 else 2 * (n - 1) - i
    return i


def ref_convolve(x, f, rank, border):
    """Definition, in double precision. ``f`` has ``rank`` axes, or the output batch axes too."""
    nb = x.ndim - rank
    batched = f.ndim > rank
    batch = f.shape[:nb] if batched else x.shape[:nb]
    ranked = x.shape[nb:]
    sizes = f.shape[f.ndim - rank:]
    out = np.zeros(tuple(batch) + tuple(ranked), dtype=np.float64)
    for idx in np.ndindex(*out.shape):
        b, r = idx[:nb], idx[nb:]
        xb = tuple(0 if x.shape[a] == 1 else b[a] for a in range(nb))
        fb = b if batched else ()
        acc = 0.0
        for w in np.ndindex(*sizes):
            src = []
            for a in range(rank):
                i = r[a] - sizes[a] // 2 + w[a]
                if border == "zero":
                    if i < 0 or i >= ranked[a]:
                        break
                else:
                    i = reflect(i, ranked[a])
                src.append(i)
            else:
                acc += float(x[xb + tuple(src)]) * float(f[fb + w])
        out[idx] = acc
    return out


def along(f, rank, axis):
    """A 1-D filter ``(B.., K)`` as a kernel with ``rank`` axes, ``K`` on ``axis`` (0 is the first ranked axis)."""
    shape = [1] * rank
    shape[axis] = f.shape[-1]
    return f.reshape(f.shape[:-1] + tuple(shape))


def tolerance(dtype, taps):
    # Each of the `taps` products and sums rounds once, at 6e-8 (float32) or 1.1e-16 (float64)
    # of values of order 1, and the float32 inputs are themselves rounded: a few units of that
    # per tap covers it.
    return (4e-7 if np.dtype(dtype) == np.float32 else 1e-14) * taps


# (input shape, rank, filter shape): odd and even sizes, size-1 axes, batch axes, kernels of 3 and 5
# (noa's specialised paths), kernels with one convolved axis (noa's separable path), mixed kernels,
# and kernels larger than the axis (several reflections).
CASES = [
    ((9,), 1, (3,)), ((8,), 1, (5,)), ((3,), 1, (9,)), ((1,), 1, (5,)), ((2, 3, 7), 1, (7,)),
    ((6, 7), 2, (3, 3)), ((7, 6), 2, (5, 5)), ((5, 8), 2, (3, 7)), ((5, 8), 2, (1, 5)), ((5, 8), 2, (7, 1)),
    ((2, 4, 5), 2, (5, 3)), ((1, 6), 2, (3, 5)), ((3, 2), 2, (7, 9)),
    ((4, 5, 6), 3, (3, 3, 3)), ((5, 5, 4), 3, (5, 5, 5)), ((4, 5, 6), 3, (5, 3, 3)), ((4, 5, 6), 3, (1, 3, 5)),
    ((4, 5, 6), 3, (3, 1, 1)), ((4, 5, 6), 3, (1, 5, 1)), ((4, 5, 6), 3, (1, 1, 7)),
    ((2, 3, 4, 5), 3, (3, 5, 3)), ((1, 4, 5), 3, (3, 3, 3)), ((2, 1, 3, 1, 4), 3, (3, 3, 3)),
]


@pytest.mark.parametrize("border", ["zero", "reflect"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape,rank,fshape", CASES)
def test_convolve_matches_definition(xp, rng, shape, rank, fshape, dtype, border):
    x = rng.uniform(-1, 1, shape).astype(dtype)
    f = rng.uniform(-1, 1, fshape).astype(dtype)
    got = cv.convolve(xp.asarray(x), xp.asarray(f), rank=rank, border=border)
    assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == shape
    expected = ref_convolve(x, f, rank, border)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=tolerance(dtype, f.size))
    # The ranked names are the same function.
    named = {1: cv.convolve_1d, 2: cv.convolve_2d, 3: cv.convolve_3d}[rank]
    np.testing.assert_array_equal(to_np(named(xp.asarray(x), xp.asarray(f), border=border)), to_np(got))


@pytest.mark.parametrize("border", ["zero", "reflect"])
def test_convolve_float64_is_the_same_sum_in_the_same_order(xp, rng, border):
    """Double-precision input: the library adds the same products in the same order as the loop."""
    x = rng.standard_normal((2, 5, 6, 7))
    f = rng.standard_normal((3, 5, 3))
    got = cv.convolve(xp.asarray(x), xp.asarray(f), rank=3, border=border)
    np.testing.assert_array_equal(to_np(got), ref_convolve(x, f, 3, border))


def test_kernel_is_not_flipped(xp):
    """A delta gives the kernel reversed about its centre: noa correlates. Control: not the kernel itself."""
    f = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]], dtype=np.float32)
    x = np.zeros((9, 8), dtype=np.float32)
    x[4, 3] = 1
    got = to_np(cv.convolve_2d(xp.asarray(x), xp.asarray(f)))
    window = got[2:7, 2:5]
    np.testing.assert_array_equal(window, f[::-1, ::-1])
    assert not np.array_equal(window, f)
    assert got.sum() == f.sum() and np.count_nonzero(got) == f.size
    # And directly: output[i] = sum_w input[i - 1 + w] * filter[w] reads the next element with the last tap.
    ramp = np.arange(6, dtype=np.float32)
    out = to_np(cv.convolve_1d(xp.asarray(ramp), xp.asarray(np.array([0, 0, 1], dtype=np.float32))))
    np.testing.assert_array_equal(out, [1, 2, 3, 4, 5, 0])
    out = to_np(cv.convolve_1d(xp.asarray(ramp), xp.asarray(np.array([0, 0, 1], dtype=np.float32)), border="reflect"))
    np.testing.assert_array_equal(out, [1, 2, 3, 4, 5, 4])


@pytest.mark.parametrize("rank,shape,fshape", [(1, (40,), (9,)), (2, (20, 23), (5, 7)), (3, (9, 10, 11), (3, 5, 7))])
def test_convolve_against_scipy(xp, rng, rank, shape, fshape):
    """scipy.ndimage.correlate, origin at k // 2: mode="constant" is ZERO and mode="mirror" is REFLECT."""
    ndimage = pytest.importorskip("scipy.ndimage")
    x = rng.standard_normal(shape)
    f = rng.standard_normal(fshape)
    for border, mode in (("zero", "constant"), ("reflect", "mirror")):
        expected = ndimage.correlate(x, f, mode=mode, cval=0.0)
        got = to_np(cv.convolve(xp.asarray(x), xp.asarray(f), rank=rank, border=border))
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)  # double precision, other summation order
        got32 = to_np(cv.convolve(xp.asarray(x.astype(np.float32)), xp.asarray(f.astype(np.float32)), rank=rank, border=border))
        np.testing.assert_allclose(got32, expected, rtol=0, atol=1e-5 * np.abs(expected).max())
        # Controls: the flipped kernel, and the other mirror (edge element repeated), are clearly different.
        assert np.abs(got - ndimage.convolve(x, f, mode=mode, cval=0.0)).max() > 0.1
    mirror = to_np(cv.convolve(xp.asarray(x), xp.asarray(f), rank=rank, border="reflect"))
    assert np.abs(mirror - ndimage.correlate(x, f, mode="reflect")).max() > 0.1


@pytest.mark.parametrize("border", ["zero", "reflect"])
def test_convolve_batched_filter_and_broadcast_input(xp, rng, border):
    f = rng.uniform(-1, 1, (2, 3, 3, 5)).astype(np.float32)  # one kernel per batch
    x = rng.uniform(-1, 1, (2, 3, 6, 7)).astype(np.float32)
    got = cv.convolve(xp.asarray(x), xp.asarray(f), rank=2, border=border)
    assert got.shape == (2, 3, 6, 7)
    np.testing.assert_allclose(to_np(got), ref_convolve(x, f, 2, border), rtol=0, atol=tolerance(np.float32, 15))
    # Each batch is the unbatched call with its own kernel.
    one = cv.convolve(xp.asarray(x[1, 2]), xp.asarray(f[1, 2]), rank=2, border=border)
    np.testing.assert_array_equal(to_np(got)[1, 2], to_np(one))
    # Batch axes of 1 in the input are broadcast to those of the filter.
    x1 = x[:, :1]
    got = cv.convolve(xp.asarray(x1), xp.asarray(f), rank=2, border=border)
    assert got.shape == (2, 3, 6, 7)
    np.testing.assert_allclose(to_np(got), ref_convolve(x1, f, 2, border), rtol=0, atol=tolerance(np.float32, 15))
    # Rank 1, batched.
    f1 = rng.uniform(-1, 1, (4, 5)).astype(np.float32)
    x1 = rng.uniform(-1, 1, (1, 9)).astype(np.float32)
    got = cv.convolve(xp.asarray(x1), xp.asarray(f1), rank=1, border=border)
    assert got.shape == (4, 9)
    np.testing.assert_allclose(to_np(got), ref_convolve(x1, f1, 1, border), rtol=0, atol=tolerance(np.float32, 5))


def test_convolve_single_element_filter_multiplies(xp, rng):
    x = rng.uniform(-1, 1, (3, 4, 5)).astype(np.float32)
    for fshape in ((1, 1), (1, 1, 1)):
        f = np.full(fshape, 2.5, dtype=np.float32)
        for border in ("zero", "reflect"):
            got = cv.convolve(xp.asarray(x), xp.asarray(f), rank=2, border=border)
            assert got.dtype == np.float32 and got.shape == x.shape
            np.testing.assert_array_equal(to_np(got), x * np.float32(2.5))
    # One element per batch is the general path, with the same result.
    f = rng.uniform(-1, 1, (3, 1, 1)).astype(np.float32)
    got = cv.convolve(xp.asarray(x), xp.asarray(f), rank=2)
    np.testing.assert_array_equal(to_np(got), x * f)
    # noa writes nothing for that at rank 1.
    with pytest.raises(NotImplementedError):
        cv.convolve(xp.asarray(x), xp.asarray(rng.uniform(-1, 1, (3, 4, 1)).astype(np.float32)), rank=1)


def test_precision_follows_the_filter(xp, rng):
    """The sum is made in the dtype of the filter and rounded once to the dtype of the input."""
    x = rng.uniform(-1, 1, (7, 8)).astype(np.float32)
    f = rng.uniform(-1, 1, (5, 3))  # float64
    got = cv.convolve_2d(xp.asarray(x), xp.asarray(f))
    assert got.dtype == np.float32
    exact = ref_convolve(x, f, 2, "zero")  # double-precision sum of the float32 data, same order
    np.testing.assert_array_equal(to_np(got), exact.astype(np.float32))
    # Control: summing in single precision gives something else.
    single = cv.convolve_2d(xp.asarray(x), xp.asarray(f.astype(np.float32)))
    assert not np.array_equal(to_np(single), to_np(got))
    # float64 input with a float32 filter: summed in single precision, returned as float64.
    x64 = rng.uniform(-1, 1, (7, 8))
    f32 = f.astype(np.float32)
    got = cv.convolve_2d(xp.asarray(x64), xp.asarray(f32))
    assert got.dtype == np.float64
    same = cv.convolve_2d(xp.asarray(x64.astype(np.float32)), xp.asarray(f32))
    np.testing.assert_array_equal(to_np(got), to_np(same).astype(np.float64))


def test_integers(xp, rng):
    x = rng.integers(-20, 20, (6, 7)).astype(np.int32)
    f = rng.integers(-3, 4, (3, 5)).astype(np.int32)
    for border in ("zero", "reflect"):
        got = cv.convolve_2d(xp.asarray(x), xp.asarray(f), border=border)
        assert got.dtype == np.int32
        np.testing.assert_array_equal(to_np(got), ref_convolve(x, f, 2, border).astype(np.int64))
    # A floating-point filter on integers: summed as floats, then truncated towards zero (a C++ cast).
    quarters = (rng.integers(-8, 9, (3, 5)) / 4).astype(np.float32)  # exact in binary
    got = cv.convolve_2d(xp.asarray(x), xp.asarray(quarters))
    assert got.dtype == np.int32
    exact = ref_convolve(x, quarters, 2, "zero")
    assert np.any(exact != np.trunc(exact)) and np.any(exact < 0)
    np.testing.assert_array_equal(to_np(got), np.trunc(exact).astype(np.int32))


def test_input_is_not_modified_and_result_is_new(xp, rng):
    x = xp.asarray(rng.uniform(-1, 1, (5, 6)).astype(np.float32))
    f = xp.asarray(np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32))
    before = to_np(x).copy()
    for border in ("zero", "reflect"):
        got = cv.convolve_2d(x, f, border=border)
        np.testing.assert_array_equal(to_np(got), before)  # the identity kernel
        got[...] = 0
        np.testing.assert_array_equal(to_np(x), before)
    got = cv.convolve_separable(x, None, None, xp.asarray(np.array([0, 1, 0], dtype=np.float32)), rank=2)
    got[...] = 0
    np.testing.assert_array_equal(to_np(x), before)


def test_convolve_errors(xp, rng):
    x = xp.asarray(rng.uniform(-1, 1, (2, 5, 6)).astype(np.float32))
    ones = lambda *shape: xp.asarray(np.ones(shape, dtype=np.float32))  # noqa: E731
    with pytest.raises(ValueError, match="odd"):
        cv.convolve(x, ones(3, 4), rank=2)
    with pytest.raises(ValueError, match="odd"):
        cv.convolve(x, ones(2, 3), rank=2)
    with pytest.raises(ValueError, match="batch"):
        cv.convolve(x, ones(3, 3, 3), rank=2)  # 3 kernels for 2 batches
    with pytest.raises(ValueError):
        cv.convolve(x, ones(3), rank=2)  # neither rank axes nor all the axes
    with pytest.raises(ValueError):
        cv.convolve(x, ones(3, 3))  # the rank of a 3-D array is not deduced
    for border in ("periodic", "clamp", "mirror", "value", "nothing"):
        with pytest.raises(NotImplementedError):
            cv.convolve(x, ones(3, 3), rank=2, border=border)
        with pytest.raises(NotImplementedError):
            cv.convolve_separable(x[None], None, ones(3), ones(3), rank=3, border=border)
    with pytest.raises(TypeError):
        cv.convolve(x.astype(np.complex64), ones(3, 3), rank=2)
    if xp is not np:
        with pytest.raises(TypeError):
            cv.convolve(x, np.ones((3, 3), dtype=np.float32), rank=2)


# ---- convolve_separable ------------------------------------------------------------------------


def ref_separable(x, filters, rank, border, dtype):
    """One pass per given filter, depth then height then width, each rounded to ``dtype``."""
    out = x
    for axis, f in enumerate(filters, start=rank - len(filters)):
        if f is None:
            continue
        out = ref_convolve(out, along(f, rank, axis), rank, border).astype(dtype)
    return out


def call_separable(xp, x, filters, rank, border):
    padded = (None,) * (3 - len(filters)) + tuple(None if f is None else xp.asarray(f) for f in filters)
    return cv.convolve_separable(xp.asarray(x), *padded, rank=rank, border=border)


# (input shape, rank, sizes of the filters of the ranked axes; 0 means no filter on that axis)
SEPARABLE_CASES = [
    ((9,), 1, (5,)), ((2, 8), 1, (3,)), ((3,), 1, (7,)),
    ((5, 6), 2, (0, 5)), ((2, 5, 6), 2, (0, 3)),
    ((5, 6), 2, (3, 5)), ((6, 5), 2, (5, 3)), ((5, 6), 2, (7, 0)), ((2, 5, 6), 2, (3, 3)), ((2, 3, 4, 5), 2, (5, 0)),
    ((1, 6), 2, (3, 5)), ((5, 1), 2, (3, 5)), ((3, 2), 2, (9, 7)),
    ((4, 5, 6), 3, (3, 5, 7)), ((4, 5, 6), 3, (5, 3, 0)), ((4, 5, 6), 3, (0, 3, 5)), ((4, 5, 6), 3, (3, 0, 5)),
    ((4, 5, 6), 3, (7, 0, 0)), ((4, 5, 6), 3, (0, 9, 0)), ((4, 5, 6), 3, (0, 0, 3)),
    ((2, 3, 4, 5), 3, (3, 3, 3)), ((1, 5, 6), 3, (0, 5, 3)), ((1, 5, 6), 3, (3, 5, 3)), ((2, 1, 4, 1, 5), 3, (3, 3, 5)),
]


@pytest.mark.parametrize("border", ["zero", "reflect"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape,rank,sizes", SEPARABLE_CASES)
def test_separable_matches_definition(xp, rng, shape, rank, sizes, dtype, border):
    x = rng.uniform(-1, 1, shape).astype(dtype)
    filters = [rng.uniform(-1, 1, k).astype(dtype) if k else None for k in sizes]
    got = call_separable(xp, x, filters, rank, border)
    assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == shape
    expected = ref_separable(x.astype(np.float64), filters, rank, border, np.float64)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=tolerance(dtype, 4 * sum(sizes)))
    # An empty filter is an absent filter.
    empty = [np.zeros(0, dtype=dtype) if f is None else f for f in filters]
    np.testing.assert_array_equal(to_np(call_separable(xp, x, empty, rank, border)), to_np(got))
    # One filtered axis: the same numbers as convolve() with that kernel.
    if sum(k > 0 for k in sizes) == 1:
        axis = [k > 0 for k in sizes].index(True)
        kernel = along(filters[axis], rank, axis)
        same = cv.convolve(xp.asarray(x), xp.asarray(kernel), rank=rank, border=border)
        np.testing.assert_array_equal(to_np(got), to_np(same))


def test_separable_is_the_outer_product_kernel(xp, rng):
    """Three passes equal one pass with the outer product of the filters, for both borders
    (reflection acts on each axis separately)."""
    x = rng.standard_normal((6, 7, 8))
    fd, fh, fw = rng.standard_normal(3), rng.standard_normal(5), rng.standard_normal(7)
    kernel = fd[:, None, None] * fh[None, :, None] * fw[None, None, :]
    for border in ("zero", "reflect"):
        got = cv.convolve_separable_3d(xp.asarray(x), xp.asarray(fd), xp.asarray(fh), xp.asarray(fw), border=border)
        full = cv.convolve_3d(xp.asarray(x), xp.asarray(kernel), border=border)
        # Double precision; 105 terms of order 1 to 10 summed in another order.
        np.testing.assert_allclose(to_np(got), to_np(full), rtol=0, atol=1e-11)
        # Control: the height and width filters exchanged give something else.
        swapped = cv.convolve_separable_3d(xp.asarray(x), xp.asarray(fd), xp.asarray(fw), xp.asarray(fh), border=border)
        assert np.abs(to_np(swapped) - to_np(full)).max() > 0.1


def test_separable_named_functions(xp, rng):
    x = rng.uniform(-1, 1, (2, 4, 5, 6)).astype(np.float32)
    fd, fh, fw = (rng.uniform(-1, 1, k).astype(np.float32) for k in (3, 5, 3))
    X, FD, FH, FW = (xp.asarray(a) for a in (x, fd, fh, fw))
    np.testing.assert_array_equal(
        to_np(cv.convolve_separable_3d(X, FD, FH, FW)), to_np(cv.convolve_separable(X, FD, FH, FW, rank=3)))
    np.testing.assert_array_equal(to_np(cv.convolve_separable(X, FD, FH, FW)), to_np(cv.convolve_separable(X, FD, FH, FW, rank=3)))
    np.testing.assert_array_equal(
        to_np(cv.convolve_separable_1d(X, FW)), to_np(cv.convolve_separable(X, None, None, FW, rank=1)))
    np.testing.assert_array_equal(
        to_np(cv.convolve_separable_2d(X, None, FW)), to_np(cv.convolve_separable(X, None, None, FW, rank=1)))
    # Below rank 3 the depth filter is ignored, and at rank 1 the height filter, as in noa.
    np.testing.assert_array_equal(
        to_np(cv.convolve_separable(X, FD, None, FW, rank=2)), to_np(cv.convolve_separable(X, None, None, FW, rank=2)))
    np.testing.assert_array_equal(
        to_np(cv.convolve_separable(X, FD, FH, FW, rank=1)), to_np(cv.convolve_separable(X, None, None, FW, rank=1)))


def test_separable_rounds_after_each_pass(xp, rng):
    """float32 input, float64 filters: each pass is summed in double and stored as float32."""
    x = rng.uniform(-1, 1, (5, 6, 7)).astype(np.float32)
    filters = [rng.uniform(-1, 1, k) for k in (3, 5, 3)]
    got = call_separable(xp, x, filters, 3, "zero")
    assert got.dtype == np.float32
    np.testing.assert_array_equal(to_np(got), ref_separable(x, filters, 3, "zero", np.float32))
    # Control: rounding only at the end is a different array.
    late = ref_separable(x.astype(np.float64), filters, 3, "zero", np.float64).astype(np.float32)
    assert not np.array_equal(to_np(got), late)


@pytest.mark.parametrize("border", ["zero", "reflect"])
def test_separable_batched_filters(xp, rng, border):
    x = rng.uniform(-1, 1, (3, 4, 5, 6))
    fd = rng.uniform(-1, 1, (3, 3))  # one per batch
    fh = rng.uniform(-1, 1, 5)  # shared
    fw = rng.uniform(-1, 1, (3, 7))
    got = to_np(call_separable(xp, x, [fd, fh, fw], 3, border))
    for b in range(3):
        one = ref_separable(x[b], [fd[b], fh, fw[b]], 3, border, np.float64)
        np.testing.assert_allclose(got[b], one, rtol=0, atol=1e-13)
    # An input batch axis of 1 is broadcast to the batches of the filters.
    got = to_np(call_separable(xp, x[:1], [None, fh, fw], 3, border))
    assert got.shape == x.shape
    for b in range(3):
        one = ref_separable(x[0], [None, fh, fw[b]], 3, border, np.float64)
        np.testing.assert_allclose(got[b], one, rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="batch"):
        call_separable(xp, x, [fd[:2], fh, fw], 3, border)
    with pytest.raises(ValueError, match="batch"):
        call_separable(xp, x[:2], [fd, fh, fw], 3, border)


def test_separable_integers(xp, rng):
    x = rng.integers(-9, 10, (4, 5, 6)).astype(np.int32)
    filters = [rng.integers(-2, 3, k).astype(np.int32) for k in (3, 3, 5)]
    got = call_separable(xp, x, filters, 3, "reflect")
    assert got.dtype == np.int32
    np.testing.assert_array_equal(to_np(got), ref_separable(x, filters, 3, "reflect", np.int64))


@pytest.mark.parametrize("border", ["zero", "reflect"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(5, 6), (6, 5), (2, 5, 6), (1, 7), (7, 1), (2, 3, 4, 5)])
def test_separable_rank_2_applies_the_height_filter(xp, rng, shape, dtype, border):
    """Rank 2 convolves along the height, then the width: the loop reference, and exactly what rank 3
    gives with a depth axis of size 1."""
    x = rng.uniform(-1, 1, shape).astype(dtype)
    fh = rng.uniform(-1, 1, 5).astype(dtype)
    fw = rng.uniform(-1, 1, 3).astype(dtype)
    X, FH, FW = xp.asarray(x), xp.asarray(fh), xp.asarray(fw)
    deep = X.reshape(shape[:-2] + (1,) + shape[-2:])
    cases = {"both": (fh, fw, FH, FW), "height": (fh, None, FH, None), "width": (None, fw, None, FW)}
    got = {}
    for name, (h, w, H, W) in cases.items():
        got[name] = cv.convolve_separable(X, None, H, W, rank=2, border=border)
        assert type(got[name]) is xp.ndarray and got[name].dtype == dtype and got[name].shape == shape
        expected = ref_separable(x.astype(np.float64), [h, w], 2, border, np.float64)
        np.testing.assert_allclose(to_np(got[name]), expected, rtol=0, atol=tolerance(dtype, 4 * 8), err_msg=name)
        # Each pass rounds to the dtype of the input, so the loop with that rounding is the same array
        # in double precision (same products, same order).
        if dtype is np.float64:
            np.testing.assert_array_equal(to_np(got[name]), ref_separable(x, [h, w], 2, border, np.float64))
        # The rank-3 route, with and without a depth filter argument that is absent.
        through_rank_3 = cv.convolve_separable(deep, None, H, W, rank=3, border=border)
        np.testing.assert_array_equal(to_np(through_rank_3).reshape(shape), to_np(got[name]), err_msg=name)
        np.testing.assert_array_equal(
            to_np(cv.convolve_separable_2d(X, H, W, border=border)), to_np(got[name]), err_msg=name)
    # A height-only filter is convolve() with a (K, 1) kernel.
    column = cv.convolve(X, xp.asarray(fh.reshape(5, 1)), rank=2, border=border)
    np.testing.assert_array_equal(to_np(got["height"]), to_np(column))
    # Controls: the height filter matters (what dropping it gives is the width-only result), and the two
    # filters are not interchangeable. Skipped where an axis of size 1 leaves a single term.
    if min(shape[-2:]) > 1:
        assert np.abs(to_np(got["both"]) - to_np(got["width"])).max() > 0.05
        swapped = cv.convolve_separable(X, None, xp.asarray(np.pad(fw, 1)), xp.asarray(fh[1:4]), rank=2, border=border)
        assert np.abs(to_np(got["both"]) - to_np(swapped)).max() > 0.05


def test_separable_rank_2_is_the_outer_product_kernel(xp, rng):
    x = rng.standard_normal((2, 7, 8))
    fh, fw = rng.standard_normal(5), rng.standard_normal(7)
    fhb = rng.standard_normal((2, 3))  # one height filter per batch
    for border in ("zero", "reflect"):
        got = cv.convolve_separable_2d(xp.asarray(x), xp.asarray(fh), xp.asarray(fw), border=border)
        full = cv.convolve_2d(xp.asarray(x), xp.asarray(fh[:, None] * fw[None, :]), border=border)
        # Double precision; 35 terms of order 1 summed in another order.
        np.testing.assert_allclose(to_np(got), to_np(full), rtol=0, atol=1e-12)
        got = to_np(cv.convolve_separable_2d(xp.asarray(x), xp.asarray(fhb), xp.asarray(fw), border=border))
        for b in range(2):
            one = ref_separable(x[b], [fhb[b], fw], 2, border, np.float64)
            np.testing.assert_array_equal(got[b], one)


def test_separable_cases_noa_does_not_compute(xp, rng):
    x = xp.asarray(rng.uniform(-1, 1, (5, 6)).astype(np.float32))
    f = xp.asarray(rng.uniform(-1, 1, 3).astype(np.float32))
    # No filter at all: noa writes nothing.
    for filters in ((None, None, None), (f, None, None)):  # a depth filter does not count at rank 2
        with pytest.raises(NotImplementedError, match="no filter"):
            cv.convolve_separable(x, *filters, rank=2)
    with pytest.raises(ValueError, match="odd"):
        cv.convolve_separable(x, None, None, xp.asarray(np.ones(4, dtype=np.float32)), rank=2)
    with pytest.raises(ValueError, match="odd"):  # checked even where the filter would be ignored
        cv.convolve_separable(x, xp.asarray(np.ones(2, dtype=np.float32)), None, f, rank=2)
