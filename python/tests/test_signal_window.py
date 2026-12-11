# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/core/Window.hpp (tests: tests/noa/signal/TestSignalWindows.cpp).
"""Windows against their definitions written as loops, against SciPy, and noa's own test values.

Where SciPy and noa coincide: ``scipy.signal.windows.gaussian`` and ``blackman`` with
``sym=True`` are the same functions as noa's. Where they do not: SciPy's periodic windows
(``sym=False``) have no noa counterpart, SciPy has no sinc window (``constant *
numpy.sinc(constant * x)`` is the same function and is used instead), SciPy's blackman of one
element is 1 while noa's is NaN, and SciPy has no half-window or sum normalisation.
"""
import math

import numpy as np
import pytest
import scipy.signal.windows as sw
from conftest import to_np

from noa_python.signal import window as nw

SIZES = [2, 3, 4, 5, 20, 21, 64, 65]
DTYPES = [np.float32, np.float64]


# -- references: the definitions, one sample at a time ---------------------------------------------
def ref_gaussian(n, stddev):
    c = (n - 1) / 2
    return np.array([math.exp(-((i - c) ** 2) / (2 * stddev ** 2)) for i in range(n)])


def ref_blackman(n):
    return np.array([
        0.42 - 0.5 * math.cos(2 * math.pi * i / (n - 1)) + 0.08 * math.cos(4 * math.pi * i / (n - 1))
        for i in range(n)
    ])


def ref_sinc(n, constant):
    c = (n - 1) / 2
    out = []
    for i in range(n):
        x = i - c
        out.append(constant if x == 0 else math.sin(math.pi * x * constant) / (math.pi * x))
    return np.array(out)


WINDOWS = {
    "gaussian": (lambda n, **kw: nw.window_gaussian(n, 3.7, **kw), lambda n: ref_gaussian(n, 3.7)),
    "blackman": (lambda n, **kw: nw.window_blackman(n, **kw), ref_blackman),
    "sinc": (lambda n, **kw: nw.window_sinc(n, 0.33, **kw), lambda n: ref_sinc(n, 0.33)),
    "sinc1": (lambda n, **kw: nw.window_sinc(n, 1.0, **kw), lambda n: ref_sinc(n, 1.0)),
}


def tolerance(dtype):
    # The samples are at most 1 in magnitude and are computed in double precision: a few units
    # in the last place of double (1e-14), or the rounding to single precision (6e-8 -> 2e-7).
    return 1e-14 if dtype == np.float64 else 2e-7


@pytest.mark.parametrize("name", list(WINDOWS))
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_full_window_is_the_definition(xp, name, n, dtype):
    make, ref = WINDOWS[name]
    out = make(n, dtype=dtype, xp=xp)
    assert isinstance(out, xp.ndarray)
    assert out.dtype == dtype
    assert out.shape == (n,)
    np.testing.assert_allclose(to_np(out), ref(n), rtol=0, atol=tolerance(dtype))


@pytest.mark.parametrize("name", list(WINDOWS))
@pytest.mark.parametrize("n", SIZES)
def test_half_window_is_the_second_half(xp, name, n):
    make, ref = WINDOWS[name]
    half = make(n, half_window=True, dtype=np.float64, xp=xp)
    assert half.shape == ((n - 1) // 2 + 1,)
    np.testing.assert_allclose(to_np(half), ref(n)[n // 2:], rtol=0, atol=1e-14)
    # The same samples as the tail of the full window the library returns. Not asserted to be
    # bit-identical: a vectorised exp/cos may round an element differently by its position.
    full = make(n, dtype=np.float64, xp=xp)
    np.testing.assert_allclose(to_np(half), to_np(full)[n // 2:], rtol=0, atol=1e-15)


@pytest.mark.parametrize("name", list(WINDOWS))
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_normalize_divides_by_the_sum_of_what_is_returned(xp, name, n, dtype):
    make, ref = WINDOWS[name]
    full_ref = ref(n)
    if abs(full_ref.sum()) < 1e-6:
        # Blackman of two elements is (-1.4e-17, -1.4e-17): dividing by its sum is rounding noise.
        pytest.skip("the window sums to zero")
    # The sums are of order 1 to n, so the relative error of the quotient is that of the samples.
    rtol = 1e-12 if dtype == np.float64 else 1e-6
    atol = 1e-14 if dtype == np.float64 else 2e-7
    sum_atol = 1e-12 if dtype == np.float64 else 1e-5

    full = to_np(make(n, normalize=True, dtype=dtype, xp=xp))
    np.testing.assert_allclose(full, full_ref / full_ref.sum(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(full.sum(dtype=np.float64), 1.0, rtol=0, atol=sum_atol)

    # With half_window, noa divides by the sum of the half it generates, not of the full window.
    half_ref = full_ref[n // 2:]
    half = to_np(make(n, normalize=True, half_window=True, dtype=dtype, xp=xp))
    np.testing.assert_allclose(half, half_ref / half_ref.sum(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(half.sum(dtype=np.float64), 1.0, rtol=0, atol=sum_atol)


def _in_order_sum(values):
    total = 0.0
    for value in values.tolist():
        total += value
    return total


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("half_window", [False, True])
def test_normalization_divides_by_the_sum_taken_in_index_order(xp, dtype, half_window):
    """noa adds the double-precision samples one by one; the quotient is then exact.

    The width grows with the size, so that no sample is subnormal in single precision: a GPU
    may flush those to zero, which is not what is under test here.
    """
    for n in list(range(1, 65)) + [127, 128, 129, 255, 1000, 4097]:
        stddev = max(1.0, n / 6)
        raw = to_np(nw.window_gaussian(n, stddev, half_window=half_window, dtype=np.float64, xp=xp))
        expected = raw.astype(dtype) / dtype(_in_order_sum(raw))
        got = to_np(nw.window_gaussian(n, stddev, normalize=True, half_window=half_window, dtype=dtype, xp=xp))
        np.testing.assert_array_equal(got, expected)


def test_control_the_order_of_the_sum_matters():
    """The check above can fail: the library's own sum differs from the in-order one for some sizes."""
    differing = 0
    for n in range(2, 4098):
        raw = nw.window_gaussian(n, max(1.0, n / 6), dtype=np.float64)
        differing += float(raw.sum()) != _in_order_sum(raw)
    assert differing > 0


def test_control_normalized_half_is_not_the_tail_of_the_normalized_full(xp):
    """The check above can fail: the two normalisations differ by about a factor of two."""
    full = to_np(nw.window_gaussian(21, 3.7, normalize=True, dtype=np.float64, xp=xp))
    half = to_np(nw.window_gaussian(21, 3.7, normalize=True, half_window=True, dtype=np.float64, xp=xp))
    assert np.abs(half - full[10:]).max() > 0.05


def test_control_wrong_centre_is_detected():
    """The definition test can fail: a centre of n // 2 for an even size is clearly different."""
    n, stddev = 20, 3.7
    wrong = np.array([math.exp(-((i - n // 2) ** 2) / (2 * stddev ** 2)) for i in range(n)])
    out = nw.window_gaussian(n, stddev, dtype=np.float64)
    assert np.abs(out - wrong).max() > 0.05
    np.testing.assert_allclose(out, ref_gaussian(n, stddev), rtol=0, atol=1e-14)


# -- SciPy ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", SIZES)
def test_gaussian_and_blackman_are_scipy_symmetric_windows(xp, n):
    # Same closed forms evaluated in double precision by different code: 1e-12 absolute.
    for stddev in (0.8, 3.7, 40.0):
        out = nw.window_gaussian(n, stddev, dtype=np.float64, xp=xp)
        np.testing.assert_allclose(to_np(out), sw.gaussian(n, stddev, sym=True), rtol=0, atol=1e-12)
    out = nw.window_blackman(n, dtype=np.float64, xp=xp)
    np.testing.assert_allclose(to_np(out), sw.blackman(n, sym=True), rtol=0, atol=1e-12)
    np.testing.assert_allclose(to_np(out), np.blackman(n), rtol=0, atol=1e-12)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("constant", [1.0, 0.33, 0.05])
def test_sinc_is_numpy_sinc(xp, n, constant):
    x = np.arange(n) - (n - 1) / 2
    out = nw.window_sinc(n, constant, dtype=np.float64, xp=xp)
    np.testing.assert_allclose(to_np(out), constant * np.sinc(constant * x), rtol=0, atol=1e-12)


def test_control_scipy_periodic_window_is_a_different_function():
    out = nw.window_blackman(20, dtype=np.float64)
    assert np.abs(out - sw.blackman(20, sym=False)).max() > 1e-2


# -- noa's own test values (TestSignalWindows.cpp), tolerance 1e-8 as there ------------------------
BLACKMAN_20 = [
    -1.38777878e-17, 1.02226199e-02, 4.50685843e-02, 1.14390287e-01,
    2.26899356e-01, 3.82380768e-01, 5.66665187e-01, 7.52034438e-01,
    9.03492728e-01, 9.88846031e-01, 9.88846031e-01, 9.03492728e-01,
    7.52034438e-01, 5.66665187e-01, 3.82380768e-01, 2.26899356e-01,
    1.14390287e-01, 4.50685843e-02, 1.02226199e-02, -1.38777878e-17,
]
BLACKMAN_21 = [
    -1.38777878e-17, 9.19310140e-03, 4.02128624e-02, 1.01386014e-01,
    2.00770143e-01, 3.40000000e-01, 5.09787138e-01, 6.89171267e-01,
    8.49229857e-01, 9.60249618e-01, 1.00000000e+00, 9.60249618e-01,
    8.49229857e-01, 6.89171267e-01, 5.09787138e-01, 3.40000000e-01,
    2.00770143e-01, 1.01386014e-01, 4.02128624e-02, 9.19310140e-03,
    -1.38777878e-17,
]
SINC_20_1 = [
    -0.0335063, 0.03744822, -0.04244132, 0.04897075, -0.05787452,
    0.07073553, -0.09094568, 0.12732395, -0.21220659, 0.63661977,
    0.63661977, -0.21220659, 0.12732395, -0.09094568, 0.07073553,
    -0.05787452, 0.04897075, -0.04244132, 0.03744822, -0.0335063,
]
SINC_21_033 = [
    -0.02575181, 0.0033284, 0.03600192, 0.0376097, -0.00333114,
    -0.05672324, -0.06718948, 0.00333279, 0.13946854, 0.2739827,
    0.33, 0.2739827, 0.13946854, 0.00333279, -0.06718948,
    -0.05672324, -0.00333114, 0.0376097, 0.03600192, 0.0033284,
    -0.02575181,
]


@pytest.mark.parametrize("make, expected", [
    (lambda **kw: nw.window_blackman(20, **kw), BLACKMAN_20),
    (lambda **kw: nw.window_blackman(21, **kw), BLACKMAN_21),
    (lambda **kw: nw.window_sinc(20, 1.0, **kw), SINC_20_1),
    (lambda **kw: nw.window_sinc(21, 0.33, **kw), SINC_21_033),
], ids=["blackman20", "blackman21", "sinc20", "sinc21"])
def test_noa_test_values(xp, make, expected):
    expected = np.array(expected)
    n = expected.size
    full = make(normalize=False, half_window=False, dtype=np.float64, xp=xp)
    np.testing.assert_allclose(to_np(full), expected, rtol=0, atol=1e-8)
    half = make(normalize=False, half_window=True, dtype=np.float64, xp=xp)
    np.testing.assert_allclose(to_np(half), expected[10:], rtol=0, atol=1e-8)
    assert half.shape == (n - 10,)


# -- single samples ---------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 20, 21])
def test_samples_are_the_window_elements(xp, n):
    samplers = {
        "gaussian": (lambda i, **kw: nw.window_gaussian_sample(i, n, 3.7, **kw), ref_gaussian(n, 3.7)),
        "sinc": (lambda i, **kw: nw.window_sinc_sample(i, n, 0.33, **kw), ref_sinc(n, 0.33)),
    }
    if n > 1:
        samplers["blackman"] = (lambda i, **kw: nw.window_blackman_sample(i, n, **kw), ref_blackman(n))
    for sample, ref in samplers.values():
        # Python integers give Python floats.
        for i in range(n):
            value = sample(i)
            assert type(value) is float
            assert value == pytest.approx(ref[i], rel=0, abs=1e-14)
        # With half_window, index 0 is the first sample of the half-window.
        for i in range(n - n // 2):
            assert sample(i, half_window=True) == pytest.approx(ref[n // 2 + i], rel=0, abs=1e-14)
        # Integer arrays give double-precision arrays of the same kind.
        index = xp.arange(n)
        values = sample(index)
        assert isinstance(values, xp.ndarray) and values.dtype == np.float64
        np.testing.assert_allclose(to_np(values), ref, rtol=0, atol=1e-14)
        values = sample(xp.arange(n - n // 2), half_window=True)
        np.testing.assert_allclose(to_np(values), ref[n // 2:], rtol=0, atol=1e-14)


def test_samples_of_an_empty_window_are_zero(xp):
    assert nw.window_gaussian_sample(0, 0, 1.0) == 0.0
    assert nw.window_blackman_sample(3, -2) == 0.0
    assert nw.window_sinc_sample(0, 0, 1.0) == 0.0
    out = nw.window_sinc_sample(xp.arange(3), 0, 1.0)
    np.testing.assert_array_equal(to_np(out), np.zeros(3))


# -- edges ------------------------------------------------------------------------------------------
def test_one_element(xp):
    np.testing.assert_array_equal(to_np(nw.window_gaussian(1, 2.0, xp=xp)), [1.0])
    np.testing.assert_array_equal(to_np(nw.window_gaussian(1, 2.0, half_window=True, xp=xp)), [1.0])
    np.testing.assert_array_equal(to_np(nw.window_sinc(1, 0.25, dtype=np.float64, xp=xp)), [0.25])
    np.testing.assert_array_equal(to_np(nw.window_sinc(1, 0.25, normalize=True, xp=xp)), [1.0])
    # A one-element blackman window is 1, as in NumPy and SciPy (the formula alone is 0 / 0).
    np.testing.assert_array_equal(to_np(nw.window_blackman(1, xp=xp)), [1.0])
    assert sw.blackman(1)[0] == 1.0


def test_zero_and_negative_sizes(xp):
    for make in (lambda **kw: nw.window_gaussian(0, 1.0, **kw),
                 lambda **kw: nw.window_blackman(0, **kw),
                 lambda **kw: nw.window_sinc(0, 1.0, **kw)):
        out = make(xp=xp)
        assert isinstance(out, xp.ndarray) and out.shape == (0,) and out.dtype == np.float32
        with pytest.raises(NotImplementedError):
            make(half_window=True, xp=xp)
    with pytest.raises(ValueError):
        nw.window_gaussian(-1, 1.0, xp=xp)


def test_defaults_and_dtype_errors():
    out = nw.window_gaussian(8, 2.0)
    assert isinstance(out, np.ndarray) and out.dtype == np.float32
    # Not normalised by default (noa's WindowOptions): the two middle samples are exp(-1/32).
    np.testing.assert_allclose(out[3:5], math.exp(-0.25 / 8.0), rtol=0, atol=1e-7)
    with pytest.raises(TypeError):
        nw.window_gaussian(8, 2.0, dtype=np.int32)
    with pytest.raises(TypeError):
        nw.window_blackman(8, dtype=np.complex64)


def test_sinc_centre_sample_is_the_constant_for_odd_sizes(xp):
    for constant in (1.0, 0.33, 2.5):
        out = to_np(nw.window_sinc(21, constant, dtype=np.float64, xp=xp))
        assert out[10] == constant
        half = to_np(nw.window_sinc(21, constant, half_window=True, dtype=np.float64, xp=xp))
        assert half[0] == constant
