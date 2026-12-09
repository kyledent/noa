# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""standardize_ifft() checked in real space: mean 0, standard deviation 1, and (x - mean) / std.

Spectra, layouts and inverse transforms are made with numpy.fft alone, in double precision, under
each of noa's four normalisations.
"""
import importlib

import numpy as np
import pytest
from conftest import to_np

st = importlib.import_module("noa_python.signal.standardize")

NAMES = ["h", "hc", "f", "fc"]
NORMS = ["forward", "backward", "ortho", "none"]
# numpy's norm= for the forward and the inverse transform under each of noa's modes. "none" scales
# neither direction: numpy's "backward" forward transform and "forward" inverse transform.
NUMPY_FORWARD = {"forward": "forward", "backward": "backward", "ortho": "ortho", "none": "backward"}
NUMPY_INVERSE = {"forward": "forward", "backward": "backward", "ortho": "ortho", "none": "forward"}
# (logical shape, rank): odd, even, tiny and size-1 axes, with and without batch axes.
CASES = [
    ((16,), 1), ((15,), 1), ((3, 8), 1), ((2,), 1), ((3,), 1), ((4,), 1), ((2, 3, 5), 1),
    ((12, 10), 2), ((9, 7), 2), ((8, 9), 2), ((2, 3, 6, 7), 2), ((6, 2), 2), ((5, 1), 2), ((1, 8), 2),
    ((4, 6, 8), 3), ((5, 7, 9), 3), ((2, 4, 5, 6), 3), ((2, 1, 6, 8), 3),
]


def ranked_axes(ndim, rank):
    return tuple(range(ndim - rank, ndim))


def shifted(a, axes, inverse=False):
    if not axes:
        return a
    return np.fft.ifftshift(a, axes=axes) if inverse else np.fft.fftshift(a, axes=axes)


def spectrum(img, rank, name, norm):
    axes = ranked_axes(img.ndim, rank)
    if name[0] == "f":
        s = np.fft.fftn(img, axes=axes, norm=NUMPY_FORWARD[norm])
        return shifted(s, axes) if name == "fc" else s
    s = np.fft.rfftn(img, axes=axes, norm=NUMPY_FORWARD[norm])
    return shifted(s, axes[:-1]) if name == "hc" else s


def image(spec, shape, rank, name, norm):
    """The inverse transform under the same mode; divided by the element count for "none", as in noa's tests."""
    axes = ranked_axes(len(shape), rank)
    if name[0] == "f":
        s = shifted(spec, axes, inverse=True) if name == "fc" else spec
        out = np.fft.ifftn(s, axes=axes, norm=NUMPY_INVERSE[norm]).real
    else:
        s = shifted(spec, axes[:-1], inverse=True) if name == "hc" else spec
        out = np.fft.irfftn(s, s=[shape[a] for a in axes], axes=axes, norm=NUMPY_INVERSE[norm])
    if norm == "none":
        out = out / np.prod([shape[a] for a in axes])
    return out


def dc_index(shape, rank, name):
    index = [slice(None)] * len(shape)
    for axis in ranked_axes(len(shape), rank):
        centred = name.endswith("c") and (name[0] == "f" or axis != len(shape) - 1)
        index[axis] = shape[axis] // 2 if centred else 0
    return tuple(index)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("shape,rank", CASES)
def test_inverse_transform_has_mean_0_and_stddev_1(xp, rng, shape, rank, norm, dtype):
    axes = ranked_axes(len(shape), rank)
    img = rng.normal(2.4, 4.1, shape)  # as in noa's tests
    expected = (img - img.mean(axis=axes, keepdims=True)) / img.std(axis=axes, keepdims=True)
    double = dtype is np.complex128
    # The energy without the zero frequency is, in the full layouts, a difference of two sums made
    # in the precision of the spectrum; it loses 1 + mean^2 / variance in relative accuracy, which
    # is ~1.3 for these images but can be large by chance for the arrays of two to five elements.
    loss = float((1 + img.mean(axis=axes) ** 2 / img.var(axis=axes)).max())
    for name in NAMES:
        x = spectrum(img, rank, name, norm).astype(dtype)
        got = st.standardize_ifft(name, xp.asarray(x), shape, rank=rank, norm=norm)
        assert type(got) is xp.ndarray
        assert got.dtype == dtype
        assert got.shape == x.shape
        back = image(to_np(got).astype(np.complex128), shape, rank, name, norm)
        # Per batch. The zero frequency is set to exactly 0, so the mean is 0 to rounding.
        np.testing.assert_allclose(back.mean(axis=axes), 0, atol=1e-12 if double else 1e-6, err_msg=name)
        # A few ULPs on the energy, times the loss (noa's own tests allow 1e-5 to 1e-4 in single).
        tol = (1e-12 if double else 3e-6) * loss
        np.testing.assert_allclose(back.std(axis=axes), 1, atol=tol, err_msg=name)
        # And it is the standardised image itself (values up to ~4).
        np.testing.assert_allclose(back, expected, atol=10 * tol, err_msg=name)


def test_control_wrong_layout_or_norm_is_not_standardised(xp, rng):
    """The statistics can fail: with the wrong zero-frequency position or scale they are far off."""
    shape, rank = (12, 10), 2
    img = rng.normal(2.4, 4.1, shape)
    x = xp.asarray(spectrum(img, rank, "h", "forward"))
    good = image(to_np(st.standardize_ifft2("h", x, shape)), shape, rank, "h", "forward")
    assert abs(good.mean()) < 1e-12 and abs(good.std() - 1) < 1e-12
    wrong_layout = image(to_np(st.standardize_ifft2("hc", x, shape)), shape, rank, "h", "forward")
    assert abs(wrong_layout.mean()) > 0.1
    wrong_norm = to_np(st.standardize_ifft2("h", x, shape, norm="backward"))
    assert abs(image(wrong_norm, shape, rank, "h", "forward").std() - 1) > 0.5


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("shape,rank", [
    ((16,), 1), ((15,), 1), ((6, 8), 2), ((6, 7), 2), ((2, 5, 8), 2), ((4, 5, 6), 3),
])
def test_half_and_full_layouts_agree(xp, rng, shape, rank, norm):
    """The half layouts count the columns between the first and the real Nyquist twice."""
    img = rng.normal(-1.0, 2.0, shape)
    half_width = shape[-1] // 2 + 1
    options = {"rank": rank, "norm": norm}
    full = to_np(st.standardize_ifft("f", xp.asarray(spectrum(img, rank, "f", norm)), shape, **options))
    half = to_np(st.standardize_ifft("h", xp.asarray(spectrum(img, rank, "h", norm)), shape, **options))
    # Double precision; the two sum the same energy in different orders.
    np.testing.assert_allclose(half, full[..., :half_width], atol=1e-11 * np.abs(full).max())
    assert np.abs(full).max() > 0


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_delta_input(xp, dtype):
    """A single 1 among N zeros: mean 1 / N, variance 1 / N - 1 / N^2."""
    for shape, position in (((9,), (2,)), ((6, 8), (0, 0)), ((5, 6), (4, 3)), ((4, 5, 6), (1, 2, 3))):
        rank, n = len(shape), int(np.prod(shape))
        img = np.zeros(shape)
        img[position] = 1.0
        expected = (img - 1 / n) / np.sqrt(1 / n - 1 / n**2)
        for name in NAMES:
            x = spectrum(img, rank, name, "forward").astype(dtype)
            got = st.standardize_ifft(name, xp.asarray(x), shape, rank=rank)
            back = image(to_np(got).astype(np.complex128), shape, rank, name, "forward")
            np.testing.assert_allclose(back, expected, atol=1e-10 if dtype is np.complex128 else 5e-5)


def test_batches_are_standardised_independently(xp, rng):
    shape, rank = (3, 2, 6, 7), 2
    img = rng.normal(size=shape) * np.array([1.0, 10.0, 100.0]).reshape(3, 1, 1, 1) + 5.0
    for name in NAMES:
        x = spectrum(img, rank, name, "forward")
        got = to_np(st.standardize_ifft(name, xp.asarray(x), shape, rank=rank))
        for b in np.ndindex(shape[:2]):
            one = to_np(st.standardize_ifft(name, xp.asarray(x[b]), shape[2:], rank=rank))
            np.testing.assert_allclose(got[b], one, atol=1e-13)
        # The deduced rank (BDHW: D > 1 means 3) is another grouping, so another result.
        deduced = to_np(st.standardize_ifft(name, xp.asarray(spectrum(img, 3, name, "forward")), shape))
        by_name = to_np(st.standardize_ifft3(name, xp.asarray(spectrum(img, 3, name, "forward")), shape))
        np.testing.assert_array_equal(deduced, by_name)
    x = xp.asarray(spectrum(img, 1, "h", "forward"))
    np.testing.assert_array_equal(
        to_np(st.standardize_ifft1("h", x, shape)), to_np(st.standardize_ifft("h", x, shape, rank=1))
    )


def test_constant_input_as_in_noa(xp):
    """No energy outside the zero frequency: zeros in the full layouts, 0 / 0 in the half layouts."""
    shape, rank = (6, 8), 2
    for name in NAMES:
        physical = shape if name[0] == "f" else (6, 5)
        x = np.zeros(physical, np.complex64)
        dc = dc_index(shape, rank, name)
        x[dc] = 3.0
        got = to_np(st.standardize_ifft(name, xp.asarray(x), shape, rank=rank))
        assert got[dc] == 0
        if name[0] == "f":
            np.testing.assert_array_equal(got, np.zeros(physical, np.complex64))
        else:
            others = np.ones(physical, bool)
            others[dc] = False
            assert np.isnan(got[others]).all()


def test_result_is_new_and_norm_accepts_the_enum(xp, rng):
    from noa_python.fft import Norm

    shape = (6, 8)
    img = rng.normal(size=shape)
    x = spectrum(img, 2, "h", "ortho").astype(np.complex64)
    xd = xp.asarray(x)
    got = st.standardize_ifft("h", xd, shape, rank=2, norm=Norm.ORTHO)
    by_name = st.standardize_ifft("h", xd, shape, rank=2, norm="ortho")
    np.testing.assert_array_equal(to_np(got), to_np(by_name))
    got[...] = 0
    np.testing.assert_array_equal(to_np(xd), x)
    # The default is noa's: Norm.FORWARD.
    default = to_np(st.standardize_ifft("h", xd, shape, rank=2))
    forward = to_np(st.standardize_ifft("h", xd, shape, rank=2, norm=Norm.FORWARD))
    np.testing.assert_array_equal(default, forward)
    assert np.abs(default - to_np(by_name)).max() > 0.1


def test_errors(xp):
    x = xp.zeros((6, 5), dtype=np.complex64)
    with pytest.raises(ValueError, match="does not remap"):
        st.standardize_ifft("h2hc", x, (6, 8), rank=2)
    with pytest.raises(TypeError, match="complex"):
        st.standardize_ifft("h", x.real, (6, 8), rank=2)
    with pytest.raises(ValueError, match="does not match"):
        st.standardize_ifft("f", x, (6, 8), rank=2)
    with pytest.raises(ValueError, match="ambiguous"):
        st.standardize_ifft("h", x, (6, 8))
    with pytest.raises(TypeError):
        st.standardize_ifft("h", [[1j, 2j]], (1, 2), rank=1)
