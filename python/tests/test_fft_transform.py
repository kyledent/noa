# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Transforms against numpy.fft computed in double precision."""
import numpy as np
import pytest
from conftest import to_np

from noa_python import fft as nf

SHAPES = [((16,), 1), ((15,), 1), ((3, 16), 1), ((8, 10), 2), ((7, 9), 2), ((2, 8, 9), 2),
          ((4, 6, 8), 3), ((5, 6, 7), 3), ((2, 4, 6, 8), 3)]
# Single precision: a transform of N elements of unit variance accumulates rounding of a few
# ulp of the largest term; 5e-5 relative to the spectrum's peak is ~100x that for these sizes.
TOL = {np.dtype(np.float32): 5e-5, np.dtype(np.float64): 1e-12}


def axes_of(shape, rank):
    return tuple(range(len(shape) - rank, len(shape)))


def numpy_norm(norm, forward):
    if norm == "none":
        return "backward" if forward else "forward"
    return norm


@pytest.mark.parametrize("norm", ["forward", "ortho", "backward", "none"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape,rank", SHAPES)
def test_r2c_c2r(xp, rng, shape, rank, dtype, norm):
    x = rng.normal(size=shape)
    axes = axes_of(shape, rank)
    got = nf.r2c(xp.asarray(x.astype(dtype)), rank=rank, norm=norm)
    cdtype = np.complex64 if dtype == np.float32 else np.complex128
    assert type(got) is xp.ndarray and got.dtype == cdtype
    assert got.shape == nf.rfft_shape(shape)
    ref = np.fft.rfftn(x.astype(dtype).astype(np.float64), axes=axes, norm=numpy_norm(norm, True))
    tol = TOL[np.dtype(dtype)] * abs(ref).max()
    np.testing.assert_allclose(to_np(got), ref, atol=tol)

    back = nf.c2r(got, shape, rank=rank, norm=norm)
    assert back.dtype == dtype and back.shape == tuple(shape)
    ref_back = np.fft.irfftn(ref, s=[shape[a] for a in axes], axes=axes, norm=numpy_norm(norm, False))
    np.testing.assert_allclose(to_np(back), ref_back, atol=TOL[np.dtype(dtype)] * abs(ref_back).max())
    if norm != "none":
        np.testing.assert_allclose(to_np(back), x, atol=TOL[np.dtype(dtype)] * 10)
    else:  # neither direction is scaled: the round trip multiplies by the number of elements
        count = np.prod([shape[a] for a in axes])
        np.testing.assert_allclose(to_np(back) / count, x, atol=TOL[np.dtype(dtype)] * 10)


@pytest.mark.parametrize("norm", ["forward", "ortho", "backward", "none"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape,rank", SHAPES)
def test_c2c(xp, rng, shape, rank, dtype, norm):
    x = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    axes = axes_of(shape, rank)
    tol = TOL[np.dtype(np.float32 if dtype == np.complex64 else np.float64)]
    fwd = nf.c2c(xp.asarray(x), nf.Sign.FORWARD, rank=rank, norm=norm)
    assert type(fwd) is xp.ndarray and fwd.dtype == dtype
    ref = np.fft.fftn(x.astype(np.complex128), axes=axes, norm=numpy_norm(norm, True))
    np.testing.assert_allclose(to_np(fwd), ref, atol=tol * abs(ref).max())
    bwd = nf.c2c(xp.asarray(x), -nf.Sign.FORWARD, rank=rank, norm=norm)
    ref = np.fft.ifftn(x.astype(np.complex128), axes=axes, norm=numpy_norm(norm, False))
    np.testing.assert_allclose(to_np(bwd), ref, atol=tol * abs(ref).max())


def test_default_norm_is_forward_and_names_match(xp, rng):
    x = xp.asarray(rng.normal(size=(2, 8, 10)).astype(np.float32))
    assert nf.NORM_DEFAULT is nf.Norm.FORWARD
    h = nf.rfft2(x)
    # With norm=FORWARD the zero-frequency term is the mean of each image.
    np.testing.assert_allclose(to_np(h[:, 0, 0]).real, to_np(x).mean(axis=(1, 2)), atol=1e-6)
    np.testing.assert_array_equal(to_np(h), to_np(nf.r2c(x, rank=2, norm="forward")))
    np.testing.assert_array_equal(to_np(nf.rfft(x, rank=2)), to_np(h))
    np.testing.assert_array_equal(to_np(nf.irfft2(h, x.shape)), to_np(nf.c2r(h, x.shape, rank=2)))
    assert nf.rfft1(x).shape == (2, 8, 6) and nf.rfft3(x).shape == (2, 8, 6)
    c = h.astype(np.complex64)
    np.testing.assert_array_equal(to_np(nf.fft2(c)), to_np(nf.c2c(c, nf.Sign.FORWARD, rank=2)))
    np.testing.assert_array_equal(to_np(nf.ifft3(c)), to_np(nf.c2c(c, nf.Sign.BACKWARD, rank=3)))
    np.testing.assert_allclose(to_np(nf.ifft1(nf.fft1(c))), to_np(c), atol=1e-6)


def test_rank_deduction_follows_bdhw(xp, rng):
    x = xp.asarray(rng.normal(size=(3, 1, 8, 10)).astype(np.float32))
    np.testing.assert_array_equal(to_np(nf.r2c(x)), to_np(nf.r2c(x, rank=2)))
    with pytest.raises(ValueError, match="ambiguous"):
        nf.r2c(x[0, 0])


def test_type_and_shape_errors(xp):
    with pytest.raises(TypeError):
        nf.r2c(xp.zeros((4, 4), dtype=np.complex64), rank=2)
    with pytest.raises(TypeError):
        nf.r2c(xp.zeros((4, 4), dtype=np.int32), rank=2)
    with pytest.raises(TypeError):
        nf.c2r(xp.zeros((4, 3), dtype=np.float32), (4, 4), rank=2)
    with pytest.raises(ValueError, match="non-redundant shape"):
        nf.c2r(xp.zeros((4, 4), dtype=np.complex64), (4, 4), rank=2)
    with pytest.raises(TypeError):
        nf.c2c(xp.zeros((4, 4), dtype=np.float32), nf.Sign.FORWARD, rank=2)


def test_fast_sizes():
    from noa_python.fft.factory import _SIZES_EVEN_CUFFT, _SIZES_EVEN_FFTW

    def smooth(n, primes):
        for p in primes:
            while n % p == 0:
                n //= p
        return n

    for table, primes in ((_SIZES_EVEN_CUFFT, (2, 3, 5, 7)), (_SIZES_EVEN_FFTW, (2, 3, 5, 7))):
        assert list(table) == sorted(set(table)) and all(n % 2 == 0 for n in table)
    assert all(smooth(n, (2, 3, 5, 7)) == 1 for n in _SIZES_EVEN_CUFFT)
    assert all(smooth(n, (2, 3, 5, 7)) in (1, 11, 13) for n in _SIZES_EVEN_FFTW)
    assert (len(_SIZES_EVEN_FFTW), len(_SIZES_EVEN_CUFFT)) == (559, 315)
    assert nf.next_fast_size(1) == 2 and nf.next_fast_size(64) == 64 and nf.next_fast_size(65) == 70
    assert nf.next_fast_size(65, library="fftw") == 66
    assert nf.next_fast_size(4097) == 4116 and nf.next_fast_size(16800) == 16800
    assert nf.next_fast_size(20001) == 20002 and nf.next_fast_size(20002) == 20002
    assert nf.next_fast_shape((3, 1, 65, 127)) == (3, 1, 70, 128)
    assert nf.next_fast_shape((65, 127), rank=1) == (65, 128)
    assert nf.next_fast_shape_3d((1, 65, 127)) == (1, 70, 128)
