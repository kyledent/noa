# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""noa_python.fft against the C++ library, through the oracle. Skipped without NOA_ORACLE.

The MRC round trip itself is tested here too, and that part always runs.
"""
import itertools

import numpy as np
import pytest
from conftest import to_np
from oracle import as_bdhw, read_mrc, requires_oracle, run_oracle, write_mrc

from noa_python import fft as nf

NAMES = ["h", "hc", "f", "fc"]
# (logical shape, rank). The oracle is 4-D BDHW; shapes are left-padded with ones.
CASES = [((3, 16), 1), ((3, 15), 1), ((2, 8, 10), 2), ((2, 7, 9), 2), ((2, 6, 8, 10), 3), ((2, 5, 7, 9), 3)]


def physical(shape, layout_name):
    return tuple(shape) if layout_name.startswith("f") else nf.rfft_shape(shape)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("shape", [(5,), (4, 6), (3, 4, 6), (2, 3, 4, 6), (2, 1, 4, 6)])
def test_mrc_round_trip(tmp_path, rng, shape, dtype):
    x = rng.normal(size=shape).astype(dtype)
    if dtype == np.complex64:
        x = (x + 1j * rng.normal(size=shape)).astype(dtype)
    write_mrc(tmp_path / "x.mrc", x)
    back = read_mrc(tmp_path / "x.mrc", shape)
    assert back.dtype == dtype
    np.testing.assert_array_equal(back, x)
    assert (tmp_path / "x.mrc").stat().st_size == 1024 + x.nbytes
    assert as_bdhw(shape)[-len(shape):] == shape and len(as_bdhw(shape)) == 4


@requires_oracle
@pytest.mark.oracle
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("shape,rank", CASES)
def test_remap_matches_noa(xp, tmp_path, rng, shape, rank, dtype):
    """A remap moves or conjugates values: the port must agree with noa exactly."""
    axes = tuple(range(len(shape) - rank, len(shape)))
    # A real array's spectrum, so that the half/full remaps are well defined; noise, not a smooth field.
    full = np.fft.fftn(rng.normal(size=shape), axes=axes)
    full = (full.real if dtype == np.float32 else full).astype(dtype)
    sources = {
        "f": full,
        "fc": np.fft.fftshift(full, axes=axes),
        "h": full[..., : shape[-1] // 2 + 1],
        "hc": np.fft.fftshift(full[..., : shape[-1] // 2 + 1], axes=axes[:-1]),
    }
    for src, dst in itertools.product(NAMES, NAMES):
        layout = f"{src}2{dst}"
        (expected,), _ = run_oracle(
            tmp_path, "fft.remap", [sources[src]], [physical(shape, dst)],
            layout=layout, shape=as_bdhw(shape), rank=rank,
        )
        got = nf.remap(layout, xp.asarray(sources[src]), shape, rank=rank)
        np.testing.assert_array_equal(to_np(got), expected, err_msg=layout)


@requires_oracle
@pytest.mark.oracle
@pytest.mark.parametrize("correct_nyquist", [False, True])
@pytest.mark.parametrize("layout", NAMES)
@pytest.mark.parametrize(
    "big,small,rank",
    [((3, 16), (3, 10), 1), ((2, 10, 12), (2, 6, 8), 2), ((2, 9, 11), (2, 6, 8), 2), ((2, 10, 12), (2, 6, 12), 2),
     ((8, 10, 12), (4, 6, 8), 3), ((2, 7, 9, 11), (2, 4, 6, 8), 3)],
)
def test_resize_matches_noa(xp, tmp_path, rng, big, small, rank, layout, correct_nyquist):
    axes = tuple(range(len(big) - rank, len(big)))
    for src_shape, dst_shape in ((big, small), (small, big)):
        spectrum = np.fft.fftn(rng.normal(size=src_shape), axes=axes, norm="forward").astype(np.complex64)
        x = to_np(nf.remap(f"f2{layout}", spectrum, src_shape, rank=rank))
        try:
            got = nf.resize(layout, xp.asarray(x), src_shape, dst_shape, rank=rank, correct_nyquist=correct_nyquist)
        except NotImplementedError:
            continue  # the fc + correct_nyquist case the port refuses (README, D3)
        (expected,), _ = run_oracle(
            tmp_path, "fft.resize", [x], [physical(dst_shape, layout)],
            layout=layout, input_shape=as_bdhw(src_shape), output_shape=as_bdhw(dst_shape),
            rank=rank, correct_nyquist=correct_nyquist,
        )
        # Moves are exact; the Nyquist correction averages two float32 values, which is exact
        # too unless the compilers contract or reorder it. Allow one unit in the last place.
        np.testing.assert_allclose(to_np(got), expected, rtol=2e-7, atol=0)


@requires_oracle
@pytest.mark.oracle
@pytest.mark.parametrize("norm", ["forward", "ortho", "backward", "none"])
@pytest.mark.parametrize("shape,rank", CASES)
def test_transforms_match_noa(xp, tmp_path, rng, shape, rank, norm):
    """FFTW (or cuFFT) against pocketfft (or cuFFT): same mathematics, different summation
    order, so agreement is to single-precision rounding of the largest term, not bit for bit."""
    x = rng.normal(size=shape).astype(np.float32)
    (expected,), _ = run_oracle(
        tmp_path, "fft.r2c", [x], [nf.rfft_shape(shape)], shape=as_bdhw(shape), rank=rank, norm=norm
    )
    got = to_np(nf.r2c(xp.asarray(x), rank=rank, norm=norm))
    np.testing.assert_allclose(got, expected, atol=2e-5 * abs(expected).max())

    (back,), _ = run_oracle(tmp_path, "fft.c2r", [expected], [shape], shape=as_bdhw(shape), rank=rank, norm=norm)
    got_back = to_np(nf.c2r(xp.asarray(expected), shape, rank=rank, norm=norm))
    np.testing.assert_allclose(got_back, back, atol=2e-5 * abs(back).max())

    c = (x + 1j * rng.normal(size=shape)).astype(np.complex64)
    for sign in (-1, 1):
        (expected,), _ = run_oracle(
            tmp_path, "fft.c2c", [c], [shape], shape=as_bdhw(shape), rank=rank, norm=norm, sign=sign
        )
        got = to_np(nf.c2c(xp.asarray(c), sign, rank=rank, norm=norm))
        np.testing.assert_allclose(got, expected, atol=2e-5 * abs(expected).max())


@requires_oracle
@pytest.mark.oracle
def test_next_fast_size_matches_noa(tmp_path):
    sizes = list(range(1, 600)) + [1000, 4097, 16799, 16800]
    _, text = run_oracle(tmp_path, "fft.next_fast_size", [], [], sizes=sizes)
    expected = [int(line) for line in text.split()]
    # noa answers from the cuFFT table if it was built with CUDA, from the FFTW table otherwise.
    candidates = {lib: [nf.next_fast_size(s, library=lib) for s in sizes] for lib in ("cufft", "fftw")}
    assert expected in candidates.values()
