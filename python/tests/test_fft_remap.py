# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""remap() against references built element by element from the definition of each layout.

The four reference layouts of one spectrum are built by an explicit loop over frequencies, with
no call into the library, and every one of the 16 remaps must turn one reference into another
exactly: a remap only moves or conjugates values.
"""
import itertools

import numpy as np
import pytest
from conftest import to_np

from noa_python import fft as nf

NAMES = ["h", "hc", "f", "fc"]
# (logical shape, rank): odd, even and size-1 axes, with and without batch axes.
CASES = [
    ((8,), 1), ((9,), 1), ((3, 8), 1), ((3, 9), 1),
    ((6, 8), 2), ((5, 7), 2), ((6, 7), 2), ((5, 8), 2), ((2, 6, 8), 2), ((2, 3, 5, 6), 2),
    ((4, 6, 8), 3), ((5, 7, 9), 3), ((4, 5, 6), 3), ((2, 4, 5, 6), 3), ((2, 1, 6, 8), 3),
]


def reference_layouts(shape, rank, dtype, rng):
    """A random spectrum that is Hermitian by construction, in all four layouts."""
    batch, ranked = shape[: len(shape) - rank], shape[len(shape) - rank:]
    half = ranked[:-1] + (ranked[-1] // 2 + 1,)
    is_complex = np.issubdtype(dtype, np.complexfloating)

    def freq_of(index, n, centered):
        return index - n // 2 if centered else (index if index < (n + 1) // 2 else index - n)

    def index_of(freq, n):  # non-centred index of a frequency in [-n // 2, (n - 1) // 2]
        return freq + n if freq < 0 else freq

    def wrap(freq, n):  # bring -freq back into the stored range (only +n/2 needs it)
        return freq - n if freq > (n - 1) // 2 else freq

    out = {name: [] for name in NAMES}
    for _ in range(int(np.prod(batch, dtype=int))):
        h = rng.uniform(-5, 5, half)
        if is_complex:
            h = h + 1j * rng.uniform(-5, 5, half)
        h = h.astype(dtype)
        if ranked[-1] % 2 == 0:
            # A real array's half transform has h[k, nyquist] == conj(h[-k, nyquist]) in the last
            # column. noa's half/full remaps rely on it (docs/040_fft_layouts.md), so give the
            # random spectrum that property.
            col = h[..., -1]
            for k in np.ndindex(col.shape):
                m = tuple((-i) % n for i, n in zip(k, ranked[:-1]))
                col[k] = np.conj(col[m]) if m != k else col[k].real
        layouts = {
            "h": h,
            "hc": np.empty(half, dtype),
            "f": np.empty(ranked, dtype),
            "fc": np.empty(ranked, dtype),
        }
        for name, arr in layouts.items():
            if name == "h":
                continue
            centered, full = name.endswith("c"), name.startswith("f")
            for index in np.ndindex(arr.shape):
                freq = [freq_of(i, n, centered) for i, n in zip(index, ranked)]
                if not full:
                    freq[-1] = index[-1]
                if freq[-1] < 0 or freq[-1] > ranked[-1] // 2:
                    # Not stored in the half transform: read the Hermitian mate, conjugated.
                    mate = [wrap(-f, n) for f, n in zip(freq[:-1], ranked[:-1])] + [-freq[-1]]
                    src = tuple(index_of(f, n) for f, n in zip(mate[:-1], ranked[:-1])) + (mate[-1],)
                    arr[index] = np.conj(h[src])
                else:
                    src = tuple(index_of(f, n) for f, n in zip(freq[:-1], ranked[:-1])) + (freq[-1],)
                    arr[index] = h[src]
        for name in NAMES:
            out[name].append(layouts[name])
    return {name: np.stack(v).reshape(batch + v[0].shape) for name, v in out.items()}


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("shape,rank", CASES)
def test_every_remap_matches_the_definition(xp, rng, shape, rank, dtype):
    refs = reference_layouts(shape, rank, dtype, rng)
    for src, dst in itertools.product(NAMES, NAMES):
        got = nf.remap(f"{src}2{dst}", xp.asarray(refs[src]), shape, rank=rank)
        assert type(got) is xp.ndarray
        assert got.dtype == dtype
        np.testing.assert_array_equal(to_np(got), refs[dst], err_msg=f"{src}2{dst} {shape} rank {rank}")


@pytest.mark.parametrize("shape,rank", CASES)
def test_references_agree_with_numpy_fft(rng, shape, rank):
    """The loop-built references are checked themselves, on the spectrum of a real array."""
    x = rng.normal(size=shape)
    axes = tuple(range(len(shape) - rank, len(shape)))
    full = np.fft.fftn(x, axes=axes)
    half = np.fft.rfftn(x, axes=axes)
    np.testing.assert_allclose(to_np(nf.remap("h2f", half, shape, rank=rank)), full, atol=1e-12)
    np.testing.assert_allclose(
        to_np(nf.remap("h2fc", half, shape, rank=rank)), np.fft.fftshift(full, axes=axes), atol=1e-12
    )
    np.testing.assert_array_equal(to_np(nf.remap("f2h", full, shape, rank=rank)), half_of(full, shape))
    np.testing.assert_array_equal(
        to_np(nf.remap("f2fc", full, shape, rank=rank)), np.fft.fftshift(full, axes=axes)
    )
    np.testing.assert_array_equal(
        to_np(nf.remap("fc2f", np.fft.fftshift(full, axes=axes), shape, rank=rank)), full
    )


def half_of(full, shape):
    return full[..., : shape[-1] // 2 + 1]


def test_named_shifts_and_rank_deduction(xp, rng):
    shape = (2, 1, 6, 8)  # B, D, H, W: rank 2 under the BDHW convention
    f = xp.asarray(rng.normal(size=shape).astype(np.float32))
    np.testing.assert_array_equal(to_np(nf.remap("f2fc", f, shape)), to_np(nf.fftshift_2d(f, shape)))
    np.testing.assert_array_equal(to_np(nf.ifftshift_2d(nf.fftshift_2d(f, shape), shape)), to_np(f))
    h = f[..., :5]
    np.testing.assert_array_equal(to_np(nf.irfftshift_2d(nf.rfftshift_2d(h, shape), shape)), to_np(h))
    np.testing.assert_array_equal(
        to_np(nf.rfftshift_3d(h, shape)), np.fft.fftshift(to_np(h), axes=(1, 2))
    )


def test_result_does_not_alias_the_input(xp, rng):
    for shape, rank in (((8,), 1), ((6, 8), 2)):
        h = xp.asarray(rng.normal(size=shape[:-1] + (shape[-1] // 2 + 1,)))
        for layout in ("h2h", "h2hc", "hc2h"):
            out = nf.remap(layout, h, shape, rank=rank)
            out[...] = 0
            assert float(abs(h).sum()) > 0


def test_errors(xp):
    x = xp.zeros((6, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="ambiguous"):
        nf.remap("f2fc", x, (6, 8))
    with pytest.raises(ValueError, match="physical shape"):
        nf.remap("h2f", x, (6, 8), rank=2)
    with pytest.raises(ValueError, match="one entry per axis"):
        nf.remap("f2fc", x, (1, 6, 8), rank=2)
    with pytest.raises(TypeError):
        nf.remap("f2fc", [[1.0, 2.0]], (1, 2), rank=1)
