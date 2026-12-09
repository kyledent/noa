# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""resize() against a reference that moves each sample by its frequency, and against physics."""
import numpy as np
import pytest
from conftest import to_np

from noa_python import fft as nf

LAYOUTS = ["h", "hc", "f", "fc"]
# (input logical shape, output logical shape, rank); the smaller one is cropped from the larger.
PAIRS = [
    ((12,), (8,), 1), ((12,), (7,), 1), ((11,), (8,), 1), ((11,), (7,), 1), ((3, 12), (3, 7), 1),
    ((10, 12), (6, 8), 2), ((10, 12), (5, 7), 2), ((9, 11), (6, 8), 2), ((9, 11), (5, 7), 2),
    ((10, 12), (10, 8), 2), ((10, 12), (6, 12), 2), ((2, 10, 11), (2, 6, 7), 2),
    ((8, 10, 12), (4, 6, 8), 3), ((7, 9, 11), (4, 6, 8), 3), ((8, 9, 12), (5, 6, 7), 3),
    ((2, 8, 10, 12), (2, 5, 6, 7), 3), ((1, 10, 12), (1, 6, 8), 3),
]


def freq_of(index, n, centered):
    return index - n // 2 if centered else (index if index < (n + 1) // 2 else index - n)


def index_of(freq, n, centered):
    return freq + n // 2 if centered else (freq + n if freq < 0 else freq)


def reference_resize(x, layout, in_shape, out_shape, rank):
    """out[f] = in[f] for every frequency f that both spectra hold; zero elsewhere."""
    full, centered = layout.startswith("f"), layout.endswith("c")
    nb = len(in_shape) - rank
    r_in, r_out = in_shape[nb:], out_shape[nb:]
    phys_out = out_shape if full else out_shape[:-1] + (out_shape[-1] // 2 + 1,)
    out = np.zeros(phys_out, dtype=x.dtype)
    xb = x.reshape((-1,) + x.shape[nb:])
    ob = out.reshape((-1,) + out.shape[nb:])
    for index in np.ndindex(ob.shape[1:]):
        src = []
        for axis, (i, n_o, n_i) in enumerate(zip(index, r_out, r_in)):
            if not full and axis == rank - 1:
                f, lo, hi = i, 0, n_i // 2
                j = f
            else:
                f = freq_of(i, n_o, centered)
                lo, hi = -(n_i // 2), (n_i - 1) // 2
                j = index_of(f, n_i, centered) if lo <= f <= hi else None
            if not lo <= f <= hi:
                src = None
                break
            src.append(j)
        if src is not None:
            ob[(slice(None),) + index] = xb[(slice(None),) + tuple(src)]
    return out


def physical(shape, layout):
    return tuple(shape) if layout.startswith("f") else tuple(shape[:-1]) + (shape[-1] // 2 + 1,)


@pytest.mark.parametrize("dtype", [np.complex64, np.float64])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("big,small,rank", PAIRS)
def test_crop_and_pad_match_the_frequency_definition(xp, rng, big, small, rank, layout, dtype):
    for src_shape, dst_shape in ((big, small), (small, big)):
        x = rng.uniform(-5, 5, physical(src_shape, layout))
        if np.issubdtype(dtype, np.complexfloating):
            x = x + 1j * rng.uniform(-5, 5, x.shape)
        x = x.astype(dtype)
        got = nf.resize(layout, xp.asarray(x), src_shape, dst_shape, rank=rank)
        assert type(got) is xp.ndarray and got.dtype == dtype
        np.testing.assert_array_equal(to_np(got), reference_resize(x, layout, src_shape, dst_shape, rank))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("big,small,rank", PAIRS)
def test_pad_then_crop_is_the_identity(xp, rng, big, small, rank, layout):
    x = xp.asarray(rng.normal(size=physical(small, layout)).astype(np.float32))
    back = nf.resize(layout, nf.resize(layout, x, small, big, rank=rank), big, small, rank=rank)
    np.testing.assert_array_equal(to_np(back), to_np(x))


def test_padding_interpolates_a_band_limited_image(xp, rng):
    """Zero-padding the spectrum of an odd-sized image resamples it: the original samples of a
    2x-finer grid are not on the grid in general, but the mean and the energy are kept, and
    cropping back returns the image."""
    small, big = (9, 11), (18, 22)
    img = rng.normal(size=small)
    h = nf.rfft2(xp.asarray(img))  # norm=FORWARD: the DC term is the mean
    padded = nf.resize("h", h, small, big, rank=2)
    up = to_np(nf.irfft2(padded, big))
    assert up.shape == big
    np.testing.assert_allclose(up.mean(), img.mean(), atol=1e-12)
    np.testing.assert_allclose((up**2).mean(), (img**2).mean(), rtol=1e-12)
    # A cosine that the small grid samples exactly is reproduced exactly on the finer grid.
    yy, xx = np.meshgrid(np.arange(9), np.arange(11), indexing="ij")
    wave = np.cos(2 * np.pi * (2 * yy / 9 + 3 * xx / 11) + 0.3)
    up = to_np(nf.irfft2(nf.resize("h", nf.rfft2(xp.asarray(wave)), small, big, rank=2), big))
    yy, xx = np.meshgrid(np.arange(18) / 2, np.arange(22) / 2, indexing="ij")
    np.testing.assert_allclose(up, np.cos(2 * np.pi * (2 * yy / 9 + 3 * xx / 11) + 0.3), atol=1e-12)


@pytest.mark.parametrize("big,small,rank", [p for p in PAIRS if p[2] >= 2])
def test_correct_nyquist_makes_the_half_spectrum_hermitian(xp, rng, big, small, rank):
    """A half spectrum is that of a real array iff r2c(c2r(h)) == h. Cropping a real array's
    spectrum to an even size breaks this at the new Nyquist planes; correct_nyquist restores it."""
    axes = tuple(range(len(big) - rank, len(big)))
    h = xp.asarray(np.fft.rfftn(rng.normal(size=big), axes=axes, norm="forward"))
    cropped_to_even = any(s % 2 == 0 and s < b for s, b in zip(small[-rank:], big[-rank:]))

    def defect(spectrum):
        back = nf.r2c(nf.c2r(spectrum, small, rank=rank), rank=rank)
        return float(abs(to_np(back) - to_np(spectrum)).max())

    fixed = nf.resize("h", h, big, small, rank=rank, correct_nyquist=True)
    # noa corrects the width-Nyquist column only when the width itself is cropped. If the width
    # is even and unchanged while another axis is cropped to an even size, the elements at
    # (that axis' Nyquist, width Nyquist) are left as they are, and the half spectrum is still
    # not Hermitian there. The port reproduces this; see the findings note in the fork's docs.
    width_gap = (
        small[-1] % 2 == 0
        and small[-1] == big[-1]
        and any(s % 2 == 0 and s < b for s, b in zip(small[-rank:-1], big[-rank:-1]))
    )
    if width_gap:
        back = to_np(nf.r2c(nf.c2r(fixed, small, rank=rank), rank=rank))
        residual = abs(back - to_np(fixed))
        assert residual[..., :-1].max() < 1e-13
        assert residual[..., -1].max() > 1e-4
    else:
        assert defect(fixed) < 1e-13
    raw = nf.resize("h", h, big, small, rank=rank)
    if cropped_to_even:
        assert defect(raw) > 1e-4  # the control: without the correction the defect is real
    else:
        np.testing.assert_array_equal(to_np(raw), to_np(fixed))
    # The same through the centred layout.
    hc = nf.remap("h2hc", h, big, rank=rank)
    fixed_c = nf.resize("hc", hc, big, small, rank=rank, correct_nyquist=True)
    np.testing.assert_array_equal(to_np(nf.remap("hc2h", fixed_c, small, rank=rank)), to_np(fixed))


@pytest.mark.parametrize("big,small,rank", [p for p in PAIRS if p[2] >= 2])
def test_correct_nyquist_full_layout_gives_a_real_image(xp, rng, big, small, rank):
    axes = tuple(range(len(big) - rank, len(big)))
    f = xp.asarray(np.fft.fftn(rng.normal(size=big), axes=axes, norm="forward"))
    fixed = nf.resize("f", f, big, small, rank=rank, correct_nyquist=True)
    image = to_np(nf.c2c(fixed, nf.Sign.BACKWARD, rank=rank))
    assert abs(image.imag).max() < 1e-13


@pytest.mark.parametrize("big,small,rank", [p for p in PAIRS if p[2] >= 2])
def test_correct_nyquist_agrees_between_f_and_fc(xp, rng, big, small, rank):
    """The centred full layout is corrected at its own Nyquist planes (index 0), so cropping in
    fc is cropping in f, remapped. Before the width column was made layout-aware it was not."""
    axes = tuple(range(len(big) - rank, len(big)))
    f = xp.asarray(np.fft.fftn(rng.normal(size=big), axes=axes, norm="forward"))
    in_f = nf.resize("f", f, big, small, rank=rank, correct_nyquist=True)
    fc = nf.remap("f2fc", f, big, rank=rank)
    in_fc = nf.resize("fc", fc, big, small, rank=rank, correct_nyquist=True)
    np.testing.assert_array_equal(to_np(nf.remap("fc2f", in_fc, small, rank=rank)), to_np(in_f))
    image = to_np(nf.c2c(nf.remap("fc2f", in_fc, small, rank=rank), nf.Sign.BACKWARD, rank=rank))
    assert abs(image.imag).max() < 1e-13
    # Control: correcting the column at width // 2 of the fc spectrum (the zero frequency) instead
    # leaves the image complex whenever the width is cropped to an even size.
    if small[-1] % 2 == 0 and small[-1] < big[-1]:
        raw = nf.resize("fc", fc, big, small, rank=rank)
        image = to_np(nf.c2c(nf.remap("fc2f", raw, small, rank=rank), nf.Sign.BACKWARD, rank=rank))
        assert abs(image.imag).max() > 1e-4


def test_correct_nyquist_rank_1_makes_the_nyquist_element_real(xp, rng):
    """As noa does with a run-time rank (checked against the C++ through the oracle)."""
    big, small = (3, 16), (3, 10)
    h = xp.asarray(np.fft.rfft(rng.normal(size=big), axis=-1, norm="forward"))
    fixed = to_np(nf.resize("h", h, big, small, rank=1, correct_nyquist=True))
    raw = to_np(nf.resize("h", h, big, small, rank=1))
    np.testing.assert_array_equal(fixed[:, :-1], raw[:, :-1])
    np.testing.assert_array_equal(fixed[:, -1], raw[:, -1].real)
    assert abs(raw[:, -1].imag).max() > 1e-3  # control: there was something to remove
    back = to_np(nf.r2c(nf.c2r(xp.asarray(fixed), small, rank=1), rank=1))
    np.testing.assert_allclose(back, fixed, rtol=0, atol=1e-13)
    # An odd new size, or no crop: nothing changes.
    np.testing.assert_array_equal(
        to_np(nf.resize("h", h, big, (3, 9), rank=1, correct_nyquist=True)), to_np(nf.resize("h", h, big, (3, 9), rank=1))
    )


def test_errors(xp):
    x = xp.zeros((10, 7), dtype=np.complex64)
    with pytest.raises(ValueError, match="crop and pad"):
        nf.resize("h", x, (10, 12), (12, 8), rank=2)
    with pytest.raises(ValueError, match="batch"):
        nf.resize("h", x, (10, 12), (8, 8), rank=1)
    with pytest.raises(ValueError, match="same input and output layout"):
        nf.resize("h2f", x, (10, 12), (8, 8), rank=2)
    with pytest.raises(ValueError, match="physical shape"):
        nf.resize("f", x, (10, 12), (8, 8), rank=2)
    same = nf.resize("h", x, (10, 12), (10, 12), rank=2)
    assert same is not x and same.shape == x.shape
