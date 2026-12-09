# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
import itertools

import numpy as np
import pytest

from noa_python.fft import Layout, Remap
from noa_python.fft import frequency as nf

NAMES = ["h", "hc", "f", "fc"]


def test_all_sixteen_layouts_parse_and_round_trip():
    seen = set()
    for src, dst in itertools.product(NAMES, NAMES):
        layout = Layout.parse(f"{src}2{dst}")
        assert str(layout) == f"{src}2{dst}"
        assert Layout.parse(str(layout).upper()) is layout
        assert layout.is_fx2xx == src.startswith("f")
        assert layout.is_xx2fx == dst.startswith("f")
        assert layout.is_xc2xx == src.endswith("c")
        assert layout.is_xx2xc == dst.endswith("c")
        assert layout.has_layout_change == (src != dst)
        assert layout.flip() is Layout.parse(f"{dst}2{src}")
        assert layout.erase_input() is Layout.parse(f"{dst}2{dst}")
        assert layout.erase_output() is Layout.parse(f"{src}2{src}")
        seen.add(layout)
    assert len(seen) == 16
    assert Remap is Layout


@pytest.mark.parametrize("name", NAMES)
def test_short_names_mean_no_change(name):
    assert Layout.parse(name) is Layout.parse(f"{name}2{name}")


def test_bit_values_match_noa():
    # src full = 1, dst full = 2, src centred = 4, dst centred = 8 (Layout.hpp).
    assert (Layout.H2H, Layout.F2H, Layout.H2F, Layout.HC2H, Layout.H2HC) == (0, 1, 2, 4, 8)
    assert Layout.FC2FC == 15


def test_centering_conversions():
    assert Layout.H2HC.to_xx2x() is Layout.H2H
    assert Layout.F2F.to_xx2xc() is Layout.F2FC
    assert Layout.FC2H.to_x2xx() is Layout.F2H
    assert Layout.H2F.to_xc2xx() is Layout.HC2F


def test_invalid_layout():
    for bad in ("h2", "x2f", "", 3.5):
        with pytest.raises(ValueError):
            Layout.parse(bad)


@pytest.mark.parametrize("n", [1, 2, 5, 6, 9, 10])
def test_index_helpers_against_numpy(n):
    idx = np.arange(n)
    # A centred array holds, at position p, the element that was at ifftshift(p).
    np.testing.assert_array_equal(np.fft.fftshift(idx), nf.ifftshift(idx, n))
    np.testing.assert_array_equal(np.fft.ifftshift(idx), nf.fftshift(idx, n))
    np.testing.assert_array_equal(nf.ifftshift(nf.fftshift(idx, n), n), idx)
    freq = np.rint(np.fft.fftfreq(n) * n).astype(int)
    np.testing.assert_array_equal(nf.index2frequency(idx, n, centered=False), freq)
    np.testing.assert_array_equal(nf.index2frequency(idx, n, centered=True), np.fft.fftshift(freq))
    for centered in (False, True):
        f = nf.index2frequency(idx, n, centered=centered)
        np.testing.assert_array_equal(nf.frequency2index(f, n, centered=centered), idx)
        # the scalar path agrees with the array path
        assert [nf.index2frequency(int(i), n, centered=centered) for i in idx] == list(f)
    assert nf.frequency_bounds((n,), rfft=False) == ((int(freq.min()),), (int(freq.max()),))
    assert nf.frequency_bounds((n,), rfft=True) == ((0,), (n // 2,))


def test_highest_frequency():
    assert nf.highest_fftfreq(64) == 0.5
    assert nf.highest_fftfreq(63) == 31 / 63


def test_rank_checked():
    assert nf.rank_checked((7,)) == 1
    assert nf.rank_checked((10, 1, 64, 64)) == 2
    assert nf.rank_checked((1, 10, 64, 64)) == 3
    assert nf.rank_checked((3, 1, 1, 64)) == 1
    assert nf.rank_checked((4, 8), 3) == 2  # limited to the number of axes
    for ambiguous in ((4, 8), (2, 4, 8)):
        with pytest.raises(ValueError):
            nf.rank_checked(ambiguous)
    with pytest.raises(ValueError):
        nf.rank_checked((4, 8), 4)


def test_frequency_grid(xp):
    fz, fy, fx = nf.frequency_grid((4, 5, 6), xp=xp, rfft=True, centered=False)
    assert fz.shape == (4, 1, 1) and fy.shape == (1, 5, 1) and fx.shape == (1, 1, 4)
    assert fz.ravel().tolist() == [0, 1, -2, -1]
    assert fy.ravel().tolist() == [0, 1, 2, -2, -1]
    assert fx.ravel().tolist() == [0, 1, 2, 3]
    fy, fx = nf.frequency_grid((4, 5), xp=xp, rfft=False, centered=True)
    assert fy.ravel().tolist() == [-2, -1, 0, 1] and fx.ravel().tolist() == [-2, -1, 0, 1, 2]
    gy, gx = nf.fftfreq_grid((4, 5), xp=xp, rfft=True, centered=False, dtype="float32")
    assert gy.dtype == np.float32 and gx.dtype == np.float32
    assert abs(float(gy.ravel()[2]) + 0.5) == 0 and abs(float(gx.ravel()[2]) - 0.4) < 1e-7
