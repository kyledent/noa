# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""noa_python.fft against the reference files of noa's own test-suite (noa-data, assets/fft).

These are the files noa's C++ tests compare with (tests/noa/fft/TestFFTRemap.cpp and
TestFFTResize.cpp). The resize inputs and expected outputs were written by noa itself, so they
are frozen output of the C++ library; the remap files were written with NumPy. Skipped unless
NOA_DATA_PATH is set.
"""
import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python import fft as nf

pytestmark = [pytest.mark.assets, requires_assets("fft")]


def index():
    return load_asset_index("fft") if assets_path("fft") is not None else {"remap": {}, "resize": {"tests": {}, "input": []}}


@pytest.mark.parametrize("key", ["2D", "3D"])
def test_fftshift_files(xp, key):
    entry, folder = index()["remap"][key], assets_path("fft")
    array = read_mrc(folder / entry["input"])
    for name, layout in (("fftshift", "f2fc"), ("ifftshift", "fc2f")):
        expected = read_mrc(folder / entry[name])
        got = nf.remap(layout, xp.asarray(array), expected.shape)  # rank from the BDHW shape, as in noa
        np.testing.assert_array_equal(to_np(got), expected)


@pytest.mark.parametrize("case", sorted(index()["resize"]["tests"], key=int))
def test_resize_files(xp, case):
    test, folder = index()["resize"]["tests"][case], assets_path("fft")
    layout = "h" if test["rfft"] else "f"
    in_shape, out_shape = tuple(test["shape_input"]), tuple(test["shape_expected"])
    physical_in = nf.rfft_shape(in_shape) if test["rfft"] else in_shape
    physical_out = nf.rfft_shape(out_shape) if test["rfft"] else out_shape
    x = read_mrc(folder / test["input"], physical_in)
    expected = read_mrc(folder / test["expected"], physical_out)
    assert x.dtype == np.complex64
    got = nf.resize(layout, xp.asarray(x), in_shape, out_shape, correct_nyquist=test["correct_nyquist"])
    assert got.dtype == np.complex64
    # noa's own test asks for 1e-10 absolute. Moving values is exact; the Nyquist correction is
    # one float32 average per element, allowed one unit in the last place here.
    np.testing.assert_allclose(to_np(got), expected, rtol=1.2e-7, atol=1e-10)


@pytest.mark.parametrize("entry", range(len(index()["resize"]["input"])))
def test_h2f_files(xp, entry):
    """Each resize input exists as a half transform and as noa's h2f remap of it."""
    node, folder = index()["resize"]["input"][entry], assets_path("fft")
    shape = tuple(node["shape"])
    half = read_mrc(folder / node["path_h"], nf.rfft_shape(shape))
    full = read_mrc(folder / node["path_f"], shape)
    np.testing.assert_array_equal(to_np(nf.remap("h2f", xp.asarray(half), shape)), full)
    np.testing.assert_array_equal(to_np(nf.remap("f2h", xp.asarray(full), shape)), half)
    # The half transform is noa's r2c of a real array: the port's c2r then r2c must return it.
    back = nf.r2c(nf.c2r(xp.asarray(half), shape))
    np.testing.assert_allclose(to_np(back), half, atol=2e-5 * abs(half).max())
