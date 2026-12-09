# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Bandpass filters and phase shifts against the files of noa's own test-suite (noa-data).

- lowpass/highpass/bandpass: written by noa (``COMPUTE_ASSETS`` in TestSignalBandpass.cpp), a
  float32 ``h`` filter for one batch; noa's test compares at 1e-6 absolute.
- shift: written by noa-data's NumPy generator; noa's test (TestSignalPhaseShift.cpp) compares
  at 1e-4 absolute.

Each test also prints the largest difference found. Skipped unless NOA_DATA_PATH is set.
"""
import importlib

import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python import fft as nf

# The modules hold a function of their own name, so import them explicitly.
nb = importlib.import_module("noa_python.signal.bandpass")
nps = importlib.import_module("noa_python.signal.phase_shift")

pytestmark = [pytest.mark.assets, requires_assets("signal")]


def index(*keys):
    if assets_path("signal") is None:
        return {}
    node = load_asset_index("signal")
    for key in keys:
        node = node[key]
    return node


def report(capsys, text):
    with capsys.disabled():
        print("\n" + text, end="")


def largest(got, expected):
    return float(abs(to_np(got) - expected).max())


def filter_case(xp, capsys, kind, case, function, pass_of):
    test, folder = index(kind)[case], assets_path("signal")
    shape = tuple(test["shape"])  # (B, D, H, W); the file holds one batch
    one = (1,) + shape[1:]
    expected = read_mrc(folder / test["path"], nf.rfft_shape(one))
    assert expected.dtype == np.float32
    got = function("h", None, one, pass_of(test), dtype=np.float32, xp=xp)
    assert type(got) is xp.ndarray and got.dtype == np.float32
    report(capsys, f"{kind} {case} {xp.__name__}: max |diff| = {largest(got, expected):.3e}")
    np.testing.assert_allclose(to_np(got), expected, atol=1e-6, rtol=0)
    # Batched and applied to noise: the file times the input, as in noa's "on-the-fly" check.
    rng = np.random.default_rng(int(case))
    x = rng.uniform(-5, 5, nf.rfft_shape(shape)).astype(np.float32)
    applied = function("h", xp.asarray(x), shape, pass_of(test))
    np.testing.assert_allclose(to_np(applied), x * expected, atol=5e-6, rtol=0)


@pytest.mark.parametrize("case", sorted(index("lowpass"), key=int))
def test_lowpass_files(xp, capsys, case):
    filter_case(xp, capsys, "lowpass", case, nb.lowpass_3d, lambda t: nb.Lowpass(t["cutoff"], t["width"]))


@pytest.mark.parametrize("case", sorted(index("highpass"), key=int))
def test_highpass_files(xp, capsys, case):
    filter_case(xp, capsys, "highpass", case, nb.highpass_3d, lambda t: nb.Highpass(t["cutoff"], t["width"]))


@pytest.mark.parametrize("case", sorted(index("bandpass"), key=int))
def test_bandpass_files(xp, capsys, case):
    filter_case(
        xp, capsys, "bandpass", case, nb.bandpass_3d,
        lambda t: nb.Bandpass(t["cutoff"][0], t["width"][0], t["cutoff"][1], t["width"][1]),
    )


def shift_case(xp, capsys, rank, case):
    test, folder = index("shift", f"{rank}d")[case], assets_path("signal")
    shape = tuple(test["shape"])[4 - rank:]
    shift = np.asarray(test["shift"], dtype=np.float32)  # noa's test reads the shift as float32
    expected = read_mrc(folder / test["output"], nf.rfft_shape(shape))
    assert expected.dtype == np.complex64
    function = nps.phase_shift_2d if rank == 2 else nps.phase_shift_3d
    if test["input"]:
        x = read_mrc(folder / test["input"], nf.rfft_shape(shape))
        got = function("h", xp.asarray(x), shape, shift)
    else:
        got = function("h", None, shape, shift, dtype=np.complex64, xp=xp)
    assert type(got) is xp.ndarray and got.dtype == np.complex64
    report(capsys, f"shift {rank}d {case} {xp.__name__}: max |diff| = {largest(got, expected):.3e}")
    np.testing.assert_allclose(to_np(got), expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("case", sorted(index("shift", "2d"), key=int))
def test_phase_shift_2d_files(xp, capsys, case):
    shift_case(xp, capsys, 2, case)


@pytest.mark.parametrize("case", sorted(index("shift", "3d"), key=int))
def test_phase_shift_3d_files(xp, capsys, case):
    shift_case(xp, capsys, 3, case)
