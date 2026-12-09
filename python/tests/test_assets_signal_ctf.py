# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""noa_python.signal.ctf against the CTF files of noa's own test-suite (noa-data, assets/signal).

The files were written by noa (``COMPUTE_ASSETS`` in tests/noa/signal/TestSignalCTF.cpp): a
double-precision CTF evaluated into a float32 spectrum, ``h`` layout for the isotropic cases and
``fc`` for the anisotropic ones. noa's test compares at 1e-4 absolute; so does this one, and it
also reports how close the port actually is. Skipped unless NOA_DATA_PATH is set.
"""
import math

import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python import fft as nf
from noa_python.signal import ctf as ns

pytestmark = [pytest.mark.assets, requires_assets("signal")]
NOA_TOLERANCE = 1e-4


def index(key):
    return load_asset_index("signal")[key] if assets_path("signal") is not None else {}


def closeness(got, expected):
    return float(abs(to_np(got).astype(np.float64) - expected.astype(np.float64)).max())


@pytest.mark.parametrize("case", sorted(index("ctf_isotropic"), key=int))
def test_ctf_isotropic_files(xp, case):
    test, folder = index("ctf_isotropic")[case], assets_path("signal")
    shape = tuple(test["shape"])  # (1, 1, H, W): rank 2 by the BDHW rule
    ctf = ns.CTFIsotropic(
        test["pixel_size"], test["defocus"], test["voltage"], test["amplitude"], test["cs"],
        test["phase_shift"], test["bfactor"], 1.0, dtype=np.float64,
    )
    expected = read_mrc(folder / test["output"], nf.rfft_shape(shape))
    assert expected.dtype == np.float32
    got = ns.ctf_isotropic("h", None, shape, ctf, dtype=np.float32, xp=xp)
    assert type(got) is xp.ndarray and got.dtype == np.float32
    np.testing.assert_allclose(to_np(got), expected, atol=NOA_TOLERANCE, rtol=0)
    # The other layouts are remaps of the same file, as in noa's test.
    for layout, remap in (("hc", "h2hc"), ("f", "h2f"), ("fc", "h2fc")):
        got = ns.ctf_isotropic(layout, None, shape, ctf, dtype=np.float32, xp=xp)
        np.testing.assert_allclose(to_np(got), to_np(nf.remap(remap, expected, shape)), atol=NOA_TOLERANCE, rtol=0)


@pytest.mark.parametrize("case", sorted(index("ctf_anisotropic"), key=int))
def test_ctf_anisotropic_files(xp, case):
    test, folder = index("ctf_anisotropic")[case], assets_path("signal")
    shape = tuple(test["shape"])[2:]  # (H, W)
    value, astigmatism, angle_degrees = test["defocus"]
    ctf = ns.CTFAnisotropic(
        tuple(test["pixel_size"]), ns.DefocusAstigmatic(value, astigmatism, math.radians(angle_degrees)),
        test["voltage"], test["amplitude"], test["cs"], test["phase_shift"], test["bfactor"], 1.0,
        dtype=np.float64,
    )
    expected = read_mrc(folder / test["output"], shape)
    got = ns.ctf_anisotropic_2d("fc", None, shape, ctf, dtype=np.float32, xp=xp)
    assert type(got) is xp.ndarray and got.dtype == np.float32
    np.testing.assert_allclose(to_np(got), expected, atol=NOA_TOLERANCE, rtol=0)
    got = ns.ctf_anisotropic_2d("f", None, shape, ctf, dtype=np.float32, xp=xp)
    np.testing.assert_allclose(
        to_np(got), to_np(nf.remap("fc2f", expected, shape, rank=2)), atol=NOA_TOLERANCE, rtol=0
    )


def test_report_closeness(xp, capsys):
    """Print the largest difference from each file, so the log shows the margin under 1e-4."""
    folder, lines = assets_path("signal"), []
    for case, test in sorted(index("ctf_isotropic").items(), key=lambda kv: int(kv[0])):
        shape = tuple(test["shape"])
        ctf = ns.CTFIsotropic(
            test["pixel_size"], test["defocus"], test["voltage"], test["amplitude"], test["cs"],
            test["phase_shift"], test["bfactor"], 1.0, dtype=np.float64,
        )
        expected = read_mrc(folder / test["output"], nf.rfft_shape(shape))
        got = ns.ctf_isotropic("h", None, shape, ctf, dtype=np.float32, xp=xp)
        got32 = ns.ctf_isotropic("h", None, shape, ctf.astype(np.float32), dtype=np.float32, xp=xp)
        lines.append(
            f"ctf_isotropic {case} {xp.__name__}: max |diff| = {closeness(got, expected):.3e} with the "
            f"double-precision CTF, {closeness(got32, expected):.3e} with it cast to single"
        )
    for case, test in sorted(index("ctf_anisotropic").items(), key=lambda kv: int(kv[0])):
        shape = tuple(test["shape"])[2:]
        value, astigmatism, angle_degrees = test["defocus"]
        ctf = ns.CTFAnisotropic(
            tuple(test["pixel_size"]), ns.DefocusAstigmatic(value, astigmatism, math.radians(angle_degrees)),
            test["voltage"], test["amplitude"], test["cs"], test["phase_shift"], test["bfactor"], 1.0,
            dtype=np.float64,
        )
        expected = read_mrc(folder / test["output"], shape)
        got = ns.ctf_anisotropic_2d("fc", None, shape, ctf, dtype=np.float32, xp=xp)
        lines.append(f"ctf_anisotropic {case} {xp.__name__}: max |diff| = {closeness(got, expected):.3e}")
    with capsys.disabled():
        print("\n" + "\n".join(lines))
    assert lines
