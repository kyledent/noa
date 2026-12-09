# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""cartesian2polar against the files of noa's own test-suite (noa-data, assets/xform, section ``polar``).

tests/noa/xform/TestXformPolar.cpp: the inputs are smooth discs drawn by noa and the outputs were
written by noa's ``cartesian2polar`` (``COMPUTE_ASSETS``): frozen output of the C++ library. The
ranges are passed without the end point, as the C++ test does. noa's tolerance is 1e-6 absolute.
Each case prints the largest difference. The inputs are radially symmetric about the centre, so
these files do not constrain the angle convention. Skipped unless NOA_DATA_PATH is set.
"""
import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python.xform import polar as npolar
from noa_python.xform.interpolation import Interp

pytestmark = [pytest.mark.assets, requires_assets("xform")]
NOA_TOLERANCE = 1e-6


def index():
    return load_asset_index("xform")["polar"] if assets_path("xform") is not None else {}


def cases():
    tests = index()
    return sorted(tests, key=int) if isinstance(tests, dict) else list(range(len(tests)))


def stack(path, shape):
    """The (B, H, W) images of a file whose BDHW shape should be ``shape`` = (B, 1, H, W)."""
    if not path.exists():
        pytest.skip(f"{path.name} was not shipped with the assets")
    data = read_mrc(path)
    assert data.size == int(np.prod(shape)) and tuple(data.shape[-2:]) == tuple(shape[-2:]), (data.shape, shape)
    return data.reshape(shape[0] * shape[1], shape[2], shape[3])


def run(xp, test, folder, **changes):
    x = stack(folder / test["input"], test["cartesian_shape"])
    options = dict(
        rho_range=(test["radius_range"][0], test["radius_range"][1], False),
        phi_range=(test["angle_range"][0], test["angle_range"][1], False),
        interp=Interp[test["interpolation_mode"].split("_", 1)[1]],  # "INTERP_LINEAR" -> LINEAR
    )
    centre = changes.pop("centre", test["cartesian_center"])
    options.update(changes)
    return npolar.cartesian2polar(xp.asarray(x), test["polar_shape"][2:], centre, **options)


@pytest.mark.parametrize("case", cases())
def test_cartesian2polar_files_written_by_noa(xp, capsys, case):
    test, folder = index()[case], assets_path("xform")
    expected = stack(folder / test["output"], test["polar_shape"])
    got = run(xp, test, folder)
    assert type(got) is xp.ndarray and got.dtype == np.float32 and got.shape == expected.shape
    diff = abs(to_np(got).astype(np.float64) - expected.astype(np.float64))
    with capsys.disabled():
        print(f"\npolar {case} {test['interpolation_mode']} {tuple(test['cartesian_shape'])} -> "
              f"{tuple(test['polar_shape'])} {xp.__name__}: max |diff| = {diff.max():.3e}, "
              f"elements beyond 1e-6: {int((diff > NOA_TOLERANCE).sum())} of {diff.size}", end="")
    assert diff.max() <= NOA_TOLERANCE


@pytest.mark.parametrize("case", cases())
def test_controls_other_readings_miss_the_files(xp, capsys, case):
    """The comparison can fail: each other reading of the options is far from noa's file.

    The inputs are discs about the transformation centre, so the files do not depend on the angle:
    they check the radius axis, the centre and the interpolation, not the direction or the origin
    of phi (test_xform_polar.py does that).
    """
    test, folder = index()[case], assets_path("xform")
    expected = stack(folder / test["output"], test["polar_shape"]).astype(np.float64)
    centre = test["cartesian_center"]
    readings = {
        "ranges with the end point": dict(
            rho_range=(test["radius_range"][0], test["radius_range"][1], True),
            phi_range=(test["angle_range"][0], test["angle_range"][1], True),
        ),
        "centre half a pixel off": dict(centre=(centre[0] - 0.5, centre[1] - 0.5)),
    }
    line = []
    for name, changes in readings.items():
        diff = abs(to_np(run(xp, test, folder, **changes)).astype(np.float64) - expected).max()
        line.append(f"{name}: {diff:.2e}")
        assert diff > 100 * NOA_TOLERANCE, name
    # The transposed output (radius along the height) has another shape, or other values.
    swapped = to_np(run(xp, test, folder)).swapaxes(-1, -2)
    assert swapped.shape != expected.shape or abs(swapped - expected).max() > 100 * NOA_TOLERANCE
    with capsys.disabled():
        print(f"\npolar {case} controls {xp.__name__}: " + "; ".join(line), end="")
