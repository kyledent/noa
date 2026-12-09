# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""2-D affine transforms against the files of noa's own test-suite (noa-data, assets/xform).

- ``transform_2d``: nearest and linear interpolation, references made with SciPy by noa-data's
  generator (tests/noa/xform/TestXformTransform2d.cpp, "vs scipy").
- ``transform_2d_more``: cubic, cubic B-spline and Lanczos, references written by noa itself
  (``GENERATE_TEST_DATA`` in the same file): frozen output of the C++ library.

noa's tolerance is 1e-4 absolute. Each test prints the largest difference and the number of
pixels beyond the tolerance. Skipped unless NOA_DATA_PATH is set.
"""
import math

import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python import xform as nx

pytestmark = [pytest.mark.assets, requires_assets("xform")]
NOA_TOLERANCE = 1e-4


def index(key):
    return load_asset_index("xform")[key] if assets_path("xform") is not None else {"tests": {}}


def cases(key):
    tests = index(key)["tests"]
    return sorted(tests, key=int) if isinstance(tests, dict) else list(range(len(tests)))


def enum_of(cls, name):
    return cls[name.split("_", 1)[1]]  # "INTERP_CUBIC_BSPLINE" -> CUBIC_BSPLINE


def image(path):
    return read_mrc(path)[0, 0]  # (1, 1, H, W) in the file


def compare(capsys, label, got, expected):
    diff = abs(to_np(got).astype(np.float64) - expected.astype(np.float64))
    with capsys.disabled():
        print(f"\n{label}: max |diff| = {diff.max():.3e}, pixels beyond 1e-4: {int((diff > NOA_TOLERANCE).sum())}"
              f" of {diff.size}", end="")
    return diff


@pytest.mark.parametrize("case", cases("transform_2d"))
def test_transform_2d_vs_scipy_files(xp, capsys, case):
    param, folder = index("transform_2d"), assets_path("xform")
    test = param["tests"][case]
    interp, border = enum_of(nx.Interp, test["interp"]), enum_of(nx.Border, test["border"])
    center = np.asarray(test["center"], dtype=np.float64)
    forward = (
        nx.translate(center)
        @ nx.translate(np.asarray(test["shift"], dtype=np.float64))
        @ nx.affine(nx.rotate(math.radians(test["rotate"])))
        @ nx.affine(nx.scale(np.asarray(test["scale"], dtype=np.float64)))
        @ nx.translate(-center)
    )
    inverse = np.linalg.inv(forward).astype(np.float32)  # noa: inverse(...).as<f32>()
    x = image(folder / param["input"])
    expected = image(folder / test["expected"])
    got = nx.transform_2d(xp.asarray(x), inverse, interp=interp, border=border, cvalue=test["cvalue"])
    assert type(got) is xp.ndarray and got.dtype == np.float32
    diff = compare(capsys, f"transform_2d {case} {interp.name}/{border.name} {xp.__name__}", got, expected)
    if interp == nx.Interp.NEAREST:
        # A coordinate that lands on a half is rounded one way or the other depending on the
        # last bit of the matrix, so single pixels may differ (noa's test says the same of the
        # borders). Everything else must be exact.
        assert (diff > 0).mean() < 2e-3
    else:
        assert diff.max() <= NOA_TOLERANCE


@pytest.mark.parametrize("case", cases("transform_2d_more"))
def test_transform_2d_files_written_by_noa(xp, capsys, case):
    param, folder = index("transform_2d_more"), assets_path("xform")
    test = param["tests"][case]
    interp, border = enum_of(nx.Interp, test["interp"]), enum_of(nx.Border, test["border"])
    center = np.asarray(param["center"], dtype=np.float64)
    forward = (
        nx.translate(center)
        @ nx.affine(nx.rotate(math.radians(param["rotate"])))
        @ nx.affine(nx.scale(np.asarray(param["scale"], dtype=np.float64)))
        @ nx.translate(-center)
    )
    inverse = np.linalg.inv(forward)[:2].astype(np.float32)  # noa: .inverse().pop_back().as<f32>()
    x = xp.asarray(image(folder / param["input"]))
    expected = image(folder / test["expected"])
    if interp.is_almost_any(nx.Interp.CUBIC_BSPLINE):
        x = nx.cubic_bspline_prefilter_2d(x)
    got = nx.transform_2d(x, inverse, interp=interp, border=border, cvalue=param["cvalue"])
    assert type(got) is xp.ndarray and got.dtype == np.float32
    diff = compare(capsys, f"transform_2d_more {case} {interp.name}/{border.name} {xp.__name__}", got, expected)
    assert diff.max() <= NOA_TOLERANCE
