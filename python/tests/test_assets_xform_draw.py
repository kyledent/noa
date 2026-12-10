# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Shapes against the files of noa's own test-suite (noa-data, assets/xform; tests/noa/xform/TestXformShape.cpp).

The files were written by noa itself (``COMPUTE_ASSETS`` in that test: ``draw_2d``/``draw_3d`` of
the double-precision operator into a float32 array): frozen output of the C++ library.

For every case, as in the C++ test: (1) the drawing is compared with the file; (2) the drawing
applied to random data equals the data times the drawing; (3) the inverted shape applied to
random data equals ``data * (cvalue - file)``. noa's tolerances: 5e-5 absolute, 5e-4 for (2) and
(3) of the 2-D ellipses and 1e-4 for those of the 3-D ellipses. The data are uniform in
[-10, 10], so (3) is ten times more sensitive than (1).

Each test prints the largest difference and the number of elements beyond the tolerance.
A test is skipped when its file was not shipped. Skipped unless NOA_DATA_PATH is set.
"""
import math

import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python.xform import draw as nd
from noa_python.xform import geometry as ng

pytestmark = [pytest.mark.assets, requires_assets("xform")]
NOA_TOLERANCE = 5e-5


def cases(key, group):
    if assets_path("xform") is None:
        return []
    tests = load_asset_index("xform")[key][group]
    return sorted(tests, key=int) if isinstance(tests, dict) else list(range(len(tests)))


def read(test, rank):
    path = assets_path("xform") / test["expected"]
    if not path.exists():
        pytest.skip(f"{path.name} was not shipped with the assets")
    data = read_mrc(path)
    expected_shape = tuple(test["shape"][4 - rank:])
    assert data.size == int(np.prod(expected_shape)), "asset shape is not correct"
    return data.reshape(expected_shape)


def check(xp, capsys, rng, label, rank, asset, shape, inverted, dtype, matrix, cvalue, applied_tolerance):
    draw = nd.draw_2d if rank == 2 else nd.draw_3d

    # Save the shape into the output.
    result = draw(None, shape.get(dtype), matrix, shape=asset.shape, dtype=np.float32, xp=xp)
    assert type(result) is xp.ndarray and result.dtype == np.float32 and result.shape == asset.shape
    difference = np.abs(to_np(result).astype(np.float64) - asset.astype(np.float64))

    # Apply the shape onto the input.
    data = rng.uniform(-10, 10, size=asset.shape).astype(np.float32)
    applied = draw(xp.asarray(data), shape.get(dtype), matrix)
    assert applied.dtype == np.float32
    applied_difference = np.abs(to_np(applied).astype(np.float64) - (to_np(result) * data).astype(np.float64))

    # Apply the inverted shape onto the input.
    data = rng.uniform(-10, 10, size=asset.shape).astype(np.float32)
    expected = data * (np.float32(cvalue) - asset)
    inverse = draw(xp.asarray(data), inverted.get(dtype), matrix)
    inverse_difference = np.abs(to_np(inverse).astype(np.float64) - expected.astype(np.float64))

    with capsys.disabled():
        print(
            f"\n{label} {xp.__name__}: drawing max |diff| = {difference.max():.3e} "
            f"({int((difference > NOA_TOLERANCE).sum())} of {difference.size} beyond {NOA_TOLERANCE:g}); "
            f"applied {applied_difference.max():.3e}; inverted, applied {inverse_difference.max():.3e} "
            f"({int((inverse_difference > applied_tolerance).sum())} beyond {applied_tolerance:g})",
            end="",
        )
    assert difference.max() <= NOA_TOLERANCE
    assert applied_difference.max() <= applied_tolerance
    assert inverse_difference.max() <= applied_tolerance


def both(cls, **arguments):
    invert = arguments.pop("invert")
    return cls(invert=invert, **arguments), cls(invert=not invert, **arguments)


@pytest.mark.parametrize("case", cases("sphere", "test2D"))
def test_sphere_2d(xp, capsys, rng, case):
    test = load_asset_index("xform")["sphere"]["test2D"][case]
    shape, inverted = both(
        nd.Sphere, center=test["center"], radius=test["radius"], smoothness=test["taper"],
        cvalue=test["cvalue"], invert=test["invert"],
    )
    # noa's test uses the float32 operator here, and the float64 one everywhere else.
    check(xp, capsys, rng, f"sphere 2d {case}", 2, read(test, 2), shape, inverted, np.float32, None,
          test["cvalue"], 5e-5)


@pytest.mark.parametrize("case", cases("sphere", "test3D"))
def test_sphere_3d(xp, capsys, rng, case):
    test = load_asset_index("xform")["sphere"]["test3D"][case]
    shape, inverted = both(
        nd.Sphere, center=test["center"], radius=test["radius"], smoothness=test["taper"],
        cvalue=test["cvalue"], invert=test["invert"],
    )
    check(xp, capsys, rng, f"sphere 3d {case}", 3, read(test, 3), shape, inverted, np.float64, None,
          test["cvalue"], 5e-5)


@pytest.mark.parametrize("case", cases("rectangle", "test2D"))
def test_rectangle_2d(xp, capsys, rng, case):
    test = load_asset_index("xform")["rectangle"]["test2D"][case]
    shape, inverted = both(
        nd.Rectangle, center=test["center"], radius=test["radius"], smoothness=test["taper"],
        cvalue=test["cvalue"], invert=test["invert"],
    )
    matrix = ng.rotate(math.radians(-test["angle"]))
    check(xp, capsys, rng, f"rectangle 2d {case}", 2, read(test, 2), shape, inverted, np.float64, matrix,
          test["cvalue"], 5e-5)


@pytest.mark.parametrize("case", cases("rectangle", "test3D"))
def test_rectangle_3d(xp, capsys, rng, case):
    test = load_asset_index("xform")["rectangle"]["test3D"][case]
    shape, inverted = both(
        nd.Rectangle, center=test["center"], radius=test["radius"], smoothness=test["taper"],
        cvalue=test["cvalue"], invert=test["invert"],
    )
    matrix = ng.rotate_y(-math.radians(test["tilt"]))
    check(xp, capsys, rng, f"rectangle 3d {case}", 3, read(test, 3), shape, inverted, np.float64, matrix,
          test["cvalue"], 5e-5)


@pytest.mark.parametrize("case", cases("ellipse", "test2D"))
def test_ellipse_2d(xp, capsys, rng, case):
    test = load_asset_index("xform")["ellipse"]["test2D"][case]
    shape, inverted = both(
        nd.Ellipse, center=test["center"], radius=test["radius"], smoothness=test["taper"],
        cvalue=test["cvalue"], invert=test["invert"],
    )
    matrix = ng.rotate(math.radians(-test["angle"]))
    check(xp, capsys, rng, f"ellipse 2d {case}", 2, read(test, 2), shape, inverted, np.float64, matrix,
          test["cvalue"], 5e-4)


@pytest.mark.parametrize("case", cases("ellipse", "test3D"))
def test_ellipse_3d(xp, capsys, rng, case):
    test = load_asset_index("xform")["ellipse"]["test3D"][case]
    shape, inverted = both(
        nd.Ellipse, center=test["center"], radius=test["radius"], smoothness=test["taper"],
        cvalue=test["cvalue"], invert=test["invert"],
    )
    matrix = ng.rotate_y(-math.radians(test["tilt"]))
    check(xp, capsys, rng, f"ellipse 3d {case}", 3, read(test, 3), shape, inverted, np.float64, matrix,
          test["cvalue"], 1e-4)


@pytest.mark.parametrize("case", cases("cylinder", "test"))
def test_cylinder(xp, capsys, rng, case):
    test = load_asset_index("xform")["cylinder"]["test"][case]
    shape, inverted = both(
        nd.Cylinder, center=test["center"], radius=test["radius"], length=test["length"],
        smoothness=test["taper"], cvalue=test["cvalue"], invert=test["invert"],
    )
    matrix = ng.rotate_y(math.radians(-test["tilt"]))
    check(xp, capsys, rng, f"cylinder {case}", 3, read(test, 3), shape, inverted, np.float64, matrix,
          test["cvalue"], 5e-5)
