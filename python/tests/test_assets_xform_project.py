# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Real-space projections against the files of noa's own test-suite (noa-data, assets/xform;
tests/noa/xform/TestXformProject.cpp).

All five files were written by noa itself (``COMPUTE_ASSETS`` in that test): frozen output of
the C++ library.

- "project sphere": five circles drawn with shifts (the input file, itself checked here against
  ``draw_2d``); their backprojection at five tilts (volume file, noa's tolerance 1e-4); and the
  forward projection of a sphere at the same tilts and shifts (images file, 1e-4).
- "fused": five circles backprojected with cubic interpolation and forward projected along
  another direction, in two steps (``image_normal``) and fused (``image_fused``); 5e-4.

Each test prints the largest difference and the number of elements beyond the tolerance.
A test is skipped when its files were not shipped. Skipped unless NOA_DATA_PATH is set.
"""
import math

import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python.xform import draw as nd
from noa_python.xform import euler as ne
from noa_python.xform import geometry as ng
from noa_python.xform import project as npj
from noa_python.xform.interpolation import Interp

pytestmark = [pytest.mark.assets, requires_assets("xform")]

VOLUME_SHAPE = (80, 256, 256)
CENTER = np.array([40.0, 128.0, 128.0])
TILTS = (-60.0, -30.0, 0.0, 30.0, 60.0)
SHIFTS = ((23.0, 32.0), (33.0, -42.0), (-52.0, -22.0), (13.0, -18.0), (37.0, 17.0))


def parameters(case):
    tests = load_asset_index("xform")["project_3d"]
    return tests[str(case)] if isinstance(tests, dict) else tests[case]


def read(name, shape):
    path = assets_path("xform") / name
    if not path.exists():
        pytest.skip(f"{path.name} was not shipped with the assets")
    return read_mrc(path).reshape(shape)


def compare(capsys, label, got, expected, tolerance):
    difference = np.abs(to_np(got).astype(np.float64) - expected.astype(np.float64))
    with capsys.disabled():
        print(
            f"\n{label}: max |diff| = {difference.max():.3e}, elements beyond {tolerance:g}: "
            f"{int((difference > tolerance).sum())} of {difference.size} (data max {np.abs(expected).max():.3g})",
            end="",
        )
    return difference


def tilt_matrix(tilt, shift=(0.0, 0.0)):
    return (
        ng.translate(np.array([0.0, CENTER[1] + shift[0], CENTER[2] + shift[1]]))
        @ ng.affine(ng.rotate_y(math.radians(tilt)))
        @ ng.translate(-CENTER)
    )


def sphere_geometry():
    matrices = [tilt_matrix(t, s) for t, s in zip(TILTS, SHIFTS)]
    backward = np.stack([m[1:3] for m in matrices])
    forward = np.stack([np.linalg.inv(m)[:3] for m in matrices])
    window = max(npj.forward_projection_window_size(VOLUME_SHAPE, m) for m in forward)
    return backward, forward, window


def test_project_sphere_input_images_are_shifted_circles(xp, capsys):
    # How noa made the input file: draw_2d of a circle through translate(-shift), truncated.
    expected = read(parameters(0)["input_images"], (5, 256, 256))
    inverse = np.stack([ng.translate(-np.asarray(s))[:2] for s in SHIFTS])
    circle = nd.Sphere((128.0, 128.0), 32.0, 5.0)
    got = nd.draw_2d(None, circle.get(), xp.asarray(inverse), shape=(5, 256, 256), dtype=np.float32, xp=xp)
    difference = compare(capsys, f"project_3d input (draw_2d) {xp.__name__}", got, expected, 5e-5)
    assert difference.max() <= 5e-5


def test_project_sphere_backward(xp, capsys):
    param = parameters(0)
    backward, _, _ = sphere_geometry()
    images = read(param["input_images"], (5, 256, 256))
    expected = read(param["output_volume"], VOLUME_SHAPE)
    got = npj.backward_project_3d(xp.asarray(images), xp.asarray(backward), VOLUME_SHAPE)
    assert type(got) is xp.ndarray and got.dtype == np.float32
    difference = compare(capsys, f"backward_project_3d {xp.__name__}", got, expected, 1e-4)
    assert difference.max() <= 1e-4


def test_project_sphere_forward(xp, capsys):
    param = parameters(0)
    _, forward, window = sphere_geometry()
    expected = read(param["output_images"], (5, 256, 256))
    volume = nd.draw_3d(None, nd.Sphere(CENTER, 32.0, 0.0).get(), shape=VOLUME_SHAPE, dtype=np.float32, xp=xp)
    got = npj.forward_project_3d(
        volume, xp.asarray(forward), window,
        add_to_output=True, output_images=xp.zeros((5, 256, 256), dtype=xp.float32),
    )
    assert type(got) is xp.ndarray and got.dtype == np.float32
    with capsys.disabled():
        print(f"\nprojection window size: {window}", end="")
    difference = compare(capsys, f"forward_project_3d {xp.__name__}", got, expected, 1e-4)
    assert difference.max() <= 1e-4


def fused_geometry():
    backward = np.stack([tilt_matrix(t)[1:3] for t in TILTS])
    rotation = ne.euler2matrix(np.radians([0.0, 40.0, 90.0]), axes="zyx", intrinsic=False)
    forward = np.linalg.inv(
        ng.translate(np.array([0.0, CENTER[1], CENTER[2]])) @ ng.affine(rotation) @ ng.translate(-CENTER)
    )[:3]
    return backward, forward, npj.forward_projection_window_size(VOLUME_SHAPE, forward)


def circles(xp):
    return nd.draw_2d(None, nd.Sphere((128.0, 128.0), 32.0, 5.0).get(), shape=(5, 256, 256), dtype=np.float32, xp=xp)


def test_fused_window_size():
    assert fused_geometry()[2] == 259  # REQUIRE(projection_window_size == 259)


def test_fused_in_two_steps(xp, capsys):
    expected = read(parameters(1)["image_normal"], (1, 256, 256))
    backward, forward, window = fused_geometry()
    volume = npj.backward_project_3d(circles(xp), xp.asarray(backward), VOLUME_SHAPE, interp=Interp.CUBIC)
    got = npj.forward_project_3d(
        volume, forward, window, add_to_output=True, output_images=xp.zeros((1, 256, 256), dtype=xp.float32)
    )
    assert type(got) is xp.ndarray and got.dtype == np.float32
    difference = compare(capsys, f"backward then forward {xp.__name__}", got, expected, 5e-4)
    assert difference.max() <= 5e-4


def test_fused(xp, capsys):
    expected = read(parameters(1)["image_fused"], (1, 256, 256))
    backward, forward, window = fused_geometry()
    got = npj.backward_and_forward_project_3d(
        circles(xp), VOLUME_SHAPE, xp.asarray(backward), forward, window, interp=Interp.CUBIC
    )
    assert type(got) is xp.ndarray and got.dtype == np.float32 and got.shape == (1, 256, 256)
    difference = compare(capsys, f"backward_and_forward_project_3d {xp.__name__}", got, expected, 5e-4)
    assert difference.max() <= 5e-4
