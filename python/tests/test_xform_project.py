# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Real-space projections (noa_python.xform.project).

References: scalar, loop-based definitions written here from noa's header (float64); known
answers (the projection along an axis is the sum along that axis; a backprojected image is
constant along the projection axis; forward(backward(image)) with identities is depth x image;
the linear weights at the edges of the virtual volume); and controls showing the checks fail for
a wrong geometry. noa's own tests of this header all need asset files: see
test_assets_xform_project.py.
"""
import itertools
import math

import numpy as np
import pytest
from conftest import to_np

from noa_python.xform import geometry as ng
from noa_python.xform import project as npj
from noa_python.xform.interpolation import Interp


# --------------------------------------------------------------------------------------------
# Loop references, from src/noa/xform/Project.hpp.
# --------------------------------------------------------------------------------------------
def lerp(data, coordinates):
    """Linear interpolation with zeros out of bounds, one point."""
    n = len(coordinates)
    base = [math.floor(c) for c in coordinates]
    fraction = [c - b for c, b in zip(coordinates, base)]
    total = 0.0
    for offsets in itertools.product((0, 1), repeat=n):
        weight = 1.0
        index = []
        for j in range(n):
            weight *= fraction[j] if offsets[j] else 1 - fraction[j]
            index.append(base[j] + offsets[j])
        if all(0 <= index[j] < data.shape[j] for j in range(n)):
            total = total + weight * data[tuple(index)]
    return total


def nearest(data, coordinates):
    index = [int(math.floor(abs(c) + 0.5) * (1 if c >= 0 else -1)) for c in coordinates]  # half away from zero
    if all(0 <= index[j] < data.shape[j] for j in range(len(index))):
        return data[tuple(index)]
    return 0.0


def image_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix[1:3] if matrix.shape[0] == 4 else matrix  # the y and x rows


def ref_backward(images, matrices, volume_shape, sample=lerp):
    out = np.zeros(volume_shape, dtype=images.dtype)
    for z, y, x in itertools.product(*[range(s) for s in volume_shape]):
        value = 0.0
        for image, matrix in zip(images, matrices):
            value = value + sample(image, image_rows(matrix) @ np.array([z, y, x, 1.0]))
        out[z, y, x] = value
    return out


def ref_volume_coordinates(matrix, volume_shape, step, radius, y, x):
    matrix = np.asarray(matrix, dtype=np.float64)[:3]
    axis = matrix[:, 0]
    plane = matrix[:, 1:] @ np.array([y, x, 1.0])
    center = [s // 2 for s in volume_shape]
    best, i = math.inf, 0
    for j in range(3):
        if abs(axis[j]) > 0:
            distance = abs(center[j] / axis[j])
            if distance < best:
                best, i = distance, j
    return plane + axis * (step - radius) + axis * ((center[i] - plane[i]) / axis[i])


def ref_forward(volume, matrix, window, image_shape, sample=lerp):
    out = np.zeros(image_shape, dtype=volume.dtype)
    for y, x in itertools.product(range(image_shape[0]), range(image_shape[1])):
        total = 0.0
        for step in range(window):
            total = total + sample(volume, ref_volume_coordinates(matrix, volume.shape, step, window // 2, y, x))
        out[y, x] = total
    return out


def ref_fused(images, volume_shape, backward, forward, window, image_shape):
    out = np.zeros(image_shape, dtype=images.dtype)
    for y, x in itertools.product(range(image_shape[0]), range(image_shape[1])):
        total = 0.0
        for step in range(window):
            p = ref_volume_coordinates(forward, volume_shape, step, window // 2, y, x)
            if any(p[j] < -1 or p[j] > volume_shape[j] for j in range(3)):
                continue
            value = 0.0
            for image, matrix in zip(images, backward):
                value = value + lerp(image, image_rows(matrix) @ np.array([p[0], p[1], p[2], 1.0]))
            for j in range(3):
                if p[j] < 0:
                    value = value * (p[j] + 1)
                elif p[j] > volume_shape[j] - 1:
                    value = value * (1 - (p[j] - volume_shape[j] + 1))
            total = total + value
        out[y, x] = total
    return out


# --------------------------------------------------------------------------------------------
# A small tilt geometry, built as in noa's test: tilt about y around the centre, then shift.
# --------------------------------------------------------------------------------------------
VOLUME_SHAPE = (6, 8, 9)
TILTS = (-40.0, 0.0, 25.0)
SHIFTS = ((0.3, -0.6), (-0.8, 0.4), (0.0, 1.2))


def tilt_matrix(tilt, shift, volume_shape=VOLUME_SHAPE):
    center = np.array([s // 2 for s in volume_shape], dtype=np.float64)
    return (
        ng.translate(np.array([0.0, center[1] + shift[0], center[2] + shift[1]]))
        @ ng.affine(ng.rotate_y(math.radians(tilt)))
        @ ng.translate(-center)
    )


def geometry():
    matrices = [tilt_matrix(t, s) for t, s in zip(TILTS, SHIFTS)]
    backward = np.stack([m[1:3] for m in matrices])  # (N, 2, 4): volume -> image
    forward = np.stack([np.linalg.inv(m)[:3] for m in matrices])  # (N, 3, 4): image -> volume
    window = max(npj.forward_projection_window_size(VOLUME_SHAPE, m) for m in forward)
    return matrices, backward, forward, window


def random(rng, shape, dtype=np.float64):
    data = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        data = data + 1j * rng.standard_normal(shape)
    return data.astype(dtype)


# --------------------------------------------------------------------------------------------
# forward_projection_window_size
# --------------------------------------------------------------------------------------------
def test_window_size():
    identity = np.eye(4)
    assert npj.forward_projection_window_size((7, 9, 11), identity) == (3 + 1) * 2 + 1
    assert npj.forward_projection_window_size((8, 9, 11), identity[:3]) == (4 + 1) * 2 + 1
    matrix = np.eye(4)
    matrix[:3, 0] = (0.5, 0.0, 0.75)  # 40 / 0.5 = 80 along z, 128 / 0.75 = 170.7 along x
    assert npj.forward_projection_window_size((80, 256, 256), matrix) == (80 + 1) * 2 + 1
    matrix[:3, 0] = (0.0, 0.0, -1.0)  # along x only
    assert npj.forward_projection_window_size((80, 256, 256), matrix) == 259
    matrix[:3, 0] = (0.3, 0.0, 0.0)  # 3 / 0.3 = 10 (or just above): the ceiling
    assert npj.forward_projection_window_size((7, 9, 11), matrix) in (23, 25)
    matrix[:3, 0] = (0.4, 0.0, 0.0)  # 3 / 0.4 = 7.5 -> 8
    assert npj.forward_projection_window_size((7, 9, 11), matrix) == 19
    assert npj.forward_projection_window_size((7, 9, 11), matrix.astype(np.float32)) == 19
    with pytest.raises(ValueError):
        npj.forward_projection_window_size((7, 9, 11), np.zeros((3, 4)))  # no projection axis
    with pytest.raises(ValueError):
        npj.forward_projection_window_size((7, 9, 11), np.eye(3))
    with pytest.raises(ValueError):
        npj.forward_projection_window_size((7, 9), identity)


def test_noa_fused_window_size():
    # tests/noa/xform/TestXformProject.cpp, "fused": REQUIRE(projection_window_size == 259).
    from noa_python.xform import euler as ne

    shape = (80, 256, 256)
    center = np.array([40.0, 128.0, 128.0])
    rotation = ne.euler2matrix(np.radians([0.0, 40.0, 90.0]), axes="zyx", intrinsic=False)
    forward = np.linalg.inv(
        ng.translate(np.array([0.0, center[1], center[2]])) @ ng.affine(rotation) @ ng.translate(-center)
    )[:3]
    assert npj.forward_projection_window_size(shape, forward) == 259


# --------------------------------------------------------------------------------------------
# Against the loop definitions.
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("form", ["2x4", "4x4"])
def test_backward_matches_the_loop_definition(xp, rng, form):
    matrices, backward, _, _ = geometry()
    images = random(rng, (3, 7, 10))  # not the size of the volume
    given = backward if form == "2x4" else np.stack(matrices)
    expected = ref_backward(images, backward, VOLUME_SHAPE)
    got = npj.backward_project_3d(xp.asarray(images), xp.asarray(given), VOLUME_SHAPE)
    assert type(got) is xp.ndarray and got.dtype == np.float64 and got.shape == VOLUME_SHAPE
    # 1e-12: the same arithmetic in double precision, summed in the same order.
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)
    assert np.abs(expected).max() > 0.5  # the reference is not trivial


@pytest.mark.parametrize("form", ["3x4", "4x4"])
def test_forward_matches_the_loop_definition(xp, rng, form):
    matrices, _, forward, window = geometry()
    volume = random(rng, VOLUME_SHAPE)
    image_shape = (7, 10)
    given = forward if form == "3x4" else np.stack([np.linalg.inv(m) for m in matrices])
    expected = np.stack([ref_forward(volume, m, window, image_shape) for m in forward])
    got = npj.forward_project_3d(xp.asarray(volume), xp.asarray(given), window, image_shape=image_shape)
    assert type(got) is xp.ndarray and got.dtype == np.float64 and got.shape == (3, 7, 10)
    # 1e-11: double precision; the order of the sum along the ray differs.
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-11)
    assert np.abs(expected).max() > 0.5


def test_fused_matches_the_loop_definition(xp, rng):
    _, backward, forward, window = geometry()
    images = random(rng, (3, 7, 10))
    image_shape = (8, 9)
    # Project along other directions than the ones that were backprojected.
    others = np.stack([np.linalg.inv(tilt_matrix(t, s))[:3] for t, s in ((10.0, (0.2, 0.1)), (-55.0, (0.0, -0.4)))])
    window = max(window, max(npj.forward_projection_window_size(VOLUME_SHAPE, m) for m in others))
    expected = np.stack([ref_fused(images, VOLUME_SHAPE, backward, m, window, image_shape) for m in others])
    got = npj.backward_and_forward_project_3d(
        xp.asarray(images), VOLUME_SHAPE, xp.asarray(backward), xp.asarray(others), window, image_shape=image_shape
    )
    assert type(got) is xp.ndarray and got.dtype == np.float64 and got.shape == (2, 8, 9)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-11)
    assert np.abs(expected).max() > 0.5


def test_control_a_wrong_geometry_fails_the_comparison(xp, rng):
    # The same checks with the tilt of the opposite sign, or the image rows swapped, are far off.
    _, backward, forward, window = geometry()
    images = random(rng, (3, 7, 10))
    volume = random(rng, VOLUME_SHAPE)
    got = to_np(npj.backward_project_3d(xp.asarray(images), xp.asarray(backward), VOLUME_SHAPE))
    opposite = np.stack([tilt_matrix(-t, s)[1:3] for t, s in zip(TILTS, SHIFTS)])
    assert np.abs(got - ref_backward(images, opposite, VOLUME_SHAPE)).max() > 0.1
    assert np.abs(got - ref_backward(images, backward[:, ::-1], VOLUME_SHAPE)).max() > 0.1
    got = to_np(npj.forward_project_3d(xp.asarray(volume), xp.asarray(forward), window, image_shape=(7, 10)))
    opposite = np.linalg.inv(tilt_matrix(-TILTS[0], SHIFTS[0]))[:3]
    assert np.abs(got[0] - ref_forward(volume, opposite, window, (7, 10))).max() > 0.1


def test_nearest_matches_the_loop_definition(xp, rng):
    _, backward, forward, window = geometry()
    images = random(rng, (3, 7, 10))
    volume = random(rng, VOLUME_SHAPE)
    got = to_np(npj.backward_project_3d(xp.asarray(images), xp.asarray(backward), VOLUME_SHAPE, interp="nearest"))
    expected = ref_backward(images, backward, VOLUME_SHAPE, sample=nearest)
    # A coordinate within rounding of a half may be rounded the other way: allow a few voxels.
    assert (np.abs(got - expected) > 1e-12).mean() < 0.01
    got = to_np(npj.forward_project_3d(xp.asarray(volume), xp.asarray(forward), window, interp=Interp.NEAREST))
    expected = np.stack([ref_forward(volume, m, window, VOLUME_SHAPE[1:], sample=nearest) for m in forward])
    assert (np.abs(got - expected) > 1e-12).mean() < 0.02


# --------------------------------------------------------------------------------------------
# Known answers.
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(6, 8, 9), (7, 5, 4), (1, 4, 5)])
def test_forward_along_z_is_the_sum_over_z(xp, rng, shape):
    volume = random(rng, shape)
    identity = np.eye(4)[:3]
    window = npj.forward_projection_window_size(shape, identity)
    got = npj.forward_project_3d(xp.asarray(volume), identity, window)
    assert got.shape == (1,) + shape[1:]
    np.testing.assert_allclose(to_np(got)[0], volume.sum(axis=0), rtol=0, atol=1e-12)
    # A window that is too small misses part of the volume (control).
    if shape[0] > 3:
        short = npj.forward_project_3d(xp.asarray(volume), identity, 3)
        assert np.abs(to_np(short)[0] - volume.sum(axis=0)).max() > 0.1


def test_forward_along_y_and_x_are_the_sums_over_those_axes(xp, rng):
    volume = random(rng, (6, 8, 9))
    # Image (step, a, b) -> volume (a, step, b): the projection axis is y.
    along_y = np.array([[0.0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]])
    window = npj.forward_projection_window_size(volume.shape, along_y)
    assert window == (4 + 1) * 2 + 1
    got = npj.forward_project_3d(xp.asarray(volume), along_y, window, image_shape=(6, 9))
    np.testing.assert_allclose(to_np(got)[0], volume.sum(axis=1), rtol=0, atol=1e-12)
    # Image (step, a, b) -> volume (a, b, step): the projection axis is x.
    along_x = np.array([[0.0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]])
    window = npj.forward_projection_window_size(volume.shape, along_x)
    got = npj.forward_project_3d(xp.asarray(volume), along_x, window, image_shape=(6, 8))
    np.testing.assert_allclose(to_np(got)[0], volume.sum(axis=2), rtol=0, atol=1e-12)


def test_backprojected_image_is_constant_along_the_projection_axis(xp, rng):
    image = random(rng, (1, 8, 9))
    # Identity: every z-section is the image.
    volume = to_np(npj.backward_project_3d(xp.asarray(image), np.eye(4), (5, 8, 9)))
    for z in range(5):
        np.testing.assert_array_equal(volume[z], image[0])
    # Along x: volume (z, y, x) -> image (y, z): constant along x.
    along_x = np.array([[0.0, 1, 0, 0], [1, 0, 0, 0]])
    volume = to_np(npj.backward_project_3d(xp.asarray(image), along_x, (9, 8, 6)))
    for x in range(6):
        np.testing.assert_array_equal(volume[:, :, x], image[0].T)
    # A tilted backprojection is constant along its (tilted) projection axis: moving a voxel by
    # the axis, the first column of the forward matrix, does not change its image coordinates.
    matrix = tilt_matrix(30.0, (0.0, 0.0), (33, 8, 33))
    axis = np.linalg.inv(matrix)[:3, 0]
    np.testing.assert_allclose(matrix[1:3, :3] @ axis, 0, atol=1e-12)
    smooth = np.cos(np.arange(33) / 10.0)[None, None, :] * np.ones((1, 8, 1))
    volume = to_np(npj.backward_project_3d(xp.asarray(smooth), matrix, (33, 8, 33)))
    start = np.array([16.0, 4.0, 16.0])
    values = [lerp(volume, start + k * axis) for k in (-4, -2, 0, 2, 4)]
    # 6e-3: the image is interpolated linearly into the voxels and the line is read back from them
    # linearly: each is off by at most h^2 / 8 x curvature = 1 / 800.
    np.testing.assert_allclose(values, values[2], rtol=0, atol=6e-3)
    across = [lerp(volume, start + np.array([0.0, 0.0, k])) for k in (-4, 0, 4)]
    assert abs(across[0] - across[1]) > 0.1  # control: it does vary in other directions


def test_several_images_are_summed(xp, rng):
    images = random(rng, (4, 8, 9))
    volume = to_np(npj.backward_project_3d(xp.asarray(images), np.eye(4)[1:3], (3, 8, 9)))
    np.testing.assert_allclose(volume[1], images.sum(axis=0), rtol=0, atol=1e-12)


def test_integer_shifts_with_every_interpolation(xp, rng):
    # At integer coordinates nearest, linear and cubic return the sample itself.
    image = random(rng, (1, 8, 9), np.float32)
    matrix = np.eye(4)
    matrix[1:3, 3] = (2.0, -3.0)  # image coordinate = voxel (y, x) + (2, -3)
    expected = np.zeros((8, 9), dtype=np.float32)
    expected[:6, 3:] = image[0, 2:, :6]
    for interp in (Interp.NEAREST, Interp.LINEAR, Interp.CUBIC, "linear_fast", "cubic_fast", "nearest_fast"):
        volume = npj.backward_project_3d(xp.asarray(image), matrix, (2, 8, 9), interp=interp)
        assert volume.dtype == np.float32
        np.testing.assert_allclose(to_np(volume)[1], expected, rtol=0, atol=1e-6)
    volume = xp.asarray(random(rng, (4, 8, 9), np.float32))
    window = npj.forward_projection_window_size((4, 8, 9), np.eye(4))
    for interp in (Interp.NEAREST, Interp.LINEAR, Interp.CUBIC):
        got = npj.forward_project_3d(volume, np.eye(4), window, interp=interp)
        np.testing.assert_allclose(to_np(got)[0], to_np(volume).sum(axis=0), rtol=0, atol=1e-5)
    for interp in (Interp.LANCZOS4, "lanczos8_fast"):
        with pytest.raises(ValueError):
            npj.backward_project_3d(xp.asarray(image), matrix, (2, 8, 9), interp=interp)
        with pytest.raises(ValueError):
            npj.forward_project_3d(volume, np.eye(4), window, interp=interp)


def test_forward_of_backward_with_identities_is_depth_times_the_image(xp, rng):
    image = random(rng, (1, 8, 9))
    depth = 5
    volume = npj.backward_project_3d(xp.asarray(image), np.eye(4), (depth, 8, 9))
    window = npj.forward_projection_window_size((depth, 8, 9), np.eye(4))
    two_steps = npj.forward_project_3d(volume, np.eye(4), window)
    np.testing.assert_allclose(to_np(two_steps)[0], depth * image[0], rtol=0, atol=1e-12)
    fused = npj.backward_and_forward_project_3d(xp.asarray(image), (depth, 8, 9), np.eye(4), np.eye(4), window)
    assert fused.shape == (1, 8, 9)
    np.testing.assert_allclose(to_np(fused)[0], depth * image[0], rtol=0, atol=1e-12)
    # A translation along the projection axis changes nothing: the window is centred on the plane
    # through the centre of the volume, wherever the matrix puts the image along the axis.
    shifted = np.eye(4)
    shifted[0, 3] = 0.37
    np.testing.assert_allclose(
        to_np(npj.forward_project_3d(volume, shifted, window)), to_np(two_steps), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        to_np(npj.backward_and_forward_project_3d(xp.asarray(image), (depth, 8, 9), np.eye(4), shifted, window)),
        to_np(fused), rtol=0, atol=1e-12,
    )


def test_fused_edge_weights(xp):
    # A virtual volume (4, 6, 6) of ones, read at x + 0.25 by images wider than it: full value
    # while x + 0.25 <= 5, the last voxel; a weight of 1 - 0.25 one quarter beyond it; nothing
    # beyond 6. The depth of 4 is the sum along z.
    ones = xp.ones((1, 12, 12), dtype=xp.float64)
    backward = np.eye(4)[1:3].copy()
    backward[:, 3] = 3.0  # the volume sits inside the images, away from their zero border
    forward = np.eye(4)[:3].copy()
    forward[2, 3] = 0.25
    window = npj.forward_projection_window_size((4, 6, 6), forward)
    assert window == 7
    got = to_np(
        npj.backward_and_forward_project_3d(ones, (4, 6, 6), backward, forward, window, image_shape=(6, 8))
    )[0]
    np.testing.assert_allclose(got, np.tile([4, 4, 4, 4, 4, 3, 0, 0], (6, 1)), rtol=0, atol=1e-12)
    # Towards negative coordinates: x - 0.25 is -0.25 at the first pixel, weight 0.75; 5.75 at
    # the seventh, weight 0.25; 6.75 at the eighth, beyond the volume.
    forward[2, 3] = -0.25
    got = to_np(
        npj.backward_and_forward_project_3d(ones, (4, 6, 6), backward, forward, window, image_shape=(6, 8))
    )[0]
    np.testing.assert_allclose(got, np.tile([3, 4, 4, 4, 4, 4, 1, 0], (6, 1)), rtol=0, atol=1e-12)


def test_fused_agrees_with_the_two_steps_inside_the_volume(xp, rng):
    # noa: "the elements within the volume_shape are unaffected". Images that vanish near the
    # edges give a volume that vanishes near its faces, where the two functions differ. What is
    # left is the interpolation of the stored volume, of second order in the voxel size.
    shape = (24, 24, 24)
    yy, xx = np.mgrid[:24, :24]
    blob = np.exp(-((yy - 12.0) ** 2 + (xx - 12.0) ** 2) / (2 * 3.0**2))
    images = np.stack([blob, blob])
    backward = np.stack([tilt_matrix(t, (0.0, 0.0), shape)[1:3] for t in (-30.0, 30.0)])
    forward = np.linalg.inv(tilt_matrix(10.0, (0.0, 0.0), shape))[:3]
    window = npj.forward_projection_window_size(shape, forward)
    volume = npj.backward_project_3d(xp.asarray(images), xp.asarray(backward), shape)
    two_steps = to_np(npj.forward_project_3d(volume, forward, window))[0]
    fused = to_np(npj.backward_and_forward_project_3d(xp.asarray(images), shape, xp.asarray(backward), forward, window))[0]
    inner = (slice(6, 18), slice(6, 18))
    assert two_steps[inner].max() > 5
    assert np.abs(two_steps[inner] - fused[inner]).max() < 0.1 * two_steps[inner].max()
    # Control: with another direction the difference is large.
    other = np.linalg.inv(tilt_matrix(60.0, (0.0, 0.0), shape))[:3]
    window = npj.forward_projection_window_size(shape, other)
    different = to_np(npj.backward_and_forward_project_3d(xp.asarray(images), shape, xp.asarray(backward), other, window))[0]
    assert np.abs(two_steps[inner] - different[inner]).max() > 0.2 * two_steps[inner].max()


# --------------------------------------------------------------------------------------------
# Options, dtypes, batches, blocks.
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128])
def test_dtypes_are_preserved(xp, rng, dtype):
    _, backward, forward, window = geometry()
    images = random(rng, (3, 7, 10), dtype)
    volume_in = random(rng, VOLUME_SHAPE, dtype)
    tolerance = 1e-4 if np.dtype(dtype) == np.complex64 or np.dtype(dtype) == np.float32 else 1e-11
    volume = npj.backward_project_3d(xp.asarray(images), xp.asarray(backward), VOLUME_SHAPE)
    assert volume.dtype == dtype
    np.testing.assert_allclose(to_np(volume), ref_backward(images, backward, VOLUME_SHAPE), rtol=0, atol=tolerance)
    projections = npj.forward_project_3d(xp.asarray(volume_in), xp.asarray(forward[:1]), window)
    assert projections.dtype == dtype
    expected = ref_forward(volume_in, forward[0], window, VOLUME_SHAPE[1:])
    np.testing.assert_allclose(to_np(projections)[0], expected, rtol=0, atol=tolerance)
    fused = npj.backward_and_forward_project_3d(
        xp.asarray(images), VOLUME_SHAPE, xp.asarray(backward), xp.asarray(forward[:1]), window
    )
    assert fused.dtype == dtype and fused.shape == (1, 7, 10)
    expected = ref_fused(images, VOLUME_SHAPE, backward, forward[0], window, (7, 10))
    np.testing.assert_allclose(to_np(fused)[0], expected, rtol=0, atol=10 * tolerance)


def test_float32_matrices_give_float32_coordinates(xp, rng):
    _, backward, forward, window = geometry()
    images = random(rng, (3, 7, 10), np.float32)
    double = to_np(npj.backward_project_3d(xp.asarray(images), xp.asarray(backward), VOLUME_SHAPE))
    single = to_np(npj.backward_project_3d(xp.asarray(images), xp.asarray(backward.astype(np.float32)), VOLUME_SHAPE))
    assert single.dtype == np.float32
    assert 0 < np.abs(single - double).max() < 1e-4  # close, and not the same computation
    volume = random(rng, VOLUME_SHAPE, np.float32)
    double = to_np(npj.forward_project_3d(xp.asarray(volume), xp.asarray(forward), window))
    single = to_np(npj.forward_project_3d(xp.asarray(volume), xp.asarray(forward.astype(np.float32)), window))
    assert 0 < np.abs(single - double).max() < 1e-3


def test_add_to_output(xp, rng):
    _, backward, forward, window = geometry()
    images = xp.asarray(random(rng, (3, 7, 10)))
    volume = xp.asarray(random(rng, VOLUME_SHAPE))
    base_volume = xp.asarray(random(rng, VOLUME_SHAPE))
    kept = to_np(base_volume).copy()
    plain = npj.backward_project_3d(images, xp.asarray(backward), VOLUME_SHAPE)
    added = npj.backward_project_3d(
        images, xp.asarray(backward), VOLUME_SHAPE, add_to_output=True, output_volume=base_volume
    )
    np.testing.assert_allclose(to_np(added), kept + to_np(plain), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(to_np(base_volume), kept)  # not modified

    base_images = xp.asarray(random(rng, (3, 8, 9)))
    kept = to_np(base_images).copy()
    plain = npj.forward_project_3d(volume, xp.asarray(forward), window)
    added = npj.forward_project_3d(volume, xp.asarray(forward), window, add_to_output=True, output_images=base_images)
    np.testing.assert_allclose(to_np(added), kept + to_np(plain), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(to_np(base_images), kept)
    # A single matrix is used for every image of the output.
    added = npj.forward_project_3d(volume, forward[0], window, add_to_output=True, output_images=base_images)
    for n in range(3):
        np.testing.assert_allclose(to_np(added)[n], kept[n] + to_np(plain)[0], rtol=0, atol=1e-12)

    base_images = xp.asarray(random(rng, (3, 7, 10)))
    plain = npj.backward_and_forward_project_3d(images, VOLUME_SHAPE, xp.asarray(backward), xp.asarray(forward), window)
    added = npj.backward_and_forward_project_3d(
        images, VOLUME_SHAPE, xp.asarray(backward), xp.asarray(forward), window,
        add_to_output=True, output_images=base_images,
    )
    np.testing.assert_allclose(to_np(added), to_np(base_images) + to_np(plain), rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        npj.backward_project_3d(images, xp.asarray(backward), VOLUME_SHAPE, add_to_output=True)
    with pytest.raises(ValueError):
        npj.backward_project_3d(images, xp.asarray(backward), VOLUME_SHAPE, output_volume=base_volume)
    with pytest.raises(TypeError):
        npj.backward_project_3d(
            images, xp.asarray(backward), VOLUME_SHAPE, add_to_output=True,
            output_volume=base_volume.astype(xp.float32),
        )


def test_batches(xp, rng):
    _, backward, forward, window = geometry()
    images = random(rng, (2, 3, 7, 10))
    volumes = random(rng, (2,) + VOLUME_SHAPE)
    backward_b = np.stack([backward, backward[::-1]])  # (2, 3, 2, 4)
    forward_b = np.stack([forward[:2], forward[1:]])  # (2, 2, 3, 4)

    got = npj.backward_project_3d(xp.asarray(images), xp.asarray(backward_b), VOLUME_SHAPE)
    assert got.shape == (2,) + VOLUME_SHAPE
    for b in range(2):
        one = npj.backward_project_3d(xp.asarray(images[b]), xp.asarray(backward_b[b]), VOLUME_SHAPE)
        np.testing.assert_allclose(to_np(got)[b], to_np(one), rtol=0, atol=1e-12)
    assert np.abs(to_np(got)[0] - to_np(got)[1]).max() > 0.1
    # One matrix for every image of every batch.
    got = npj.backward_project_3d(xp.asarray(images), backward[0], VOLUME_SHAPE)
    one = npj.backward_project_3d(xp.asarray(images[1]), xp.asarray(np.stack([backward[0]] * 3)), VOLUME_SHAPE)
    np.testing.assert_allclose(to_np(got)[1], to_np(one), rtol=0, atol=1e-12)

    got = npj.forward_project_3d(xp.asarray(volumes), xp.asarray(forward_b), window)
    assert got.shape == (2, 2, 8, 9)
    for b in range(2):
        one = npj.forward_project_3d(xp.asarray(volumes[b]), xp.asarray(forward_b[b]), window)
        np.testing.assert_allclose(to_np(got)[b], to_np(one), rtol=0, atol=1e-12)
    # A volume with a batch axis of 1 is broadcast to the batches of the matrices.
    got = npj.forward_project_3d(xp.asarray(volumes[:1]), xp.asarray(forward_b), window)
    assert got.shape == (2, 2, 8, 9)
    one = npj.forward_project_3d(xp.asarray(volumes[0]), xp.asarray(forward_b[1]), window)
    np.testing.assert_allclose(to_np(got)[1], to_np(one), rtol=0, atol=1e-12)

    got = npj.backward_and_forward_project_3d(
        xp.asarray(images), VOLUME_SHAPE, xp.asarray(backward_b), xp.asarray(forward_b), window
    )
    assert got.shape == (2, 2, 7, 10)
    for b in range(2):
        one = npj.backward_and_forward_project_3d(
            xp.asarray(images[b]), VOLUME_SHAPE, xp.asarray(backward_b[b]), xp.asarray(forward_b[b]), window
        )
        np.testing.assert_allclose(to_np(got)[b], to_np(one), rtol=0, atol=1e-12)


def test_broadcast_input_with_an_array_of_backward_matrices_is_refused(xp, rng):
    # noa indexes the (1, N) array of backward matrices with the output batch index and would
    # read beyond it; the port refuses. A single matrix is fine.
    _, backward, forward, window = geometry()
    images = xp.asarray(random(rng, (1, 3, 7, 10)))
    base = xp.zeros((2,) + VOLUME_SHAPE)
    with pytest.raises(NotImplementedError):
        npj.backward_project_3d(
            images, xp.asarray(backward[None]), VOLUME_SHAPE, add_to_output=True, output_volume=base
        )
    got = npj.backward_project_3d(images, backward[0], VOLUME_SHAPE, add_to_output=True, output_volume=base)
    np.testing.assert_array_equal(to_np(got)[0], to_np(got)[1])
    forward_b = xp.asarray(np.stack([forward[:2], forward[1:]]))
    with pytest.raises(NotImplementedError):
        npj.backward_and_forward_project_3d(images, VOLUME_SHAPE, xp.asarray(backward[None]), forward_b, window)
    got = npj.backward_and_forward_project_3d(images, VOLUME_SHAPE, backward[0], forward_b, window)
    assert got.shape == (2, 2, 7, 10)


def test_blocks_do_not_change_the_result(xp, rng, monkeypatch):
    _, backward, forward, window = geometry()
    images = xp.asarray(random(rng, (3, 7, 10)))
    volume = xp.asarray(random(rng, VOLUME_SHAPE))
    whole = (
        to_np(npj.backward_project_3d(images, xp.asarray(backward), VOLUME_SHAPE)),
        to_np(npj.forward_project_3d(volume, xp.asarray(forward), window)),
        to_np(npj.backward_and_forward_project_3d(images, VOLUME_SHAPE, xp.asarray(backward), xp.asarray(forward), window)),
    )
    monkeypatch.setattr(npj, "_BLOCK_POINTS", 2 * 8 * 9 + 5)  # two sections, or two steps, at a time
    blocked = (
        to_np(npj.backward_project_3d(images, xp.asarray(backward), VOLUME_SHAPE)),
        to_np(npj.forward_project_3d(volume, xp.asarray(forward), window)),
        to_np(npj.backward_and_forward_project_3d(images, VOLUME_SHAPE, xp.asarray(backward), xp.asarray(forward), window)),
    )
    np.testing.assert_array_equal(blocked[0], whole[0])
    np.testing.assert_allclose(blocked[1], whole[1], rtol=0, atol=1e-12)  # the sum along the ray is regrouped
    np.testing.assert_allclose(blocked[2], whole[2], rtol=0, atol=1e-12)


def test_many_angles_stay_within_the_block(xp, rng, monkeypatch):
    # The work is done image by image and block by block: 40 projections of a volume, with a
    # block of one step, give what one projection at a time gives.
    volume = xp.asarray(random(rng, (8, 10, 10), np.float32))
    forward = np.stack(
        [np.linalg.inv(tilt_matrix(t, (0.0, 0.0), (8, 10, 10)))[:3] for t in np.linspace(-60, 60, 40)]
    )
    window = max(npj.forward_projection_window_size((8, 10, 10), m) for m in forward)
    monkeypatch.setattr(npj, "_BLOCK_POINTS", 100)
    got = npj.forward_project_3d(volume, xp.asarray(forward), window)
    assert got.shape == (40, 10, 10) and got.dtype == np.float32
    for n in (0, 17, 39):
        one = npj.forward_project_3d(volume, forward[n], window)
        np.testing.assert_allclose(to_np(got)[n], to_np(one)[0], rtol=0, atol=1e-5)


def traced_peak(function):
    """The result of ``function`` and the peak of the memory it allocated on the host, in bytes."""
    import gc
    import tracemalloc

    gc.collect()
    tracemalloc.start()
    try:
        result = function()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_memory_does_not_grow_with_the_number_of_images(rng, capsys):
    # NumPy only: tracemalloc sees NumPy's allocations. Projecting along 25 directions must not
    # need more than projecting along 3, apart from the output; nor backprojecting 25 images
    # more than 3. Both sets hold the tilts -60, 0 and 60: the memory of a block depends on how
    # much of it falls in the volume, which is largest at 0.
    shape = (32, 96, 96)
    volume = random(rng, shape, np.float32)

    def tilts(n):
        matrices = [tilt_matrix(t, (0.0, 0.0), shape) for t in np.linspace(-60, 60, n)]
        return np.stack([m[1:3] for m in matrices]), np.stack([np.linalg.inv(m)[:3] for m in matrices])

    window = max(npj.forward_projection_window_size(shape, m) for m in tilts(3)[1])
    few, peak_few = traced_peak(lambda: npj.forward_project_3d(volume, tilts(3)[1], window))
    many, peak_many = traced_peak(lambda: npj.forward_project_3d(volume, tilts(25)[1], window))
    points = min(npj._BLOCK_POINTS, window * 96 * 96)
    with capsys.disabled():
        print(
            f"\nforward_project_3d: peak {peak_few / 2**20:.1f} MiB for 3 projections, {peak_many / 2**20:.1f} MiB "
            f"for 25 ({peak_few / points:.0f} bytes per point of a block of {points})",
            end="",
        )
    # 25 %: blocks at other tilts hold slightly different numbers of points. Eight times the
    # images would be 800 %.
    assert peak_many <= 1.25 * peak_few + (many.nbytes - few.nbytes)
    assert peak_few <= 4096 * points  # a bound per point of the block, with a wide margin

    images_few, images_many = random(rng, (3, 96, 96), np.float32), random(rng, (25, 96, 96), np.float32)
    _, peak_few = traced_peak(lambda: npj.backward_project_3d(images_few, tilts(3)[0], shape))
    _, peak_many = traced_peak(lambda: npj.backward_project_3d(images_many, tilts(25)[0], shape))
    points = min(npj._BLOCK_POINTS, 32 * 96 * 96)
    with capsys.disabled():
        print(
            f"\nbackward_project_3d: peak {peak_few / 2**20:.1f} MiB for 3 images, {peak_many / 2**20:.1f} MiB "
            f"for 25 ({peak_few / points:.0f} bytes per point of a block of {points})",
            end="",
        )
    assert peak_many <= 1.25 * peak_few
    assert peak_few <= 4096 * points + 4 * 32 * 96 * 96

    _, peak_few = traced_peak(
        lambda: npj.backward_and_forward_project_3d(images_few, shape, tilts(3)[0], tilts(3)[1], window)
    )
    _, peak_many = traced_peak(
        lambda: npj.backward_and_forward_project_3d(images_many, shape, tilts(25)[0], tilts(25)[1], window)
    )
    with capsys.disabled():
        print(
            f"\nbackward_and_forward_project_3d: peak {peak_few / 2**20:.1f} MiB for 3 x 3 images, "
            f"{peak_many / 2**20:.1f} MiB for 25 x 25",
            end="",
        )
    assert peak_many <= 1.25 * peak_few + 25 * 96 * 96 * 4


def test_errors(xp, rng):
    _, backward, forward, window = geometry()
    images = xp.asarray(random(rng, (3, 7, 10)))
    volume = xp.asarray(random(rng, VOLUME_SHAPE))
    with pytest.raises(ValueError):
        npj.backward_project_3d(images, xp.asarray(backward[:2]), VOLUME_SHAPE)  # 2 matrices, 3 images
    with pytest.raises(ValueError):
        npj.backward_project_3d(images, xp.asarray(forward), VOLUME_SHAPE)  # 3x4 matrices
    with pytest.raises(ValueError):
        npj.forward_project_3d(volume, xp.asarray(backward), window)  # 2x4 matrices
    with pytest.raises(ValueError):
        npj.backward_project_3d(images, backward[0], (6, 8))
    with pytest.raises(ValueError):
        npj.forward_project_3d(volume, forward[0], 0)
    with pytest.raises(ValueError):
        npj.backward_project_3d(images[0], backward[0], VOLUME_SHAPE)  # images need (N, H, W)
    with pytest.raises(TypeError):
        npj.backward_project_3d(images.astype(xp.int32), backward[0], VOLUME_SHAPE)
    # A projection axis of zero: noa divides by zero and converts the result to an index.
    flat = np.eye(4)[:3].copy()
    flat[0, 0] = 0.0
    with pytest.raises(ValueError):
        npj.forward_project_3d(volume, flat, window)
    with pytest.raises(ValueError):
        npj.backward_and_forward_project_3d(images, VOLUME_SHAPE, backward[0], flat, window)
    with pytest.raises(TypeError):
        npj.backward_and_forward_project_3d(
            images, VOLUME_SHAPE, xp.asarray(backward.astype(np.float32)), xp.asarray(forward), window
        )
