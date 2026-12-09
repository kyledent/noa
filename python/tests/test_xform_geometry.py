# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Transform.hpp.
"""Matrix builders against hand-written matrices, unit vectors and SciPy's rotations.

noa's vectors and matrices are in (z, y, x) order. SciPy's are in (x, y, z) order, so a SciPy
matrix is compared after reversing its rows and its columns, ``m[::-1, ::-1]``, and a SciPy axis
after reversing its components. The controls show that the comparison fails without the reversal.
"""
import numpy as np
import pytest
from conftest import to_np
from scipy.spatial.transform import Rotation

from noa_python.xform import geometry as g

QUARTER = np.pi / 2
# Double precision: cos(pi / 2) is 6e-17, not 0.
ATOL = 1e-15

HAND_WRITTEN = {
    # (y, x): x -> y
    "rotate": [[0, 1], [-1, 0]],
    # (z, y, x): about z, x -> y
    "rotate_z": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    # about y, z -> x
    "rotate_y": [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    # about x, y -> z
    "rotate_x": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
}
Z, Y, X = np.eye(3)  # unit vectors in (z, y, x) order


@pytest.mark.parametrize("name", sorted(HAND_WRITTEN))
def test_quarter_turns_are_the_hand_written_matrices(xp, name):
    expected = np.array(HAND_WRITTEN[name], dtype=np.float64)
    n = expected.shape[0]
    got = getattr(g, name)(xp.asarray(QUARTER))
    assert type(got) is xp.ndarray and got.dtype == np.float64 and got.shape == (n, n)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=ATOL)

    got_affine = getattr(g, name)(xp.asarray(QUARTER), affine=True)
    expected_affine = np.eye(n + 1)
    expected_affine[:n, :n] = expected
    assert got_affine.shape == (n + 1, n + 1)
    np.testing.assert_allclose(to_np(got_affine), expected_affine, rtol=0, atol=ATOL)


def test_quarter_turns_move_the_unit_vectors_counter_clockwise():
    # Right-handed, active: about z, x goes to y and y to -x; about x, y goes to z; about y, z goes to x.
    cases = [
        (g.rotate_z, X, Y), (g.rotate_z, Y, -X), (g.rotate_z, Z, Z),
        (g.rotate_x, Y, Z), (g.rotate_x, Z, -Y), (g.rotate_x, X, X),
        (g.rotate_y, Z, X), (g.rotate_y, X, -Z), (g.rotate_y, Y, Y),
    ]
    for builder, start, end in cases:
        np.testing.assert_allclose(builder(QUARTER) @ start, end, rtol=0, atol=ATOL)
    # 2-D, (y, x) order: x = (0, 1) goes to y = (1, 0), and y to -x.
    np.testing.assert_allclose(g.rotate(QUARTER) @ np.array([0.0, 1.0]), [1, 0], rtol=0, atol=ATOL)
    np.testing.assert_allclose(g.rotate(QUARTER) @ np.array([1.0, 0.0]), [0, -1], rtol=0, atol=ATOL)


@pytest.mark.parametrize("name,letter", [("rotate_z", "z"), ("rotate_y", "y"), ("rotate_x", "x")])
def test_axis_rotations_match_scipy_with_the_axis_order_reversed(xp, rng, name, letter):
    angles = rng.uniform(-2 * np.pi, 2 * np.pi, 7)
    got = to_np(getattr(g, name)(xp.asarray(angles)))
    assert got.shape == (7, 3, 3)
    for angle, matrix in zip(angles, got):
        xyz = Rotation.from_euler(letter, angle).as_matrix()  # (x, y, z) rows and columns
        # 1e-14: both are sines and cosines of the same double, a few ulp apart at most.
        np.testing.assert_allclose(matrix, xyz[::-1, ::-1], rtol=0, atol=1e-14)
        # Proper rotation: orthonormal, determinant +1.
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.linalg.det(matrix), 1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize("name,letter", [("rotate_z", "z"), ("rotate_y", "y"), ("rotate_x", "x")])
def test_control_scipy_matrix_without_the_reversal_differs(name, letter):
    angle = 0.3
    xyz = Rotation.from_euler(letter, angle).as_matrix()
    assert np.abs(getattr(g, name)(angle) - xyz).max() > 0.25  # sin(0.3) = 0.2955 lands elsewhere or flips


def test_in_plane_rotation_matches_scipy_about_z(rng):
    for angle in rng.uniform(-2 * np.pi, 2 * np.pi, 5):
        xy = Rotation.from_euler("z", angle).as_matrix()[:2, :2]  # (x, y) block
        np.testing.assert_allclose(g.rotate(angle), xy[::-1, ::-1], rtol=0, atol=1e-14)
        # Control: in (x, y) order the off-diagonal signs are the other way round.
        assert np.abs(g.rotate(angle) - xy).max() == pytest.approx(2 * abs(np.sin(angle)), abs=1e-14)


def test_axis_angle_matches_scipy_rotation_vector(xp, rng):
    axes_zyx = rng.normal(size=(6, 3))
    axes_zyx /= np.linalg.norm(axes_zyx, axis=-1, keepdims=True)
    angles = rng.uniform(-2 * np.pi, 2 * np.pi, 6)
    got = to_np(g.rotate(xp.asarray(axes_zyx), xp.asarray(angles)))
    assert got.shape == (6, 3, 3)
    for axis, angle, matrix in zip(axes_zyx, angles, got):
        xyz = Rotation.from_rotvec(angle * axis[::-1]).as_matrix()  # the axis in (x, y, z) order
        np.testing.assert_allclose(matrix, xyz[::-1, ::-1], rtol=0, atol=1e-14)
        # Control: the (z, y, x) axis handed to SciPy as it is gives another rotation.
        wrong = Rotation.from_rotvec(angle * axis).as_matrix()[::-1, ::-1]
        assert np.abs(matrix - wrong).max() > 1e-3


def test_axis_angle_about_the_coordinate_axes_is_rotate_zyx(rng):
    for angle in rng.uniform(-np.pi, np.pi, 4):
        np.testing.assert_allclose(g.rotate(Z, angle), g.rotate_z(angle), rtol=0, atol=1e-15)
        np.testing.assert_allclose(g.rotate(Y, angle), g.rotate_y(angle), rtol=0, atol=1e-15)
        np.testing.assert_allclose(g.rotate(X, angle), g.rotate_x(angle), rtol=0, atol=1e-15)


def test_scale_and_translate_known_answers(xp):
    np.testing.assert_array_equal(to_np(g.scale(xp.asarray([2.0, 3.0]))), [[2, 0], [0, 3]])
    np.testing.assert_array_equal(
        to_np(g.scale(xp.asarray([2.0, 3.0]), affine=True)), [[2, 0, 0], [0, 3, 0], [0, 0, 1]]
    )
    np.testing.assert_array_equal(to_np(g.scale(xp.asarray([2.0, 3.0, 4.0]))), np.diag([2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(
        to_np(g.scale(xp.asarray([2.0, 3.0, 4.0]), affine=True)), np.diag([2.0, 3.0, 4.0, 1.0])
    )
    np.testing.assert_array_equal(
        to_np(g.translate(xp.asarray([5.0, -7.0]))), [[1, 0, 5], [0, 1, -7], [0, 0, 1]]
    )
    np.testing.assert_array_equal(
        to_np(g.translate(xp.asarray([5.0, -7.0, 9.0]))),
        [[1, 0, 0, 5], [0, 1, 0, -7], [0, 0, 1, 9], [0, 0, 0, 1]],
    )


@pytest.mark.parametrize("n", [2, 3])
def test_affine_and_linear_conversions(xp, rng, n):
    lin = rng.normal(size=(n, n))
    shift = rng.normal(size=n)
    full = np.eye(n + 1)
    full[:n, :n] = lin
    np.testing.assert_array_equal(to_np(g.affine(xp.asarray(lin))), full)
    full[:n, n] = shift
    np.testing.assert_array_equal(to_np(g.affine(xp.asarray(lin), xp.asarray(shift))), full)
    truncated = full[:n]
    np.testing.assert_array_equal(to_np(g.affine(xp.asarray(truncated))), full)
    np.testing.assert_array_equal(to_np(g.linear(xp.asarray(full))), lin)
    np.testing.assert_array_equal(to_np(g.linear(xp.asarray(truncated))), lin)
    # The last row of an affine matrix is dropped by linear(), whatever it holds.
    odd = full.copy()
    odd[n] = rng.normal(size=n + 1)
    np.testing.assert_array_equal(to_np(g.linear(xp.asarray(odd))), lin)
    # A new array, not a view.
    source = xp.asarray(full)
    out = g.linear(source)
    out[...] = 0
    np.testing.assert_array_equal(to_np(source), full)


def test_affine_and_linear_reject_other_shapes():
    with pytest.raises(ValueError):
        g.affine(np.eye(4))
    with pytest.raises(ValueError):
        g.affine(np.eye(3)[:2], [1.0, 2.0])  # a truncated matrix already has a translation
    with pytest.raises(ValueError):
        g.affine(np.eye(2), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        g.linear(np.eye(2))
    with pytest.raises(ValueError):
        g.scale([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(TypeError):
        g.rotate()
    with pytest.raises(ValueError):
        g.rotate(Z, 0.1, affine=True)


@pytest.mark.parametrize("n", [2, 3])
def test_transform_vector_is_the_homogeneous_product(xp, rng, n):
    full = np.eye(n + 1)
    full[:n] = rng.normal(size=(n, n + 1))
    vectors = rng.normal(size=(5, n))
    homogeneous = np.concatenate([vectors, np.ones((5, 1))], axis=1)
    expected_affine = (homogeneous @ full.T)[:, :n]
    expected_linear = vectors @ full[:n, :n].T
    v = xp.asarray(vectors)
    for matrix, expected in (
        (full, expected_affine), (full[:n], expected_affine), (full[:n, :n], expected_linear)
    ):
        got = g.transform_vector(xp.asarray(matrix), v)
        assert type(got) is xp.ndarray and got.shape == (5, n)
        # 1e-14: sums of n + 1 products of O(1) doubles.
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(to_np(g.transform_vector(None, v)), vectors)
    # One matrix per vector.
    matrices = rng.normal(size=(5, n, n))
    got = to_np(g.transform_vector(xp.asarray(matrices), v))
    np.testing.assert_allclose(got, np.einsum("bij,bj->bi", matrices, vectors), rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        g.transform_vector(xp.asarray(np.eye(n + 2)), v)


def test_precision_follows_the_argument(xp):
    assert g.rotate(0.1).dtype == np.float64 and type(g.rotate(0.1)) is np.ndarray
    assert g.rotate(np.float32(0.1)).dtype == np.float32
    assert g.rotate_y(xp.asarray(0.1, dtype=np.float32), affine=True).dtype == np.float32
    assert g.rotate(1).dtype == np.float64  # an integer angle is a double
    assert g.scale(xp.asarray([1, 2], dtype=np.float32)).dtype == np.float32
    assert g.translate(xp.asarray([1, 2, 3], dtype=np.float32)).dtype == np.float32
    assert g.translate([1, 2, 3]).dtype == np.float64
    axis = xp.asarray([0, 0, 1], dtype=np.float32)
    assert g.rotate(axis, xp.asarray(0.1, dtype=np.float32)).dtype == np.float32
    assert g.rotate(axis, xp.asarray(0.1)).dtype == np.float64
    assert g.affine(xp.eye(2, dtype=np.float32)).dtype == np.float32
    assert g.linear(xp.eye(4, dtype=np.float32)).dtype == np.float32
    got = g.rotate_z(xp.asarray([0.1, 0.2], dtype=np.float32))
    assert type(got) is xp.ndarray and got.shape == (2, 3, 3)
    # float32 sines and cosines of the float32 angle, not rounded doubles of the double angle.
    angle = np.float32(0.7)
    s, c = np.sin(angle), np.cos(angle)
    np.testing.assert_array_equal(g.rotate(angle), [[c, s], [-s, c]])


def test_batches_of_parameters_give_batches_of_matrices(xp, rng):
    angles = rng.uniform(-3, 3, (2, 3))
    got = to_np(g.rotate(xp.asarray(angles), affine=True))
    assert got.shape == (2, 3, 3, 3)
    for index in np.ndindex(2, 3):
        # The same backend gives the same bits; the CPU and GPU sines may differ by an ulp.
        one = g.rotate(xp.asarray(angles[index]), affine=True)
        np.testing.assert_array_equal(got[index], to_np(one))
        np.testing.assert_allclose(got[index], g.rotate(angles[index], affine=True), rtol=0, atol=1e-15)
    shifts = rng.normal(size=(4, 3))
    got = to_np(g.translate(xp.asarray(shifts)))
    assert got.shape == (4, 4, 4)
    for i in range(4):
        np.testing.assert_array_equal(got[i], g.translate(shifts[i]))
    scales = rng.normal(size=(4, 2))
    got = to_np(g.scale(xp.asarray(scales)))
    for i in range(4):
        np.testing.assert_array_equal(got[i], np.diag(scales[i]))
    # One axis, several angles.
    got = to_np(g.rotate(xp.asarray(Z), xp.asarray(angles[0])))
    assert got.shape == (3, 3, 3)
    for i in range(3):
        np.testing.assert_allclose(got[i], g.rotate_z(angles[0, i]), rtol=0, atol=1e-15)


def test_rotation_about_a_centre_and_its_inverse():
    # The example of noa's docs: rotate about the centre of a 64^3 volume.
    centre = np.array([32.0, 32.0, 32.0])
    angle = np.deg2rad(45.0)
    forward = g.translate(centre) @ g.affine(g.rotate_z(angle)) @ g.translate(-centre)
    np.testing.assert_allclose(g.transform_vector(forward, centre), centre, rtol=0, atol=1e-12)
    # A point one pixel along x from the centre goes 45 degrees towards y.
    moved = g.transform_vector(forward, centre + X)
    np.testing.assert_allclose(moved - centre, (Y + X) / np.sqrt(2), rtol=0, atol=1e-12)
    # Inverting: the inverses of the factors in the reverse order, i.e. the opposite angle.
    inverse = g.translate(centre) @ g.affine(g.rotate_z(-angle)) @ g.translate(-centre)
    np.testing.assert_allclose(inverse, np.linalg.inv(forward), rtol=0, atol=1e-12)
    # Scaling inverts by the reciprocal, translation by the opposite shift.
    np.testing.assert_allclose(g.scale([0.5, 4.0]) @ g.scale([2.0, 0.25]), np.eye(2), rtol=0, atol=0)
    np.testing.assert_array_equal(g.translate([3.0, -2.0]) @ g.translate([-3.0, 2.0]), np.eye(3))


def test_numpy_and_cupy_arguments_cannot_be_mixed(xp):
    if xp is np:
        pytest.skip("needs a CuPy array to mix with a NumPy one")
    with pytest.raises(TypeError):
        g.rotate(np.array([0.0, 0.0, 1.0]), xp.asarray(0.1))
    with pytest.raises(TypeError):
        g.transform_vector(np.eye(2), xp.asarray([1.0, 2.0]))
