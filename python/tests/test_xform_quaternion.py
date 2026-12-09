# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Quaternions against SciPy's Rotation, with the two reversals written out.

noa: coefficients (z, y, x, w), matrices in (z, y, x) order.
SciPy: coefficients (x, y, z, w), matrices in (x, y, z) order.
So ``q_noa = q_scipy[[2, 1, 0, 3]]`` and ``m_noa = m_scipy[::-1, ::-1]``.
"""
import math

import numpy as np
import pytest
from conftest import to_np
from scipy.spatial.transform import Rotation

from noa_python.xform import euler as ne
from noa_python.xform import geometry as ng
from noa_python.xform import quaternion as nq

ZYXW_FROM_XYZW = [2, 1, 0, 3]


def scipy_rotations(n, seed=20261209):
    """n random rotations as (noa quaternions with w >= 0, noa matrices, the SciPy object)."""
    rotations = Rotation.random(n, random_state=seed)
    q = rotations.as_quat()  # (x, y, z, w)
    q = q * np.where(q[:, 3:] < 0, -1.0, 1.0)
    return q[:, ZYXW_FROM_XYZW].copy(), rotations.as_matrix()[:, ::-1, ::-1].copy(), rotations


def test_component_order_is_zyxw(xp):
    """noa's "new" case: from_coefficients(1, 2, 3, 4) is z=1, y=2, x=3, w=4."""
    q = xp.asarray([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(to_np(nq.to_imag(q)), [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(to_np(nq.conj(q)), [-1.0, -2.0, -3.0, 4.0])
    assert float(nq.norm(q)) == pytest.approx(math.sqrt(30.0), abs=1e-15)
    unit = nq.normalize(q)
    assert type(unit) is xp.ndarray and float(nq.norm(unit)) == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(to_np(unit), np.array([1.0, 2.0, 3.0, 4.0]) / math.sqrt(30.0), rtol=0, atol=1e-15)
    # w is the real part: (0, 0, 0, 1) is the identity rotation and the unit of the product.
    identity = xp.asarray([0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(to_np(nq.quaternion2matrix(identity)), np.eye(3))
    np.testing.assert_array_equal(to_np(nq.multiply(identity, q)), to_np(q))
    np.testing.assert_array_equal(to_np(nq.multiply(q, identity)), to_np(q))
    # i j = k with (z, y, x, w) storage: x * y = z.
    i, j, k = xp.asarray([0.0, 0, 1, 0]), xp.asarray([0.0, 1, 0, 0]), xp.asarray([1.0, 0, 0, 0])
    np.testing.assert_array_equal(to_np(nq.multiply(i, j)), to_np(k))
    np.testing.assert_array_equal(to_np(nq.multiply(j, i)), -to_np(k))


def test_noa_rotate_case(xp):
    """noa's "rotate" case: a quarter turn about z takes x to y, by all three routes."""
    m = ng.rotate_z(xp.asarray(math.radians(90.0)))
    v = xp.asarray([0.0, 0.0, 1.0])  # (z, y, x): the x axis
    np.testing.assert_allclose(to_np(m @ v), [0.0, 1.0, 0.0], rtol=0, atol=1e-15)
    q = nq.matrix2quaternion(m)
    assert type(q) is xp.ndarray and q.shape == (4,) and q.dtype == np.float64
    # A quarter turn about z: (z, y, x, w) = (sin 45, 0, 0, cos 45).
    np.testing.assert_allclose(to_np(q), [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], rtol=0, atol=1e-15)
    pure = xp.asarray([0.0, 0.0, 1.0, 0.0])
    sandwich = nq.multiply(nq.multiply(q, pure), nq.conj(q))
    np.testing.assert_allclose(to_np(sandwich), [0.0, 1.0, 0.0, 0.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(to_np(nq.rotate(q, v)), [0.0, 1.0, 0.0], rtol=0, atol=1e-15)


def test_noa_rotations_case(xp, rng):
    """noa's "rotations" case: 1000 Euler rotations; matrix, rotate, q v q* and to_matrix agree."""
    angles = rng.uniform(-1.0, 1.0, (1000, 3))
    vectors = rng.uniform(-1.0, 1.0, (1000, 3))
    matrices = ne.euler2matrix(xp.asarray(angles))
    v = xp.asarray(vectors)
    q = nq.matrix2quaternion(matrices)
    assert q.shape == (1000, 4)
    v0 = to_np((matrices @ v[..., None])[..., 0])
    v1 = to_np(nq.rotate(q, v))
    pure = xp.concatenate((v, xp.zeros((1000, 1))), axis=-1)
    v2 = to_np(nq.multiply(nq.multiply(q, pure), nq.conj(q)))
    v3 = to_np((nq.quaternion2matrix(q) @ v[..., None])[..., 0])
    # Every component of the quaternion is good to a few ulp of 1, and the vectors are shorter
    # than 2: 1e-13 leaves margin. noa asks 1e-6.
    np.testing.assert_allclose(v1, v0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(v2[:, :3], v0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(v2[:, 3], 0.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(v3, v0, rtol=0, atol=1e-13)


def test_quaternion2matrix_is_scipy(xp):
    q, m, _ = scipy_rotations(200)
    got = nq.quaternion2matrix(xp.asarray(q))
    assert type(got) is xp.ndarray and got.shape == (200, 3, 3) and got.dtype == np.float64
    np.testing.assert_allclose(to_np(got), m, rtol=0, atol=1e-14)  # a few ulp of 1
    # -q is the same rotation.
    np.testing.assert_allclose(to_np(nq.quaternion2matrix(xp.asarray(-q))), m, rtol=0, atol=1e-14)
    # One quaternion, given as a list.
    np.testing.assert_allclose(nq.quaternion2matrix(list(q[0])), m[0], rtol=0, atol=1e-14)


def test_matrix2quaternion_is_scipy(xp):
    q, m, _ = scipy_rotations(200)
    got = nq.matrix2quaternion(xp.asarray(m))
    assert type(got) is xp.ndarray and got.shape == (200, 4) and got.dtype == np.float64
    got = to_np(got)
    assert (got[:, 3] >= 0).all()
    # Only the largest component is a square root of the diagonal; the others are off-diagonal
    # sums divided by it. Every component, whatever its size, is good to a few ulp of 1.
    error = abs(got - q).max()
    assert error < 1e-14, f"max |q - q_scipy| = {error:.3g}"
    np.testing.assert_allclose(to_np(nq.quaternion2matrix(xp.asarray(got))), m, rtol=0, atol=1e-14)


def test_controls_for_the_two_orders():
    """The SciPy comparison can fail: each wrong reading of the orders gives another matrix."""
    rotation = Rotation.from_euler("xyz", [0.4, 0.9, 1.4])
    q_xyzw = rotation.as_quat()
    m_xyz = rotation.as_matrix()
    q = q_xyzw[ZYXW_FROM_XYZW]
    ours = nq.quaternion2matrix(q)
    assert abs(ours - m_xyz[::-1, ::-1]).max() < 1e-14  # both reversals: equal
    assert abs(nq.quaternion2matrix(q_xyzw) - m_xyz[::-1, ::-1]).max() > 0.1  # coefficients not reordered
    assert abs(ours - m_xyz).max() > 0.1  # matrix not reversed
    # Neither reversal: SciPy reading (z, y, x, w) as (x, y, z, w) gives the transpose, i.e.
    # the inverse rotation, because swapping x and z changes the handedness.
    neither = Rotation.from_quat(q).as_matrix()
    assert abs(neither - ours.T).max() < 1e-14
    assert abs(neither - ours).max() > 0.1
    # w last, not first.
    assert abs(nq.quaternion2matrix(np.roll(q, 1)) - ours).max() > 0.1
    # And for the inverse function.
    assert abs(nq.matrix2quaternion(m_xyz[::-1, ::-1]) - q * np.sign(q[3])).max() < 1e-13
    assert abs(nq.matrix2quaternion(m_xyz) - q * np.sign(q[3])).max() > 0.1


def test_multiply_composes_like_matrices(xp):
    qa, ma, ra = scipy_rotations(100, seed=1)
    qb, mb, rb = scipy_rotations(100, seed=2)
    product = nq.multiply(xp.asarray(qa), xp.asarray(qb))
    assert type(product) is xp.ndarray and product.shape == (100, 4)
    np.testing.assert_allclose(to_np(nq.norm(product)), 1.0, rtol=0, atol=1e-14)
    got = to_np(nq.quaternion2matrix(product))
    np.testing.assert_allclose(got, ma @ mb, rtol=0, atol=1e-14)
    np.testing.assert_allclose(got, (ra * rb).as_matrix()[:, ::-1, ::-1], rtol=0, atol=1e-14)
    # Control: the product does not commute.
    other = to_np(nq.quaternion2matrix(nq.multiply(xp.asarray(qb), xp.asarray(qa))))
    assert abs(other - ma @ mb).max() > 0.1
    # conj is the inverse rotation.
    np.testing.assert_allclose(to_np(nq.quaternion2matrix(nq.conj(xp.asarray(qa)))), ma.transpose(0, 2, 1),
                               rtol=0, atol=1e-14)
    # Broadcasting: one quaternion against many.
    one = nq.multiply(xp.asarray(qa[0]), xp.asarray(qb))
    np.testing.assert_allclose(to_np(nq.quaternion2matrix(one)), ma[0] @ mb, rtol=0, atol=1e-14)


def test_rotate_is_scipy_apply(xp, rng):
    q, m, rotations = scipy_rotations(100)
    v_zyx = rng.normal(size=(100, 3))
    got = nq.rotate(xp.asarray(q), xp.asarray(v_zyx))
    assert type(got) is xp.ndarray and got.shape == (100, 3) and got.dtype == np.float64
    expected = rotations.apply(v_zyx[:, ::-1])[:, ::-1]  # SciPy rotates (x, y, z) vectors
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(to_np(got), np.einsum("nij,nj->ni", m, v_zyx), rtol=0, atol=1e-13)
    # Control: the vector read as (x, y, z) gives another answer.
    assert abs(to_np(got) - rotations.apply(v_zyx)).max() > 0.1
    # One quaternion, many vectors, and a batch of shape (4, 25).
    many = nq.rotate(xp.asarray(q[0]), xp.asarray(v_zyx))
    np.testing.assert_allclose(to_np(many), v_zyx @ m[0].T, rtol=0, atol=1e-13)
    shaped = nq.rotate(xp.asarray(q.reshape(4, 25, 4)), xp.asarray(v_zyx.reshape(4, 25, 3)))
    np.testing.assert_array_equal(to_np(shaped).reshape(100, 3), to_np(got))


def test_single_precision_is_preserved(xp, rng):
    q, m, _ = scipy_rotations(100)
    v = rng.normal(size=(100, 3))
    q32, v32 = xp.asarray(q.astype(np.float32)), xp.asarray(v.astype(np.float32))
    for got, expected in (
        (nq.quaternion2matrix(q32), m),
        (nq.multiply(q32, q32[::-1]), to_np(nq.multiply(xp.asarray(q), xp.asarray(q[::-1])))),
        (nq.rotate(q32, v32), np.einsum("nij,nj->ni", m, v)),
        (nq.conj(q32), to_np(nq.conj(xp.asarray(q)))),
        (nq.normalize(q32 * np.float32(3)), q),
        (nq.norm(q32), np.ones(100)),
        (nq.to_imag(q32), q[:, :3]),
    ):
        assert type(got) is xp.ndarray and got.dtype == np.float32
        # float32 products and sums of values of order 1 (the vectors reach ~3): a few 1e-7.
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=5e-6)
    # matrix2quaternion, here on rotations whose four components are all large (small components:
    # test_round_trip_random_and_near_identity, test_small_components_are_accurate_in_single_precision).
    q64 = rng.uniform(0.3, 0.7, (100, 4)) * rng.choice([-1.0, 1.0], (100, 4))
    q64[:, 3] = abs(q64[:, 3])
    q64 /= np.linalg.norm(q64, axis=1, keepdims=True)
    m64 = Rotation.from_quat(q64[:, ZYXW_FROM_XYZW]).as_matrix()[:, ::-1, ::-1].copy()
    got = nq.matrix2quaternion(xp.asarray(m64.astype(np.float32)))
    assert type(got) is xp.ndarray and got.dtype == np.float32
    np.testing.assert_allclose(to_np(got), q64, rtol=0, atol=5e-6)
    # Mixed precisions compute in double.
    assert nq.multiply(q32, xp.asarray(q)).dtype == np.float64
    assert nq.rotate(q32, xp.asarray(v)).dtype == np.float64


# ---------------------------------------------------------------------------------------------
# matrix2quaternion: Shepperd's method (noa Quaternion::from_matrix)
# ---------------------------------------------------------------------------------------------
# Half-turn axes, (z, y, x). The first six are those of noa's own test; the others have three
# non-zero components of mixed signs.
HALF_TURN_AXES_ZYX = [
    (0.0, -math.sqrt(0.5), math.sqrt(0.5)),
    (math.sqrt(0.5), math.sqrt(0.5), 0.0),
    (-math.sqrt(0.5), 0.0, math.sqrt(0.5)),
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0),
    (0.6, -0.8, 0.0),
    (1 / math.sqrt(14.0), -2 / math.sqrt(14.0), 3 / math.sqrt(14.0)),
    (-1 / math.sqrt(3.0), -1 / math.sqrt(3.0), 1 / math.sqrt(3.0)),
    (2 / 3, -1 / 3, -2 / 3),
    (-0.48, 0.6, 0.64),
]
MIXED_SIGN = [min(a) < 0 < max(a) for a in HALF_TURN_AXES_ZYX]


def half_turn_matrix(axis):
    """A rotation by pi about the unit vector a is 2 a a^T - 1 (in any order of the axes)."""
    a = np.asarray(axis, dtype=np.float64)
    return 2.0 * np.outer(a, a) - np.eye(3)


def diagonal_only_matrix2quaternion(m):
    """The formula noa had before its fix: magnitudes from the diagonal, signs by copysign. A control."""
    w = math.sqrt(max(0.0, 1 + m[2][2] + m[1][1] + m[0][0])) / 2
    z = math.copysign(math.sqrt(max(0.0, 1 - m[2][2] - m[1][1] + m[0][0])) / 2, m[1][2] - m[2][1])
    y = math.copysign(math.sqrt(max(0.0, 1 - m[2][2] + m[1][1] - m[0][0])) / 2, m[2][0] - m[0][2])
    x = math.copysign(math.sqrt(max(0.0, 1 + m[2][2] - m[1][1] - m[0][0])) / 2, m[0][1] - m[1][0])
    return np.array([z, y, x, w])


def up_to_sign(got, expected):
    """max |got -+ expected| per quaternion, the smaller of the two: q and -q are one rotation."""
    return np.minimum(abs(got - expected).max(axis=-1), abs(got + expected).max(axis=-1))


def scipy_matrix_of(q_zyxw):
    return Rotation.from_quat(np.asarray(q_zyxw, dtype=np.float64)[..., ZYXW_FROM_XYZW]).as_matrix()[..., ::-1, ::-1]


def test_noa_half_turn_case(xp):
    """noa's "from_matrix, rotations by pi" case: six half turns, the matrix made by to_matrix."""
    for axis in HALF_TURN_AXES_ZYX[:6]:
        expected = np.array([axis[0], axis[1], axis[2], 0.0])
        matrix = nq.quaternion2matrix(xp.asarray(expected))
        got = nq.matrix2quaternion(matrix)
        assert type(got) is xp.ndarray and got.shape == (4,) and got.dtype == np.float64
        same = abs(to_np(got) - expected).sum()
        opposite = abs(to_np(got) + expected).sum()
        assert min(same, opposite) < 1e-12, str(axis)  # noa's tolerance
        np.testing.assert_allclose(to_np(nq.quaternion2matrix(got)), to_np(matrix), rtol=0, atol=1e-12,
                                   err_msg=str(axis))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_half_turns_about_any_axis(xp, dtype):
    """Rotations by exactly pi, also about axes whose components have opposite signs.

    The matrices are 2 a a^T - 1, exactly symmetric, so w is exactly zero and the signs can only
    come from the off-diagonal sums.
    """
    axes = np.array(HALF_TURN_AXES_ZYX)
    matrices = np.stack([half_turn_matrix(a) for a in axes])
    got = nq.matrix2quaternion(xp.asarray(matrices.astype(dtype)))
    assert type(got) is xp.ndarray and got.shape == (len(axes), 4) and got.dtype == dtype
    got = to_np(got).astype(np.float64)
    assert (got[:, 3] >= 0).all()
    # float64: a few ulp of 1. float32: the matrix elements are rounded to 6e-8 and enter linearly.
    tolerance = 1e-14 if dtype == np.float64 else 1e-6
    expected = np.concatenate((axes, np.zeros((len(axes), 1))), axis=1)
    assert up_to_sign(got, expected).max() < tolerance
    assert abs(got[:, 3]).max() < tolerance
    # The rotation is the right one: our matrix, SciPy's matrix of our quaternion, SciPy's quaternion.
    rebuilt = to_np(nq.quaternion2matrix(xp.asarray(got.astype(dtype))))
    np.testing.assert_allclose(rebuilt, matrices, rtol=0, atol=4 * tolerance)
    np.testing.assert_allclose(scipy_matrix_of(got), matrices, rtol=0, atol=4 * tolerance)
    q_scipy = Rotation.from_matrix(matrices[:, ::-1, ::-1]).as_quat()[:, ZYXW_FROM_XYZW]
    assert up_to_sign(got, q_scipy).max() < tolerance
    # Control: the diagonal-only formula gives another rotation for every mixed-sign axis (its
    # imaginary parts are all >= 0), and the right one for the others.
    assert sum(MIXED_SIGN) >= 6
    for matrix, mixed in zip(matrices, MIXED_SIGN):
        old = diagonal_only_matrix2quaternion(matrix)
        error = abs(scipy_matrix_of(old) - matrix).max()
        # (1e-6, not 1e-14: where 2 a_i^2 - 1 rounds to an ulp, it returns sqrt(ulp) for a zero.)
        assert (error > 0.1) if mixed else (error < 1e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("delta", [0.0, 1e-12, 1e-9, 1e-7, 1e-6])
def test_rotations_next_to_pi(xp, rng, dtype, delta):
    """Rotations by pi - delta and pi + delta, delta <= 1e-6 rad, about 200 random axes.

    Expected quaternion in closed form, (axis sin(angle / 2), cos(angle / 2)); matrix from SciPy.
    """
    axes_xyz = rng.normal(size=(200, 3))
    axes_xyz /= np.linalg.norm(axes_xyz, axis=1, keepdims=True)
    for angle in (math.pi - delta, math.pi + delta):
        matrices = Rotation.from_rotvec(angle * axes_xyz).as_matrix()[:, ::-1, ::-1].copy()
        expected = np.concatenate((axes_xyz[:, ::-1] * math.sin(angle / 2), np.full((200, 1), math.cos(angle / 2))),
                                  axis=1)
        got = nq.matrix2quaternion(xp.asarray(matrices.astype(dtype)))
        assert type(got) is xp.ndarray and got.dtype == dtype
        rebuilt = to_np(nq.quaternion2matrix(got))
        got = to_np(got).astype(np.float64)
        assert (got[:, 3] >= 0).all()
        if dtype == np.float64:
            # A few ulp of 1 in the matrix and in the quaternion; 1e-14 leaves margin.
            assert up_to_sign(got, expected).max() < 1e-14
            np.testing.assert_allclose(rebuilt, matrices, rtol=0, atol=1e-14)
            if delta >= 1e-9 and angle < math.pi:
                # w = sin(delta / 2) is far above the rounding error: the sign is determined.
                assert abs(got - expected).max() < 1e-14
            if delta >= 1e-9 and angle > math.pi:
                # w < 0 in the closed form: the result is its opposite, with w > 0.
                assert abs(got + expected).max() < 1e-14 and (got[:, 3] > 0).all()
        else:
            # The float32 matrix is the rotation rounded to 6e-8 per element; these errors enter the
            # quaternion linearly (times <= 1/2, two per component) and the rebuilt matrix twice more.
            # Here w (<= 5e-7) is of the size of that error, so only the rotation is compared.
            assert up_to_sign(got, expected).max() < 1e-6
            np.testing.assert_allclose(rebuilt, matrices, rtol=0, atol=2e-6)
        np.testing.assert_allclose(scipy_matrix_of(got), matrices, rtol=0,
                                   atol=1e-14 if dtype == np.float64 else 2e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_round_trip_random_and_near_identity(xp, rng, dtype):
    """matrix -> quaternion -> matrix, and the quaternion against the one the matrix was made of."""
    q_random, m_random, _ = scipy_rotations(2000)
    # Near the identity: rotation vectors of length 1e-3 to 1e-9 rad, and the identity itself.
    lengths = 10.0 ** rng.uniform(-9, -3, (500, 1))
    directions = rng.normal(size=(500, 3))
    rotvecs = np.concatenate((lengths * directions / np.linalg.norm(directions, axis=1, keepdims=True),
                              np.zeros((1, 3))))
    near = Rotation.from_rotvec(rotvecs)
    q_near = near.as_quat()[:, ZYXW_FROM_XYZW]
    q_near = q_near * np.where(q_near[:, 3:] < 0, -1.0, 1.0)
    m_near = near.as_matrix()[:, ::-1, ::-1].copy()
    # float64: a few ulp of 1. float32: the matrix is rounded to 6e-8 per element, see above.
    q_tolerance, m_tolerance = (1e-14, 1e-14) if dtype == np.float64 else (1e-6, 2e-6)
    for q, m in ((q_random, m_random), (q_near, m_near)):
        got = nq.matrix2quaternion(xp.asarray(m.astype(dtype)))
        assert type(got) is xp.ndarray and got.shape == q.shape and got.dtype == dtype
        rebuilt = to_np(nq.quaternion2matrix(got))
        got = to_np(got).astype(np.float64)
        assert (got[:, 3] >= 0).all()
        assert abs(np.linalg.norm(got, axis=1) - 1).max() < q_tolerance
        error = abs(got - q).max()
        assert error < q_tolerance, f"max |q - q_scipy| = {error:.3g}"
        np.testing.assert_allclose(rebuilt, m, rtol=0, atol=m_tolerance)
    # The identity gives exactly (0, 0, 0, 1).
    np.testing.assert_array_equal(to_np(nq.matrix2quaternion(xp.asarray(np.eye(3, dtype=dtype)))), [0, 0, 0, 1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_every_branch_and_sign(xp, dtype):
    """Each of w, x, y, z as the largest component, with every combination of signs of the others."""
    cases = []
    for largest in range(4):  # index in (z, y, x, w)
        for signs in np.ndindex(2, 2, 2, 2):
            q = np.full(4, 0.25)
            q[largest] = 0.9
            q *= 1.0 - 2.0 * np.array(signs)
            if q[3] < 0:
                continue  # the same rotations as the cases with w > 0
            cases.append(q / np.linalg.norm(q))
    cases.append(np.full(4, 0.5))  # a four-way tie
    q = np.array(cases)
    assert q.shape == (33, 4)
    m = scipy_matrix_of(q).copy()
    got = nq.matrix2quaternion(xp.asarray(m.astype(dtype)))
    assert got.dtype == dtype
    np.testing.assert_allclose(to_np(got), q, rtol=0, atol=1e-14 if dtype == np.float64 else 1e-6)
    # One matrix at a time (no batch axis) gives the same values.
    for i in (0, 9, 17, 25, 32):
        one = nq.matrix2quaternion(xp.asarray(m[i].astype(dtype)))
        assert one.shape == (4,) and one.dtype == dtype
        np.testing.assert_array_equal(to_np(one), to_np(got)[i])


def test_small_components_are_accurate_in_single_precision(xp):
    """The accuracy no longer depends on the size of the component.

    A rotation by 1e-3 rad about z, in float32: z = sin(5e-4). Taken from the diagonal, z is
    sqrt(2 - 2 cos(1e-3)) / 2, and 1 - cos(1e-3) = 5e-7 is only 8.4 float32 ulp of 1: z comes out
    2 % off. Taken from the off-diagonal elements (+-sin(1e-3)) it is good to float32 rounding.
    """
    angle = 1e-3
    c, s = np.float32(math.cos(angle)), np.float32(math.sin(angle))
    # (z, y, x) matrix of a rotation about z, which takes x towards y.
    matrix = np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=np.float32)
    np.testing.assert_allclose(matrix, scipy_matrix_of([math.sin(angle / 2), 0, 0, math.cos(angle / 2)]), rtol=0,
                               atol=1e-7)  # the matrix is the one meant
    got = nq.matrix2quaternion(xp.asarray(matrix))
    assert got.dtype == np.float32
    got = to_np(got).astype(np.float64)
    z = math.sin(angle / 2)
    assert abs(got[0] - z) < 1e-9  # relative 2e-6 of 5e-4: a few float32 ulp
    np.testing.assert_allclose(got, [z, 0.0, 0.0, math.cos(angle / 2)], rtol=0, atol=1e-7)
    # Control: the diagonal-only formula, in float32, is off by 1e-5 on the same matrix.
    one = np.float32(1)
    old_z = float(np.sqrt(max(np.float32(0), one - matrix[2, 2] - matrix[1, 1] + matrix[0, 0])) / np.float32(2))
    assert abs(old_z - z) > 5e-6


def test_shapes_and_errors(xp):
    q, m, _ = scipy_rotations(6)
    batched = nq.quaternion2matrix(xp.asarray(q.reshape(2, 3, 4)))
    assert batched.shape == (2, 3, 3, 3)
    assert nq.matrix2quaternion(batched).shape == (2, 3, 4)
    np.testing.assert_array_equal(to_np(batched).reshape(6, 3, 3), to_np(nq.quaternion2matrix(xp.asarray(q))))
    with pytest.raises(ValueError):
        nq.quaternion2matrix(xp.zeros((5, 3)))
    with pytest.raises(ValueError):
        nq.matrix2quaternion(xp.zeros((4, 4)))
    with pytest.raises(ValueError):
        nq.rotate(xp.asarray(q), xp.zeros((6, 2)))
    with pytest.raises(ValueError):
        nq.multiply(xp.asarray(q), xp.zeros((6, 3)))
