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
    # from_matrix gets a component of size c to ~eps / c; the smallest of these 4000 is ~1e-4,
    # hence 1e-10. noa asks 1e-6.
    np.testing.assert_allclose(v1, v0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(v2[:, :3], v0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(v2[:, 3], 0.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(v3, v0, rtol=0, atol=1e-10)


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
    # The magnitudes are sqrt(1 +- diagonal) / 2: a component of size c is good to ~eps / c.
    # The smallest of these 800 components is ~1e-3, so 1e-9 leaves margin.
    error = abs(got - q).max()
    assert error < 1e-9, f"max |q - q_scipy| = {error:.3g}"
    np.testing.assert_allclose(to_np(nq.quaternion2matrix(xp.asarray(got))), m, rtol=0, atol=1e-10)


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
    # matrix2quaternion divides the rounding error by the size of the component, so it is tested
    # in single precision on rotations whose four components are all large.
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


def test_half_turn_signs_follow_noa(xp):
    """At exactly pi the signs come from differences that are zero: noa's formula, reproduced.

    A half turn about the axis a is 2 a a^T - 1, a symmetric matrix. About (x, y) = (1, 1)/sqrt(2)
    the quaternion comes back; about (1, -1)/sqrt(2) it comes back as the first one.
    """
    s = math.sqrt(0.5)
    same = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])[::-1, ::-1].copy()  # (x, y, z) -> (z, y, x)
    mixed = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])[::-1, ::-1].copy()
    q_same = nq.matrix2quaternion(xp.asarray(same))
    np.testing.assert_allclose(to_np(q_same), [0.0, s, s, 0.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(to_np(nq.quaternion2matrix(q_same)), same, rtol=0, atol=1e-15)
    q_mixed = nq.matrix2quaternion(xp.asarray(mixed))
    np.testing.assert_allclose(to_np(q_mixed), [0.0, s, s, 0.0], rtol=0, atol=1e-15)  # should be (0, -s, s, 0)
    assert abs(to_np(nq.quaternion2matrix(q_mixed)) - mixed).max() == pytest.approx(2.0, abs=1e-14)
    # A hair away from pi the signs are right again.
    near = Rotation.from_rotvec((math.pi - 1e-6) * np.array([s, -s, 0.0])).as_matrix()[::-1, ::-1].copy()
    q_near = to_np(nq.matrix2quaternion(xp.asarray(near)))
    np.testing.assert_allclose(q_near[:3], [0.0, -s, s], rtol=0, atol=1e-6)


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
