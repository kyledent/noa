# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Quaternion.hpp.
"""Quaternions for 3-D rotations, as arrays ``(.., 4)``.

**Component order: (z, y, x, w)**, noa's: the three imaginary parts in the ``(z, y, x)`` order
of noa's vectors, then the real part. SciPy's ``Rotation.from_quat`` takes ``(x, y, z, w)``, so
``q_scipy = q[..., [2, 1, 0, 3]]``.

Matrices are noa's ``(z, y, x)`` 3x3 rotation matrices (``noa_python.xform.geometry``,
``euler``): SciPy's ``(x, y, z)`` matrix with rows and columns reversed. With both reversals,

    quaternion2matrix(q) == Rotation.from_quat(q[..., [2, 1, 0, 3]]).as_matrix()[..., ::-1, ::-1]

The product is the Hamilton product, and ``quaternion2matrix(multiply(a, b))`` is
``quaternion2matrix(a) @ quaternion2matrix(b)``.

Every function takes a sequence, a NumPy array or a CuPy array and accepts leading batch axes.
float32 in gives float32 out; anything else gives float64.

Not in noa, so not here: slerp, quaternions from Euler angles or axis-angle (go through the
matrix).
"""
from __future__ import annotations

import numpy as np

from ..backend import array_namespace, is_cupy


def _namespace(*values):
    gpu = [v for v in values if is_cupy(v)]
    return array_namespace(gpu[0]) if gpu else np


def _real(xp, value):
    a = xp.asarray(value)
    return a if a.dtype == np.float32 else a.astype(np.float64)


def _quaternion(xp, q, name: str = "quaternion"):
    q = _real(xp, q)
    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError(f"{name} should have shape (.., 4), in (z, y, x, w) order, but got shape {tuple(q.shape)}")
    return q


def _pair(a, b):
    xp = _namespace(a, b)
    a, b = _real(xp, a), _real(xp, b)
    if a.dtype != b.dtype:
        a, b = a.astype(np.float64), b.astype(np.float64)
    return xp, a, b


def matrix2quaternion(matrix):
    """Quaternions ``(.., 4)``, ``(z, y, x, w)``, of 3x3 ``(z, y, x)`` rotation matrices ``(.., 3, 3)``.

    noa ``matrix2quaternion`` / ``Quaternion::from_matrix``. Only pure rotations: no scaling, no
    reflection. The result has ``w >= 0``.

    Shepperd's method, as in noa: with ``ww, xx, yy, zz = 1 +- the diagonal`` (four times the
    squared components), the largest component is ``sqrt(largest) / 2`` and the three others are
    sums or differences of off-diagonal elements divided by four times it. The first of
    ``ww, xx, yy, zz`` that is not smaller than the ones after it is taken (ties go to w, then
    x, then y). The quaternion is then negated if ``w < 0``. Rotations by pi, where ``w`` is
    zero, are handled: the signs of the imaginary parts come from the off-diagonal sums.

    Everything is computed in the precision of the matrix. The divisor is at least 1/2, so
    every component, whatever its size, is good to a few ulp of 1 for an exact rotation matrix
    (the matrix elements enter linearly, their errors are not amplified).
    """
    xp = _namespace(matrix)
    m = _real(xp, matrix)
    if m.shape[-2:] != (3, 3):
        raise ValueError(f"expected 3x3 matrices, but got shape {tuple(m.shape)}")
    t = m.dtype.type
    one, two, four = t(1), t(2), t(4)
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    m01, m10 = m[..., 0, 1], m[..., 1, 0]
    m02, m20 = m[..., 0, 2], m[..., 2, 0]
    m12, m21 = m[..., 1, 2], m[..., 2, 1]
    ww = one + m22 + m11 + m00
    xx = one + m22 - m11 - m00
    yy = one - m22 + m11 - m00
    zz = one - m22 - m11 + m00
    # noa's if / else if chain, as masks. Any NaN makes every comparison false: the last branch.
    is_w = (ww >= xx) & (ww >= yy) & (ww >= zz)
    is_x = ~is_w & (xx >= yy) & (xx >= zz)
    is_y = ~is_w & ~is_x & (yy >= zz)

    def select(if_w, if_x, if_y, if_z):
        return xp.where(is_w, if_w, xp.where(is_x, if_x, xp.where(is_y, if_y, if_z)))

    largest = xp.sqrt(select(ww, xx, yy, zz)) / two  # the component of the branch taken
    s = one / (four * largest)
    w = select(largest, (m01 - m10) * s, (m20 - m02) * s, (m12 - m21) * s)
    x = select((m01 - m10) * s, largest, (m21 + m12) * s, (m20 + m02) * s)
    y = select((m20 - m02) * s, (m21 + m12) * s, largest, (m10 + m01) * s)
    z = select((m12 - m21) * s, (m20 + m02) * s, (m10 + m01) * s, largest)
    q = xp.stack((z, y, x, w), axis=-1)
    # q and -q are the same rotation; keep w >= 0.
    return xp.where(q[..., 3:] < 0, -q, q)


def quaternion2matrix(quaternion):
    """3x3 ``(z, y, x)`` rotation matrices ``(.., 3, 3)`` of quaternions ``(.., 4)``, ``(z, y, x, w)``.

    noa ``quaternion2matrix`` / ``Quaternion::to_matrix``. The quaternions should be normalised;
    they are not checked.
    """
    xp = _namespace(quaternion)
    q = _quaternion(xp, quaternion)
    z, y, x, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    two = q.dtype.type(2)
    one = q.dtype.type(1)
    tx, ty, tz = two * x, two * y, two * z
    twx, twy, twz = tx * w, ty * w, tz * w
    txx, txy, txz = tx * x, ty * x, tz * x
    tyy, tyz, tzz = ty * y, tz * y, tz * z
    m = xp.empty(tuple(q.shape[:-1]) + (3, 3), dtype=q.dtype)
    m[..., 0, 0] = one - (txx + tyy)
    m[..., 0, 1] = tyz + twx
    m[..., 0, 2] = txz - twy
    m[..., 1, 0] = tyz - twx
    m[..., 1, 1] = one - (txx + tzz)
    m[..., 1, 2] = txy + twz
    m[..., 2, 0] = txz + twy
    m[..., 2, 1] = txy - twz
    m[..., 2, 2] = one - (tyy + tzz)
    return m


def multiply(lhs, rhs):
    """Hamilton product ``lhs * rhs`` of quaternions ``(.., 4)`` (noa ``operator*``); batches broadcast.

    The rotation of the product is ``rhs`` first, then ``lhs``.
    """
    xp, a, b = _pair(lhs, rhs)
    a, b = _quaternion(xp, a, "lhs"), _quaternion(xp, b, "rhs")
    az, ay, ax, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bz, by, bx, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return xp.stack(
        (
            aw * bz + az * bw + ax * by - ay * bx,
            aw * by + ay * bw + az * bx - ax * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        axis=-1,
    )


def conj(quaternion):
    """Conjugates ``(-z, -y, -x, w)`` (noa ``Quaternion::conj``): the inverse rotation of a unit quaternion."""
    xp = _namespace(quaternion)
    q = _quaternion(xp, quaternion)
    return xp.concatenate((-q[..., :3], q[..., 3:]), axis=-1)


def norm(quaternion):
    """Euclidean norm of the four coefficients, shape ``(..)`` (noa ``Quaternion::norm``)."""
    xp = _namespace(quaternion)
    q = _quaternion(xp, quaternion)
    return xp.sqrt((q * q).sum(axis=-1))


def normalize(quaternion):
    """The quaternions divided by their norm (noa ``Quaternion::normalize``)."""
    xp = _namespace(quaternion)
    q = _quaternion(xp, quaternion)
    return q / xp.sqrt((q * q).sum(axis=-1, keepdims=True))


def to_imag(quaternion):
    """The imaginary part ``(z, y, x)``, shape ``(.., 3)`` (noa ``Quaternion::to_imag``)."""
    xp = _namespace(quaternion)
    return _quaternion(xp, quaternion)[..., :3].copy()


def rotate(quaternion, zyx):
    """Rotate ``(z, y, x)`` vectors ``(.., 3)`` by unit quaternions ``(.., 4)`` (noa ``Quaternion::rotate``).

    The same as ``quaternion2matrix(q) @ v`` and as the vector part of ``q * (v, 0) * conj(q)``.
    The quaternions should be normalised; they are not checked. Batches broadcast.
    """
    xp, q, v = _pair(quaternion, zyx)
    q = _quaternion(xp, q)
    if v.ndim < 1 or v.shape[-1] != 3:
        raise ValueError(f"zyx should have shape (.., 3), but got shape {tuple(v.shape)}")
    z, y, x, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    v0, v1, v2 = v[..., 0], v[..., 1], v[..., 2]
    # Adapted (by noa) from https://github.com/moble/quaternion/blob/main/src/quaternion.h
    s0 = w * v2 + y * v0 - z * v1
    s1 = w * v1 + z * v2 - x * v0
    s2 = w * v0 + x * v1 - y * v2
    two = q.dtype.type(2)  # the quaternion is taken as normalised
    return xp.stack(
        (
            v0 + two * (x * s1 - y * s0),
            v1 + two * (z * s0 - x * s2),
            v2 + two * (y * s2 - z * s1),
        ),
        axis=-1,
    )
