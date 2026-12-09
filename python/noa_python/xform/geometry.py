# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Transform.hpp.
"""Scaling, rotation, translation and affine matrices, in noa's conventions.

Conventions (``docs/041_geometric_transformations.md`` of noa):

- Vectors and matrices are *rightmost*: a 2-D vector is ``(y, x)``, a 3-D vector ``(z, y, x)``,
  and the rows and columns of a matrix are in the same order. A matrix pre-multiplies a column
  vector: ``v' = M @ v``.
- Transformations are active and the coordinate system is right-handed. A positive angle turns
  ``x`` towards ``y`` (about ``z``), ``y`` towards ``z`` (about ``x``) and ``z`` towards ``x``
  (about ``y``): counter-clockwise when looking at the origin from the positive side of the
  axis. In (x, y, z) order these are the usual right-handed rotation matrices; the matrices
  here are those with rows and columns reversed.
- Angles are in radians; shifts are in elements (pixels).
- ``transform_2d``/``transform_3d`` (``noa_python.xform.transform``) take the *inverse*
  matrix, the one that maps output coordinates to input coordinates.

Every function takes scalars, sequences, NumPy arrays or CuPy arrays, and accepts leading batch
axes: an array of ``B..`` angles gives ``B..`` matrices. A CuPy argument gives a CuPy result,
anything else a NumPy one. float32 arguments give float32 matrices; everything else gives
float64 (noa's matrices take the type of the argument in the same way).
"""
from __future__ import annotations

import numpy as np

from ..backend import array_namespace, is_cupy


def _namespace(*values):
    """NumPy, or CuPy if any argument is a CuPy array (then no argument may be a NumPy array)."""
    gpu = [v for v in values if is_cupy(v)]
    if not gpu:
        return np
    if any(isinstance(v, np.ndarray) and v.ndim > 0 for v in values):
        raise TypeError("NumPy and CuPy arrays cannot be mixed in one call")
    return array_namespace(gpu[0])


def _real(xp, value):
    """As an array of float32 (if it is float32 already) or float64."""
    a = xp.asarray(value)
    return a if a.dtype == np.float32 else a.astype(np.float64)


def _common(*arrays):
    """float32 if every array is float32, float64 otherwise."""
    return np.dtype(np.float32) if all(a.dtype == np.float32 for a in arrays) else np.dtype(np.float64)


def _eye(xp, batch, n, dtype):
    m = xp.zeros(tuple(batch) + (n, n), dtype=dtype)
    for i in range(n):
        m[..., i, i] = 1
    return m


def _plane_rotation(angle, i: int, j: int, n: int, affine: bool):
    """Identity, except ``m[i, i] = m[j, j] = cos``, ``m[i, j] = sin`` and ``m[j, i] = -sin``."""
    xp = _namespace(angle)
    a = _real(xp, angle)
    s, c = xp.sin(a), xp.cos(a)
    m = _eye(xp, a.shape, n + bool(affine), a.dtype)
    m[..., i, i] = c
    m[..., i, j] = s
    m[..., j, i] = -s
    m[..., j, j] = c
    return m


def scale(s, *, affine: bool = False):
    """Scaling matrix from the ``(y, x)`` or ``(z, y, x)`` scaling factors ``s`` of shape ``(.., N)``.

    Returns ``(.., N, N)``, or ``(.., N + 1, N + 1)`` with ``affine=True``.
    """
    xp = _namespace(s)
    s = _real(xp, s)
    n = _vector_size(s, "s")
    m = _eye(xp, s.shape[:-1], n + bool(affine), s.dtype)
    for i in range(n):
        m[..., i, i] = s[..., i]
    return m


def rotate(*args, affine: bool = False):
    """Rotation matrix. Two forms, as noa's two overloads:

    ``rotate(angle, affine=False)``
        The 2-D ``(y, x)`` matrix of an in-plane rotation by ``angle`` radians,
        ``[[cos, sin], [-sin, cos]]``: a positive angle turns ``x`` towards ``y``.
        ``(.., 2, 2)``, or ``(.., 3, 3)`` with ``affine=True``.

    ``rotate(axis, angle)``
        The 3-D ``(z, y, x)`` matrix of a rotation by ``angle`` radians about ``axis``, a
        *normalised* ``(z, y, x)`` vector of shape ``(.., 3)`` (not checked, as in a release build
        of noa). ``(.., 3, 3)``; this form has no affine variant, use ``affine(rotate(axis, angle))``.
    """
    if len(args) == 1:
        return _plane_rotation(args[0], 0, 1, 2, affine)
    if len(args) != 2:
        raise TypeError("rotate takes (angle) for a 2-D rotation or (axis, angle) for a 3-D one")
    if affine:
        raise ValueError("rotate(axis, angle) returns a 3x3 matrix; use affine(rotate(axis, angle))")
    axis, angle = args
    xp = _namespace(axis, angle)
    axis, angle = _real(xp, axis), _real(xp, angle)
    if axis.ndim < 1 or axis.shape[-1] != 3:
        raise ValueError(f"axis should be a (z, y, x) vector of shape (.., 3), but got shape {axis.shape}")
    dtype = _common(axis, angle)
    axis, angle = axis.astype(dtype, copy=False), angle.astype(dtype, copy=False)
    # see https://www.euclideanspace.com/maths/geometry/rotations/conversions/angleToMatrix/index.htm
    s, c = xp.sin(angle), xp.cos(angle)
    t = 1 - c
    a0, a1, a2 = axis[..., 0], axis[..., 1], axis[..., 2]
    batch = np.broadcast_shapes(axis.shape[:-1], angle.shape)
    m = xp.empty(batch + (3, 3), dtype=dtype)
    m[..., 0, 0] = a0 * a0 * t + c
    m[..., 0, 1] = a1 * a0 * t + a2 * s
    m[..., 0, 2] = a2 * a0 * t - a1 * s
    m[..., 1, 0] = a1 * a0 * t - a2 * s
    m[..., 1, 1] = a1 * a1 * t + c
    m[..., 1, 2] = a2 * a1 * t + a0 * s
    m[..., 2, 0] = a2 * a0 * t + a1 * s
    m[..., 2, 1] = a2 * a1 * t - a0 * s
    m[..., 2, 2] = a2 * a2 * t + c
    return m


def rotate_z(angle, *, affine: bool = False):
    """3-D ``(z, y, x)`` rotation by ``angle`` radians about the outermost axis, z.

    ``[[1, 0, 0], [0, cos, sin], [0, -sin, cos]]``: a positive angle turns ``x`` towards ``y``.
    """
    return _plane_rotation(angle, 1, 2, 3, affine)


def rotate_y(angle, *, affine: bool = False):
    """3-D ``(z, y, x)`` rotation by ``angle`` radians about the second axis, y.

    ``[[cos, 0, -sin], [0, 1, 0], [sin, 0, cos]]``: a positive angle turns ``z`` towards ``x``.
    """
    return _plane_rotation(angle, 2, 0, 3, affine)


def rotate_x(angle, *, affine: bool = False):
    """3-D ``(z, y, x)`` rotation by ``angle`` radians about the innermost axis, x.

    ``[[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]]``: a positive angle turns ``y`` towards ``z``.
    """
    return _plane_rotation(angle, 0, 1, 3, affine)


def translate(shift):
    """Affine translation matrix from the ``(y, x)`` or ``(z, y, x)`` ``shift``, in elements.

    ``shift`` has shape ``(.., N)``; returns ``(.., N + 1, N + 1)``.
    """
    xp = _namespace(shift)
    shift = _real(xp, shift)
    n = _vector_size(shift, "shift")
    m = _eye(xp, shift.shape[:-1], n + 1, shift.dtype)
    m[..., :n, n] = shift
    return m


def affine(matrix, translate=None):
    """Affine ``(.., N + 1, N + 1)`` matrix from a linear or a truncated affine matrix.

    ``matrix`` is linear, ``(.., N, N)``, with an optional translation ``translate`` of shape
    ``(.., N)`` (zero by default), or truncated affine, ``(.., N, N + 1)``. N is 2 or 3.
    """
    xp = _namespace(matrix, translate)
    matrix = _real(xp, matrix)
    rows, cols = _matrix_shape(matrix)
    if rows not in (2, 3) or cols not in (rows, rows + 1):
        raise ValueError(f"expected a 2x2, 3x3, 2x3 or 3x4 matrix, but got {rows}x{cols}")
    if cols == rows + 1:
        if translate is not None:
            raise ValueError("a truncated affine matrix already has a translation")
        m = _eye(xp, matrix.shape[:-2], rows + 1, matrix.dtype)
        m[..., :rows, :] = matrix
        return m
    if translate is None:
        m = _eye(xp, matrix.shape[:-2], rows + 1, matrix.dtype)
        m[..., :rows, :rows] = matrix
        return m
    translate = _real(xp, translate)
    if translate.ndim < 1 or translate.shape[-1] != rows:
        raise ValueError(f"translate should have shape (.., {rows}), but got {translate.shape}")
    batch = np.broadcast_shapes(matrix.shape[:-2], translate.shape[:-1])
    m = _eye(xp, batch, rows + 1, _common(matrix, translate))
    m[..., :rows, :rows] = matrix
    m[..., :rows, rows] = translate
    return m


def linear(matrix):
    """The linear ``(.., N, N)`` part of an affine ``(.., N + 1, N + 1)`` or truncated
    ``(.., N, N + 1)`` matrix. N is 2 or 3."""
    xp = _namespace(matrix)
    matrix = _real(xp, matrix)
    rows, cols = _matrix_shape(matrix)
    if (rows, cols) not in ((3, 3), (2, 3), (4, 4), (3, 4)):
        raise ValueError(f"expected a 3x3, 2x3, 4x4 or 3x4 matrix, but got {rows}x{cols}")
    n = cols - 1
    return matrix[..., :n, :n].copy()


def transform_vector(xform, vector):
    """Transform the ``(y, x)`` or ``(z, y, x)`` vector(s) ``vector`` of shape ``(.., N)``.

    ``xform`` is a linear ``(.., N, N)``, truncated affine ``(.., N, N + 1)`` or affine
    ``(.., N + 1, N + 1)`` matrix (the last row of an affine matrix is not read), or ``None``
    for the identity. The non-homogeneous vector is passed and returned. noa's quaternion form
    is not ported.
    """
    xp = _namespace(xform, vector)
    vector = _real(xp, vector)
    n = _vector_size(vector, "vector")
    if xform is None:
        return vector.copy()
    xform = _real(xp, xform)
    rows, cols = _matrix_shape(xform)
    if (rows, cols) not in ((n, n), (n, n + 1), (n + 1, n + 1)):
        raise ValueError(
            f"a {n}-D vector needs a {n}x{n}, {n}x{n + 1} or {n + 1}x{n + 1} matrix, but got {rows}x{cols}"
        )
    dtype = _common(xform, vector)
    xform, vector = xform.astype(dtype, copy=False), vector.astype(dtype, copy=False)
    batch = np.broadcast_shapes(xform.shape[:-2], vector.shape[:-1])
    out = xp.empty(batch + (n,), dtype=dtype)
    for r in range(n):
        # noa's dot product is a left fold over the columns, the homogeneous 1 last.
        acc = xform[..., r, 0] * vector[..., 0]
        for c in range(1, n):
            acc = acc + xform[..., r, c] * vector[..., c]
        if cols == n + 1:
            acc = acc + xform[..., r, n]
        out[..., r] = acc
    return out


def _vector_size(v, name: str) -> int:
    if v.ndim < 1 or v.shape[-1] not in (2, 3):
        raise ValueError(f"{name} should be a vector of shape (.., 2) or (.., 3), but got shape {v.shape}")
    return int(v.shape[-1])


def _matrix_shape(m) -> tuple[int, int]:
    if m.ndim < 2:
        raise ValueError(f"expected a matrix of shape (.., rows, columns), but got shape {m.shape}")
    return int(m.shape[-2]), int(m.shape[-1])
