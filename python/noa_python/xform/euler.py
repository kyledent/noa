# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Euler.hpp and Euler.cpp.
"""Euler angles to and from 3x3 rotation matrices.

The matrices are noa's: ``(z, y, x)`` order, as built by ``geometry.rotate_z/y/x``. ``axes``
names the three rotation axes in the order of the angles, e.g. ``"zyz"``. With ``intrinsic``
(the default) the matrix is ``R(axes[0]) @ R(axes[1]) @ R(axes[2])``, otherwise the product is
taken in the reverse order. ``right_handed=False`` negates the angles.

Equivalently, with SciPy and the rows and columns of its ``(x, y, z)`` matrix reversed:
``Rotation.from_euler(axes.upper() if intrinsic else axes.lower(), angles)``.
"""
from __future__ import annotations

import numpy as np

from ..backend import array_namespace
from . import geometry

_VALID_AXES = ("ZYZ", "ZXZ", "ZYX", "ZXY", "XYZ", "XYX", "XZX", "XZY", "YXY", "YXZ", "YZX", "YZY")
_ROTATE = {"X": geometry.rotate_x, "Y": geometry.rotate_y, "Z": geometry.rotate_z}

# matrix2euler, one row per decomposition, transcribed from Euler.cpp (rotm2xyx, ...). Each
# entry names a matrix element "rc", with a leading "-" for its negative:
#   middle angle = function(element); gimbal lock if |element| < 1e-4;
#   first angle when locked = atan2(a, b); first angle = atan2(a, b); third angle = atan2(a, b).
_DECOMPOSITIONS = {
    "XYX": ("acos", "22", "20", ("-10", "11"), ("21", "20"), ("12", "-02")),
    "YZY": ("acos", "11", "12", ("-02", "00"), ("10", "12"), ("01", "-21")),
    "ZXZ": ("acos", "00", "20", ("-21", "22"), ("02", "01"), ("20", "-10")),
    "XZX": ("acos", "22", "20", ("01", "00"), ("20", "-21"), ("02", "12")),
    "YXY": ("acos", "11", "21", ("20", "22"), ("12", "-10"), ("21", "01")),
    "ZYZ": ("acos", "00", "20", ("12", "11"), ("01", "-02"), ("10", "20")),
    "XYZ": ("-asin", "02", "22", ("-10", "11"), ("01", "00"), ("12", "22")),
    "YZX": ("-asin", "21", "22", ("-02", "00"), ("20", "22"), ("01", "11")),
    "ZXY": ("-asin", "10", "12", ("-21", "22"), ("12", "11"), ("20", "00")),
    "XZY": ("asin", "12", "22", ("01", "00"), ("-10", "11"), ("-02", "22")),
    "YXZ": ("asin", "01", "11", ("20", "22"), ("-02", "00"), ("-21", "11")),
    "ZYX": ("asin", "20", "11", ("12", "11"), ("-21", "22"), ("-10", "00")),
}


def _checked_axes(axes: str) -> str:
    name = str(axes).strip().upper()
    if name not in _VALID_AXES:
        raise ValueError(f'axes "{axes}" are not valid; expected one of {", ".join(a.lower() for a in _VALID_AXES)}')
    return name


def euler2matrix(angles, *, axes: str = "zyx", intrinsic: bool = True, right_handed: bool = True):
    """3x3 rotation matrices from Euler angles (noa ``euler2matrix``).

    ``angles`` is ``(.., 3)``, in radians: a sequence, or a NumPy or CuPy array. float32 in gives
    float32 out; anything else gives float64. Returns ``(.., 3, 3)``.
    """
    name = _checked_axes(axes)
    xp = array_namespace(angles) if hasattr(angles, "dtype") and hasattr(angles, "shape") else np
    angles = xp.asarray(angles)
    if angles.dtype != np.float32:
        angles = angles.astype(np.float64)
    if angles.shape[-1:] != (3,):
        raise ValueError(f"angles should have three values on the last axis, but got shape {tuple(angles.shape)}")
    if not right_handed:
        angles = -angles
    r1, r2, r3 = (_ROTATE[axis](angles[..., i]) for i, axis in enumerate(name))
    return r1 @ r2 @ r3 if intrinsic else r3 @ r2 @ r1


def matrix2euler(rotation, *, axes: str = "zyx", intrinsic: bool = True, right_handed: bool = True):
    """Euler angles, in radians, of rotation matrices (noa ``matrix2euler``).

    ``rotation`` is ``(.., 3, 3)`` in ``(z, y, x)`` order; returns ``(.., 3)`` of the same
    precision. Within 1e-4 of gimbal lock the third angle is set to 0, as in noa.
    """
    name = _checked_axes(axes)
    if intrinsic:
        name = name[::-1]
    xp = array_namespace(rotation) if hasattr(rotation, "dtype") and hasattr(rotation, "shape") else np
    m = xp.asarray(rotation)
    if m.dtype != np.float32:
        m = m.astype(np.float64)
    if m.shape[-2:] != (3, 3):
        raise ValueError(f"expected 3x3 matrices, but got shape {tuple(m.shape)}")
    t = m.dtype.type

    def element(spec: str):
        sign = -1 if spec.startswith("-") else 1
        r, c = int(spec[-2]), int(spec[-1])
        return sign * m[..., r, c]

    function, middle, lock, locked_first, first, third = _DECOMPOSITIONS[name]
    e1 = xp.arccos(element(middle)) if function == "acos" else xp.arcsin(element(middle))
    if function == "-asin":
        e1 = -e1
    locked = xp.abs(element(lock)) < t(1e-4)
    e0 = xp.where(locked, xp.arctan2(element(locked_first[0]), element(locked_first[1])),
                  xp.arctan2(element(first[0]), element(first[1])))
    e2 = xp.where(locked, xp.zeros_like(e1), xp.arctan2(element(third[0]), element(third[1])))
    euler = xp.stack((e2, e1, e0) if intrinsic else (e0, e1, e2), axis=-1)
    return euler if right_handed else -euler
