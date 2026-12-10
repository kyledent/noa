# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/Draw.hpp and src/noa/xform/core/Draw.hpp.
"""Drawing geometric shapes into arrays: spheres (circles), ellipses, rectangles and cylinders.

A shape is described by :class:`Sphere`, :class:`Ellipse`, :class:`Rectangle` or
:class:`Cylinder`; ``shape.get(dtype)`` gives its drawing operator (``get_binary`` the one
without a smooth edge), and :func:`draw_2d`/:func:`draw_3d` evaluate the operator at every index
of an array, optionally through an inverse transform, and optionally combine the drawing with an
input array (multiplication by default).

Conventions, read from the C++:

- Centres, radii and coordinates are in ``(y, x)`` or ``(z, y, x)`` order, in elements. The
  element at index ``i`` is at coordinate ``i``; nothing is implied about the centre, which is
  whatever ``center`` says (``n // 2`` is the usual choice).
- A drawing is ``cvalue`` inside the shape and 0 outside; ``invert`` swaps the two.
- The edge of the shape belongs to it: a point at exactly ``radius`` is inside.
- **Smooth edge.** ``smoothness`` is the width, in elements, of a raised-cosine taper that starts
  *at the edge of the shape and extends outwards*: at a distance ``d`` from the edge,
  ``0 < d <= smoothness``, the value is ``cvalue * (1 + cos(pi * d / smoothness)) / 2``. The
  shape is not shrunk: ``radius`` is where the taper begins, ``radius + smoothness`` where it
  reaches 0. ``d`` is measured
  - for a sphere, from the centre: ``d = |r| - radius``;
  - for an ellipse, *along the ray from the centre*, not along the normal of the surface:
    ``d = |r| - e``, with ``e`` the distance from the centre to the surface in that direction;
  - for a rectangle, per axis: ``d_j = |r_j| - radius_j``, and the tapers of the axes that are
    beyond their radius are multiplied (corners are products of two or three tapers);
  - for a cylinder, radially (``d = |(y, x)| - radius``) and along z (``d = |z| - length``),
    the two multiplied.
- The ``length`` of a cylinder is its *half*-length: it spans ``center_z - length`` to
  ``center_z + length``. Its axis is z.
- An ellipse radius is clamped below at 1e-6.
- The drawing is computed in the precision of the operator (float64 by default, as noa's
  ``get()``) and then cast to the output.

Transforms. ``inverse_transforms`` maps the coordinates of the output to those of the shape:

- a linear matrix, 2x2 or 3x3, or a quaternion, is applied about the centre of the shape:
  ``shape(M @ (coordinates - center))``;
- an affine matrix, 2x3 or 3x3 in 2-D, 3x4 or 4x4 in 3-D, is applied to the coordinates
  themselves: ``shape(M @ (coordinates, 1) - center)``.

To draw a shape rotated by ``R``, pass the inverse (for a rotation, the transpose).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Sequence

import numpy as np

from ..backend import array_namespace, is_cupy, real_dtype
from . import quaternion as _quaternion

#: Number of elements drawn at once.
_BLOCK_POINTS = 1 << 19


def _float_dtype(dtype) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"a drawing operator is float32 or float64, but got {dtype}")
    return dtype


def _dot(c):
    acc = c[0] * c[0]
    for j in range(1, len(c)):
        acc = acc + c[j] * c[j]
    return acc


def _nonzero(value):
    """The smoothness to divide by. With a smoothness of 0 no finite point is in the taper, and
    this keeps the unused branch free of divisions by zero."""
    return value if value != 0 else type(value)(1)


class _Drawable:
    """Common part of the drawing operators (noa's ``drawable`` concept)."""

    #: Number of coordinates: 2 or 3.
    rank: int
    #: Whether the operator has a smooth edge (``get()``) or not (``get_binary()``).
    is_smooth: bool

    def _init(self, center, dtype, ranks=(2, 3)):
        self.dtype = _float_dtype(dtype)
        self._t = self.dtype.type
        center = [self._t(float(v)) for v in center]
        if len(center) not in ranks:
            raise ValueError(f"center should have {' or '.join(str(r) for r in ranks)} values, but got {len(center)}")
        self.rank = len(center)
        self._center = center

    def _vector(self, values, name: str):
        values = [self._t(float(v)) for v in values]
        if len(values) != self.rank:
            raise ValueError(f"{name} should have {self.rank} values, but got {len(values)}")
        return values

    @property
    def center(self) -> np.ndarray:
        """Centre of the object, ``(N,)`` in the precision of the operator."""
        return np.asarray(self._center, dtype=self.dtype)

    def _values(self, xp):
        """The values inside and outside the object, as 0-d arrays."""
        inside = xp.asarray(self._t(not self._is_inverted) * self._cvalue)
        outside = xp.asarray(self._t(self._is_inverted) * self._cvalue)
        return inside, outside

    def _centered(self, xp, c):  # pragma: no cover - implemented by the operators
        raise NotImplementedError

    def _draw(self, xp, components, xform, is_quaternion: bool):
        """Draw at the coordinates given as one broadcastable array per axis (noa ``draw_at``)."""
        n = self.rank
        center = self._center
        if xform is None:
            centered = [components[j] - center[j] for j in range(n)]
        elif is_quaternion:
            shape = np.broadcast_shapes(*[tuple(c.shape) for c in components])
            vector = xp.stack([xp.broadcast_to(components[j] - center[j], shape) for j in range(n)], axis=-1)
            rotated = _quaternion.rotate(xform, vector)
            centered = [rotated[..., j] for j in range(n)]
        elif int(xform.shape[-1]) == n:  # linear: about the centre of the object
            shifted = [components[j] - center[j] for j in range(n)]
            centered = []
            for r in range(n):
                acc = xform[r, 0] * shifted[0]
                for k in range(1, n):
                    acc = acc + xform[r, k] * shifted[k]
                centered.append(acc)
        else:  # affine: the matrix says where the centre is
            centered = []
            for r in range(n):
                acc = xform[r, 0] * components[0]
                for k in range(1, n):
                    acc = acc + xform[r, k] * components[k]
                acc = acc + xform[r, n]
                centered.append(acc - center[r])
        return self._centered(xp, centered)

    def draw_at_centered(self, centered_coordinates):
        """Draw at coordinates relative to the centre of the object: ``(.., N)`` in, ``(..)`` out."""
        xp = array_namespace(centered_coordinates)
        c = self._coordinates(centered_coordinates)
        return xp.asarray(self._centered(xp, [c[..., j] for j in range(self.rank)]))

    def draw_at(self, coordinates, inverse_transform=None, *, quaternion: bool = False):
        """Draw at the given coordinates: ``(.., N)`` in, ``(..)`` out, in the operator's precision.

        ``inverse_transform`` is one matrix (linear ``N x N``, or affine ``N x (N + 1)`` or
        ``(N + 1) x (N + 1)``), or, with ``quaternion=True`` and ``N = 3``, one ``(z, y, x, w)``
        quaternion; see the module docstring for the centre of the rotation.
        """
        xp = array_namespace(coordinates)
        c = self._coordinates(coordinates)
        xform = _as_transforms(xp, inverse_transform, self.rank, self.dtype, quaternion)
        if xform is not None and xform.ndim != (1 if quaternion else 2):
            raise ValueError("draw_at takes a single transform")
        return xp.asarray(self._draw(xp, [c[..., j] for j in range(self.rank)], xform, quaternion))

    def _coordinates(self, coordinates):
        if coordinates.ndim < 1 or int(coordinates.shape[-1]) != self.rank:
            raise ValueError(
                f"coordinates should have shape (.., {self.rank}), but got {tuple(coordinates.shape)}"
            )
        return coordinates.astype(self.dtype, copy=False)


class DrawSphere(_Drawable):
    """Drawing operator of a circle or sphere (noa ``DrawSphere``).

    ``smoothness=None`` gives the operator without a smooth edge.
    """

    def __init__(self, center, radius, cvalue=1.0, smoothness=None, is_inverted=False, *, dtype=np.float64):
        self._init(center, dtype)
        t = self._t
        self.is_smooth = smoothness is not None
        self._radius = t(radius)
        self._cvalue = t(cvalue)
        self._is_inverted = bool(is_inverted)
        with np.errstate(over="ignore"):
            self._radius_sqd = self._radius * self._radius
            if self.is_smooth:
                self._smoothness = t(smoothness)
                edge = self._radius + self._smoothness
                self._radius_edge_sqd = edge * edge

    def _centered(self, xp, c):
        t = self._t
        dst_sqd = _dot(c)
        inside, outside = self._values(xp)
        if not self.is_smooth:
            return xp.where(dst_sqd > self._radius_sqd, outside, inside)
        weight = xp.cos(t(np.pi) * (xp.sqrt(dst_sqd) - self._radius) / _nonzero(self._smoothness))
        if self._is_inverted:
            weight = -weight
        taper = (t(1) + weight) * t(0.5) * self._cvalue
        return xp.where(
            dst_sqd > self._radius_edge_sqd, outside, xp.where(dst_sqd <= self._radius_sqd, inside, taper)
        )


class DrawEllipse(_Drawable):
    """Drawing operator of an ellipse or ellipsoid (noa ``DrawEllipse``).

    ``radius`` is ``(y, x)`` or ``(z, y, x)``. ``smoothness=None`` gives the operator without a
    smooth edge.
    """

    def __init__(self, center, radius, cvalue=1.0, smoothness=None, is_inverted=False, *, dtype=np.float64):
        self._init(center, dtype)
        t = self._t
        self.is_smooth = smoothness is not None
        radius = [max(r, t(1e-6)) for r in self._vector(radius, "radius")]
        self._cvalue = t(cvalue)
        self._is_inverted = bool(is_inverted)
        if self.is_smooth:
            self._smoothness = t(smoothness)
            with np.errstate(over="ignore"):
                radius = [r * r for r in radius]  # the smooth operator keeps the squared radii
        self._radius = radius

    def _centered(self, xp, c):
        t = self._t
        radius = self._radius
        inside, outside = self._values(xp)
        if not self.is_smooth:
            scaled = [c[j] / radius[j] for j in range(self.rank)]
            rho = _dot(scaled)
            if self._is_inverted:
                return xp.where(rho > 1, outside, inside)
            return xp.where(rho <= 1, inside, outside)

        # Current polar or spherical coordinate, and the radius of the ellipse in that direction.
        irho = xp.sqrt(_dot(c))
        if self.rank == 2:
            iphi = xp.arctan2(c[0], c[1])
            cos_phi, sin_phi = xp.cos(iphi), xp.sin(iphi)
            erho = t(1) / xp.sqrt(cos_phi * cos_phi / radius[1] + sin_phi * sin_phi / radius[0])
        else:
            iphi = xp.arctan2(c[1], c[2])
            itheta = xp.arctan2(xp.hypot(c[1], c[2]), c[0])
            cos_phi, sin_phi = xp.cos(iphi), xp.sin(iphi)
            cos_theta, sin_theta = xp.cos(itheta), xp.sin(itheta)
            cos2phi, sin2phi = cos_phi * cos_phi, sin_phi * sin_phi
            cos2theta, sin2theta = cos_theta * cos_theta, sin_theta * sin_theta
            erho = t(1) / xp.sqrt(
                cos2phi * sin2theta / radius[2] + sin2phi * sin2theta / radius[1] + cos2theta / radius[0]
            )

        distance = (irho - erho) / _nonzero(self._smoothness)
        cosine = xp.cos(t(np.pi) * distance)
        if self._is_inverted:
            taper = (t(1) - cosine) * t(0.5) * self._cvalue
        else:
            taper = (t(1) + cosine) * t(0.5) * self._cvalue
        return xp.where(irho > erho + self._smoothness, outside, xp.where(irho <= erho, inside, taper))


class DrawRectangle(_Drawable):
    """Drawing operator of a rectangle or box (noa ``DrawRectangle``).

    ``radius`` is the half-size per axis, ``(y, x)`` or ``(z, y, x)``. ``smoothness=None`` gives
    the operator without a smooth edge.
    """

    def __init__(self, center, radius, cvalue=1.0, smoothness=None, is_inverted=False, *, dtype=np.float64):
        self._init(center, dtype)
        t = self._t
        self.is_smooth = smoothness is not None
        self._radius = self._vector(radius, "radius")
        self._cvalue = t(cvalue)
        self._is_inverted = bool(is_inverted)
        if self.is_smooth:
            self._smoothness = t(smoothness)
            self._radius_edge = [r + self._smoothness for r in self._radius]

    def _centered(self, xp, c):
        t = self._t
        inside, outside = self._values(xp)
        distances = [xp.abs(component) for component in c]
        within = None
        for j, a in enumerate(distances):
            ok = a <= self._radius[j]
            within = ok if within is None else within & ok
        if not self.is_smooth:
            return xp.where(within, inside, outside)

        beyond, mask = None, None
        for j, a in enumerate(distances):
            out = ~(self._radius_edge[j] >= a)
            beyond = out if beyond is None else beyond | out
            in_taper = (self._radius[j] < a) & (a <= self._radius_edge[j])
            distance = (a - self._radius[j]) / _nonzero(self._smoothness)
            factor = xp.where(in_taper, (t(1) + xp.cos(t(np.pi) * distance)) * t(0.5), xp.ones_like(a))
            mask = factor if mask is None else mask * factor
        taper = (t(1) - mask) * self._cvalue if self._is_inverted else mask * self._cvalue
        return xp.where(beyond, outside, xp.where(within, inside, taper))


class DrawCylinder(_Drawable):
    """Drawing operator of a cylinder along z (noa ``DrawCylinder``).

    ``radius_length`` is ``(radius, length)``, the length being the half-length. ``smoothness=None``
    gives the operator without a smooth edge.
    """

    def __init__(self, center, radius_length, cvalue=1.0, smoothness=None, is_inverted=False, *, dtype=np.float64):
        self._init(center, dtype, ranks=(3,))
        t = self._t
        self.is_smooth = smoothness is not None
        radius, length = (t(float(v)) for v in radius_length)
        self._radius = radius
        self._length = length
        self._cvalue = t(cvalue)
        self._is_inverted = bool(is_inverted)
        with np.errstate(over="ignore"):
            self._radius_sqd = radius * radius
            if self.is_smooth:
                self._smoothness = t(smoothness)
                edge = radius + self._smoothness
                self._radius_edge_sqd = edge * edge
                self._length_edge = length + self._smoothness

    def _centered(self, xp, c):
        t = self._t
        inside, outside = self._values(xp)
        dst_z = xp.abs(c[0])
        dst_yx_sqd = c[1] * c[1] + c[2] * c[2]
        if not self.is_smooth:
            return xp.where((dst_z > self._length) | (dst_yx_sqd > self._radius_sqd), outside, inside)

        smoothness = _nonzero(self._smoothness)
        beyond = (dst_z > self._length_edge) | (dst_yx_sqd > self._radius_edge_sqd)
        dst_yx = (xp.sqrt(dst_yx_sqd) - self._radius) / smoothness
        radial = xp.where(
            dst_yx_sqd <= self._radius_sqd,
            xp.ones_like(dst_yx_sqd),
            (t(1) + xp.cos(t(np.pi) * dst_yx)) * t(0.5),
        )
        dst = (dst_z - self._length) / smoothness
        axial = xp.where(dst_z > self._length, (t(1) + xp.cos(t(np.pi) * dst)) * t(0.5), xp.ones_like(dst_z))
        mask = radial * axial
        body = (t(1) - mask) * self._cvalue if self._is_inverted else mask * self._cvalue
        return xp.where(beyond, outside, body)


@dataclasses.dataclass(frozen=True)
class Sphere:
    """A circle (2 coordinates) or a sphere (3) (noa ``Sphere``).

    ``center``: ``(y, x)`` or ``(z, y, x)``. ``radius``: in elements. ``smoothness``: width of the
    raised-cosine edge, beyond the radius. ``cvalue``: value inside. ``invert``: swap inside and
    outside.
    """

    center: Sequence[float]
    radius: float
    smoothness: float = 0.0
    cvalue: float = 1.0
    invert: bool = False

    def get(self, dtype=np.float64) -> DrawSphere:
        """The drawing operator, in float32 or float64."""
        return DrawSphere(self.center, self.radius, self.cvalue, self.smoothness, self.invert, dtype=dtype)

    def get_binary(self, dtype=np.float64) -> DrawSphere:
        """The drawing operator without a smooth edge, whatever ``smoothness`` is."""
        return DrawSphere(self.center, self.radius, self.cvalue, None, self.invert, dtype=dtype)


@dataclasses.dataclass(frozen=True)
class Ellipse:
    """An ellipse (2 coordinates) or an ellipsoid (3) (noa ``Ellipse``). ``radius`` is per axis."""

    center: Sequence[float]
    radius: Sequence[float]
    smoothness: float = 0.0
    cvalue: float = 1.0
    invert: bool = False

    def get(self, dtype=np.float64) -> DrawEllipse:
        return DrawEllipse(self.center, self.radius, self.cvalue, self.smoothness, self.invert, dtype=dtype)

    def get_binary(self, dtype=np.float64) -> DrawEllipse:
        return DrawEllipse(self.center, self.radius, self.cvalue, None, self.invert, dtype=dtype)


@dataclasses.dataclass(frozen=True)
class Rectangle:
    """A rectangle (2 coordinates) or a box (3) (noa ``Rectangle``). ``radius`` is the half-size per axis."""

    center: Sequence[float]
    radius: Sequence[float]
    smoothness: float = 0.0
    cvalue: float = 1.0
    invert: bool = False

    def get(self, dtype=np.float64) -> DrawRectangle:
        return DrawRectangle(self.center, self.radius, self.cvalue, self.smoothness, self.invert, dtype=dtype)

    def get_binary(self, dtype=np.float64) -> DrawRectangle:
        return DrawRectangle(self.center, self.radius, self.cvalue, None, self.invert, dtype=dtype)


@dataclasses.dataclass(frozen=True)
class Cylinder:
    """A cylinder along z (noa ``Cylinder``). ``length`` is the half-length."""

    center: Sequence[float]
    radius: float
    length: float
    smoothness: float = 0.0
    cvalue: float = 1.0
    invert: bool = False

    def get(self, dtype=np.float64) -> DrawCylinder:
        return DrawCylinder(
            self.center, (self.radius, self.length), self.cvalue, self.smoothness, self.invert, dtype=dtype
        )

    def get_binary(self, dtype=np.float64) -> DrawCylinder:
        return DrawCylinder(self.center, (self.radius, self.length), self.cvalue, None, self.invert, dtype=dtype)


def draw_at(drawable, coordinates, inverse_transform=None, *, quaternion: bool = False):
    """Draw at the transformed coordinates (noa ``draw_at``): ``drawable.draw_at(...)``."""
    return drawable.draw_at(coordinates, inverse_transform, quaternion=quaternion)


def _as_transforms(xp, transforms, rank: int, dtype, quaternions: bool):
    """The transforms as an array of ``xp`` in the precision of the operator, or None."""
    if transforms is None:
        return None
    if is_cupy(transforms):
        if xp is np:
            raise TypeError("NumPy and CuPy arrays cannot be mixed in one call")
        t = transforms
    else:
        t = np.asarray(transforms)
        if t.size == 0:
            return None
        if xp is not np:
            # A single transform is a parameter and may live on the host; an array of them is
            # data and has to be on the device of the output, as in noa.
            if t.ndim != (1 if quaternions else 2):
                raise TypeError("an array of transforms should be a CuPy array, like the output")
            t = xp.asarray(t)
    if t.size == 0:  # noa: an empty array is no transformation
        return None
    if quaternions:
        if rank != 3:
            raise ValueError("quaternions are for 3-D drawings")
        if t.ndim < 1 or int(t.shape[-1]) != 4:
            raise ValueError(f"quaternions should have shape (.., 4), but got {tuple(t.shape)}")
    else:
        allowed = ((rank, rank), (rank, rank + 1), (rank + 1, rank + 1))
        if t.ndim < 2 or tuple(int(s) for s in t.shape[-2:]) not in allowed:
            expected = ", ".join(f"{r}x{c}" for r, c in allowed)
            raise ValueError(f"a {rank}-D drawing takes {expected} matrices, but got shape {tuple(t.shape)}")
    return t.astype(dtype, copy=False)


def _draw_grid(xp, op, rank_shape, xform, is_quaternion: bool):
    """The drawing over the whole grid of indices, ``rank_shape``, in the operator's precision."""
    rank = len(rank_shape)
    per_slice = int(np.prod(rank_shape[1:], dtype=np.int64))
    step = max(1, _BLOCK_POINTS // per_slice)
    out = xp.empty(rank_shape, dtype=op.dtype)
    for start in range(0, rank_shape[0], step):
        stop = min(rank_shape[0], start + step)
        components = []
        for axis, size in enumerate(rank_shape):
            shape = [1] * rank
            if axis == 0:
                values = xp.arange(start, stop, dtype=op.dtype)
                shape[0] = stop - start
            else:
                values = xp.arange(size, dtype=op.dtype)
                shape[axis] = size
            components.append(values.reshape(shape))
        out[start:stop] = op._draw(xp, components, xform, is_quaternion)
    return out


def _round_half_away(xp, x):
    """``std::round``: to nearest, halves away from zero."""
    truncated = xp.trunc(x)
    away = truncated + xp.copysign(xp.ones_like(x), x)
    return xp.where(xp.abs(x - truncated) >= 0.5, away, truncated)


def draw(
    input,
    drawing_op,
    inverse_transforms=None,
    binary_op: Callable | None = None,
    *,
    rank: int,
    shape: Sequence[int] | None = None,
    dtype=None,
    xp=None,
    quaternions: bool = False,
):
    """Draw onto an array (noa ``draw``).

    Parameters
    ----------
    input:
        ``(B.., H, W)`` for ``rank=2`` or ``(B.., D, H, W)`` for ``rank=3``, the array the
        drawing is applied to, or ``None`` to get the drawing itself.
    drawing_op:
        One drawing operator (``Sphere(...).get()`` and so on, or any object with the same
        ``_draw`` interface), or a (nested) sequence of operators of shape ``B..``, one per batch
        element. All must have the same precision.
    inverse_transforms:
        ``None`` (no transformation), one matrix, or an array ``(B.., r, c)`` of them, one per
        batch element: linear ``R x R`` matrices, applied about the centre of the object, or
        affine ``R x (R + 1)`` or ``(R + 1) x (R + 1)`` ones. With ``quaternions=True`` (3-D
        only): one ``(z, y, x, w)`` quaternion or an array ``(B.., 4)``. They are cast to the
        precision of the operator. An empty array is no transformation. A single transform may
        be a NumPy array whatever the output is.
    binary_op:
        ``binary_op(input, drawing) -> array``, applied to the whole arrays (the drawing is in
        the operator's precision and broadcastable to the input); the result is cast to the
        output dtype. Default: ``input * drawing``, the drawing first rounded to the nearest
        integer if the input is an integer array. Ignored without an input.
    rank:
        2 or 3.
    shape:
        Shape of the output, batch axes included. Required without an input. With an input it
        defaults to the input's shape; batch axes of size 1 of the input are broadcast to it.
    dtype, xp:
        Without an input: the dtype of the output (float32/64 or complex64/128; default
        float32) and the array module (default NumPy).
    quaternions:
        Whether ``inverse_transforms`` holds quaternions.

    Returns
    -------
    A new array of shape ``shape``: the drawing, or the input combined with it, in the dtype of
    the input.
    """
    if rank not in (2, 3):
        raise ValueError(f"rank should be 2 or 3, but got {rank}")
    if input is None:
        if shape is None:
            raise ValueError("without an input, shape= is required")
        xp = np if xp is None else xp
        out_dtype = np.dtype(np.float32 if dtype is None else dtype)
        real_dtype(out_dtype)  # float32/64 or complex64/128, or TypeError
        out_shape = tuple(int(s) for s in shape)
    else:
        if xp is not None and array_namespace(input) is not xp:
            raise TypeError("xp= disagrees with the input")
        xp = array_namespace(input)
        if dtype is not None and np.dtype(dtype) != input.dtype:
            raise TypeError("the output has the dtype of the input; dtype= is for drawing without an input")
        out_dtype = input.dtype
        if out_dtype.kind not in "iufc":
            raise TypeError(f"unsupported dtype {out_dtype}")
        if input.size == 0:
            raise ValueError("Empty array detected")
        out_shape = tuple(int(s) for s in (input.shape if shape is None else shape))
        in_shape = tuple(int(s) for s in input.shape)
        if len(in_shape) != len(out_shape):
            raise ValueError(f"the input and the output should have as many axes, got {in_shape} and {out_shape}")
        if in_shape[len(in_shape) - rank:] != out_shape[len(out_shape) - rank:]:
            raise ValueError(
                f"The rank axes are not compatible, input:ranks={in_shape[-rank:]}, output:ranks={out_shape[-rank:]}"
            )
        if any(a not in (1, b) for a, b in zip(in_shape[:-rank], out_shape[:-rank])):
            raise ValueError(
                f"The batch axes are not compatible, input:batches={in_shape[:-rank]}, "
                f"output:batches={out_shape[:-rank]}"
            )
    if len(out_shape) < rank or any(s <= 0 for s in out_shape):
        raise ValueError(f"a {rank}-D drawing needs a shape of {rank} or more positive sizes, but got {out_shape}")
    batch, rank_shape = out_shape[: len(out_shape) - rank], out_shape[len(out_shape) - rank:]

    # One operator, or one per batch element.
    single_op = hasattr(drawing_op, "_draw")
    if single_op:
        ops = None
        op_dtype, op_rank = drawing_op.dtype, drawing_op.rank
    else:
        ops = np.empty(len(list(_flatten(drawing_op))), dtype=object)
        for k, op in enumerate(_flatten(drawing_op)):
            ops[k] = op
        if ops.size != int(np.prod(batch, dtype=np.int64)) or _nested_shape(drawing_op) != batch:
            raise ValueError(
                f"The drawing operators should be specified as a (nested) sequence of shape {batch}"
            )
        ops = ops.reshape(batch)
        op_dtype, op_rank = ops.flat[0].dtype, ops.flat[0].rank
        if any(op.dtype != op_dtype or op.rank != op_rank for op in ops.flat):
            raise TypeError("the drawing operators should have the same precision and rank")
    if op_rank != rank:
        raise ValueError(f"a {rank}-D drawing needs an operator with {rank} coordinates, but got {op_rank}")

    xforms = _as_transforms(xp, inverse_transforms, rank, op_dtype, quaternions)
    single_xform = xforms is None or xforms.ndim == (1 if quaternions else 2)
    if not single_xform and tuple(int(s) for s in xforms.shape[: xforms.ndim - (1 if quaternions else 2)]) != batch:
        raise ValueError(
            f"The transforms (matrices or quaternions) should be specified as an array of shape {batch} "
            f"(+ the transform), but got transforms:shape={tuple(xforms.shape)}"
        )

    if single_op and single_xform:
        drawing = _draw_grid(xp, drawing_op, rank_shape, xforms, quaternions)
    else:
        drawing = xp.empty(batch + rank_shape, dtype=op_dtype)
        for index in np.ndindex(*batch):
            op = drawing_op if single_op else ops[index]
            xform = xforms if single_xform else xforms[index]
            drawing[index] = _draw_grid(xp, op, rank_shape, xform, quaternions)

    if input is None:
        return xp.broadcast_to(drawing, out_shape).astype(out_dtype)
    if binary_op is not None:
        return xp.broadcast_to(xp.asarray(binary_op(input, drawing)), out_shape).astype(out_dtype)
    if out_dtype.kind in "iu":
        factor = _round_half_away(xp, drawing).astype(out_dtype)
    else:
        factor = drawing.astype(real_dtype(out_dtype), copy=False)
    return xp.broadcast_to(input * factor, out_shape).astype(out_dtype)


def _flatten(ops):
    if hasattr(ops, "_draw"):
        yield ops
        return
    for item in (ops.flat if isinstance(ops, np.ndarray) else ops):
        yield from _flatten(item)


def _nested_shape(ops) -> tuple[int, ...]:
    if hasattr(ops, "_draw"):
        return ()
    if isinstance(ops, np.ndarray):
        return tuple(int(s) for s in ops.shape)
    ops = list(ops)
    if not ops:
        return (0,)
    return (len(ops),) + _nested_shape(ops[0])


def draw_2d(
    input,
    drawing_op,
    inverse_transforms=None,
    binary_op: Callable | None = None,
    *,
    shape: Sequence[int] | None = None,
    dtype=None,
    xp=None,
):
    """:func:`draw` with ``rank=2``: ``(B.., H, W)`` arrays, ``(y, x)`` operators, 2x2, 2x3 or 3x3 matrices."""
    return draw(input, drawing_op, inverse_transforms, binary_op, rank=2, shape=shape, dtype=dtype, xp=xp)


def draw_3d(
    input,
    drawing_op,
    inverse_transforms=None,
    binary_op: Callable | None = None,
    *,
    shape: Sequence[int] | None = None,
    dtype=None,
    xp=None,
    quaternions: bool = False,
):
    """:func:`draw` with ``rank=3``: ``(B.., D, H, W)`` arrays, ``(z, y, x)`` operators, 3x3, 3x4 or 4x4
    matrices, or quaternions."""
    return draw(
        input, drawing_op, inverse_transforms, binary_op,
        rank=3, shape=shape, dtype=dtype, xp=xp, quaternions=quaternions,
    )
