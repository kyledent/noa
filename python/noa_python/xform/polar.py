# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Polar.hpp and src/noa/xform/PolarTransform.hpp.
"""Polar coordinates and real-space cartesian <-> polar transforms of 2-D arrays.

Conventions (noa's):

- Cartesian vectors are *rightmost*, ``(y, x)`` or ``(z, y, x)``, as everywhere in noa.
- ``rho`` is the distance from the origin. ``phi`` is the angle measured from the ``x`` axis
  towards the ``y`` axis, in radians: ``(y, x) = rho * (sin(phi), cos(phi))``. With ``x`` to the
  right and ``y`` up this is counter-clockwise. ``theta`` is the inclination from the ``z`` axis.
- **A polar array is** ``(B.., H, W)`` **with phi along the height (second to last axis) and rho
  along the width (last axis)**: ``polar[h, w]`` is the cartesian image at angle ``phi(h)`` and
  radius ``rho(w)`` about the centre. Polar coordinates are ``(phi index, rho index)``.

The two array transforms sample ``rho`` and ``phi`` on the ranges given as noa ``Linspace``:
``(start, stop, endpoint)``, with ``step = (stop - start) / max(1, size - endpoint)`` and
``value(i) = start + i * step``. The defaults, ``(0, 0, False)``, stand for
``rho in [0, min(H - centre_y, W - centre_x))`` and ``phi in [0, 2 pi)``.

The coordinate helpers of ``core/Polar.hpp`` (``polar2rho``, ``rho2polar``, ...) use another
rule: their ranges always include the end point, ``step = (stop - start) / (size - 1)``. The
array transforms do not call them.

Out-of-bounds samples are zero (``Border.ZERO``), also along phi: **the angle axis does not wrap
around**. See :func:`polar2cartesian` for what that does next to the ``+x`` axis.

Cubic B-spline: as in noa's array interface, the transforms do not prefilter; pass
``cubic_bspline_prefilter(input)`` to interpolate.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..backend import array_namespace, is_cupy, real_dtype
from .interpolation import Border, Interp, interpolate

_DEFAULT_RANGE = (0.0, 0.0, False)


def _namespace(*values):
    gpu = [v for v in values if is_cupy(v)]
    return array_namespace(gpu[0]) if gpu else np


def _real(xp, value):
    """As an array of float32 (if it is float32 already) or float64."""
    a = xp.asarray(value)
    return a if a.dtype == np.float32 else a.astype(np.float64)


def _pair(values, name: str) -> tuple[float, float]:
    values = tuple(float(v) for v in values)
    if len(values) != 2:
        raise ValueError(f"{name} should have two values, but got {len(values)}")
    return values


# ---------------------------------------------------------------------------------------------
# core/Polar.hpp: polar -> cartesian
# ---------------------------------------------------------------------------------------------
def polar2rho(polar_coordinate, polar_size: int, radius_range, log_polar: bool):
    """The radius at a (fractional) index of the radial axis of a polar grid (noa ``polar2rho``).

    ``radius_range`` is the ``[start, end]`` radius of the grid, in pixels, both ends included:
    index 0 is ``start`` and index ``polar_size - 1`` is ``end``. With ``log_polar`` the radius
    is ``exp(index * log(end - start) / (polar_size - 1)) - 1 + start``, which reaches
    ``end - 1`` (not ``end``) at the last index.
    """
    xp = _namespace(polar_coordinate)
    c = _real(xp, polar_coordinate)
    t = c.dtype.type
    start, stop = (t(v) for v in _pair(radius_range, "radius_range"))
    effective_size = t(int(polar_size) - 1)
    if log_polar:
        step = np.log(stop - start) / effective_size
        return xp.exp(c * step) - t(1) + start
    step = (stop - start) / effective_size
    return c * step + start


def polar2phi(coordinate, size: int, angle_range):
    """The angle, in radians, at a (fractional) index of the angle axis (noa ``polar2phi``).

    ``angle_range`` is ``[start, end]`` in radians, both ends included.
    """
    xp = _namespace(coordinate)
    c = _real(xp, coordinate)
    t = c.dtype.type
    start, stop = (t(v) for v in _pair(angle_range, "angle_range"))
    step = (stop - start) / t(int(size) - 1)
    return c * step + start


def polar2cartesian_coordinates(
    polar_coordinate, polar_shape, cartesian_center, radius_range, angle_range, log_polar: bool
):
    """Cartesian ``(y, x)`` of polar-grid coordinates ``(phi index, rho index)``.

    noa's six-argument ``polar2cartesian``. ``polar_coordinate`` is ``(.., 2)``, ``polar_shape``
    the ``(H, W)`` of the polar grid, ``cartesian_center`` the ``(y, x)`` centre. The ranges
    include both ends (see :func:`polar2rho`, :func:`polar2phi`). Returns ``(.., 2)``.
    """
    xp = _namespace(polar_coordinate)
    c = _real(xp, polar_coordinate)
    if c.shape[-1:] != (2,):
        raise ValueError(f"polar_coordinate should have shape (.., 2), but got {tuple(c.shape)}")
    t = c.dtype.type
    cy, cx = (t(v) for v in _pair(cartesian_center, "cartesian_center"))
    phi = polar2phi(c[..., 0], polar_shape[0], angle_range)
    rho = polar2rho(c[..., 1], polar_shape[1], radius_range, log_polar)
    return xp.stack((cy + rho * xp.sin(phi), cx + rho * xp.cos(phi)), axis=-1)


def rho_phi2cartesian(rho, phi):
    """``(y, x) = (rho sin(phi), rho cos(phi))``: noa's two-argument ``polar2cartesian``. Returns ``(.., 2)``."""
    xp = _namespace(rho, phi)
    rho, phi = _real(xp, rho), _real(xp, phi)
    if rho.dtype != phi.dtype:
        rho, phi = rho.astype(np.float64), phi.astype(np.float64)
    rho, phi = xp.broadcast_arrays(rho, phi)
    return xp.stack((rho * xp.sin(phi), rho * xp.cos(phi)), axis=-1)


def spherical2cartesian(rho, phi, theta):
    """``(z, y, x)`` of the spherical coordinates ``(rho, phi, theta)`` (noa ``spherical2cartesian``).

    ``z = rho cos(theta)``, ``y = rho sin(phi) sin(theta)``, ``x = rho cos(phi) sin(theta)``.
    Returns ``(.., 3)``.
    """
    xp = _namespace(rho, phi, theta)
    rho, phi, theta = _real(xp, rho), _real(xp, phi), _real(xp, theta)
    if not (rho.dtype == phi.dtype == theta.dtype):
        rho, phi, theta = (v.astype(np.float64) for v in (rho, phi, theta))
    rho, phi, theta = xp.broadcast_arrays(rho, phi, theta)
    sin_theta = xp.sin(theta)
    return xp.stack((rho * xp.cos(theta), rho * xp.sin(phi) * sin_theta, rho * xp.cos(phi) * sin_theta), axis=-1)


# ---------------------------------------------------------------------------------------------
# core/Polar.hpp: cartesian -> polar
# ---------------------------------------------------------------------------------------------
def _vector(coordinate, sizes=(2, 3)):
    xp = _namespace(coordinate)
    c = _real(xp, coordinate)
    if c.ndim < 1 or c.shape[-1] not in sizes:
        raise ValueError(
            f"expected cartesian coordinates of shape (.., N), N in {sizes}, but got shape {tuple(c.shape)}"
        )
    return xp, c


def cartesian2rho(cartesian_coordinate):
    """The norm of ``(y, x)`` or ``(z, y, x)`` vectors of shape ``(.., N)`` (noa ``cartesian2rho``)."""
    xp, c = _vector(cartesian_coordinate)
    return xp.sqrt((c * c).sum(axis=-1))


def rho2polar(rho, polar_size: int, radius_range, log_polar: bool):
    """The index on the radial axis of a polar grid of the radius ``rho`` (noa ``rho2polar``).

    The inverse of :func:`polar2rho`.
    """
    xp = _namespace(rho)
    rho = _real(xp, rho)
    t = rho.dtype.type
    start, stop = (t(v) for v in _pair(radius_range, "radius_range"))
    effective_size = t(int(polar_size) - 1)
    if log_polar:
        step = np.log(stop - start) / effective_size
        return xp.log(rho + t(1) - start) / step
    step = (stop - start) / effective_size
    return (rho - start) / step


def cartesian2phi(coordinate, offset: bool = True):
    """The angle phi of ``(y, x)`` or ``(z, y, x)`` vectors of shape ``(.., N)`` (noa ``cartesian2phi``).

    ``atan2(y, x)``. With ``offset`` (noa's template argument ``OFFSET``, default true) negative
    angles get ``2 pi`` added, so the result is in ``[0, 2 pi)``; without, it is in ``[-pi, pi]``.
    """
    xp, c = _vector(coordinate)
    angle = xp.arctan2(c[..., -2], c[..., -1])
    if offset:
        t = c.dtype.type
        angle = xp.where(angle < 0, angle + t(np.pi) * t(2), angle)
    return angle


def cartesian2theta(coordinate):
    """The inclination theta, in ``[0, pi]``, of ``(z, y, x)`` vectors (noa ``cartesian2theta``).

    ``atan2(hypot(y, x), z)``.
    """
    xp, c = _vector(coordinate, sizes=(3,))
    return xp.arctan2(xp.hypot(c[..., 1], c[..., 2]), c[..., 0])


def phi2polar(phi, polar_size: int, angle_range):
    """The index on the angle axis of a polar grid of the angle ``phi`` (noa ``phi2polar``).

    The inverse of :func:`polar2phi`.
    """
    xp = _namespace(phi)
    phi = _real(xp, phi)
    t = phi.dtype.type
    start, stop = (t(v) for v in _pair(angle_range, "angle_range"))
    step_angle = (stop - start) / t(int(polar_size) - 1)
    return (phi - start) / step_angle


def cartesian2polar_coordinates(
    cartesian_coordinate, cartesian_center, polar_shape, radius_range, angle_range, log_polar: bool
):
    """Polar-grid coordinates ``(phi index, rho index)`` of cartesian ``(y, x)`` coordinates.

    noa's six-argument ``cartesian2polar``; the inverse of :func:`polar2cartesian_coordinates`
    for angles in ``[0, 2 pi)``. Returns ``(.., 2)``.

    ``phi = atan2(y - centre_y, x - centre_x)`` moved to ``[0, 2 pi)``, ``rho`` the distance to
    the centre, then :func:`phi2polar` and :func:`rho2polar`. The input is not modified (the C++
    takes the coordinate by value).
    """
    xp, c = _vector(cartesian_coordinate, sizes=(2,))
    t = c.dtype.type
    cy, cx = (t(v) for v in _pair(cartesian_center, "cartesian_center"))
    c = xp.stack((c[..., 0] - cy, c[..., 1] - cx), axis=-1)
    phi = cartesian2phi(c)
    rho = cartesian2rho(c)
    return xp.stack(
        (phi2polar(phi, polar_shape[0], angle_range), rho2polar(rho, polar_shape[1], radius_range, log_polar)),
        axis=-1,
    )


# ---------------------------------------------------------------------------------------------
# PolarTransform.hpp
# ---------------------------------------------------------------------------------------------
def _linspace(value, name: str) -> tuple[float, float, bool]:
    if hasattr(value, "start") and hasattr(value, "stop") and hasattr(value, "endpoint"):
        return float(value.start), float(value.stop), bool(value.endpoint)
    value = tuple(value)
    if len(value) != 3:
        raise ValueError(f"{name} should be (start, stop, endpoint), but got {len(value)} values")
    return float(value[0]), float(value[1]), bool(value[2])


def _shape2(shape, name: str) -> tuple[int, int]:
    shape = tuple(int(s) for s in shape)
    if len(shape) != 2 or any(s <= 0 for s in shape):
        raise ValueError(f"{name} should be two positive sizes (H, W), but got {shape}")
    return shape


def _grid(real, cartesian_shape, cartesian_center, polar_shape, rho_range, phi_range):
    """Centre, starts and steps in the precision of the data (noa's ``coord_t``)."""
    cy, cx = _pair(cartesian_center, "cartesian_center")
    rho_start, rho_stop, rho_endpoint = _linspace(rho_range, "rho_range")
    phi_start, phi_stop, phi_endpoint = _linspace(phi_range, "phi_range")
    # set_polar_window_range_to_default: in double precision, then cast.
    if rho_start == 0 and rho_stop == 0:
        rho_stop = min(cartesian_shape[0] - cy, cartesian_shape[1] - cx)
    if phi_start == 0 and phi_stop == 0:
        phi_stop = 2 * math.pi
    if rho_stop - rho_start < 0:
        raise ValueError(f"rho_range should not decrease, but got start={rho_start}, stop={rho_stop}")
    t = real.type
    # Linspace::for_size(size).step, computed in coord_t.
    phi_step = (t(phi_stop) - t(phi_start)) / t(max(1, polar_shape[0] - int(phi_endpoint)))
    rho_step = (t(rho_stop) - t(rho_start)) / t(max(1, polar_shape[1] - int(rho_endpoint)))
    return t(cy), t(cx), t(phi_start), phi_step, t(rho_start), rho_step


def _check_input(input, name: str):
    xp = array_namespace(input)
    if input.ndim < 2:
        raise ValueError(f"{name} should have two or more axes, but got {input.ndim}")
    if input.size == 0:
        raise ValueError("empty array detected")
    if getattr(input, "_is_texture", False):  # out-of-bounds samples are zeros, as in noa
        input.require_zero_border()
    return xp, real_dtype(input.dtype)


def cartesian2polar(
    cartesian,
    polar_shape: Sequence[int],
    cartesian_center: Sequence[float],
    *,
    rho_range=_DEFAULT_RANGE,
    phi_range=_DEFAULT_RANGE,
    interp: Interp | str = Interp.LINEAR,
):
    """Transform 2-D array(s) from cartesian to polar coordinates (noa ``cartesian2polar``).

    ``polar[.., h, w] = cartesian(centre + rho(w) * (sin(phi(h)), cos(phi(h))))``

    Parameters
    ----------
    cartesian:
        ``(B.., H, W)``, float32, float64, complex64 or complex128.
    polar_shape:
        ``(Hp, Wp)`` of the output: ``Hp`` angles (rows) and ``Wp`` radii (columns).
    cartesian_center:
        ``(y, x)`` centre of the transformation, in pixels of the cartesian array.
    rho_range:
        ``(start, stop, endpoint)`` of the radius, in pixels, sampled over the width ``Wp``.
        Default ``(0, 0, False)``: ``stop = min(H - centre_y, W - centre_x)``.
    phi_range:
        ``(start, stop, endpoint)`` of the angle, in radians, sampled over the height ``Hp``.
        Default ``(0, 0, False)``: the whole circle, ``[0, 2 pi)``.
    interp:
        Interpolation method. Samples out of the cartesian array are zero.

    Returns
    -------
    A new array ``(B.., Hp, Wp)`` of the dtype of ``cartesian``. The coordinates are computed in
    the precision of the data (float32 for float32 and complex64), as in noa.
    """
    xp, real = _check_input(cartesian, "cartesian")
    polar_shape = _shape2(polar_shape, "polar_shape")
    cy, cx, phi_start, phi_step, rho_start, rho_step = _grid(
        real, tuple(cartesian.shape[-2:]), cartesian_center, polar_shape, rho_range, phi_range
    )
    phi = (xp.arange(polar_shape[0], dtype=real) * phi_step + phi_start)[:, None]
    rho = (xp.arange(polar_shape[1], dtype=real) * rho_step + rho_start)[None, :]
    coordinates = xp.stack((xp.sin(phi) * rho + cy, xp.cos(phi) * rho + cx), axis=-1)  # (Hp, Wp, 2)
    return interpolate(cartesian, coordinates, interp, Border.ZERO)


def polar2cartesian(
    polar,
    cartesian_shape: Sequence[int],
    cartesian_center: Sequence[float],
    *,
    rho_range=_DEFAULT_RANGE,
    phi_range=_DEFAULT_RANGE,
    interp: Interp | str = Interp.LINEAR,
):
    """Transform 2-D array(s) from polar to cartesian coordinates (noa ``polar2cartesian``).

    For every output pixel, ``phi = atan2(y - centre_y, x - centre_x)`` **moved to**
    ``[0, 2 pi)`` and ``rho = hypot(..)`` are computed, and the polar array is interpolated at
    ``((phi - phi_start) / phi_step, (rho - rho_start) / rho_step)``.

    Parameters
    ----------
    polar:
        ``(B.., Hp, Wp)``: ``Hp`` angles (rows), ``Wp`` radii (columns).
    cartesian_shape:
        ``(H, W)`` of the output.
    cartesian_center, rho_range, phi_range, interp:
        As in :func:`cartesian2polar`; the default ``rho_range`` is computed from
        ``cartesian_shape``. Pass the values the polar array was made with.

    Returns
    -------
    A new array ``(B.., H, W)`` of the dtype of ``polar``.

    Two consequences of the C++ that are reproduced here:

    - The angle axis does not wrap around. With the default ``[0, 2 pi)`` on ``Hp`` rows, the
      pixels whose angle lies between the last row and ``2 pi`` (just below the ``+x`` axis)
      are interpolated between the last row and zeros. Wider kernels (cubic, Lanczos) also
      read zeros just above the ``+x`` axis.
    - Because phi is in ``[0, 2 pi)``, a ``phi_range`` that starts below 0 (e.g. ``[-pi, pi)``)
      does not map back: the pixels with ``phi > phi stop`` come out zero.
    """
    xp, real = _check_input(polar, "polar")
    cartesian_shape = _shape2(cartesian_shape, "cartesian_shape")
    cy, cx, phi_start, phi_step, rho_start, rho_step = _grid(
        real, cartesian_shape, cartesian_center, tuple(polar.shape[-2:]), rho_range, phi_range
    )
    t = real.type
    y = xp.arange(cartesian_shape[0], dtype=real)[:, None] - cy
    x = xp.arange(cartesian_shape[1], dtype=real)[None, :] - cx
    phi = xp.arctan2(y, x)  # broadcasts to (H, W)
    phi = xp.where(phi < 0, phi + t(np.pi) * t(2), phi)
    rho = xp.sqrt(y * y + x * x)
    coordinates = xp.stack(((phi - phi_start) / phi_step, (rho - rho_start) / rho_step), axis=-1)  # (H, W, 2)
    return interpolate(polar, coordinates, interp, Border.ZERO)
