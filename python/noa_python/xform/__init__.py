# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/.
"""Geometric transformations and interpolation (noa::xform).

Sub-modules: ``geometry`` (matrices), ``euler`` (Euler angles), ``interpolation`` (``Interp``, ``Border`` and the
real-space interpolators), ``prefilter`` (cubic B-spline prefilter) and ``transform``
(``transform_2d``, ``transform_3d``). Their functions are re-exported here under noa's names,
except the generic ``transform.transform``, which would hide the sub-module of that name.

Matrices and vectors are in ``(z, y, x)`` order. A transform takes the *inverse* matrix: it
maps output coordinates to input coordinates.
"""
from .euler import euler2matrix, matrix2euler  # noqa: F401
from .geometry import (  # noqa: F401
    affine,
    linear,
    rotate,
    rotate_x,
    rotate_y,
    rotate_z,
    scale,
    transform_vector,
    translate,
)
from .interpolation import (  # noqa: F401
    Border,
    Interp,
    index_at,
    interpolate,
    interpolate_1d,
    interpolate_2d,
    interpolate_3d,
    interpolation_weights,
    is_interpolation_window_inbound,
    is_interpolation_window_outbound,
)
from .prefilter import (  # noqa: F401
    cubic_bspline_prefilter,
    cubic_bspline_prefilter_1d,
    cubic_bspline_prefilter_2d,
    cubic_bspline_prefilter_3d,
)
from .transform import transform_2d, transform_3d  # noqa: F401
