# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/.
"""Geometric transformations and interpolation (noa::xform).

Sub-modules: ``geometry`` (matrices), ``euler`` (Euler angles), ``interpolation`` (``Interp``, ``Border`` and the
real-space interpolators), ``prefilter`` (cubic B-spline prefilter) and ``transform``
(``transform_2d``, ``transform_3d``), ``quaternion``, ``polar``, ``interpolation_spectrum``,
``transform_spectrum``, ``polar_spectrum``, ``rotational_average``, ``symmetry``,
``fourier_interpolation_correction``, ``fourier_project``, ``project`` and ``draw``
(``xform.draw`` is the sub-module; its generic ``draw`` function is ``xform.draw.draw``). Their functions are re-exported here under noa's names,
except the generic ``transform.transform`` and ``transform_spectrum.transform_spectrum``, which
would hide the sub-modules of those names. ``xform.rotational_average`` is the function; reach
that module with ``importlib.import_module``. Quaternions stay in ``xform.quaternion``, and the
coordinate helpers of the polar transforms in ``xform.polar``.

Matrices and vectors are in ``(z, y, x)`` order. A transform takes the *inverse* matrix: it
maps output coordinates to input coordinates.
"""
from .draw import (  # noqa: F401
    Cylinder,
    DrawCylinder,
    DrawEllipse,
    DrawRectangle,
    DrawSphere,
    Ellipse,
    Rectangle,
    Sphere,
    draw_2d,
    draw_3d,
    draw_at,
)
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
from .project import (  # noqa: F401
    backward_and_forward_project_3d,
    backward_project_3d,
    forward_project_3d,
    forward_projection_window_size,
)
from . import quaternion  # noqa: F401  (its functions share names with others: use xform.quaternion.multiply)
from .interpolation_spectrum import (  # noqa: F401
    InterpolatorSpectrum,
    interpolate_spectrum,
    is_interpolation_spectrum_window_inbound,
)
from .polar import cartesian2polar, polar2cartesian  # noqa: F401
from .polar_spectrum import spectrum2polar  # noqa: F401
from .rotational_average import (  # noqa: F401
    equiphase_average,
    equiphase_average_2d,
    equiphase_rescale_1d,
    equiphase_rescale_and_average_1d,
    rotational_average,
    rotational_average_2d,
    rotational_average_3d,
)
from .fourier_interpolation_correction import (  # noqa: F401
    fourier_interpolation_correction_2d,
    fourier_interpolation_correction_3d,
)
from .fourier_project import (  # noqa: F401
    WindowedSinc,
    extract_central_slices_3d,
    insert_and_extract_central_slices_3d,
    insert_central_slices_3d,
    rasterize_central_slices_3d,
)
from .symmetry import (  # noqa: F401
    Symmetry,
    SymmetryCode,
    cx_symmetry_matrices,
    symmetrize,
    symmetrize_2d,
    symmetrize_3d,
)
from .texture import Texture  # noqa: F401
from .transform import transform_2d, transform_3d  # noqa: F401
from .transform_spectrum import transform_spectrum_2d, transform_spectrum_3d  # noqa: F401
