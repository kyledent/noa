# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/FSC.hpp.
"""Fourier shell (ring, line) correlation between two half spectra.

``fsc_isotropic`` and ``fsc_anisotropic`` keep the interface, the conventions and the shelling
scheme of noa's ``FSC.hpp``, but this module is **deliberately not a reproduction of that
header**. The header is excluded from noa's build, has no test and does not compile; read as
written it is wrong in several ways. What is computed here is the correct quantity, defined
below; the differences from the header are listed at the end.

Definition
----------
Let ``A`` and ``B`` be the *full* discrete Fourier transforms of two real arrays of ``rank``
1, 2 or 3 and of spatial shape ``(n_1, .., n_rank)`` (the last ``rank`` axes of ``shape``).
The element of integer frequency ``k`` has the frequency vector ``f = (k_i / n_i)``, signed,
in cycles per pixel (``numpy.fft.fftfreq``). With ``m = min(n_i)``:

- an element with ``|f| > 0.5`` (past Nyquist) is left out; ``|f| = 0.5`` is kept;
- otherwise it has the radius ``r = |f| * m`` and is split between the shells ``floor(r)`` and
  ``min(floor(r) + 1, m // 2)`` with the linear weights ``1 - t`` and ``t``,
  ``t = r - floor(r)``. The upper shell is clamped, so an element between the last shell and
  Nyquist (odd ``m``) goes to the last shell in full.

There are ``n_shells = m // 2 + 1`` shells; shell ``s`` is centred on ``s / m`` cycles per
pixel, whatever the axis, so that a rectangular array can be passed. With ``w_s(k)`` the
weight of element ``k`` in shell ``s``::

    FSC(s) = sum_k w_s(k) Re(A(k) conj(B(k)))
             / sqrt( sum_k w_s(k) |A(k)|^2 * sum_k w_s(k) |B(k)|^2 )

and ``FSC(s) = 0`` where either sum of the denominator is zero. The sums run over the full
spectrum. The inputs are half spectra: every stored element is counted with its Friedel
multiplicity, 2 for the columns ``0 < x < W / 2`` whose mates are not stored, 1 for the
self-conjugate columns ``x = 0`` and (even width) ``x = W / 2`` which are stored with their
mates. For the half spectra of real arrays the result is therefore identical to the sum over
the full spectrum. (A stored element with a Nyquist component along an even axis and any other
non-zero component is past Nyquist, so the sign ambiguity of such components never matters.)

The conical ("anisotropic") version restricts the sums of row ``c`` to the elements inside the
double cone of axis ``d_c`` and half-angle ``cone_aperture``: those with
``|f . d_c| / (|f| |d_c|) >= cos(cone_aperture)``. The zero frequency is inside every cone.

Numerical details
-----------------
- Everything is computed in double precision, whatever the input: the frequencies, the weights,
  the products of the (converted) input values and the shell sums. The result is cast once, at
  the end, to the real precision of the input (float32 for complex64).
- The normalisation is ``sum_lr / sqrt(sum_ll) / sqrt(sum_rr)`` where both powers are above
  zero, else 0. There is no absolute floor: multiplying either input by a positive constant
  leaves the result unchanged (as long as the squared amplitudes are representable in double
  precision). A shell that holds nothing but rounding noise, such as the transform of a
  band-limited array, is *not* empty: its value is the correlation of that noise.
- The Nyquist cut-off keeps ``|f|^2 <= 0.25 * (1 + 1e-12)``, so that an element exactly at
  Nyquist off the axes (sizes 6, 10, ..) is kept whichever way its frequency rounds.
- A radius within 1e-9 of an integer is that integer, so that an element exactly on a shell
  does not leak a rounding-sized weight into the neighbouring shell.
- The cone test is ``|f . u| >= (cos(aperture) - 1e-12) * |f|`` with ``u`` the normalised
  direction: an element exactly on the axis is inside a cone of aperture 0. An element exactly
  on the surface of a cone is in or out as the rounding decides.

Differences from ``FSC.hpp`` as written
---------------------------------------
1. **Shells are sized from the logical shape.** The header sizes its output with ``n_shells``
   of the half shape and then writes up to shell ``min(D, H, W) // 2`` of the logical shape,
   out of bounds.
2. **Rank 1 and 2 work.** The header scales the radius by the smallest of ``(D, H, W)`` with
   the missing axes counted as 1, so that every element of an image or of a line falls in
   shell 0. Here the minimum is over the spatial axes of the given rank only. (:func:`n_shells`
   therefore no longer reads the dimensionality from the sizes: a spatial axis of size 1 gives
   a single shell; pass a lower rank instead.)
3. **Friedel weighting.** The header counts every stored element once, which is not the
   correlation over the full spectrum.
4. **The cone keeps what is inside it.** The header skips an element when
   ``|cos| > cos(aperture)``, that is when it is inside the cone, against its own comment.
5. **Cone directions are compared with frequency vectors**, signed and in cycles per pixel,
   for both layouts and for rectangular shapes. The header builds the direction of an element
   from its array index divided by the radius in shell units, which is the direction of the
   frequency only for a non-centred cube and non-negative ``kz`` and ``ky``. The directions
   are normalised here (the header uses them as given), and the zero frequency belongs to
   every cone by definition rather than through a not-a-number comparison.
6. **The denominator guard is relative.** The header divides by
   ``max(1e-6, sqrt(sum_ll * sum_rr))``, so that identical inputs of amplitude 1e-4 give 0.01.
7. **Double-precision sums and frequencies.** The header accumulates in the output precision
   and in the order the threads run, and takes the aperture as ``f32`` in one overload and
   ``f64`` in the other; its Nyquist cut-off is a floating-point comparison that flips for
   off-axis Nyquist elements.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import frequency_grid, rank_checked, rfft_shape
from ..fft.layout import Layout

__all__ = ["n_shells", "fsc_isotropic", "fsc_anisotropic"]

#: Relative slack of the Nyquist cut-off on ``|f| ** 2``.
NYQUIST_SLACK = 1e-12
#: A radius (in shells) closer than this to an integer is that integer.
RADIUS_SNAP = 1e-9
#: Slack of the cone test on the cosine.
CONE_SLACK = 1e-12


def _split_shape(shape: Sequence[int], rank) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(batch axes, spatial axes) of a logical shape."""
    shape = tuple(int(s) for s in shape)
    if len(shape) == 0 or any(s < 1 for s in shape):
        raise ValueError(f"empty shape detected: {shape}")
    if rank is not None and 1 <= int(rank) <= 3 and int(rank) > len(shape):
        raise ValueError(f"a rank of {rank} needs at least {rank} axes, but the shape is {shape}")
    r = rank_checked(shape, rank)
    return shape[:len(shape) - r], shape[len(shape) - r:]


def n_shells(shape: Sequence[int], *, rank: int | None = None) -> int:
    """Number of shells of the FSC of spectra of the logical ``shape``.

    ``min(spatial sizes) // 2 + 1``, the spatial axes being the last ``rank`` axes of ``shape``
    (the others are batch axes). ``rank`` is required for shapes of 2 or 3 axes and read from
    the ``B..DHW`` convention for 4 or more. Pass the logical shape, not the shape of the half
    spectrum.
    """
    return min(_split_shape(shape, rank)[1]) // 2 + 1


def _unit_directions(xp, cone_directions, rank: int):
    """Normalised cone directions as rows of ``rank`` host floats, (z, y, x) order."""
    cones = xp.asarray(cone_directions, dtype=np.float64)
    if cones.ndim == 1:
        cones = cones.reshape(1, -1)
    if cones.ndim != 2 or cones.shape[0] == 0 or cones.shape[1] not in (3, rank):
        raise ValueError(
            "the cone directions should be one (z, y, x) vector or an array of them (N, 3) "
            f"(or the last {rank} of these components for rank {rank}), "
            f"but got shape {tuple(cones.shape)}")
    norms = xp.sqrt((cones * cones).sum(axis=1))
    if not bool(xp.all(xp.isfinite(norms) & (norms > 0))):
        raise ValueError("the cone directions should be finite and not zero")
    units = cones / norms.reshape(-1, 1)
    # The components along axes the spectra do not have meet a zero frequency: they count in
    # the norm of the direction only.
    first = int(cones.shape[1]) - rank
    return [[float(units[c, first + i]) for i in range(rank)] for c in range(int(cones.shape[0]))]


def _launch_fsc(layout, lhs, rhs, shape, rank, cone_directions, cone_aperture):
    layout = Layout.parse(layout)
    if layout.has_layout_change or not layout.is_hx2hx:
        raise ValueError(f"the layout should be h2h or hc2hc, but got {layout}")
    xp = array_namespace(lhs, rhs)
    if lhs.dtype.kind != "c" or rhs.dtype.kind != "c":
        raise TypeError(f"the inputs should be complex, but got lhs:{lhs.dtype} and rhs:{rhs.dtype}")
    if lhs.dtype != rhs.dtype:
        raise TypeError(
            f"the two inputs should have the same dtype, but got lhs:{lhs.dtype} and rhs:{rhs.dtype}")
    out_real = real_dtype(lhs.dtype)

    shape = tuple(int(s) for s in shape)
    if lhs.size == 0 or rhs.size == 0:
        raise ValueError("empty array detected")
    batch, spatial = _split_shape(shape, rank)
    r = len(spatial)
    expected = rfft_shape(shape)
    if tuple(rhs.shape) != expected:
        raise ValueError(
            f"given the logical shape {shape}, the expected non-redundant shape is {expected}, "
            f"but got {tuple(rhs.shape)}")
    if tuple(lhs.shape) != tuple(rhs.shape):
        raise ValueError(
            "the two input arrays should have the same shape. Got "
            f"lhs:{tuple(lhs.shape)} and rhs:{tuple(rhs.shape)}")

    units = None
    if cone_directions is not None:
        units = _unit_directions(xp, cone_directions, r)
        aperture = float(cone_aperture)
        if not (math.isfinite(aperture) and aperture >= 0.0):
            raise ValueError(f"the cone aperture should be an angle >= 0 in radians, but got {aperture}")
        cos_threshold = math.cos(aperture) - CONE_SLACK

    min_size = min(spatial)
    max_shell = min_size // 2
    count = max_shell + 1
    half = rfft_shape(spatial)
    width = spatial[-1]

    # Frequency vector of every stored element, in cycles per pixel, in double precision.
    freqs = [g.astype(np.float64) / float(n) for g, n in zip(
        frequency_grid(spatial, xp=xp, rfft=True, centered=layout.is_xx2xc), spatial)]
    norm_sqd = freqs[0] * freqs[0]
    for f in freqs[1:]:
        norm_sqd = norm_sqd + f * f
    norm_sqd = xp.broadcast_to(norm_sqd, half)
    keep = norm_sqd <= 0.25 * (1.0 + NYQUIST_SLACK)
    norm = xp.sqrt(norm_sqd)

    # Radius in shells, and the linear split between the two neighbouring shells.
    radius = norm * float(min_size)
    nearest = xp.rint(radius)
    radius = xp.where(xp.abs(radius - nearest) <= RADIUS_SNAP, nearest, radius)
    radius_floor = xp.floor(radius)
    shell_low = xp.minimum(radius_floor, float(max_shell)).astype(xp.int64)
    shell_high = xp.minimum(shell_low + 1, max_shell)  # clamped: see the module docstring
    fraction_high = radius - radius_floor
    fraction_low = 1.0 - fraction_high

    # Friedel multiplicity of the stored columns, and the Nyquist cut-off.
    x = xp.arange(width // 2 + 1, dtype=xp.int64)
    multiplicity = 2.0 - ((x == 0) | (2 * x == width)).astype(np.float64)
    base_weight = xp.where(keep, multiplicity, 0.0)  # (spatial half shape), float64

    # The three products of every element, in double precision.
    n_batch = int(np.prod(batch, dtype=np.int64))
    a = lhs.reshape((n_batch,) + half)
    b = rhs.reshape((n_batch,) + half)
    a_re, a_im = a.real.astype(np.float64), a.imag.astype(np.float64)
    b_re, b_im = b.real.astype(np.float64), b.imag.astype(np.float64)
    values = (
        a_re * b_re + a_im * b_im,  # Re(lhs * conj(rhs))
        a_re * a_re + a_im * a_im,
        b_re * b_re + b_im * b_im,
    )

    size = n_batch * count
    offsets = (xp.arange(n_batch, dtype=xp.int64) * count).reshape((n_batch,) + (1,) * r)
    indices = tuple(xp.broadcast_to(shell + offsets, a.shape).ravel()
                    for shell in (shell_low, shell_high))

    def reduce(weight):
        """The normalised shells (n_batch, count), float64, for the element weights ``weight``."""
        sums = [xp.zeros(size, dtype=np.float64) for _ in values]
        for index, fraction in zip(indices, (fraction_low, fraction_high)):
            w = weight * fraction
            for total, value in zip(sums, values):
                total += xp.bincount(index, weights=(value * w).ravel(), minlength=size)
        numerator, power_lhs, power_rhs = sums
        valid = (power_lhs > 0) & (power_rhs > 0)
        quotient = (numerator / xp.sqrt(xp.where(valid, power_lhs, 1.0))
                    / xp.sqrt(xp.where(valid, power_rhs, 1.0)))
        return xp.where(valid, quotient, 0.0).reshape(n_batch, count)

    if units is None:
        output = reduce(base_weight).reshape(batch + (count,))
        return xp.ascontiguousarray(output.astype(out_real))

    rows = []
    for unit in units:
        dot = freqs[0] * unit[0]
        for f, u in zip(freqs[1:], unit[1:]):
            dot = dot + f * u
        # |cos(angle)| >= cos(aperture), without dividing: true at the zero frequency.
        inside = xp.abs(dot) >= cos_threshold * norm
        rows.append(reduce(xp.where(inside, base_weight, 0.0)))
    output = xp.stack(rows, axis=1).reshape(batch + (len(rows), count))
    return xp.ascontiguousarray(output.astype(out_real))


def fsc_isotropic(layout, lhs, rhs, shape: Sequence[int], *, rank: int | None = None):
    """Fourier shell correlation between two half spectra, over the full spectrum.

    Parameters
    ----------
    layout:
        ``"h2h"`` or ``"hc2hc"`` (or ``"h"``, ``"hc"``): whether the inputs are centred.
    lhs, rhs:
        Half spectra ``(B.., [D, [H,]] W // 2 + 1)`` of the same shape and complex dtype. They
        are taken to be the half transforms of real arrays.
    shape:
        Logical shape of the inputs, batch axes included.
    rank:
        1, 2 or 3: the number of trailing axes of a spectrum. Required for shapes of 2 or 3
        axes; read from the ``B..DHW`` convention for 4 or more.

    Returns
    -------
    A new real array ``(B.., n_shells(shape))`` of the real precision of the inputs. Shell
    ``s`` is centred on ``s / min(spatial sizes)`` cycles per pixel. A shell without power in
    either input is 0.

    See the module docstring for the definition (linear shell splitting, Friedel weighting,
    Nyquist cut-off) and for how this differs from noa's ``FSC.hpp``.
    """
    return _launch_fsc(layout, lhs, rhs, shape, rank, None, None)


def fsc_anisotropic(layout, lhs, rhs, shape: Sequence[int], cone_directions, cone_aperture, *,
                    rank: int | None = None):
    """Conical Fourier shell correlation between two half spectra, one row per cone.

    Parameters
    ----------
    layout, lhs, rhs, shape, rank:
        As for :func:`fsc_isotropic`.
    cone_directions:
        Axes of the cones, ``(N, 3)`` in ``(z, y, x)`` order, or one vector. They need not be
        normalised; a zero vector is refused. For spectra of rank 1 or 2, vectors of ``rank``
        components (the last ones of ``(z, y, x)``) are accepted too; with three components,
        those along the missing axes only tilt the cone axis out of the spectrum.
    cone_aperture:
        Half-angle of the cones, in radians, measured from the cone axis; the same for every
        cone. 0 keeps the elements exactly on the axis; pi / 2 or more keeps everything.

    Returns
    -------
    A new real array ``(B.., N, n_shells(shape))`` of the real precision of the inputs. Row
    ``c`` is the FSC over the elements of the full spectrum inside the double cone ``c``:
    ``|cos(angle between the frequency vector and the axis)| >= cos(cone_aperture)``. The zero
    frequency is inside every cone.
    """
    if cone_directions is None:
        raise TypeError("fsc_anisotropic needs the directions of the cones")
    return _launch_fsc(layout, lhs, rhs, shape, rank, cone_directions, cone_aperture)
