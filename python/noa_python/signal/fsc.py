# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/FSC.hpp.
"""Fourier shell correlation between two half spectra (noa ``fsc_isotropic``, ``fsc_anisotropic``).

The header this is ported from is excluded from noa's build (it carries a FIXME saying so) and
noa has no test for it. The port follows the source **as it is written**, including several
behaviours that look unintended; they are listed below and pinned by the tests, so that a later
decision to change one is a visible change. Read this list before relying on the functions.

What is computed (noa ``FSCIsotropic``). Every stored element of the half spectrum, of integer
frequency ``(kz, ky, kx)`` and normalised frequency ``f = (kz / D, ky / H, kx / W)``, is

- skipped if ``|f| ** 2 > 0.25`` (past Nyquist);
- otherwise split between the shells ``floor(radius)`` and ``min(floor(radius) + 1, last)``,
  ``radius = |f| * min(D, H, W)``, with the linear weights ``1 - t`` and ``t``,
  ``t = radius - floor(radius)``. The second shell is clamped, so the last shell receives both
  halves of the elements at its radius.

Three weighted sums are kept per shell: ``Re(lhs * conj(rhs))``, ``|lhs| ** 2`` and
``|rhs| ** 2``. The result is ``sum_lr / max(1e-6, sqrt(sum_ll * sum_rr))``.

Shells. There are ``n_shells(shape) = min(D, H, W) // 2 + 1`` shells for a volume; shell ``k``
is centred on the frequency ``k / min(D, H, W)`` cycles per pixel, so that the frequencies are
normalised and a rectangular volume can be passed.

Behaviours of the source that are reproduced (see the tests of the same names):

1. **No Friedel weighting.** Every stored element counts once. The elements with
   ``0 < kx < Nyquist`` stand for two elements of the full spectrum, those of the ``kx = 0``
   plane (and of the ``kx`` Nyquist plane of an even width) are stored with their mates, so
   the result is not the FSC over the full spectrum.
2. **The denominator has an absolute floor of 1e-6.** The result depends on the scale of the
   inputs: spectra whose shell power is below 1e-6 (easily the case with the default
   ``Norm.FORWARD`` scaling of small values) give an FSC below 1 for identical inputs. An empty
   shell is 0.
3. **Spectra of rank 1 and 2 collapse into the first shell.** The radius is scaled by the
   smallest of ``(D, H, W)`` with the missing axes counted as 1, so for an image or a line
   every element lands in shell 0 and the other shells are 0. Only rank 3 is meaningful.
4. **Anisotropic: the cone test is inverted.** An element is skipped when
   ``|cos(angle to the cone axis)| > cos(aperture)``, that is when it is *inside* the double
   cone. A row of the result is the FSC of the elements outside its cone.
5. **Anisotropic: the direction of an element is built from its array index**, not from its
   frequency, divided by the radius in shell units. It is the direction of the frequency only
   for a non-centred cube and non-negative ``kz`` and ``ky``. At a zero radius the direction is
   not a number, the comparison is false and the element is kept in every cone.
6. **Anisotropic: the aperture goes through single precision** (the returning overload of noa
   takes an ``f32``).

One thing cannot be reproduced: noa sizes its output with ``n_shells`` of the *half* shape
while the reduction writes up to shell ``min(D, H, W) // 2`` of the *logical* shape, which is
out of bounds for a cube. Here the number of shells comes from the logical shape; the two agree
whenever noa's write is in bounds.

Precision. As in noa, the frequencies, the radius and the weights are computed in the real
precision of the input for the isotropic FSC, and in the precision of the cone directions for
the anisotropic one. Unlike noa, which adds every contribution to the output in the output
precision and in the order the threads run, the sums are accumulated in double precision and
cast once, before the normalisation, which is done in the output precision.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import frequency_grid, rank_checked, rfft_shape, shape_rank
from ..fft.layout import Layout

__all__ = ["n_shells", "fsc_isotropic", "fsc_anisotropic"]

#: noa ``FSCNormalization::EPSILON``, the floor of the denominator.
EPSILON = 1e-6


def _spectrum_shape(shape: Sequence[int], rank) -> tuple[tuple[int, ...], tuple[int, int, int]]:
    """(batch axes, (D, H, W)) of a logical shape; the axes a rank does not have are 1."""
    shape = tuple(int(s) for s in shape)
    if rank is not None and 1 <= int(rank) <= 3 and int(rank) > len(shape):
        raise ValueError(f"a rank of {rank} needs at least {rank} axes, but the shape is {shape}")
    r = rank_checked(shape, rank)
    split = len(shape) - r
    return shape[:split], (1,) * (3 - r) + shape[split:]


def _n_shells_dhw(dhw: tuple[int, int, int]) -> int:
    # noa switches on the number of dimensions of a (B)DHW shape, which it reads from the sizes.
    ndim = shape_rank(dhw)
    if ndim == 3:
        return min(dhw) // 2 + 1
    if ndim == 2:
        return min(dhw[1:]) // 2 + 1
    return (dhw[2] if dhw[2] > 1 else dhw[1]) // 2 + 1


def n_shells(shape: Sequence[int], *, rank: int | None = None) -> int:
    """Number of shells of the FSC of spectra of the logical ``shape`` (noa ``n_shells``).

    ``min(D, H, W) // 2 + 1`` for a volume, ``min(H, W) // 2 + 1`` for an image and
    ``W // 2 + 1`` for a line. As in noa the dimensionality is read from the sizes of the
    ``(D, H, W)`` axes: a volume with a depth of 1 is an image. ``rank`` only says how many
    trailing axes of ``shape`` belong to a spectrum (the others are batch axes).

    Pass the logical shape, not the shape of the half spectrum (see the module docstring).
    """
    return _n_shells_dhw(_spectrum_shape(shape, rank)[1])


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
    if lhs.size == 0 or rhs.size == 0 or len(shape) == 0 or any(s < 1 for s in shape):
        raise ValueError("empty array detected")
    batch, dhw = _spectrum_shape(shape, rank)
    expected = rfft_shape(shape)
    if tuple(rhs.shape) != expected:
        raise ValueError(
            f"given the logical shape {shape}, the expected non-redundant shape is {expected}, "
            f"but got {tuple(rhs.shape)}")
    if tuple(lhs.shape) != tuple(rhs.shape):
        raise ValueError(
            "the two input arrays should have the same shape. Got "
            f"lhs:{tuple(lhs.shape)} and rhs:{tuple(rhs.shape)}")

    # Coordinate precision. noa: the real type of the output (isotropic), the value type of
    # the cone directions (anisotropic).
    cones = None
    if cone_directions is None:
        ct = out_real.type
    else:
        cones = xp.asarray(cone_directions)
        if cones.ndim == 1:
            cones = cones.reshape(1, -1)
        if cones.ndim != 2 or cones.shape[0] == 0 or cones.shape[1] != 3:
            raise ValueError(
                "the cone directions should be one (z, y, x) vector or an array of them (N, 3), "
                f"but got shape {tuple(cones.shape)}")
        ct = (cones.dtype if cones.dtype in (np.dtype(np.float32), np.dtype(np.float64))
              else np.dtype(np.float64)).type
        cones = cones.astype(ct, copy=False)
        # noa: the returning overload takes the aperture as f32; the cosine is taken in the
        # coordinate precision.
        cos_aperture = np.cos(ct(np.float32(cone_aperture)))

    count = _n_shells_dhw(dhw)
    min_size = min(dhw)
    max_shell = min_size // 2

    # Normalised frequency of every stored element (noa: index2frequency times 1 / shape).
    centered = layout.is_xx2xc
    fz, fy, fx = (g.astype(ct) * (ct(1) / ct(n))
                  for g, n in zip(frequency_grid(dhw, xp=xp, rfft=True, centered=centered), dhw))
    radius_sqd = fz * fz + fy * fy + fx * fx
    keep = ~(radius_sqd > ct(0.25))  # noa: "if (radius_sqd > 0.25) return;"
    radius = xp.sqrt(radius_sqd) * ct(min_size)
    radius_floor = xp.floor(radius)

    # Lerp weights, in the real precision of the input.
    shell_low = xp.where(keep, radius_floor, ct(0)).astype(xp.int64)
    shell_high = xp.minimum(shell_low + 1, max_shell)  # clamped
    fraction_high = (radius - radius_floor).astype(out_real, copy=False)
    fraction_low = out_real.type(1) - fraction_high

    # Preliminary values, in the precision of the input.
    n_batch = int(np.prod(batch, dtype=np.int64))
    half = rfft_shape(dhw)
    a = lhs.reshape((n_batch,) + half)
    b = rhs.reshape((n_batch,) + half)
    a_re, a_im, b_re, b_im = a.real, a.imag, b.real, b.imag
    values = (
        a_re * b_re + a_im * b_im,  # noa dot(lhs, rhs) = Re(lhs * conj(rhs))
        a_re * a_re + a_im * a_im,  # noa abs_squared
        b_re * b_re + b_im * b_im,
    )

    size = n_batch * count
    offsets = (xp.arange(n_batch, dtype=xp.int64) * count).reshape(n_batch, 1, 1, 1)
    zero = out_real.type(0)
    floor = out_real.type(EPSILON)

    def reduce(mask):
        """The normalised shells (n_batch, count) of the elements where ``mask``."""
        sums = [xp.zeros(size, dtype=np.float64) for _ in values]
        for shell, fraction in ((shell_low, fraction_low), (shell_high, fraction_high)):
            weight = xp.where(mask, fraction, zero)
            index = xp.broadcast_to(shell + offsets, a.shape).ravel()
            for total, value in zip(sums, values):
                total += xp.bincount(index, weights=(value * weight).ravel(), minlength=size)
        numerator, denominator_lhs, denominator_rhs = (s.astype(out_real) for s in sums)
        # noa FSCNormalization: output /= max(EPSILON, sqrt(lhs * rhs)), in the output precision.
        denominator = xp.maximum(xp.sqrt(denominator_lhs * denominator_rhs), floor)
        return (numerator / denominator).astype(out_real, copy=False).reshape(n_batch, count)

    if cones is None:
        return xp.ascontiguousarray(reduce(keep).reshape(batch + (count,)))

    # noa: normalized_direction = Vec(z, y, x) / radius, with the array indices.
    iz, iy, ix = (xp.arange(n, dtype=xp.int64).astype(ct).reshape(
        (1,) * i + (-1,) + (1,) * (2 - i)) for i, n in enumerate(half))
    rows = []
    with np.errstate(all="ignore"):  # a zero radius divides by zero; reproduced, see the docstring
        dz, dy, dx = iz / radius, iy / radius, ix / radius
        for c in range(int(cones.shape[0])):
            cos_angle = dz * cones[c, 0] + dy * cones[c, 1] + dx * cones[c, 2]
            skipped = xp.abs(cos_angle) > cos_aperture  # noa: "continue"
            rows.append(reduce(keep & ~skipped))
    output = xp.stack(rows, axis=1)  # (n_batch, n_cones, count)
    return xp.ascontiguousarray(output.reshape(batch + (len(rows), count)))


def fsc_isotropic(layout, lhs, rhs, shape: Sequence[int], *, rank: int | None = None):
    """Isotropic Fourier shell correlation between two half spectra.

    Parameters
    ----------
    layout:
        ``"h2h"`` or ``"hc2hc"`` (or ``"h"``, ``"hc"``): whether the inputs are centred.
    lhs, rhs:
        Half spectra ``(B.., D, H, W // 2 + 1)`` of the same shape and complex dtype.
    shape:
        Logical shape of the inputs, batch axes included.
    rank:
        The number of trailing axes of a spectrum. Required for shapes of 2 or 3 axes; read
        from the ``B..DHW`` convention for 4 or more. Only rank 3 gives a meaningful result
        (module docstring, point 3).

    Returns
    -------
    A new real array ``(B.., n_shells(shape))`` of the real precision of the inputs. Shell ``k``
    is centred on ``k / min(D, H, W)`` cycles per pixel.

    See the module docstring for the definition and for the behaviours inherited from noa (no
    Friedel weighting, the absolute floor of the denominator).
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
        Directions of the cones, ``(N, 3)`` in ``(z, y, x)`` order (or one vector). They are
        used as given: noa expects them normalised and does not normalise them. Their dtype
        (float32 or float64; anything else, Python numbers included, counts as float64) is the
        precision of the frequency arithmetic.
    cone_aperture:
        Aperture of the cones, in radians, the same for every cone.

    Returns
    -------
    A new real array ``(B.., N, n_shells(shape))`` of the real precision of the inputs.

    As written in noa, and reproduced here, a row holds the elements **outside** its cone, and
    the direction of an element is taken from its array index (module docstring, points 4
    to 6). The result is the conical FSC one expects only after these are settled upstream.
    """
    if cone_directions is None:
        raise TypeError("fsc_anisotropic needs the directions of the cones")
    return _launch_fsc(layout, lhs, rhs, shape, rank, cone_directions, cone_aperture)
