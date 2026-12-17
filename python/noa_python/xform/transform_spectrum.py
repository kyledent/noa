# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/TransformSpectrum.hpp.
"""Rotate and scale 2-D and 3-D spectra, with an optional real-space shift.

For every frequency ``f`` of the output (normalised, cycles per pixel, ``(z, y, x)`` order) the
functions compute ``inverse_rotation @ f`` and interpolate the input spectrum there:

    output(f) = input(inverse_rotation @ f) * exp(-2 pi i dot(post_shift, f))

**The matrix is the inverse transform**, as for the real-space ``transform_2d/3d``: it maps output
frequencies to input frequencies. It is a linear ``R x R`` matrix (no translation), applied about
the zero frequency, to *normalised* frequencies, so a rotation of a rectangular spectrum is a
rotation of the image and not of its index grid.

- For a rotation ``A`` of the image about its origin (the real-space index 0), pass
  ``inverse(A)``, e.g. ``geometry.rotate(-angle)`` to turn the image by ``+angle`` (``x`` towards
  ``y``): the spectrum of a rotated image is the rotated spectrum.
- For a real-space linear map ``A`` in general (image ``g(r) = f(inverse(A) @ r)``), the spectrum
  is ``G(k) = |det A| F(transpose(A) @ k)``: pass ``transpose(A)``, which is ``inverse(A)`` only
  for rotations, and scale the result by ``|det A|`` yourself. noa's tests build the matrix as
  ``inverse(rotate(a) @ scale(1 / s))`` for an image rotated by ``a`` and scaled by ``s``.
- To rotate about another point ``c``, shift the image by ``-c`` first (``signal.phase_shift``)
  and pass ``post_shifts=c``: the post-shift is a real-space shift, in pixels, applied after the
  rotation as the phase ramp of ``signal.phase_shift`` (positive moves the content towards
  higher indices), evaluated at the frequencies of the *output*.

Frequencies above ``fftfreq_cutoff`` (``dot(f, f) > cutoff ** 2``) are set to zero in the
output. The interpolation, the handling of the half layouts and of the edges of the spectrum
are those of ``interpolation_spectrum.interpolate_spectrum``; nothing is read periodically, so
the content of a spectrum rotated beyond its own edges is lost (zero).

Precision, as in noa: the dtype of the matrices (float32, or else float64) is the precision of
the frequencies and of the phase before it is cast to the precision of the data; the weights
and the sum are computed in the precision of the data.

A ``Texture`` as input is read with its own method (``interp`` is then ignored, as in noa) and
must have a ZERO border; a hardware texture is read as noa reads one, see
``Texture.interpolate_spectrum``.

Not ported: quaternions as rotations, and the real output of a complex input (the power spectrum:
take ``abs(output) ** 2``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..backend import array_namespace, is_cupy, real_dtype
from ..fft.frequency import frequency_grid, rfft_shape
from ..fft.layout import Layout
from .interpolation import Interp
from .interpolation_spectrum import interpolate_spectrum


def _is_array(a) -> bool:
    return hasattr(a, "dtype") and hasattr(a, "shape")


def _rotation_elements(xp, rotations, rank: int):
    """The matrices as ``element(r, c)``, with their batch shape and the coordinate type."""
    host_single = False
    if is_cupy(rotations):
        if xp is np:
            raise TypeError("NumPy and CuPy arrays cannot be mixed in one call")
    elif xp is not np:
        # A single matrix is a parameter, like noa's Mat, and may live on the host. An array of
        # matrices is data and has to be on the device of the input, as in noa.
        rotations = np.asarray(rotations)
        if rotations.ndim != 2:
            raise TypeError("an array of matrices should be a CuPy array, like the input")
        host_single = True
    else:
        rotations = np.asarray(rotations)
    if rotations.ndim < 2 or tuple(rotations.shape[-2:]) != (rank, rank):
        raise ValueError(
            f"a {rank}-D spectrum transform needs {rank}x{rank} matrices, but got shape {tuple(rotations.shape)}"
        )
    if rotations.dtype != np.float32:
        rotations = rotations.astype(np.float64)
    batch = tuple(int(s) for s in rotations.shape[:-2])
    ct = rotations.dtype.type

    if host_single:
        def element(r, c):
            return ct(rotations[r, c])
    else:
        def element(r, c):
            return rotations[..., r, c].reshape(batch + (1,) * rank)

    return element, batch, ct


def _shift_elements(xp, shifts, rank: int, ct, is_complex: bool):
    """The post-shifts as ``element(axis)`` with their batch shape, or ``(None, ())`` when there
    is nothing to apply: no shift, one zero vector, an empty array, or a real input."""
    if shifts is None or not is_complex:
        return None, ()
    if _is_array(shifts) and shifts.ndim >= 2:
        if array_namespace(shifts) is not xp:
            raise TypeError("an array of shifts should be of the same kind as the input (NumPy or CuPy)")
        if shifts.size == 0:
            return None, ()
        vectors = shifts.astype(ct, copy=False)
        host_single = False
    else:
        host = np.asarray(shifts.tolist() if _is_array(shifts) else shifts, dtype=ct)
        if host.size == 0:
            return None, ()
        if host.ndim == 1:
            if not np.any(host != 0):  # noa: shifts.any_ne(0)
                return None, ()
            vectors, host_single = host, True
        else:  # nested sequences of vectors: placed where the work runs
            vectors, host_single = xp.asarray(host), False
    if vectors.shape[-1] != rank:
        raise ValueError(f"a {rank}-D spectrum transform needs shifts of {rank} values, but got {vectors.shape[-1]}")
    batch = tuple(int(s) for s in vectors.shape[:-1])

    if host_single:
        def element(axis):
            return ct(vectors[axis])
    else:
        def element(axis):
            return vectors[..., axis].reshape(batch + (1,) * rank)

    return element, batch


def _check_batch(what: str, batch, out_batch):
    try:
        ok = np.broadcast_shapes(batch, out_batch) == out_batch
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"the batch axes of the {what}, {batch}, do not broadcast to those of the output, {out_batch}")


def transform_spectrum(
    layout: Layout | str,
    input,
    shape: Sequence[int],
    inverse_rotations,
    post_shifts=None,
    *,
    rank: int,
    interp: Interp | str = Interp.LINEAR,
    fftfreq_cutoff: float = 0.5,
):
    """Apply one or several 2-D or 3-D transforms to (r)FFTs (noa ``transform_spectrum``).

    Parameters
    ----------
    layout:
        Layouts of the input and of the output, e.g. ``"hc2h"``. Every layout and remap is
        supported; a single name (``"hc"``) means both are the same.
    input:
        Spectra ``(Bi.., H, Wi)`` (``rank=2``) or ``(Bi.., D, H, Wi)`` (``rank=3``) in the input
        layout; complex64/128, or float32/64 (e.g. power spectra). It has as many axes as
        ``shape``; a batch axis of size 1 is broadcast. Or a ``Texture`` holding them.
    shape:
        Logical shape of the input and of the output (the shape of the real-space arrays),
        batch axes of the output included: ``(Bo.., [D,] H, W)``.
    inverse_rotations:
        ``R x R`` inverse rotation/scaling matrices in ``(z, y, x)`` order, ``R = rank``: one
        matrix, or an array ``(Bm.., R, R)`` whose batch axes broadcast to ``Bo..``. Their dtype
        (float32, or else float64) is the precision of the frequency arithmetic. A single
        matrix may be a NumPy array (or nested sequence) whatever the input is; an array of
        matrices must be of the same kind as the input.
    post_shifts:
        Real-space shift(s), in pixels, ``(z, y, x)`` order, applied as a phase ramp after the
        transformation: one vector of ``R`` values or an array ``(Bs.., R)`` whose batch axes
        broadcast to ``Bo..``. ``None``, one zero vector or an empty array: no shift. Ignored
        for a real input, as in noa.
    rank:
        2 or 3.
    interp:
        Interpolation method (default LINEAR); every method is supported. CUBIC_BSPLINE does
        not prefilter.
    fftfreq_cutoff:
        Highest output frequency to compute, in cycles per pixel, clamped to ``[0, 0.5]``.
        Output frequencies beyond it are zero.

    Returns
    -------
    A new array ``(Bo.., [D,] H, Wo)`` in the output layout, of the dtype of ``input``.

    See the module docstring for the direction of the transform and the sign of the shift.
    """
    if rank not in (2, 3):
        raise ValueError(f"rank should be 2 or 3, but got {rank}")
    layout = Layout.parse(layout)
    xp = array_namespace(input)
    is_texture = getattr(input, "_is_texture", False)
    if is_texture:
        if input.rank != rank:
            raise ValueError(f"a {input.rank}-D texture cannot be the input of a {rank}-D transform")
        input.require_zero_border()
        interp = input.interp
    else:
        interp = Interp.parse(interp)
    shape = tuple(int(s) for s in shape)
    if len(shape) < rank or any(s <= 0 for s in shape):
        raise ValueError(f"shape should have {rank} or more positive entries, but got {shape}")
    if input.size == 0:
        raise ValueError("empty array detected")
    real = real_dtype(input.dtype)
    is_complex = input.dtype.kind == "c"
    if input.ndim != len(shape):
        raise ValueError(
            f"the input should have as many axes as the logical shape {shape}, but got {input.ndim}"
        )
    n_batch = len(shape) - rank
    out_batch, shape_r = shape[:n_batch], shape[n_batch:]
    in_batch = tuple(int(s) for s in input.shape[:n_batch])
    _check_batch("input", in_batch, out_batch)
    in_physical = rfft_shape(shape_r) if layout.is_hx2xx else shape_r
    if tuple(int(s) for s in input.shape[n_batch:]) != in_physical:
        raise ValueError(
            f"the input shape does not match the logical shape: got {tuple(input.shape)} "
            f"and {shape}, rfft={layout.is_hx2xx}"
        )
    is_dst_rfft = layout.is_xx2hx
    out_physical = rfft_shape(shape_r) if is_dst_rfft else shape_r

    element, matrix_batch, ct = _rotation_elements(xp, inverse_rotations, rank)
    _check_batch("matrices", matrix_batch, out_batch)
    shift, shift_batch = _shift_elements(xp, post_shifts, rank, ct, is_complex)
    if shift is not None:
        _check_batch("shifts", shift_batch, out_batch)

    # The normalised frequency of every output element, one broadcastable array per axis.
    frequency = frequency_grid(shape_r, xp=xp, rfft=is_dst_rfft, centered=layout.is_xx2xc)
    f_shape = [ct(n) for n in shape_r]
    fftfreq = [k.astype(ct) / n for k, n in zip(frequency, f_shape)]

    cutoff = ct(min(max(float(fftfreq_cutoff), 0.0), 0.5))
    cutoff_sqd = cutoff * cutoff
    fftfreq_sqd = fftfreq[0] * fftfreq[0]
    for f in fftfreq[1:]:
        fftfreq_sqd = fftfreq_sqd + f * f
    beyond_cutoff = fftfreq_sqd > cutoff_sqd

    # rotated = inverse_rotation @ fftfreq, a left fold over the columns (noa's dot), then back
    # to a frequency in samples.
    components = []
    for r in range(rank):
        acc = element(r, 0) * fftfreq[0]
        for c in range(1, rank):
            acc = acc + element(r, c) * fftfreq[c]
        components.append(xp.broadcast_to(acc * f_shape[r], matrix_batch + out_physical))
    coordinates = xp.stack(components, axis=-1)  # (Bm.., [D,] H, Wo, R)

    if not matrix_batch:
        value = interpolate_spectrum(layout, input, coordinates, shape_r, interp)
    else:
        # One matrix per batch element: align the two sets of batch axes on the right.
        coordinates = coordinates.reshape((1,) * (n_batch - len(matrix_batch)) + tuple(coordinates.shape))
        value = interpolate_spectrum(layout, input, coordinates, shape_r, interp, per_batch=True)

    if shift is not None:
        # A post-shift: the phase is computed at the frequencies of the output, in the
        # precision of the matrices, and cast to the precision of the data before sincos.
        two_pi = ct(2) * ct(np.pi)
        phase = None
        for axis in range(rank):
            term = (two_pi * shift(axis)) * fftfreq[axis]
            phase = term if phase is None else phase + term
        phase = (-phase).astype(real)
        factor = xp.empty(phase.shape, dtype=input.dtype)
        factor.real = xp.cos(phase)
        factor.imag = xp.sin(phase)
        value = value * factor

    value = xp.where(beyond_cutoff, input.dtype.type(0), value)
    out_shape = out_batch + out_physical
    if tuple(value.shape) != out_shape:
        value = xp.broadcast_to(value, out_shape)
    return xp.ascontiguousarray(value).astype(input.dtype, copy=False)


def transform_spectrum_2d(
    layout: Layout | str,
    input,
    shape: Sequence[int],
    inverse_rotations,
    post_shifts=None,
    *,
    interp: Interp | str = Interp.LINEAR,
    fftfreq_cutoff: float = 0.5,
):
    """Apply one or several 2-D transforms to 2-D (r)FFTs: :func:`transform_spectrum` with ``rank=2``.

    ``inverse_rotations`` are 2x2 ``(y, x)`` matrices mapping output to input frequencies.
    """
    return transform_spectrum(
        layout, input, shape, inverse_rotations, post_shifts, rank=2, interp=interp,
        fftfreq_cutoff=fftfreq_cutoff,
    )


def transform_spectrum_3d(
    layout: Layout | str,
    input,
    shape: Sequence[int],
    inverse_rotations,
    post_shifts=None,
    *,
    interp: Interp | str = Interp.LINEAR,
    fftfreq_cutoff: float = 0.5,
):
    """Apply one or several 3-D transforms to 3-D (r)FFTs: :func:`transform_spectrum` with ``rank=3``.

    ``inverse_rotations`` are 3x3 ``(z, y, x)`` matrices mapping output to input frequencies.
    """
    return transform_spectrum(
        layout, input, shape, inverse_rotations, post_shifts, rank=3, interp=interp,
        fftfreq_cutoff=fftfreq_cutoff,
    )
