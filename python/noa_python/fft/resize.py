# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/fft/Resize.hpp.
"""Crop or zero-pad spectra, which resamples the real-space array."""
from __future__ import annotations

from typing import Sequence

from ..backend import array_namespace
from .frequency import frequency2index, index2frequency, rank_checked, rfft_shape
from .layout import Layout


def _axis_map(xp, n_small: int, n_large: int, *, centered: bool, half_width: bool):
    """Indices, along an axis of the larger spectrum, of the samples the smaller one keeps."""
    if half_width:  # last axis of a half transform: index == frequency, low frequencies first
        return xp.arange(n_small // 2 + 1)
    idx = xp.arange(n_small)
    if centered:
        return idx + abs(n_large // 2 - n_small // 2)
    return xp.where(idx < (n_small + 1) // 2, idx, idx + (n_large - n_small))


def _symmetrize(xp, plane, paired_axes, sizes, *, centered: bool):
    """Conjugate-average the Hermitian pairs of ``plane`` along ``paired_axes``.

    The pair of frequency ``f`` is ``-f``, except at the Nyquist frequency ``-n / 2`` of an
    even-sized axis, which is its own pair. An element that is its own pair along every axis
    ends up real.
    """
    pair = plane
    for axis, n in zip(paired_axes, sizes):
        idx = xp.arange(n)
        freq = index2frequency(idx, n, centered=centered)
        nyquist = -((n + 1) // 2) if n % 2 == 0 else None  # odd axes have no self-paired Nyquist
        freq_pair = -freq if nyquist is None else xp.where(freq == nyquist, freq, -freq)
        pair = xp.take(pair, frequency2index(freq_pair, n, centered=centered), axis=axis)
    if xp.iscomplexobj(plane):
        pair = xp.conj(pair)
    return (plane + pair) / plane.real.dtype.type(2)


def resize(
    layout: Layout | str,
    x,
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    *,
    rank: int | None = None,
    correct_nyquist: bool = False,
):
    """Crop or zero-pad FFT(s).

    Parameters
    ----------
    layout:
        ``"h"``, ``"hc"``, ``"f"`` or ``"fc"``: the layout of both the input and the output.
    x:
        Spectrum of shape ``(B.., R)``; the last ``rank`` axes are ``W``, ``HW`` or ``DHW``.
    input_shape, output_shape:
        Logical shapes of the input and output, batch axes included. Every transformed axis
        must shrink (crop) or every one must grow (pad); the batch axes cannot change.
    rank:
        Number of trailing axes that are transformed. Required for 2-D and 3-D arrays.
    correct_nyquist:
        For rank 2 or 3, after cropping an axis to a new even size, restore the Hermitian
        symmetry of the new Nyquist planes by conjugate-averaging the Hermitian pairs. Without
        it, the inverse real transform of the result is implementation-defined.

    Returns
    -------
    A new array of the same dtype as ``x``, with the physical shape that ``output_shape`` has
    in ``layout``.
    """
    layout = Layout.parse(layout)
    if layout.has_layout_change:
        raise ValueError(f"resize needs the same input and output layout, but got {layout}")
    xp = array_namespace(x)
    input_shape = tuple(int(s) for s in input_shape)
    output_shape = tuple(int(s) for s in output_shape)
    if len(input_shape) != x.ndim or len(output_shape) != x.ndim:
        raise ValueError("input_shape and output_shape should have one entry per axis of the input")
    if x.size == 0:
        raise ValueError("empty array detected")

    is_full = layout.is_fx2xx
    centered = layout.is_xc2xx
    expected = input_shape if is_full else rfft_shape(input_shape)
    if tuple(x.shape) != expected:
        raise ValueError(
            f"given the {layout} layout, the input spectrum is expected to have a physical shape of "
            f"{expected}, but got {tuple(x.shape)}"
        )
    if input_shape == output_shape:
        return x.copy()

    if all(i >= o for i, o in zip(input_shape, output_shape)):
        crop = True
    elif all(i <= o for i, o in zip(input_shape, output_shape)):
        crop = False
    else:
        raise ValueError(
            f"cannot crop and pad at the same time, but got input:shape={input_shape} "
            f"and output:shape={output_shape}"
        )

    ndim = x.ndim
    rank = rank_checked(output_shape, rank)
    first = ndim - rank
    if input_shape[:first] != output_shape[:first]:
        raise ValueError(
            f"the batch dimensions cannot be resized, but got rank={rank}, "
            f"input_shape={input_shape}, output_shape={output_shape}"
        )

    out = x
    for axis in range(first, ndim):
        n_in, n_out = input_shape[axis], output_shape[axis]
        half_width = (not is_full) and axis == ndim - 1
        if n_in == n_out:
            continue
        idx = _axis_map(xp, min(n_in, n_out), max(n_in, n_out), centered=centered, half_width=half_width)
        if crop:
            out = xp.take(out, idx, axis=axis)
        else:
            padded_shape = list(out.shape)
            padded_shape[axis] = n_out // 2 + 1 if half_width else n_out
            padded = xp.zeros(padded_shape, dtype=out.dtype)
            padded[(slice(None),) * axis + (idx,)] = out
            out = padded
    if out is x:
        out = x.copy()

    if correct_nyquist and crop and rank >= 2:
        out = xp.ascontiguousarray(out)
        _correct_nyquist(xp, out, input_shape, output_shape, rank, is_full=is_full, centered=centered)
    return out


def _correct_nyquist(xp, out, input_shape, output_shape, rank, *, is_full: bool, centered: bool):
    """Restore the Hermitian symmetry of the Nyquist planes created by cropping. In place."""
    ndim = out.ndim
    w, h = ndim - 1, ndim - 2

    def cropped_to_even(axis):
        return output_shape[axis] % 2 == 0 and input_shape[axis] > output_shape[axis]

    # Width: the plane at x = Nyquist, paired along every other transformed axis. The corrections of a half
    # transform along the height and depth, below, rely on this plane being corrected. If the width is even but
    # not cropped, the plane is only wrong where it meets the new y or z Nyquist.
    correct_nyquist_x = cropped_to_even(w)
    if not is_full and output_shape[w] % 2 == 0:
        correct_nyquist_x = correct_nyquist_x or any(
            output_shape[a] > 1 and cropped_to_even(a) for a in range(ndim - rank, w)
        )
    if correct_nyquist_x:
        # Half transforms are never centred along the width, so Nyquist is the last column. A full
        # centred transform has its zero frequency at width // 2 and Nyquist at index 0.
        if is_full:
            nyquist_x = int(frequency2index(-(output_shape[w] // 2), output_shape[w], centered=centered))
        else:
            nyquist_x = output_shape[w] // 2
        axes = tuple(range(ndim - rank, w))
        sel = (Ellipsis, nyquist_x)
        out[sel] = _symmetrize(xp, out[sel], axes, [output_shape[a] for a in axes], centered=centered)

    # Height: the plane at y = Nyquist. In a half transform only x = 0 still needs it.
    if output_shape[h] > 1 and cropped_to_even(h):
        nyquist_y = int(frequency2index(-(output_shape[h] // 2), output_shape[h], centered=centered))
        _correct_plane(xp, out, output_shape, rank, h, nyquist_y, is_full=is_full, centered=centered)

    # Depth: the plane at z = Nyquist.
    if rank == 3:
        d = ndim - 3
        if output_shape[d] > 1 and cropped_to_even(d):
            nyquist_z = int(frequency2index(-(output_shape[d] // 2), output_shape[d], centered=centered))
            _correct_plane(xp, out, output_shape, rank, d, nyquist_z, is_full=is_full, centered=centered)


def _correct_plane(xp, out, output_shape, rank, fixed_axis, fixed_index, *, is_full: bool, centered: bool):
    ndim = out.ndim
    moved = xp.moveaxis(out, fixed_axis, 0)  # a view: (fixed, B.., remaining transformed axes)
    plane = moved[fixed_index]
    # Axes of ``plane`` that are transformed: the last rank - 1 of them.
    plane_ranked = tuple(range(plane.ndim - (rank - 1), plane.ndim))
    sizes = [output_shape[a] for a in range(ndim - rank, ndim) if a != fixed_axis]
    if is_full:
        moved[fixed_index] = _symmetrize(xp, plane, plane_ranked, sizes, centered=centered)
    else:
        # Half transform: the width is not paired, and only the x = 0 line needs correcting,
        # because the x = Nyquist plane was corrected first and x > 0 has no stored pair.
        line = plane[..., 0]
        line_axes = tuple(range(line.ndim - (rank - 2), line.ndim)) if rank > 2 else ()
        moved[fixed_index][..., 0] = _symmetrize(xp, line, line_axes, sizes[:-1], centered=centered)


def resize_1d(layout, x, input_shape, output_shape, **options):
    return resize(layout, x, input_shape, output_shape, rank=1, **options)


def resize_2d(layout, x, input_shape, output_shape, **options):
    return resize(layout, x, input_shape, output_shape, rank=2, **options)


def resize_3d(layout, x, input_shape, output_shape, **options):
    return resize(layout, x, input_shape, output_shape, rank=3, **options)
