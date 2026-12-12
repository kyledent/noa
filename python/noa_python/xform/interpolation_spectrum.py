# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Interpolation.hpp (the Fourier-space paths:
# interpolate_spectrum, is_interpolation_spectrum_window_inbound, InterpolatorSpectrum).
"""Interpolation of 1-D, 2-D and 3-D spectra at floating-point frequencies.

A spectrum is addressed by **frequency, in samples** (not normalised): the vector
``(kz, ky, kx)``, in the order of the axes, with the zero frequency at ``(0, 0, 0)`` whatever the
layout. Multiply a normalised frequency (cycles per pixel) by the logical size of each axis to
get it. The layout of the stored spectrum (``h``, ``hc``, ``f`` or ``fc``) only says where each
integer frequency is stored.

What the C++ does, and this port with it:

- **Bounds.** The integer frequencies that exist along a full axis of size ``n`` are
  ``-(n // 2) .. (n - 1) // 2``; along the last axis of a half layout, ``0 .. n // 2``
  (``fft.frequency_bounds``). A sample of the interpolation window outside these bounds
  contributes zero: the border is always ``Border.ZERO``, and the spectrum is *not* treated as
  periodic. So for an even ``n`` the frequency ``+n / 2`` does not exist on a full axis, although
  it aliases to ``-n / 2``.
- **Half layouts and the Hermitian mate.** A frequency with ``kx < 0`` is not stored. Its value is
  the complex conjugate of the value at the opposite frequency ``-k`` (all components negated).
  With a window of two samples (LINEAR) the *coordinate* is negated once, before the window is
  laid out ("early flip"), and the interpolated value is conjugated. With a larger window each
  sample of the window is negated and conjugated on its own. ``always_flip_per_index`` selects
  the second way for LINEAR too.
  The early flip is exact except next to the edges of an even-sized axis, where the frequency
  ``-n / 2`` of the mate becomes ``+n / 2``, which is out of bounds: the value is then weighted
  towards zero. noa documents this as a known limitation.
- **NEAREST** rounds halves away from zero (``std::round``) and reads one sample. It negates
  and conjugates when ``kx < 0`` **in every layout, full layouts included**. For a Hermitian
  spectrum this gives the right value, except that the frequencies whose mate is out of bounds
  read zero: on full layouts with an even width, the whole column ``kx = -n / 2``. For a full
  spectrum that is not Hermitian the left half is the conjugate of the mirrored right half.
- **Other methods** start the window at ``floor(frequency)`` and use the weights of
  ``interpolation.interpolation_weights``: the floor and fraction in the precision of the
  frequencies, the weights and the sum in the precision of the data. CUBIC_BSPLINE does not
  prefilter. The ``_FAST`` methods are the plain ones (no texture hardware).
- Real spectra (e.g. power spectra) are read the same way, without the conjugation.

This port always checks every sample of the window against the bounds, which is noa's
``OPTIMISTIC_INBOUND_CHECK = false`` path. noa's default path first asks
:func:`is_interpolation_spectrum_window_inbound` whether the whole window is in bounds and then
skips the per-sample checks. The two paths give the same values.

Not ported: ``interpolate_spectrum_using_texture`` (GPU textures) and ``ASSUME_INBOUND``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import frequency2index, frequency_bounds, rfft_shape
from ..fft.layout import Layout
from .interpolation import Border, Interp, _in_blocks, interpolation_weights


def _window(interp: Interp) -> tuple[int, int, int]:
    # S=2:           0, 1
    # S=4:       -1, 0, 1, 2
    # S=6:    -2,-1, 0, 1, 2, 3
    # S=8: -3,-2,-1, 0, 1, 2, 3, 4
    size = interp.window_size()
    return size, -((size - 1) // 2), size // 2


def _round_half_away(xp, x):
    """``std::round``: to nearest, halves away from zero. ``x - trunc(x)`` is exact."""
    truncated = xp.trunc(x)
    away = truncated + xp.copysign(xp.ones_like(x), x)
    return xp.where(xp.abs(x - truncated) >= 0.5, away, truncated)


def _batch_offsets(xp, in_batch, out_batch, n_spatial: int):
    """Offset, in the flattened input, of the array each output batch element reads from."""
    nb = len(out_batch)
    offsets = xp.zeros(out_batch, dtype=xp.int64)
    stride = n_spatial
    for axis in range(nb - 1, -1, -1):
        n_in = in_batch[axis]
        if n_in != 1:  # an input batch axis of size 1 is broadcast
            shape = [1] * nb
            shape[axis] = n_in
            offsets = offsets + (xp.arange(n_in, dtype=xp.int64) * stride).reshape(shape)
        stride *= n_in
    return offsets


def _and(a, b):
    if a is None:
        return b
    return a if b is None else a & b


def is_interpolation_spectrum_window_inbound(interp, bounds, frequency, *, is_flipped: bool = False,
                                             is_rfft: bool = True):
    """noa's test of whether an interpolation window is fully inside the frequency bounds.

    Parameters
    ----------
    interp:
        Interpolation method; NEAREST counts as the two samples of LINEAR, as in noa.
    bounds:
        ``(lowest, highest)``: two sequences of N integer frequencies, as returned by
        ``fft.frequency_bounds``.
    frequency:
        Array ``(.., N)`` of frequencies in samples (floored) or of integer frequencies.
    is_flipped:
        True if the frequencies were already negated where ``kx < 0`` (the early flip of a half
        layout): the window is tested as it is.
    is_rfft:
        Whether the spectrum is a half one (default). In a half spectrum without an early flip,
        every sample of the window with ``kx < 0`` is read at its negation, so a window that
        straddles ``kx = 0`` is tested both as it is and negated. A full spectrum is never
        flipped: pass False.

    Returns
    -------
    Boolean array ``(..)``.

    This follows the C++, and is kept for reference; :func:`interpolate_spectrum` does not use
    it. The upper test is ``k + END >= highest`` (not ``>``), so a window that ends exactly on
    the highest frequency is reported as not inbound. That errs on the safe side.
    """
    interp = Interp.parse(interp)
    _, start, end = _window(interp)
    xp = array_namespace(frequency)
    n = int(frequency.shape[-1])
    lowest, highest = bounds
    if frequency.dtype.kind in "iu":
        ints = frequency.astype(xp.int64)
    else:
        ints = xp.floor(frequency).astype(xp.int64)

    def inside(axis, first, last):
        return (first >= int(lowest[axis])) & (last < int(highest[axis]))

    if is_flipped or not is_rfft:
        inbound = None
        for axis in range(n):
            k = ints[..., axis]
            inbound = _and(inbound, inside(axis, k + start, k + end))
        return inbound
    # Samples with kx >= 0 are read at the indices of the window, samples with kx < 0 at their negation.
    x = ints[..., n - 1]
    reads_window = x + end >= 0
    reads_negated = x + start < 0
    inbound = None
    for axis in range(n - 1):
        k = ints[..., axis]
        ok = (~reads_window | inside(axis, k + start, k + end)) & (~reads_negated | inside(axis, -k - end, -k - start))
        inbound = _and(inbound, ok)
    # Along x only the indices that are not negative are read: x + END, and -(x + START) once flipped.
    x_last = xp.maximum(xp.where(reads_window, x + end, 0), xp.where(reads_negated, -(x + start), 0))
    return _and(inbound, x_last < int(highest[n - 1]))


def interpolate_spectrum(
    layout: Layout | str,
    input,
    frequency,
    shape: Sequence[int],
    interp: Interp | str = Interp.LINEAR,
    *,
    per_batch: bool = False,
    always_flip_per_index: bool = False,
    bounds=None,
):
    """Interpolate (r)FFTs at the given frequencies; see :func:`_interpolate_spectrum` for the parameters.

    Large requests are evaluated in blocks of points, with the same result element for element.
    ``input`` may be a :class:`~noa_python.xform.Texture` with ``Border.ZERO``: ``interp`` is then
    ignored in favour of the texture's, as in noa.
    """
    if getattr(input, "_is_texture", False):  # the method is the texture's
        return input.interpolate_spectrum(layout, frequency, shape, per_batch=per_batch,
                                          always_flip_per_index=always_flip_per_index, bounds=bounds)
    xp = array_namespace(input, frequency)
    return _in_blocks(
        xp,
        lambda f: _interpolate_spectrum(
            layout, input, f, shape, interp, per_batch=per_batch, always_flip_per_index=always_flip_per_index,
            bounds=bounds,
        ),
        input, frequency, per_batch,
    )


def _interpolate_spectrum(
    layout: Layout | str,
    input,
    frequency,
    shape: Sequence[int],
    interp: Interp | str = Interp.LINEAR,
    *,
    per_batch: bool = False,
    always_flip_per_index: bool = False,
    bounds=None,
):
    """Interpolate 1-D, 2-D or 3-D spectra at the given frequencies (noa ``interpolate_spectrum``).

    Parameters
    ----------
    layout:
        Layout of ``input``: ``"h"``, ``"hc"``, ``"f"`` or ``"fc"``. Of a remap such as
        ``"hc2h"`` only the input side is read.
    input:
        Spectrum ``(B.., [[D,] H,] W)`` in that layout, real or complex, float32/64 or
        complex64/128. The number of interpolated axes, N, is the size of the last axis of
        ``frequency``; the leading axes are batch axes. In a half layout the last axis has
        ``shape[-1] // 2 + 1`` elements.
    frequency:
        Array ``(.., N)`` of frequencies **in samples**, ``(kz, ky, kx)`` order, zero frequency at
        0 (float32 or float64; other types are converted to float64). Its precision is the
        precision of the floor and of the fraction.
    shape:
        Logical shape of the spectrum, i.e. the shape of the real-space array. Its last N
        entries are read (leading batch entries are allowed and ignored).
    interp:
        Interpolation method (default LINEAR). Every method is supported.
    per_batch:
        False: ``frequency`` is ``(P.., N)`` and every batch element is sampled at the same
        points; the result is ``(B.., P..)``. True: ``frequency`` is ``(Bf.., P.., N)`` with as
        many batch axes as ``input``; the two sets of batch axes are broadcast against each
        other and the result is ``(broadcast(B.., Bf..), P..)``.
    always_flip_per_index:
        noa's ``ALWAYS_FLIP_PER_INDEX``. For LINEAR on a half layout, negate and conjugate each
        sample of the window instead of negating the coordinate once. It removes the small
        error of the early flip on the central axes at the Nyquist frequency of even sizes.
        No effect on the other methods (they always flip per sample) or on full layouts.
    bounds:
        ``(lowest, highest)`` frequency bounds to use instead of ``fft.frequency_bounds(shape)``.

    Returns
    -------
    A new array of the dtype of ``input``. Samples out of bounds count as zero.

    See the module docstring for the conventions, in particular how ``kx < 0`` is read.
    """
    xp = array_namespace(input, frequency)
    layout = Layout.parse(layout)
    is_rfft = layout.is_hx2xx
    is_centered = layout.is_xc2xx
    interp = Interp.parse(interp).erase_fast()
    real = real_dtype(input.dtype)
    is_complex = input.dtype.kind == "c"
    if frequency.ndim < 1 or frequency.shape[-1] not in (1, 2, 3):
        raise ValueError(f"frequency should have shape (.., N), N in 1, 2, 3, but got {tuple(frequency.shape)}")
    n = int(frequency.shape[-1])
    if input.ndim < n:
        raise ValueError(f"{n}-D frequencies need a spectrum with at least {n} axes, but got {input.ndim}")
    if input.size == 0:
        raise ValueError("empty array detected")
    shape = tuple(int(s) for s in shape)
    if len(shape) < n:
        raise ValueError(f"the logical shape should have at least {n} entries, but got {shape}")
    shape = shape[len(shape) - n:]
    physical = rfft_shape(shape) if is_rfft else shape
    first = input.ndim - n
    if tuple(int(s) for s in input.shape[first:]) != physical:
        raise ValueError(
            f"given the logical shape {shape} and a {'half' if is_rfft else 'full'} layout, the last {n} axes "
            f"of the spectrum should be {physical}, but got {tuple(input.shape[first:])}"
        )
    if frequency.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        frequency = frequency.astype(np.float64)
    lowest, highest = frequency_bounds(shape, rfft=is_rfft) if bounds is None else bounds
    lowest, highest = tuple(int(v) for v in lowest), tuple(int(v) for v in highest)
    if len(lowest) != n or len(highest) != n:
        raise ValueError(f"bounds should be two sequences of {n} frequencies, but got {(lowest, highest)}")

    in_batch = tuple(int(s) for s in input.shape[:first])
    if per_batch:
        if frequency.ndim - 1 < first:
            raise ValueError(
                f"per_batch frequencies need the {first} batch axes of the spectrum, but got {tuple(frequency.shape)}"
            )
        points = tuple(frequency.shape[first:-1])
        out_batch = np.broadcast_shapes(in_batch, tuple(frequency.shape[:first]))
    else:
        points = tuple(frequency.shape[:-1])
        out_batch = in_batch
    strides = [int(np.prod(physical[axis + 1:], dtype=np.int64)) for axis in range(n)]
    n_physical = int(np.prod(physical, dtype=np.int64))
    offsets = _batch_offsets(xp, in_batch, out_batch, n_physical).reshape(out_batch + (1,) * len(points))
    if xp is not np:  # one kernel launch, the same operations in the same order
        from ._interpolate_gpu import interpolate_spectrum_gpu

        frequency_batch = tuple(frequency.shape[:first]) if per_batch else ()
        which = xp.arange(int(np.prod(frequency_batch, dtype=np.int64)), dtype=xp.int64)
        which = xp.broadcast_to(which.reshape(frequency_batch), out_batch)
        return interpolate_spectrum_gpu(
            xp, input, frequency, interp, real, _batch_offsets(xp, in_batch, out_batch, n_physical), which, points, n,
            lowest=lowest, highest=highest, logical=shape, physical=physical, is_rfft=is_rfft,
            centered=is_centered,
            flip_per_index=is_rfft and (bool(always_flip_per_index) or interp.window_size() > 2),
        )

    flat = input.reshape(-1)
    zero = input.dtype.type(0)

    def tap(axis, k):
        """Offset in the flattened spectrum of the integer frequency ``k`` along ``axis``, and
        whether ``k`` is within the bounds."""
        valid = (k >= int(lowest[axis])) & (k <= int(highest[axis]))
        if is_rfft and axis == n - 1:
            index = k  # the index is the frequency, whatever the centring
        else:
            index = frequency2index(k, shape[axis], centered=is_centered)
        return xp.clip(index, 0, physical[axis] - 1) * strides[axis], valid

    def conjugate_where(negated, value):
        return xp.where(negated, xp.conj(value), value) if is_complex else value

    if interp is Interp.NEAREST:
        ints = _round_half_away(xp, frequency).astype(xp.int64)
        negated = ints[..., n - 1] < 0  # in every layout, as in the C++
        linear_index, valid = offsets, None
        for axis in range(n):
            k = ints[..., axis]
            offset, ok = tap(axis, xp.where(negated, -k, k))
            linear_index = linear_index + offset
            valid = _and(valid, ok)
        out = xp.where(valid, conjugate_where(negated, flat[linear_index]), zero)
        return xp.asarray(out).astype(input.dtype, copy=False)

    size, start, _ = _window(interp)
    flip_per_index = is_rfft and (bool(always_flip_per_index) or size > 2)
    flip_early = is_rfft and not flip_per_index
    if flip_early:
        early = frequency[..., n - 1] < 0
        frequency = xp.where(early[..., None], -frequency, frequency)
    floored = xp.floor(frequency)
    indices = floored.astype(xp.int64)
    weights = interpolation_weights(interp, frequency - floored, dtype=real)  # (S, .., N)

    # The samples of the window along each axis. For the per-sample flip, the samples of the
    # leading axes are also prepared negated: which of the two is read depends on the sign of
    # the frequency of the sample along the last axis.
    last = n - 1
    plain = [[tap(axis, indices[..., axis] + (start + k)) for k in range(size)] for axis in range(last)]
    flipped = (
        [[tap(axis, -(indices[..., axis] + (start + k))) for k in range(size)] for axis in range(last)]
        if flip_per_index else None
    )
    last_taps = []
    for k in range(size):
        kx = indices[..., last] + (start + k)
        if flip_per_index:
            negated = kx < 0
            last_taps.append(tap(last, xp.where(negated, -kx, kx)) + (negated,))
        else:
            last_taps.append(tap(last, kx) + (None,))

    def accumulate(axis, index_plain, valid_plain, index_flipped, valid_flipped):
        # noa's order: innermost (last) axis first, each partial sum times the weight of the
        # next axis out.
        total = None
        for k in range(size):
            if axis < last:
                offset, ok = plain[axis][k]
                next_flipped = (None, None)
                if flip_per_index:
                    offset_f, ok_f = flipped[axis][k]
                    next_flipped = (index_flipped + offset_f, _and(valid_flipped, ok_f))
                value = accumulate(axis + 1, index_plain + offset, _and(valid_plain, ok), *next_flipped)
            else:
                offset, ok, negated = last_taps[k]
                if flip_per_index and last > 0:
                    index = xp.where(negated, index_flipped, index_plain)
                    valid = xp.where(negated, valid_flipped, valid_plain)
                else:
                    index, valid = index_plain, valid_plain
                value = flat[index + offset]
                if flip_per_index:
                    value = conjugate_where(negated, value)
                value = xp.where(_and(valid, ok), value, zero)
            term = value * weights[k][..., axis]
            total = term if total is None else total + term
        return total

    try:
        out = accumulate(0, offsets, None, offsets, None)
    finally:
        accumulate = None  # break the cycle between the function and its closure (see interpolation.interpolate)
    if flip_early:
        out = conjugate_where(early, out)
    return xp.asarray(out).astype(input.dtype, copy=False)


class InterpolatorSpectrum:
    """An interpolation method bound to a layout and a logical shape (noa ``InterpolatorSpectrum``).

    ``InterpolatorSpectrum(layout, interp, shape).get(input, frequency)`` is
    ``interpolate_spectrum(layout, input, frequency, shape, interp)``. The border is always
    ``Border.ZERO``.
    """

    BORDER = Border.ZERO
    DEFAULT_ALWAYS_FLIP_PER_INDEX = False

    def __init__(self, layout: Layout | str, interp: Interp | str, shape: Sequence[int]):
        self._layout = Layout.parse(layout)
        self._interp = Interp.parse(interp)
        self._shape = tuple(int(s) for s in shape)
        if len(self._shape) not in (1, 2, 3):
            raise ValueError(f"the logical shape should have 1, 2 or 3 entries, but got {self._shape}")
        self._bounds = frequency_bounds(self._shape, rfft=self._layout.is_hx2xx)

    @property
    def layout(self) -> Layout:
        return self._layout

    @property
    def interp(self) -> Interp:
        return self._interp

    @property
    def shape(self) -> tuple[int, ...]:
        """Logical shape of the spectrum."""
        return self._shape

    @property
    def bounds(self):
        """Lowest and highest frequency along each axis."""
        return self._bounds

    def get(self, input, frequency, *, per_batch: bool = False,
            always_flip_per_index: bool = DEFAULT_ALWAYS_FLIP_PER_INDEX):
        """Interpolate ``input`` at ``frequency`` (in samples, zero frequency at 0)."""
        if frequency.ndim < 1 or frequency.shape[-1] != len(self._shape):
            raise ValueError(
                f"frequency should have shape (.., {len(self._shape)}), but got {tuple(frequency.shape)}"
            )
        return interpolate_spectrum(
            self._layout, input, frequency, self._shape, self._interp,
            per_batch=per_batch, always_flip_per_index=always_flip_per_index,
        )
