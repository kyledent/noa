# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/Bandpass.hpp.
"""Lowpass, highpass and bandpass filters for spectra.

Cutoffs and widths are in cycles per pixel. The soft edge is half a period of a raised cosine
(a Hann window) of the given width: a lowpass is 1 up to the cutoff and reaches 0 at
``cutoff + width``; a highpass is 0 up to ``cutoff - width`` and reaches 1 at the cutoff. With a
width of (nearly) zero the edge is hard, and the cutoff itself is in the pass band.

As in noa, the parameters are given in double precision, cast to the precision of the spectrum,
and the filter is then computed in that precision.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

from ..backend import array_namespace
from ..fft.layout import Layout
from .filter_spectrum import FFTFREQ_RANGE_DEFAULT, Linspace, filter_spectrum


class Lowpass(NamedTuple):
    """Lowpass or highpass parameters, in cycles per pixel.

    At ``cutoff`` the lowpass starts to roll off and the highpass is fully recovered; ``width``
    is the width of the Hann edge.
    """

    cutoff: float
    width: float = 0.0


Highpass = Lowpass


class Bandpass(NamedTuple):
    """Bandpass parameters, in cycles per pixel."""

    highpass_cutoff: float
    highpass_width: float
    lowpass_cutoff: float
    lowpass_width: float


_LOWPASS, _HIGHPASS = "lowpass", "highpass"


def _soft_window(kind: str, cutoff, width, fftfreq, xp):
    """noa ``Bandpass::get_soft_window_``; ``cutoff`` and ``width`` are scalars of the array's precision."""
    ct = fftfreq.dtype.type
    if kind == _LOWPASS:
        passed = fftfreq <= cutoff
        stopped = fftfreq >= cutoff + width
        distance = -(fftfreq - cutoff)  # cutoff - fftfreq
    else:
        passed = fftfreq >= cutoff
        stopped = fftfreq <= cutoff - width
        distance = fftfreq - cutoff
    if width > 0:
        window = (xp.cos(distance * ct(np.pi) / width) + ct(1)) * ct(0.5)
    else:
        # With no width every frequency is either passed or stopped, so this is never read.
        window = xp.zeros(fftfreq.shape, dtype=fftfreq.dtype)
    window[stopped] = 0
    window[passed] = 1  # tested first in noa, so it wins where both hold
    return window


def _hard_window(kind: str, cutoff_sqd, fftfreq_sqd):
    """noa ``Bandpass::get_hard_window_``: the comparison is made on the squared frequencies."""
    passed = fftfreq_sqd <= cutoff_sqd if kind == _LOWPASS else fftfreq_sqd >= cutoff_sqd
    return passed.astype(fftfreq_sqd.dtype)


class _BandpassFilter:
    """noa ``details::Bandpass``: a filter for :func:`filter_spectrum`."""

    def __init__(self, kinds: Sequence[str], soft: bool, cutoffs: Sequence[float], widths: Sequence[float]):
        self.kinds = tuple(kinds)
        self.soft = bool(soft)
        self.cutoffs = tuple(float(c) for c in cutoffs)
        self.widths = tuple(float(w) for w in widths)

    def __call__(self, fftfreq):
        xp = array_namespace(*fftfreq)
        ct = fftfreq[0].dtype.type
        fftfreq_sqd = fftfreq[0] * fftfreq[0]
        for f in fftfreq[1:]:
            fftfreq_sqd = fftfreq_sqd + f * f
        out = None
        if self.soft:
            norm = xp.sqrt(fftfreq_sqd)
            for kind, cutoff, width in zip(self.kinds, self.cutoffs, self.widths):
                window = _soft_window(kind, ct(cutoff), ct(width), norm, xp)
                out = window if out is None else out * window
        else:
            for kind, cutoff in zip(self.kinds, self.cutoffs):
                window = _hard_window(kind, ct(cutoff) * ct(cutoff), fftfreq_sqd)
                out = window if out is None else out * window
        return out


def lowpass(
    layout: Layout | str,
    x,
    shape: Sequence[int],
    pass_: Lowpass | Sequence[float],
    *,
    rank: int | None = None,
    fftfreq_range: Linspace | tuple = FFTFREQ_RANGE_DEFAULT,
    dtype=None,
    xp=None,
):
    """Lowpass spectra, or compute the filter when ``x`` is ``None``.

    ``pass_`` is ``(cutoff, width)``. The edge is soft if ``width > 1e-6`` and hard otherwise.
    See :func:`~noa_python.signal.filter_spectrum.filter_spectrum` for the other arguments.
    """
    cutoff, width = Lowpass(*pass_)
    flt = _BandpassFilter([_LOWPASS], float(width) > 1e-6, [cutoff], [width])
    return filter_spectrum(layout, x, shape, flt, rank=rank, fftfreq_range=fftfreq_range, dtype=dtype, xp=xp)


def highpass(
    layout: Layout | str,
    x,
    shape: Sequence[int],
    pass_: Highpass | Sequence[float],
    *,
    rank: int | None = None,
    fftfreq_range: Linspace | tuple = FFTFREQ_RANGE_DEFAULT,
    dtype=None,
    xp=None,
):
    """Highpass spectra, or compute the filter when ``x`` is ``None``.

    ``pass_`` is ``(cutoff, width)``. The edge is soft if ``width > 1e-6`` and hard otherwise.
    """
    cutoff, width = Highpass(*pass_)
    flt = _BandpassFilter([_HIGHPASS], float(width) > 1e-6, [cutoff], [width])
    return filter_spectrum(layout, x, shape, flt, rank=rank, fftfreq_range=fftfreq_range, dtype=dtype, xp=xp)


def bandpass(
    layout: Layout | str,
    x,
    shape: Sequence[int],
    pass_: Bandpass | Sequence[float],
    *,
    rank: int | None = None,
    fftfreq_range: Linspace | tuple = FFTFREQ_RANGE_DEFAULT,
    dtype=None,
    xp=None,
):
    """Bandpass spectra, or compute the filter when ``x`` is ``None``.

    ``pass_`` is ``(highpass_cutoff, highpass_width, lowpass_cutoff, lowpass_width)``: the product
    of a highpass and a lowpass.

    As in noa, the soft windows are used if either **cutoff** is above 1e-6, whatever the widths
    (a zero width then gives a hard edge through the soft formula), and the hard windows, which
    ignore the widths, are used otherwise.
    """
    pass_ = Bandpass(*pass_)
    soft = float(pass_.highpass_cutoff) > 1e-6 or float(pass_.lowpass_cutoff) > 1e-6
    flt = _BandpassFilter(
        [_HIGHPASS, _LOWPASS],
        soft,
        [pass_.highpass_cutoff, pass_.lowpass_cutoff],
        [pass_.highpass_width, pass_.lowpass_width],
    )
    return filter_spectrum(layout, x, shape, flt, rank=rank, fftfreq_range=fftfreq_range, dtype=dtype, xp=xp)


def lowpass_1d(layout, x, shape, pass_, **options):
    return lowpass(layout, x, shape, pass_, rank=1, **options)


def lowpass_2d(layout, x, shape, pass_, **options):
    return lowpass(layout, x, shape, pass_, rank=2, **options)


def lowpass_3d(layout, x, shape, pass_, **options):
    return lowpass(layout, x, shape, pass_, rank=3, **options)


def highpass_1d(layout, x, shape, pass_, **options):
    return highpass(layout, x, shape, pass_, rank=1, **options)


def highpass_2d(layout, x, shape, pass_, **options):
    return highpass(layout, x, shape, pass_, rank=2, **options)


def highpass_3d(layout, x, shape, pass_, **options):
    return highpass(layout, x, shape, pass_, rank=3, **options)


def bandpass_1d(layout, x, shape, pass_, **options):
    return bandpass(layout, x, shape, pass_, rank=1, **options)


def bandpass_2d(layout, x, shape, pass_, **options):
    return bandpass(layout, x, shape, pass_, rank=2, **options)


def bandpass_3d(layout, x, shape, pass_, **options):
    return bandpass(layout, x, shape, pass_, rank=3, **options)
