# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/Standardize.hpp.
"""Standardise a real-space signal (mean 0, standard deviation 1) through its spectrum."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import rank_checked, rfft_shape
from ..fft.layout import Layout
from ..fft.transform import NORM_DEFAULT, Norm


def _abs_squared(z):
    return z.real * z.real + z.imag * z.imag


def standardize_ifft(
    layout: Layout | str,
    x,
    shape: Sequence[int],
    *,
    rank: int | None = None,
    norm: Norm | str = NORM_DEFAULT,
):
    """Scale spectra so that their inverse transforms have a mean of 0 and a standard deviation of 1.

    Parameters
    ----------
    layout:
        Layout of the spectrum, the same on both sides: ``"h"``, ``"hc"``, ``"f"`` or ``"fc"``.
    x:
        Complex spectrum of shape ``(B.., R)``, where ``R`` is ``W``, ``HW`` or ``DHW``. The half
        layouts are taken to be transforms of real arrays.
    shape:
        Logical shape (the shape of the real-space array), batch axes included.
    rank:
        Number of trailing axes that are transformed. Required for 2-D and 3-D arrays.
    norm:
        The normalisation the spectrum was computed with, and that the inverse transform will
        use. With ``Norm.NONE`` the unscaled inverse transform has a standard deviation equal to
        the number of elements.

    Returns
    -------
    A new array of the dtype of ``x``. Each batch is standardised on its own: the zero frequency
    is set to 0 and the rest is divided by the square root of its energy, which is summed in the
    precision of ``x``.

    Notes
    -----
    A spectrum with no energy outside the zero frequency (a constant array) gives zeros.
    """
    layout = Layout.parse(layout)
    if layout.has_layout_change:
        raise ValueError(f"standardize_ifft does not remap: the layout should be h, hc, f or fc, not {layout}")
    xp = array_namespace(x)
    if x.dtype.kind != "c":
        raise TypeError("standardize_ifft expects a complex array")
    rdtype = real_dtype(x.dtype)
    rt = rdtype.type
    shape = tuple(int(s) for s in shape)
    is_full = layout.is_fx2fx
    is_centered = layout.is_xc2xc
    physical = shape if is_full else rfft_shape(shape)
    if x.size == 0:
        raise ValueError("empty array detected")
    if tuple(x.shape) != physical:
        raise ValueError(
            f"the input shape {tuple(x.shape)} does not match the expected shape {physical}, given the "
            f"logical shape {shape} and the {layout} layout"
        )
    rank = rank_checked(shape, rank)
    ndim = len(shape)
    axes = tuple(range(ndim - rank, ndim))

    # noa takes the scale in double precision and casts it to the precision of the spectrum.
    n_elements = float(math.prod(shape[ndim - rank:]))
    norm = Norm.parse(norm)
    scale = 1.0 if norm is Norm.FORWARD else math.sqrt(n_elements) if norm is Norm.ORTHO else n_elements
    scale = xp.asarray(scale, dtype=rdtype)

    # Where the zero frequency is, as a slice per axis so that the axes are kept.
    dc = [slice(None)] * ndim
    for axis in axes:
        centered_here = is_centered and (is_full or axis != ndim - 1)
        index = shape[axis] // 2 if centered_here else 0
        dc[axis] = slice(index, index + 1)
    dc = tuple(dc)
    dc_energy = _abs_squared(x[dc])

    def energy(part):
        return xp.sum(_abs_squared(part), axis=axes, keepdims=True, dtype=rdtype)

    with np.errstate(divide="ignore", invalid="ignore"):
        if is_full:
            spectrum_energy = xp.maximum(energy(x) - dc_energy, xp.zeros_like(dc_energy))
            factor = scale / xp.sqrt(spectrum_energy)
            factor[~(spectrum_energy > 0)] = 0
        else:
            # Half transform of a real array: the columns between the first one and the last one
            # (the real Nyquist, if the width is even) stand for two halves of the full spectrum.
            is_even = shape[-1] % 2 == 0
            half = physical[-1]
            energy_0 = energy(x[..., 1 : half - int(is_even)])
            energy_1 = energy(x[..., 0:1])
            energy_2 = energy(x[..., half - 1 :]) if is_even else xp.zeros_like(energy_1)
            # The same zero-energy guard as the full layouts: a constant array has no energy
            # outside the zero frequency.
            spectrum_energy = energy_0 * rt(2) + energy_1 - dc_energy + energy_2
            factor = scale / xp.sqrt(spectrum_energy)
            factor[~(spectrum_energy > 0)] = 0
        out = x * factor
    out[dc] = 0
    return out


def standardize_ifft1(layout, x, shape, **options):
    return standardize_ifft(layout, x, shape, rank=1, **options)


def standardize_ifft2(layout, x, shape, **options):
    return standardize_ifft(layout, x, shape, rank=2, **options)


def standardize_ifft3(layout, x, shape, **options):
    return standardize_ifft(layout, x, shape, rank=3, **options)
