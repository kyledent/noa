# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/fft/Remap.hpp.
"""Remap spectra between the half/full and centred/non-centred layouts."""
from __future__ import annotations

from typing import Sequence

from ..backend import array_namespace
from .frequency import rank_checked, rfft_shape
from .layout import Layout


def _check_physical_shape(what: str, x, layout_full: bool, shape: tuple[int, ...], layout: Layout):
    expected = shape if layout_full else rfft_shape(shape)
    if tuple(x.shape) != expected:
        raise ValueError(
            f"given the {layout} layout, the {what} spectrum is expected to have a physical shape of "
            f"{expected}, but got {tuple(x.shape)}"
        )


def _h2f(x, shape: tuple[int, ...], rank: int):
    """Half to full, both non-centred: fill the redundant half by Hermitian symmetry."""
    xp = array_namespace(x)
    ndim = x.ndim
    width = shape[-1]
    half = width // 2 + 1
    out = xp.empty(shape, dtype=x.dtype)
    out[..., :half] = x
    if width > half:
        # out[.., o, w] = conj(x[.., (n - o) % n, width - w]) for w >= half.
        tail = x[..., width - xp.arange(half, width)]
        for axis in range(ndim - rank, ndim - 1):
            n = shape[axis]
            tail = xp.take(tail, (n - xp.arange(n)) % n, axis=axis)
        if xp.iscomplexobj(tail):
            tail = xp.conj(tail)
        out[..., half:] = tail
    return out


def remap(layout: Layout | str, x, shape: Sequence[int], *, rank: int | None = None):
    """Remap FFT(s) from one layout to another.

    Parameters
    ----------
    layout:
        The operation, e.g. ``"h2hc"`` or ``Layout.FC2F``.
    x:
        Spectrum of shape ``(B.., R)`` where the last ``rank`` axes ``R`` are ``W``, ``HW`` or
        ``DHW``. Real arrays (e.g. power spectra) and complex arrays are both accepted.
    shape:
        Logical shape of the input and output, that is the shape of the real-space array,
        including the batch axes. It has as many entries as ``x`` has axes.
    rank:
        Number of trailing axes that are transformed. Required for 2-D and 3-D arrays.

    Returns
    -------
    A new array in the output layout, of the same dtype as ``x``.

    Notes
    -----
    The half-to-full remaps rebuild the redundant half from Hermitian symmetry. As in noa, they
    are wrong at the real-Nyquist frequencies of even-sized axes if the field is anisotropic
    with an angle that is not a multiple of pi/2 (see noa's docs/040_fft_layouts.md).

    noa can also write the power spectrum when a complex input is remapped into a real output.
    This port has no output argument: take ``abs(x) ** 2`` first.
    """
    layout = Layout.parse(layout)
    xp = array_namespace(x)
    shape = tuple(int(s) for s in shape)
    if len(shape) != x.ndim:
        raise ValueError(f"shape {shape} should have one entry per axis of the {x.ndim}-D input")
    if x.size == 0:
        raise ValueError("empty array detected")
    _check_physical_shape("input", x, layout.is_fx2xx, shape, layout)
    rank = rank_checked(shape, rank)
    ndim = x.ndim
    ranked = tuple(range(ndim - rank, ndim))
    leading = ranked[:-1]  # the transformed axes that are full length in a half transform

    def shifted(a, axes, inverse=False):
        if not axes:
            return a.copy()
        return xp.fft.ifftshift(a, axes=axes) if inverse else xp.fft.fftshift(a, axes=axes)

    half = shape[-1] // 2 + 1

    if not layout.has_layout_change:
        return x.copy()
    if layout == Layout.H2HC:
        return shifted(x, leading)
    if layout == Layout.HC2H:
        return shifted(x, leading, inverse=True)
    if layout == Layout.F2FC:
        return shifted(x, ranked)
    if layout == Layout.FC2F:
        return shifted(x, ranked, inverse=True)
    if layout == Layout.F2H:
        return x[..., :half].copy()
    if layout == Layout.F2HC:
        return shifted(x[..., :half], leading)
    if layout == Layout.FC2H:
        return shifted(x, ranked, inverse=True)[..., :half].copy()
    if layout == Layout.FC2HC:
        return shifted(x, (ndim - 1,), inverse=True)[..., :half].copy()
    if layout == Layout.H2F:
        return _h2f(x, shape, rank)
    if layout == Layout.H2FC:
        return shifted(_h2f(x, shape, rank), ranked)
    if layout == Layout.HC2F:
        return _h2f(shifted(x, leading, inverse=True), shape, rank)
    if layout == Layout.HC2FC:
        return shifted(_h2f(shifted(x, leading, inverse=True), shape, rank), ranked)
    raise AssertionError(layout)  # pragma: no cover


def remap_1d(layout, x, shape):
    return remap(layout, x, shape, rank=1)


def remap_2d(layout, x, shape):
    return remap(layout, x, shape, rank=2)


def remap_3d(layout, x, shape):
    return remap(layout, x, shape, rank=3)


def fftshift_1d(x, shape):
    return remap(Layout.F2FC, x, shape, rank=1)


def fftshift_2d(x, shape):
    return remap(Layout.F2FC, x, shape, rank=2)


def fftshift_3d(x, shape):
    return remap(Layout.F2FC, x, shape, rank=3)


def ifftshift_1d(x, shape):
    return remap(Layout.FC2F, x, shape, rank=1)


def ifftshift_2d(x, shape):
    return remap(Layout.FC2F, x, shape, rank=2)


def ifftshift_3d(x, shape):
    return remap(Layout.FC2F, x, shape, rank=3)


def rfftshift_1d(x, shape):
    return remap(Layout.H2HC, x, shape, rank=1)


def rfftshift_2d(x, shape):
    return remap(Layout.H2HC, x, shape, rank=2)


def rfftshift_3d(x, shape):
    return remap(Layout.H2HC, x, shape, rank=3)


def irfftshift_1d(x, shape):
    return remap(Layout.HC2H, x, shape, rank=1)


def irfftshift_2d(x, shape):
    return remap(Layout.HC2H, x, shape, rank=2)


def irfftshift_3d(x, shape):
    return remap(Layout.HC2H, x, shape, rank=3)
