# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/fft/Transform.hpp and src/noa/fft/core/Transform.hpp.
"""Fourier transforms.

The transforms read and write the non-centred layouts (``h`` for the real transforms, ``f`` for
the complex ones). As in noa, **the default normalisation is** ``Norm.FORWARD``: the forward
transform is divided by the number of transformed elements and the backward one is not. This
differs from NumPy's default.
"""
from __future__ import annotations

import enum
from typing import Sequence

from ..backend import array_namespace, complex_dtype, fft_module, real_dtype
from .frequency import rank_checked, rfft_shape


class Sign(enum.IntEnum):
    """Sign of the exponent in the transform."""

    FORWARD = -1
    BACKWARD = 1


class Norm(enum.Enum):
    """Which direction of a forward/backward pair is scaled. ORTHO scales both by 1/sqrt(N)."""

    FORWARD = "forward"
    ORTHO = "ortho"
    BACKWARD = "backward"
    NONE = "none"

    @classmethod
    def parse(cls, value: "Norm | str") -> "Norm":
        return value if isinstance(value, cls) else cls(str(value).lower())


NORM_DEFAULT = Norm.FORWARD


def _backend_norm(norm: Norm, sign: Sign) -> str:
    """The ``norm=`` argument that makes NumPy-style FFTs scale as noa does."""
    if norm is Norm.NONE:
        # NumPy scales one direction for each named mode; pick the mode whose scaled direction
        # is the other one.
        return "backward" if sign is Sign.FORWARD else "forward"
    return norm.value


def _axes(ndim: int, rank: int) -> tuple[int, ...]:
    return tuple(range(ndim - rank, ndim))


def r2c(x, *, rank: int | None = None, norm: Norm | str = NORM_DEFAULT):
    """Real-to-complex transform of the last ``rank`` axes. Returns the ``h`` layout.

    float32 in gives complex64 out, float64 gives complex128.
    """
    xp = array_namespace(x)
    if x.size == 0:
        raise ValueError("empty array detected")
    real_dtype(x.dtype)  # rejects integer and complex input, as noa does
    if xp.iscomplexobj(x):
        raise TypeError("r2c expects a real array")
    rank = rank_checked(x.shape, rank)
    out = fft_module(xp).rfftn(x, axes=_axes(x.ndim, rank), norm=_backend_norm(Norm.parse(norm), Sign.FORWARD))
    return out.astype(complex_dtype(x.dtype), copy=False)


def c2r(x, shape: Sequence[int], *, rank: int | None = None, norm: Norm | str = NORM_DEFAULT):
    """Complex-to-real transform of a ``h`` layout spectrum.

    ``shape`` is the logical shape of the output, batch axes included; the width cannot be read
    from the spectrum, because ``n`` and ``n + 1`` share a half shape when ``n`` is even.
    """
    xp = array_namespace(x)
    shape = tuple(int(s) for s in shape)
    if x.size == 0:
        raise ValueError("empty array detected")
    if not xp.iscomplexobj(x):
        raise TypeError("c2r expects a complex array")
    if tuple(x.shape) != rfft_shape(shape):
        raise ValueError(
            f"given the real output with a shape of {shape}, the non-redundant shape of the complex "
            f"input should be {rfft_shape(shape)}, but got {tuple(x.shape)}"
        )
    rank = rank_checked(shape, rank)
    axes = _axes(x.ndim, rank)
    out = fft_module(xp).irfftn(
        x, s=[shape[a] for a in axes], axes=axes, norm=_backend_norm(Norm.parse(norm), Sign.BACKWARD)
    )
    return out.astype(real_dtype(x.dtype), copy=False)


def c2c(x, sign: Sign | int, *, rank: int | None = None, norm: Norm | str = NORM_DEFAULT):
    """Complex-to-complex transform of the last ``rank`` axes, in the ``f`` layout."""
    xp = array_namespace(x)
    if x.size == 0:
        raise ValueError("empty array detected")
    if not xp.iscomplexobj(x):
        raise TypeError("c2c expects a complex array")
    sign = Sign(sign)
    rank = rank_checked(x.shape, rank)
    fft = fft_module(xp)
    func = fft.fftn if sign is Sign.FORWARD else fft.ifftn
    out = func(x, axes=_axes(x.ndim, rank), norm=_backend_norm(Norm.parse(norm), sign))
    return out.astype(complex_dtype(x.dtype), copy=False)


# -- names as in noa ---------------------------------------------------------------------------
def rfft(x, **options):
    return r2c(x, **options)


def rfft1(x, **options):
    return r2c(x, rank=1, **options)


def rfft2(x, **options):
    return r2c(x, rank=2, **options)


def rfft3(x, **options):
    return r2c(x, rank=3, **options)


def irfft(x, shape, **options):
    return c2r(x, shape, **options)


def irfft1(x, shape, **options):
    return c2r(x, shape, rank=1, **options)


def irfft2(x, shape, **options):
    return c2r(x, shape, rank=2, **options)


def irfft3(x, shape, **options):
    return c2r(x, shape, rank=3, **options)


def fft(x, **options):
    return c2c(x, Sign.FORWARD, **options)


def fft1(x, **options):
    return c2c(x, Sign.FORWARD, rank=1, **options)


def fft2(x, **options):
    return c2c(x, Sign.FORWARD, rank=2, **options)


def fft3(x, **options):
    return c2c(x, Sign.FORWARD, rank=3, **options)


def ifft(x, **options):
    return c2c(x, Sign.BACKWARD, **options)


def ifft1(x, **options):
    return c2c(x, Sign.BACKWARD, rank=1, **options)


def ifft2(x, **options):
    return c2c(x, Sign.BACKWARD, rank=2, **options)


def ifft3(x, **options):
    return c2c(x, Sign.BACKWARD, rank=3, **options)


