# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/core/Interp.hpp and
# src/noa/xform/core/Interpolation.hpp (the real-space paths), with Border from
# src/noa/runtime/core/Border.hpp and index_at from src/noa/runtime/core/Access.hpp.
"""Real-space interpolation of 1-D, 2-D and 3-D arrays at floating-point coordinates.

Coordinate system (noa's): the sample at index ``i`` sits at coordinate ``i``, so 0.5 is midway
between the first two samples and the data cover ``[-0.5, n - 0.5]``. Coordinates are vectors
in ``(z, y, x)`` order, the order of the axes.

The interpolation window may be partly out of bounds: each element that is out of bounds is
replaced according to the :class:`Border`, and the window is still summed with its weights.

Rounding rules, read from the C++:

- nearest: ``std::round``, i.e. halves round away from zero (0.5 -> 1, -0.5 -> -1, 2.5 -> 3);
- the others: the window starts from ``floor(coordinate)`` (towards minus infinity), and the
  weights are computed from ``coordinate - floor(coordinate)`` in ``[0, 1)``;
- the floor and the fraction are computed in the precision of the coordinates (float32 or
  float64), the weights and the sum in the precision of the data.

The ``_FAST`` methods exist for GPU texture hardware in noa's CUDA backend. Without a texture
(noa's CPU backend, and its CUDA backend when given plain arrays) they are the same as the plain
methods, and that is what they are in this module. ``texture.Texture`` is the texture.

Not ported: the Fourier-space interpolators (``interpolate_spectrum``,
``interpolate_spectrum_using_texture``, ``InterpolatorSpectrum``) and the compile-time
``InterpSet``/``BorderSet``. ``interpolate_using_texture`` is in ``texture``.
"""
from __future__ import annotations

import enum

import numpy as np

from ..backend import array_namespace, block_elements, for_each_block, real_dtype


class Interp(enum.IntEnum):
    """Interpolation method. The values are noa's."""

    #: Nearest neighbour.
    NEAREST = 0
    #: Linear (lerp).
    LINEAR = 1
    #: Cubic convolution (Keys) with A = -0.5, i.e. Catmull-Rom.
    CUBIC = 2
    #: Cubic B-spline. Not interpolating unless the data went through ``cubic_bspline_prefilter``.
    CUBIC_BSPLINE = 3
    #: Windowed sinc with 4, 6 or 8 taps. See :func:`interpolation_weights` for the kernel.
    LANCZOS4 = 4
    LANCZOS6 = 5
    LANCZOS8 = 6
    NEAREST_FAST = 100
    LINEAR_FAST = 101
    CUBIC_FAST = 102
    CUBIC_BSPLINE_FAST = 103
    LANCZOS4_FAST = 104
    LANCZOS6_FAST = 105
    LANCZOS8_FAST = 106

    @classmethod
    def parse(cls, value: "Interp | str | int") -> "Interp":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls[value.upper()]
        return cls(int(value))

    def is_any(self, *values) -> bool:
        """Whether the method equals any of ``values``."""
        return any(self == v for v in values)

    def is_almost_any(self, *values) -> bool:
        """Whether the method, with its ``_FAST`` erased, equals any of ``values``."""
        erased = self.erase_fast()
        return any(erased == v for v in values)

    def is_fast(self) -> bool:
        return int(self) >= 100

    def erase_fast(self) -> "Interp":
        return Interp(int(self) - 100) if int(self) >= 100 else self

    def window_size(self) -> int:
        """Number of samples read along each axis: 2, 4, 6 or 8 (2 for nearest, as in noa)."""
        return _WINDOW_SIZE[self.erase_fast()]


_WINDOW_SIZE = {
    Interp.NEAREST: 2,
    Interp.LINEAR: 2,
    Interp.CUBIC: 4,
    Interp.CUBIC_BSPLINE: 4,
    Interp.LANCZOS4: 4,
    Interp.LANCZOS6: 6,
    Interp.LANCZOS8: 8,
}


class Border(enum.IntEnum):
    """How out-of-bounds indices are handled. The values are noa's."""

    #: Wrap around to the opposite edge: ``(a b c d | a b c d | a b c d)``.
    PERIODIC = 0
    #: Replicate the last element: ``(a a a a | a b c d | d d d d)``.
    CLAMP = 1
    #: Mirror, the edge element repeated: ``(d c b a | a b c d | d c b a)``.
    MIRROR = 2
    #: Zeros beyond the edge: ``(0 0 0 0 | a b c d | 0 0 0 0)``.
    ZERO = 3
    #: A constant beyond the edge: ``(k k k k | a b c d | k k k k)``.
    VALUE = 4
    #: Reflect about the edge element: ``(d c b | a b c d | c b a)``.
    REFLECT = 5
    #: Out-of-bounds values are left unchanged. Not available for interpolation.
    NOTHING = 6

    @classmethod
    def parse(cls, value: "Border | str | int") -> "Border":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls[value.upper()]
        return cls(int(value))

    def is_any(self, *values) -> bool:
        return any(self == v for v in values)

    def is_finite(self) -> bool:
        return self in (Border.ZERO, Border.VALUE, Border.NOTHING)


def index_at(border, size: int, idx):
    """Map the indices ``idx`` into ``[0, size - 1]`` according to ``border`` (noa ``index_at``).

    ``border`` is CLAMP, PERIODIC, MIRROR or REFLECT. In-bounds indices are returned unchanged.
    ``idx`` is an integer or an integer array; an array of the same kind is returned.

    On an axis of size 1 every index maps to 0, for every border.
    """
    border = Border.parse(border)
    size = int(size)
    if size <= 0:
        raise ValueError(f"size should be positive, but got {size}")
    xp = array_namespace(idx) if hasattr(idx, "dtype") and hasattr(idx, "shape") else np
    idx = xp.asarray(idx)
    if border is Border.CLAMP:
        return xp.clip(idx, 0, size - 1)
    if border is Border.PERIODIC:
        return idx % size  # floored remainder, in [0, size)
    if border is Border.MIRROR:
        # 0 1 2 3 3 2 1 0 0 1 2 3 3 2 1 0 |  0 1 2 3  | 3 2 1 0 0 1 2 3 3 2 1 0
        period = 2 * size
        idx = xp.where(idx < 0, -idx - 1, idx) % period
        return xp.where(idx >= size, period - idx - 1, idx)
    if border is Border.REFLECT:
        # 0 1 2 3 2 1 0 1 2 3 2 1 |  0 1 2 3  | 2 1 0 1 2 3 2 1 0
        if size == 1:  # the period below would be 0
            return idx * 0
        period = 2 * size - 2
        idx = xp.where(idx < 0, -idx, idx) % period
        return xp.where(idx >= size, period - idx, idx)
    raise ValueError(f"index_at needs CLAMP, PERIODIC, MIRROR or REFLECT, but got {border!r}")


# (-1)^i * (cos(i pi / 4), sin(i pi / 4)): the table noa takes from OpenCV's Lanczos4.
_S45 = 0.7071067811865475
_LANCZOS_CS = (
    (1.0, 0.0), (-_S45, -_S45), (0.0, 1.0), (_S45, -_S45),
    (-1.0, 0.0), (_S45, _S45), (0.0, -1.0), (-_S45, _S45),
)


def interpolation_weights(interp, fraction, dtype=None):
    """Interpolation weights along one axis, for fractions in ``[0, 1)``.

    Parameters
    ----------
    interp:
        LINEAR, CUBIC, CUBIC_BSPLINE or LANCZOS4/6/8 (``_FAST`` is ignored).
    fraction:
        Array of fractions, ``coordinate - floor(coordinate)``, of any shape.
    dtype:
        float32 or float64, the type the weights are computed in; the fractions are cast to it
        first, as in noa. Default: the dtype of ``fraction``.

    Returns
    -------
    Array of shape ``(S,) + fraction.shape``, ``S = interp.window_size()``. Weight ``k`` applies
    to the sample at ``floor(coordinate) + k - (S - 1) // 2``, so the offsets are ``0, 1`` for
    ``S = 2``, ``-1..2`` for 4, ``-2..3`` for 6 and ``-3..4`` for 8.

    The kernels, at a distance ``t`` from the sample:

    - LINEAR: ``1 - |t|``.
    - CUBIC: Keys' cubic convolution with ``A = -0.5`` (Catmull-Rom). The last weight is one minus
      the others.
    - CUBIC_BSPLINE: the cubic B-spline basis: ``1/6, 2/3, 1/6`` at a fraction of 0.
    - LANCZOS4/6/8: ``sinc(t) * sinc(t / 4)`` on 4, 6 or 8 taps, divided by the sum of the taps so
      that the weights add up to one. The window is the 8-tap one (``a = 4``) for all three sizes;
      the 4- and 6-tap kernels are that kernel truncated, not Lanczos-2 and Lanczos-3. A fraction
      within one machine epsilon of 0 or 1 puts a weight of exactly one on the nearest sample.

    NEAREST raises ``NotImplementedError``: noa's code for it writes ``coefficients[axis][tap]``
    into an array laid out as ``[tap][axis]`` and is not used by its interpolators, which round
    the coordinate instead.
    """
    interp = Interp.parse(interp).erase_fast()
    xp = array_namespace(fraction)
    dtype = np.dtype(fraction.dtype if dtype is None else dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"the weights are float32 or float64, but got {dtype}")
    t = dtype.type
    f = fraction.astype(dtype, copy=False)

    if interp is Interp.NEAREST:
        raise NotImplementedError("noa's nearest-neighbour weights are not usable; round the coordinate")

    if interp is Interp.LINEAR:
        return xp.stack([t(1) - f, f])

    if interp is Interp.CUBIC:
        a = t(-0.5)  # https://stackoverflow.com/a/26828782, some use A=-0.75
        f1 = f + t(1)
        g = t(1) - f
        c0 = ((a * f1 - t(5) * a) * f1 + t(8) * a) * f1 - t(4) * a
        c1 = ((a + t(2)) * f - (a + t(3))) * f * f + t(1)
        c2 = ((a + t(2)) * g - (a + t(3))) * g * g + t(1)
        c3 = t(1) - c0 - c1 - c2
        return xp.stack([c0, c1, c2, c3])

    if interp is Interp.CUBIC_BSPLINE:
        one_sixth = t(1) / t(6)
        two_third = t(2) / t(3)
        one_minus = t(1) - f
        one_squared = one_minus * one_minus
        squared = f * f
        return xp.stack([
            one_sixth * one_squared * one_minus,
            two_third - t(0.5) * squared * (t(2) - f),
            two_third - t(0.5) * one_squared * (t(2) - one_minus),
            one_sixth * squared * f,
        ])

    # Lanczos. One sine and one cosine per element, whatever the window size (the OpenCV trick):
    # sin(y0 + i pi / 4) is expanded with the angle-addition formula.
    size = interp.window_size()
    center = size // 2 - 1
    eps = t(np.finfo(dtype).eps)
    at_first = f <= eps
    at_second = f >= t(1) - eps
    # The general formula divides by zero at these two; they are overwritten below.
    safe = xp.where(at_first | at_second, t(0.5), f)
    pi, quarter = t(np.pi), t(0.25)
    shifted = safe + t(center)
    y0 = -shifted * pi * quarter
    s0, c0 = xp.sin(y0), xp.cos(y0)
    coefficients = []
    total = None
    for i in range(size):
        yj = -(shifted - t(i)) * pi * quarter
        cs_sin, cs_cos = _LANCZOS_CS[i]
        coefficient = (t(cs_sin) * s0 + t(cs_cos) * c0) / (yj * yj)
        coefficients.append(coefficient)
        total = coefficient if total is None else total + coefficient
    scale = t(1) / total  # normalise the convolution kernel
    out = []
    for i, coefficient in enumerate(coefficients):
        coefficient = coefficient * scale
        coefficient = xp.where(at_second, t(1) if i == center + 1 else t(0), coefficient)
        coefficient = xp.where(at_first, t(1) if i == center else t(0), coefficient)
        out.append(coefficient)
    return xp.stack(out)


def _window(interp: Interp) -> tuple[int, int, int]:
    size = interp.window_size()
    return size, -((size - 1) // 2), size // 2


def _floored_indices(xp, coordinates):
    if coordinates.dtype.kind in "iu":
        return coordinates
    return xp.floor(coordinates).astype(xp.int64)


def is_interpolation_window_inbound(interp, shape, coordinates):
    """Whether the interpolation window at each coordinate is fully in bounds.

    ``shape`` is the ``N``-D shape of the data, ``coordinates`` an array ``(.., N)`` of
    coordinates (floored) or of integer indices (taken as they are). Returns a boolean array
    ``(..)``. As in noa, the window of NEAREST is taken to be the two samples of LINEAR.
    """
    _, start, end = _window(Interp.parse(interp))
    xp = array_namespace(coordinates)
    indices = _floored_indices(xp, coordinates)
    inbound = None
    for axis, size in enumerate(shape):
        index = indices[..., axis]
        ok = (index + start >= 0) & (index + end < int(size))
        inbound = ok if inbound is None else inbound & ok
    return inbound


def is_interpolation_window_outbound(interp, shape, coordinates):
    """Whether the interpolation window at each coordinate is fully out of bounds.

    Same arguments as :func:`is_interpolation_window_inbound`.
    """
    _, start, end = _window(Interp.parse(interp))
    xp = array_namespace(coordinates)
    indices = _floored_indices(xp, coordinates)
    outbound = None
    for axis, size in enumerate(shape):
        index = indices[..., axis]
        out = (index + end < 0) | (index + start >= int(size))
        outbound = out if outbound is None else outbound | out
    return outbound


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


def _axis_taps(xp, border: Border, size: int, stride: int, raw):
    """Offsets along one axis of the samples at the indices ``raw``, and whether they are in bounds
    (``None`` when the border mode maps every index into bounds)."""
    if border in (Border.ZERO, Border.VALUE):
        valid = (raw >= 0) & (raw < size)
        return xp.clip(raw, 0, size - 1) * stride, valid
    return index_at(border, size, raw) * stride, None


def _and(a, b):
    if a is None:
        return b
    return a if b is None else a & b


#: Output elements (batches included) interpolated at a time. Bounds the window temporaries (indices,
#: validity and weights of every sample of the window: hundreds of bytes per element) to those of one block.
_BLOCK_ELEMENTS = 1 << 20


def _in_blocks(xp, whole, input, coordinates, per_batch: bool):
    """``whole(coordinates)`` evaluated over blocks of points along the first point axis.

    ``coordinates`` is ``([Bc..,] P.., N)`` and ``whole`` returns ``(Bo.., P..)``. The result is the same
    element for element; only the peak memory changes. Small or malformed calls go straight to ``whole``.
    """
    if xp is not np:  # one kernel launch per call: there are no window temporaries to bound
        return whole(coordinates)
    if coordinates.ndim < 2 or coordinates.shape[-1] not in (1, 2, 3):
        return whole(coordinates)
    first = input.ndim - int(coordinates.shape[-1])
    if first < 0 or (per_batch and coordinates.ndim - 1 < first):
        return whole(coordinates)
    lead = first if per_batch else 0
    point_axes = [a for a in range(lead, coordinates.ndim - 1) if coordinates.shape[a] > 1]
    if not point_axes:
        return whole(coordinates)
    in_batch = tuple(input.shape[:first])
    try:
        out_batch = np.broadcast_shapes(in_batch, tuple(coordinates.shape[:lead])) if per_batch else in_batch
    except ValueError:
        return whole(coordinates)
    total = int(np.prod(out_batch + tuple(coordinates.shape[lead:-1]), dtype=np.int64))
    block_size = block_elements(xp, total, _BLOCK_ELEMENTS)
    if total <= block_size:
        return whole(coordinates)
    axis = point_axes[0]
    size = int(coordinates.shape[axis])
    step = max(1, block_size // (total // size))
    out_axis = len(out_batch) + (axis - lead)
    def block(start: int):
        return whole(coordinates[(slice(None),) * axis + (slice(start, min(start + step, size)),)])

    def write(start: int, part=None):
        output[(slice(None),) * out_axis + (slice(start, min(start + step, size)),)] = (
            block(start) if part is None else part
        )

    # The first block gives the shape and dtype of the result; the others fill it, on several threads.
    first_part = block(0)
    shape = list(first_part.shape)
    shape[out_axis] = size
    output = xp.empty(tuple(shape), dtype=first_part.dtype)
    write(0, first_part)
    del first_part
    for_each_block(xp, write, range(step, size, step))
    return output


def interpolate(input, coordinates, interp=Interp.LINEAR, border=Border.ZERO, cvalue=0, *, per_batch=False):
    """Interpolate 1-D, 2-D or 3-D data at the given coordinates (noa ``interpolate``).

    Large requests are evaluated in blocks of points (see ``_BLOCK_ELEMENTS``); the parameters and the
    result are those of :func:`_interpolate`. ``input`` may be a :class:`~noa_python.xform.Texture`:
    ``interp``, ``border`` and ``cvalue`` are then ignored in favour of the texture's, as in noa.
    """
    if getattr(input, "_is_texture", False):  # the method, border and constant are the texture's
        return input.interpolate(coordinates, per_batch=per_batch)
    xp = array_namespace(input, coordinates)
    return _in_blocks(
        xp, lambda c: _interpolate(input, c, interp, border, cvalue, per_batch=per_batch), input, coordinates,
        per_batch,
    )


def _interpolate(input, coordinates, interp=Interp.LINEAR, border=Border.ZERO, cvalue=0, *, per_batch=False):
    """Interpolate 1-D, 2-D or 3-D data at the given coordinates (noa ``interpolate``).

    Parameters
    ----------
    input:
        Array ``(B.., [[D,] H,] W)`` of float32, float64, complex64 or complex128. The number
        of interpolated axes, N, is the size of the last axis of ``coordinates``; the leading
        axes are batch axes.
    coordinates:
        Array ``(.., N)`` of float32 or float64 coordinates in ``(z, y, x)`` order (other types
        are converted to float64). Its precision is the precision of the floor and of the
        fraction. Coordinates should be finite.
    interp:
        Interpolation method. ``_FAST`` methods are the plain ones (see the module docstring).
    border:
        How samples of the window that are out of bounds are read. Every mode but NOTHING.
    cvalue:
        The constant of ``Border.VALUE``.
    per_batch:
        False: ``coordinates`` is ``(P.., N)`` and every batch element is sampled at the same
        points; the result is ``(B.., P..)``. True: ``coordinates`` is ``(Bc.., P.., N)`` with
        as many batch axes as ``input``; the two sets of batch axes are broadcast against each
        other and the result is ``(broadcast(B.., Bc..), P..)``.

    Returns
    -------
    A new array of the dtype of ``input``.

    The window is summed as in noa: innermost axis first, each partial sum multiplied by the
    weight of the next axis out. CUBIC_BSPLINE reads the data as B-spline coefficients: pass
    data that went through ``cubic_bspline_prefilter`` to interpolate.
    """
    xp = array_namespace(input, coordinates)
    interp = Interp.parse(interp).erase_fast()
    border = Border.parse(border)
    if border is Border.NOTHING:
        raise ValueError("Border.NOTHING is not supported by the interpolators")
    real = real_dtype(input.dtype)
    if coordinates.ndim < 1 or coordinates.shape[-1] not in (1, 2, 3):
        raise ValueError(f"coordinates should have shape (.., N), N in 1, 2, 3, but got {coordinates.shape}")
    n = int(coordinates.shape[-1])
    if input.ndim < n:
        raise ValueError(f"{n}-D coordinates need an input with at least {n} axes, but got {input.ndim}")
    if input.size == 0:
        raise ValueError("empty array detected")
    if coordinates.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        coordinates = coordinates.astype(np.float64)

    first = input.ndim - n
    in_batch = tuple(int(s) for s in input.shape[:first])
    spatial = tuple(int(s) for s in input.shape[first:])
    if per_batch:
        if coordinates.ndim - 1 < first:
            raise ValueError(
                f"per_batch coordinates need the {first} batch axes of the input, but got {coordinates.shape}"
            )
        points = tuple(coordinates.shape[first:-1])
        out_batch = np.broadcast_shapes(in_batch, tuple(coordinates.shape[:first]))
    else:
        points = tuple(coordinates.shape[:-1])
        out_batch = in_batch
    strides = [int(np.prod(spatial[axis + 1:], dtype=np.int64)) for axis in range(n)]
    n_spatial = int(np.prod(spatial, dtype=np.int64))
    offsets = _batch_offsets(xp, in_batch, out_batch, n_spatial).reshape(out_batch + (1,) * len(points))
    flat = input.reshape(-1)
    finite = border in (Border.ZERO, Border.VALUE)
    fill = input.dtype.type(cvalue) if border is Border.VALUE else input.dtype.type(0)

    if xp is not np:  # one kernel launch, the same operations in the same order
        from ._interpolate_gpu import interpolate_gpu

        coordinate_batch = tuple(coordinates.shape[:first]) if per_batch else ()
        which = xp.arange(int(np.prod(coordinate_batch, dtype=np.int64)), dtype=xp.int64)
        which = xp.broadcast_to(which.reshape(coordinate_batch), out_batch)
        return interpolate_gpu(
            xp, input, coordinates, interp, border, fill, real,
            _batch_offsets(xp, in_batch, out_batch, n_spatial), which, points, n,
        )

    if interp is Interp.NEAREST:
        rounded = _round_half_away(xp, coordinates).astype(xp.int64)
        linear_index, valid = offsets, None
        for axis in range(n):
            offset, ok = _axis_taps(xp, border, spatial[axis], strides[axis], rounded[..., axis])
            linear_index = linear_index + offset
            valid = _and(valid, ok)
        out = flat[linear_index]
        if finite:
            out = xp.where(valid, out, fill)
        return xp.asarray(out).astype(input.dtype, copy=False)

    # S=2:           0, 1
    # S=4:       -1, 0, 1, 2
    # S=6:    -2,-1, 0, 1, 2, 3
    # S=8: -3,-2,-1, 0, 1, 2, 3, 4
    size, start, _ = _window(interp)
    floored = xp.floor(coordinates)
    indices = floored.astype(xp.int64)
    weights = interpolation_weights(interp, coordinates - floored, dtype=real)  # (S, .., N)
    taps = [
        [_axis_taps(xp, border, spatial[axis], strides[axis], indices[..., axis] + (start + k))
         for k in range(size)]
        for axis in range(n)
    ]

    def accumulate(axis, linear_index, valid):
        total = None
        for k in range(size):
            offset, ok = taps[axis][k]
            index_k = linear_index + offset
            valid_k = _and(valid, ok)
            if axis == n - 1:
                value = flat[index_k]
                if finite:
                    value = xp.where(valid_k, value, fill)
            else:
                value = accumulate(axis + 1, index_k, valid_k)
            term = value * weights[k][..., axis]
            total = term if total is None else total + term
        return total

    try:
        out = accumulate(0, offsets, None)
    finally:
        # A function that calls itself is a reference cycle with its own closure: clear the name so that the
        # taps and weights it holds are freed on return, not when the cyclic collector next runs.
        accumulate = None
    return xp.asarray(out).astype(input.dtype, copy=False)


def interpolate_1d(
    input, coordinates, interp=Interp.LINEAR, border=Border.ZERO, cvalue=0, *, per_batch=False
):
    """:func:`interpolate` with ``(.., 1)`` coordinates."""
    return _interpolate_nd(1, input, coordinates, interp, border, cvalue, per_batch)


def interpolate_2d(
    input, coordinates, interp=Interp.LINEAR, border=Border.ZERO, cvalue=0, *, per_batch=False
):
    """:func:`interpolate` with ``(.., 2)`` coordinates, in ``(y, x)`` order."""
    return _interpolate_nd(2, input, coordinates, interp, border, cvalue, per_batch)


def interpolate_3d(
    input, coordinates, interp=Interp.LINEAR, border=Border.ZERO, cvalue=0, *, per_batch=False
):
    """:func:`interpolate` with ``(.., 3)`` coordinates, in ``(z, y, x)`` order."""
    return _interpolate_nd(3, input, coordinates, interp, border, cvalue, per_batch)


def _interpolate_nd(n, input, coordinates, interp, border, cvalue, per_batch):
    if coordinates.ndim < 1 or coordinates.shape[-1] != n:
        raise ValueError(f"coordinates should have shape (.., {n}), but got {tuple(coordinates.shape)}")
    return interpolate(input, coordinates, interp, border, cvalue, per_batch=per_batch)
