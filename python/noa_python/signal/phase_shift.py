# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/PhaseShift.hpp and src/noa/fft/core/Frequency.hpp.
"""Shift real-space arrays by multiplying their spectra with a phase ramp.

The factor at the normalised frequency ``f`` (cycles per pixel) for a shift ``s`` (pixels) is
``exp(-2 pi i dot(s, f))``, which moves the content of the real-space array by ``+s``: an integer
shift gives ``numpy.roll(image, s)``. Shifts are in ``(z, y, x)`` order, like the axes.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import frequency_grid, rfft_shape
from ..fft.layout import Layout
from ..fft.remap import remap


def _allclose(x, y, epsilon=1e-6) -> bool:
    """noa ``allclose`` for two scalars of one precision: absolute epsilon, or 2 ULPs relative."""
    ct = type(x)
    diff = abs(x - y)
    if not np.isfinite(diff):
        return False
    return bool(diff <= ct(epsilon) or diff <= max(abs(x), abs(y)) * (np.finfo(ct).eps * ct(2)))


def _is_array(a) -> bool:
    return hasattr(a, "dtype") and hasattr(a, "shape")


def _parse_shifts(shifts):
    """Return ``(vector, array, coord_type)``; one of ``vector`` and ``array`` is ``None``.

    ``vector`` is one shift, as a host array of 1 to 3 values. ``array`` holds one shift per
    batch, ``(B.., R)``: the caller's NumPy or CuPy array, or a host array built from nested
    sequences.

    The precision of the shifts is the precision of all the frequency arithmetic, as in noa, where
    it is the value type of the ``Vec``. NumPy and CuPy arrays of float32 or float64 keep theirs;
    anything else (Python numbers, sequences, integer arrays) is double, like a C++ ``Vec{1.5, 2.}``.
    """
    if _is_array(shifts):
        ct = shifts.dtype.type if shifts.dtype in (np.dtype(np.float32), np.dtype(np.float64)) else np.float64
        if shifts.ndim >= 2:
            return None, shifts.astype(ct, copy=False), ct
        # One vector is a parameter (a Vec, passed by value, in noa). Its one to three values are
        # read on the host: they decide between the zero-shift, half-shift and general paths.
        return np.atleast_1d(np.asarray(shifts.tolist(), dtype=ct)), None, ct
    host = np.asarray(shifts, dtype=np.float64)
    if host.ndim >= 2:
        return None, host, np.float64
    return np.atleast_1d(host), None, np.float64


_GPU_SOURCE = r"""
// One thread per element of the spectra, in the input layout. sizes: the logical sizes of the
// transformed axes, right-aligned (1 for a missing axis); physical: the stored sizes, likewise.
// scaled: 2 pi times the shifts, `rank` values per batch (or one set for all, single_shift).
extern "C" __global__ void phase_shift(
    const REAL* input, REAL* output, const COORD* scaled, long long total, int rank, int single_shift,
    int is_rfft, int centered, int half_shift, COORD cutoff_sqd,
    long long size0, long long size1, long long size2, long long physical0, long long physical1, long long physical2)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long sizes[3] = {size0, size1, size2};
    const long long physical[3] = {physical0, physical1, physical2};
    const long long elements = physical0 * physical1 * physical2;
    const long long p = e % elements;
    const long long index[3] = {p / (physical1 * physical2), (p / physical2) % physical1, p % physical2};
    const COORD* shift = scaled + (single_shift ? 0 : (e / elements) * rank);

    if (half_shift) {  // a shift of half the size along every axis: exp(-i pi k) = +-1, exactly
        long long parity = 0;
        for (int i = 0; i < rank; ++i) {
            const int j = 3 - rank + i;
            const long long n = sizes[j];
            long long k = index[j];
            if (!(is_rfft && j == 2))
                k = centered ? k - n / 2 : (k < (n + 1) / 2 ? k : k - n);
            parity += k < 0 ? -k : k;
        }
        const REAL sign = parity % 2 ? (REAL)-1 : (REAL)1;
        output[2 * e] = input[2 * e] * sign;
        output[2 * e + 1] = input[2 * e + 1] * sign;
        return;
    }
    COORD phase = (COORD)0, fftfreq_sqd = (COORD)0;
    for (int i = 0; i < rank; ++i) {
        const int j = 3 - rank + i;
        const long long n = sizes[j];
        long long k = index[j];
        if (!(is_rfft && j == 2))
            k = centered ? k - n / 2 : (k < (n + 1) / 2 ? k : k - n);
        const COORD f = (COORD)k * ((COORD)1 / (COORD)n);
        const COORD term = f * shift[i];
        phase = i == 0 ? term : phase + term;
        fftfreq_sqd = i == 0 ? f * f : fftfreq_sqd + f * f;
    }
    const REAL angle = (REAL)(-phase);  // cast to the precision of the spectrum before the sine and cosine
    const bool shifted = fftfreq_sqd <= cutoff_sqd;
    const REAL factor_re = shifted ? REAL_COS(angle) : (REAL)1;
    const REAL factor_im = shifted ? REAL_SIN(angle) : (REAL)0;
    const REAL re = input[2 * e], im = input[2 * e + 1];
    output[2 * e] = re * factor_re - im * factor_im;
    output[2 * e + 1] = re * factor_im + im * factor_re;
}
"""
_GPU_KERNELS: dict = {}


def _phase_shift_gpu(xp, x, scaled, single_shift: bool, rank: int, ranked_shape, is_rfft: bool, centered: bool,
                     cutoff_sqd, rdtype, ct, half_shift: bool = False):
    """The general case as one kernel launch: ``x`` times the phase factors, in the input layout."""
    key = (np.dtype(rdtype).name, np.dtype(ct).name)
    kernel = _GPU_KERNELS.get(key)
    if kernel is None:
        single = np.dtype(rdtype) == np.float32
        c = {"float32": "float", "float64": "double"}
        source = (_GPU_SOURCE.replace("REAL_COS", "cosf" if single else "cos")
                  .replace("REAL_SIN", "sinf" if single else "sin")
                  .replace("REAL", c[key[0]]).replace("COORD", c[key[1]]))
        kernel = _GPU_KERNELS[key] = xp.RawKernel(source, "phase_shift", options=("--fmad=false",))
    data = xp.ascontiguousarray(x)
    output = xp.empty(data.shape, dtype=data.dtype)
    sizes = (1,) * (3 - rank) + tuple(ranked_shape)
    physical = (1,) * (3 - rank) + tuple(int(n) for n in data.shape[data.ndim - rank:])
    total = int(data.size)
    threads = 256
    kernel(((total + threads - 1) // threads,), (threads,),
           (data, output, xp.ascontiguousarray(scaled, dtype=ct).reshape(-1), np.int64(total), np.int32(rank),
            np.int32(single_shift), np.int32(is_rfft), np.int32(centered), np.int32(half_shift),
            np.dtype(ct).type(cutoff_sqd),
            np.int64(sizes[0]), np.int64(sizes[1]), np.int64(sizes[2]),
            np.int64(physical[0]), np.int64(physical[1]), np.int64(physical[2])))
    return output


def phase_shift(
    layout: Layout | str,
    x,
    shape: Sequence[int],
    shifts,
    fftfreq_cutoff: float = 1.0,
    *,
    dtype=None,
    xp=None,
):
    """Phase-shift spectra, or compute the phase factors.

    Parameters
    ----------
    layout:
        Layouts of the input and output: ``hx2hx`` or ``fx2fx``, e.g. ``"h"``, ``"h2hc"``,
        ``"fc2f"``.
    x:
        Complex spectrum of shape ``(B.., R)`` in the input layout, or an array with the same
        number of axes that broadcasts to it (as in noa). ``None`` to get the phase factors.
    shape:
        Logical shape of the result (the shape of the real-space array), batch axes included.
    shifts:
        One shift vector of ``R`` values, ``(z, y, x)`` order, in pixels; or an array of them of
        shape ``(B.., R)``, one per batch. **Its last axis sets the rank** ``R`` (1, 2 or 3) and
        therefore which axes are batch axes: a ``DHW`` array with 2-D shifts is a stack of ``HW``
        transforms. A plain number is a 1-D shift. float32 shifts give single-precision
        frequency arithmetic and float64 shifts (or Python numbers) double, as in noa; the
        phase factor itself is evaluated in the precision of the spectrum. An array of shifts
        given as a NumPy or CuPy array must be of the backend of ``x``.
    fftfreq_cutoff:
        Frequencies above this (in cycles per pixel, ``dot(f, f) > cutoff ** 2``) are not
        shifted.
    dtype:
        Only without ``x``: complex dtype of the factors. The default is complex64.
    xp:
        Only without ``x``: ``numpy`` or ``cupy``. The default is the backend of ``shifts`` if
        that is an array of vectors, otherwise ``numpy``.

    Returns
    -------
    A new array in the output layout, of the dtype of ``x``.

    Notes
    -----
    As in noa, a single vector is special-cased: a shift within 1e-6 of zero returns the input,
    remapped (whatever the cutoff); and, when ``fftfreq_cutoff >= sqrt(0.5)``, a shift of half
    the size along every axis multiplies by exactly +1 or -1 at every frequency. An array of
    shifts always takes the general path.

    At the real Nyquist frequency of an even-sized axis the factor of a fractional shift is
    complex, so there the shifted half transform is no longer that of a real array (noa leaves
    this as a TODO); a real inverse transform discards what does not fit.
    """
    layout = Layout.parse(layout)
    if not (layout.is_hx2hx or layout.is_fx2fx):
        raise ValueError(f"the layout should be hx2hx or fx2fx, but got {layout}")
    shape = tuple(int(s) for s in shape)
    is_rfft = layout.is_hx2hx
    physical = rfft_shape(shape) if is_rfft else shape

    vector, array, ct = _parse_shifts(shifts)
    rank = int(vector.shape[0] if vector is not None else array.shape[-1])
    if rank not in (1, 2, 3):
        raise ValueError(f"shifts should have 1, 2 or 3 values per vector, but got {rank}")
    if rank > len(shape):
        raise ValueError(f"{rank}-D shifts need at least {rank} axes, but the shape is {shape}")
    batch_shape, ranked_shape = shape[: len(shape) - rank], shape[len(shape) - rank:]
    array_is_callers = array is not None and _is_array(shifts)

    if x is not None:
        xp = array_namespace(x)
        if dtype is not None:
            raise ValueError("dtype= only applies when x is None: the result has the dtype of x")
        if x.dtype.kind != "c":
            raise TypeError("phase_shift expects a complex array")
        rdtype = real_dtype(x.dtype)
        cdtype = x.dtype
        if x.size == 0:
            raise ValueError("empty array detected")
        if x.ndim != len(physical):
            raise ValueError(
                f"given the logical shape {shape} and the {layout} layout, the input is expected to have "
                f"a shape of {physical}, but got {tuple(x.shape)}"
            )
        if tuple(x.shape) != physical:
            try:
                x = xp.broadcast_to(x, physical)
            except ValueError:
                raise ValueError(
                    f"cannot broadcast an array of shape {tuple(x.shape)} into an array of shape {physical}"
                ) from None
    else:
        if xp is None:
            xp = array_namespace(array) if array_is_callers else np
        cdtype = np.dtype(np.complex64 if dtype is None else dtype)
        if cdtype.kind != "c":
            raise TypeError("dtype should be complex64 or complex128")
        rdtype = real_dtype(cdtype)
        if any(s < 1 for s in shape):
            raise ValueError("empty array detected")

    if array is not None:
        if not array_is_callers:
            array = xp.asarray(array)  # built from nested sequences: placed where the work runs
        elif array_namespace(array) is not xp:
            raise TypeError("the array of shifts and the input should be of the same backend (NumPy or CuPy)")
        if tuple(array.shape[:-1]) != batch_shape:
            raise ValueError(
                f"given the shape {shape} with {rank}-D phase-shifts, the expected shape of the shifts is "
                f"{batch_shape + (rank,)}, but got {tuple(array.shape)}"
            )

    def finish(out):
        return remap(layout, out, shape, rank=rank)  # always a new array

    frequency = frequency_grid(ranked_shape, xp=xp, rfft=is_rfft, centered=layout.is_xc2xx)

    if vector is not None:
        # No shift: a copy, remapped.
        if all(_allclose(s, ct(0)) for s in vector):
            return finish(xp.ones(physical, dtype=cdtype) if x is None else x)

        # A shift of half the size: exp(-i pi k) = +-1, exactly.
        if float(fftfreq_cutoff) >= np.sqrt(0.5):
            if all(_allclose(abs(s), ct(n) / ct(2)) for s, n in zip(vector, ranked_shape)):
                if x is not None and xp is not np:  # one launch, and no second copy
                    out = _phase_shift_gpu(xp, x, xp.zeros(rank, dtype=ct), True, rank, ranked_shape, is_rfft,
                                           layout.is_xc2xx, ct(0), rdtype, ct, half_shift=True)
                    return out if layout.is_xc2xx == layout.is_xx2xc else finish(out)
                sign = None
                for k in frequency:
                    k_sign = 1 - 2 * (abs(k) % 2)
                    sign = k_sign if sign is None else sign * k_sign
                if x is None:
                    return finish(xp.broadcast_to(sign.astype(cdtype), physical))
                return finish(x * sign.astype(rdtype))

    # The general case. Everything up to the phase is computed in the precision of the shifts.
    two_pi = ct(2) * ct(np.pi)
    if x is not None and xp is not np:  # one kernel launch: the same operations in the same order
        if vector is not None:
            scaled = xp.asarray(np.array([two_pi * v for v in vector], dtype=ct))
        else:
            scaled = array * two_pi
        cutoff = ct(fftfreq_cutoff)
        out = _phase_shift_gpu(xp, x, scaled, vector is not None, rank, ranked_shape, is_rfft,
                               layout.is_xc2xx, cutoff * cutoff, rdtype, ct)
        # The kernel wrote a new array in the input layout: nothing to copy when that is the output's.
        return out if layout.is_xc2xx == layout.is_xx2xc else finish(out)
    fftfreq_sqd = phase = None
    for i, (k, n) in enumerate(zip(frequency, ranked_shape)):
        f = k.astype(ct) * (ct(1) / ct(n))
        if vector is not None:
            scaled_shift = two_pi * vector[i]  # a scalar of the precision of the shifts
        else:
            scaled_shift = (array[..., i] * two_pi).reshape(batch_shape + (1,) * rank)
        term = f * scaled_shift
        phase = term if phase is None else phase + term
        fftfreq_sqd = f * f if fftfreq_sqd is None else fftfreq_sqd + f * f
    cutoff = ct(fftfreq_cutoff)
    shifted = fftfreq_sqd <= cutoff * cutoff
    phase = (-phase).astype(rdtype)  # cast to the precision of the spectrum before sincos, as in noa

    factor = xp.empty(phase.shape, dtype=cdtype)
    factor.real = xp.where(shifted, xp.cos(phase), xp.ones_like(phase))
    factor.imag = xp.where(shifted, xp.sin(phase), xp.zeros_like(phase))
    if x is None:
        return finish(xp.broadcast_to(factor, physical))
    return finish(x * factor)


def _phase_shift_nd(n: int, layout, x, shape, shifts, fftfreq_cutoff, options):
    vector, array, _ = _parse_shifts(shifts)
    got = int(vector.shape[0] if vector is not None else array.shape[-1])
    if got != n:
        raise ValueError(f"phase_shift_{n}d expects {n} value(s) per shift, but got {got}")
    return phase_shift(layout, x, shape, shifts, fftfreq_cutoff, **options)


def phase_shift_1d(layout, x, shape, shifts, fftfreq_cutoff: float = 1.0, **options):
    """:func:`phase_shift` with 1-D shifts: a number, ``(1,)`` or ``(B.., 1)``."""
    return _phase_shift_nd(1, layout, x, shape, shifts, fftfreq_cutoff, options)


def phase_shift_2d(layout, x, shape, shifts, fftfreq_cutoff: float = 1.0, **options):
    """:func:`phase_shift` with 2-D shifts: ``(2,)`` or ``(B.., 2)``, in ``(y, x)`` order."""
    return _phase_shift_nd(2, layout, x, shape, shifts, fftfreq_cutoff, options)


def phase_shift_3d(layout, x, shape, shifts, fftfreq_cutoff: float = 1.0, **options):
    """:func:`phase_shift` with 3-D shifts: ``(3,)`` or ``(B.., 3)``, in ``(z, y, x)`` order."""
    return _phase_shift_nd(3, layout, x, shape, shifts, fftfreq_cutoff, options)
