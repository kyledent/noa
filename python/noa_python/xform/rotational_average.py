# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/RotationalAverage.hpp.
"""Rotational averages of spectra, and the equiphase operations on 1-D spectra.

- :func:`rotational_average`: the 1-D radial sum or average of 2-D or 3-D spectra.
- :func:`equiphase_average`: the same for 2-D spectra, along the iso-phase curves of anisotropic
  CTFs (``CTFAnisotropic.isotropic_fftfreq`` replaces the magnitude of the frequency).
- :func:`equiphase_rescale_and_average_1d`: 1-D spectra are stretched so that the phases of their
  CTFs match a target CTF, then summed or averaged.
- :func:`equiphase_rescale_1d`: the same stretch by interpolation, without the reduction.

How an element is binned (noa ``LerpAndAddAtomicallyToOutput``). The output has ``n_shells``
bins whose centres span the output frequency range ``[start, stop]`` linearly, both ends
included. An element at the frequency ``f`` has the fractional bin coordinate
``radius = (f - start) / (stop - start) * (n_shells - 1)`` and is split between the bins
``floor(radius)`` and ``floor(radius) + 1`` with the linear weights ``1 - t`` and ``t``,
``t = radius - floor(radius)``. A half that falls outside ``[0, n_shells - 1]`` is dropped, the
other half is kept: an element just below the first bin, or just above the last one, still
contributes its partial weight. There is no other rasterisation in noa (a nearest-bin option
is a TODO there).

The weights are the sums of these linear weights. The sum output is the sum of
``value * weight``; the average is that sum divided by the weights, and 0 where the weight is
below the machine epsilon of the output precision (noa ``divide_safe``).

Half layouts. Every stored element is binned once. A half spectrum (``h``, ``hc``) holds only
half of the elements of the full one, so sums and weights of a half spectrum are not those of
the full spectrum of the same data, and neither are the averages: the full layouts count twice
the elements with ``0 < x < Nyquist``, and once the ``x = 0`` column (and the ``x`` Nyquist
column of an even width), which the half layouts hold in full. ``h`` and ``hc`` give the same
result, as do ``f`` and ``fc``.

Precision. As in noa, the frequencies, the bin coordinates and the linear weights are computed
in the precision of the output (float32 for float32/complex64). Unlike noa, which adds every
contribution to the output in the output precision and in the order the threads run, the
sums are accumulated in double precision and cast once at the end.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import frequency_grid, rank_checked, rfft_shape
from ..fft.layout import Layout
from ..signal.ctf import CTFAnisotropic, CTFIsotropic
from .interpolation import Interp, interpolation_weights

__all__ = [
    "rotational_average",
    "rotational_average_2d",
    "rotational_average_3d",
    "equiphase_average",
    "equiphase_average_2d",
    "equiphase_rescale_and_average_1d",
    "equiphase_rescale_1d",
]

#: noa's default ``RotationalAverageOptions::input_fftfreq`` and ``output_fftfreq``.
FFTFREQ_DEFAULT = (0.0, -1.0, True)


# -- helpers ------------------------------------------------------------------------------------
def _parse_range(fftfreq_range) -> tuple[float, float, bool]:
    """(start, stop, endpoint) from a tuple of 2 or 3, or an object with these attributes."""
    if hasattr(fftfreq_range, "start") and hasattr(fftfreq_range, "stop"):
        return (float(fftfreq_range.start), float(fftfreq_range.stop),
                bool(getattr(fftfreq_range, "endpoint", True)))
    values = tuple(fftfreq_range)
    if len(values) == 2:
        return float(values[0]), float(values[1]), True
    if len(values) == 3:
        return float(values[0]), float(values[1]), bool(values[2])
    raise ValueError("a frequency range should be (start, stop) or (start, stop, endpoint)")


def _parse_layout(layout) -> Layout:
    """H2H, HC2H, F2H or FC2H. The name of the input layout alone (``"hc"``) is accepted."""
    if isinstance(layout, str) and layout.upper() in ("H", "HC", "F", "FC"):
        layout = f"{layout}2h"
    layout = Layout.parse(layout)
    if not layout.is_xx2hx or layout.is_xx2xc:
        raise ValueError(f"the layout should be h2h, hc2h, f2h or fc2h, but got {layout}")
    return layout


def _linspace_step(start, stop, endpoint: bool, size: int):
    """noa ``Linspace::for_size(size).step``, in the type of ``start`` and ``stop``."""
    ct = type(start)
    count = max(1, int(size) - int(endpoint))
    with np.errstate(all="ignore"):
        return ct((stop - start) / ct(count))


def _output_dtypes(input, dtype):
    """(output dtype, whether the power spectrum is computed), following noa's spectrum types."""
    real_dtype(input.dtype)  # rejects anything that is not f32/f64/c64/c128
    out_dtype = np.dtype(input.dtype if dtype is None else dtype)
    real_dtype(out_dtype)
    input_is_complex = input.dtype.kind == "c"
    if out_dtype.kind == "c" and not input_is_complex:
        raise TypeError("a real input cannot give a complex output")
    return out_dtype, input_is_complex and out_dtype.kind != "c"


def _cast_or_abs_squared(x, out_dtype, power: bool):
    if power:  # noa abs_squared: re * re + im * im, in the precision of the input
        re, im = x.real, x.imag
        return (re * re + im * im).astype(out_dtype, copy=False)
    return x.astype(out_dtype, copy=False)


def _batch_reduction(in_batch: tuple[int, ...], reduce_batch_axes):
    """Output batch shape, and for each input batch the flat index of its output batch."""
    nb = len(in_batch)
    if isinstance(reduce_batch_axes, (int, np.integer)):
        reduce_batch_axes = (reduce_batch_axes,)
    reduced = set()
    for axis in reduce_batch_axes:
        axis = int(axis)
        if not -nb <= axis < nb:
            raise ValueError(f"batch axis {axis} is out of range: there are {nb} batch axes")
        reduced.add(axis % nb)
    out_batch = tuple(1 if i in reduced else b for i, b in enumerate(in_batch))
    index = np.zeros(in_batch, dtype=np.int64)
    stride = 1
    for axis in reversed(range(nb)):
        if axis in reduced:
            continue
        along = [1] * nb
        along[axis] = in_batch[axis]
        index = index + np.arange(in_batch[axis], dtype=np.int64).reshape(along) * stride
        stride *= in_batch[axis]
    return out_batch, index


def _output_range(output_fftfreq, n_shells: int, ct, default_stop=None):
    """(start, span, cutoffs) of the output bins, in the coordinate precision ``ct``.

    The range is turned into an inclusive one, as noa does. With ``default_stop`` (the
    rotational averages), a negative start is 0 and a stop that is negative or zero is the
    highest input frequency.
    """
    start, stop, endpoint = _parse_range(output_fftfreq)
    start, stop = ct(start), ct(stop)
    if default_stop is not None:
        if start < 0:
            start = ct(0)
        if stop <= 0:
            stop = default_stop
    if not endpoint:
        stop = ct(stop - _linspace_step(start, stop, False, n_shells))
    span = ct(stop - start)
    step = _linspace_step(start, stop, True, n_shells)
    # noa: the frequencies outside of these cannot contribute and are skipped. The second one is
    # stop + (n_shells - 1) * step in noa, which is looser than needed but decides what a single
    # shell (n_shells == 1) receives, so it is kept as it is.
    cutoff = (ct(start + ct(-1) * step), ct(stop + ct(n_shells - 1) * step))
    return start, span, cutoff


_BIN_SOURCE = r"""
extern "C" __global__ void lerp_and_add(
    const REAL* value, const COORD* fftfreq, const bool* valid, const long long* offsets,
    double* sums, double* weights, long long total, long long points, long long fftfreq_size,
    int components, int has_valid, COORD start, COORD span, COORD cutoff_low, COORD cutoff_high,
    long long n_shells)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const COORD f = fftfreq[e % fftfreq_size];
    const COORD radius = ((f - start) / span) * (COORD)(n_shells - 1);
    if (!(f >= cutoff_low && f <= cutoff_high && isfinite(radius)) || (has_valid && !valid[e % fftfreq_size]))
        return;
    const COORD radius_floor = COORD_FLOOR(radius);
    const COORD fraction_high = radius - radius_floor;
    const COORD fraction[2] = {(COORD)1 - fraction_high, fraction_high};
    const long long low = (long long)radius_floor;
    for (int s = 0; s < 2; ++s) {
        const long long shell = low + s;
        if (shell < 0 || shell > n_shells - 1)
            continue;
        const REAL weight = (REAL)fraction[s];  // cast before the product, as in noa
        const long long index = offsets[e / points] + shell;
        for (int part = 0; part < components; ++part)
            atomicAdd(sums + index * components + part, (double)(value[e * components + part] * weight));
        atomicAdd(weights + index, (double)weight);
    }
}
"""
_BIN_KERNELS: dict = {}


def _bin_gpu(xp, value, fftfreq, valid, offsets, sums, weights, start, span, cutoff, n_shells, out_real):
    """The two bincounts of :func:`_lerp_and_add` as one kernel: every element adds its two
    contributions to ``sums`` and ``weights`` (double precision) with atomic additions."""
    ct = np.dtype(fftfreq.dtype)
    key = (np.dtype(out_real).name, ct.name)
    kernel = _BIN_KERNELS.get(key)
    if kernel is None:
        c = {"float32": "float", "float64": "double"}
        source = (_BIN_SOURCE.replace("COORD_FLOOR", "floorf" if ct == np.float32 else "floor")
                  .replace("REAL", c[np.dtype(out_real).name]).replace("COORD", c[ct.name]))
        kernel = _BIN_KERNELS[key] = xp.RawKernel(source, "lerp_and_add", options=("--fmad=false",))
    # The frequencies either repeat over the leading (batch) axes of the values or are given for each.
    trailing = tuple(fftfreq.shape) == tuple(value.shape[value.ndim - fftfreq.ndim:]) if fftfreq.ndim else False
    if not trailing:
        fftfreq = xp.broadcast_to(fftfreq, value.shape)
    if valid is not None:
        valid = xp.ascontiguousarray(xp.broadcast_to(valid, fftfreq.shape), dtype=xp.bool_)
    fftfreq = xp.ascontiguousarray(fftfreq)
    total = int(value.size)
    points = total // int(offsets.size)
    threads = 256
    kernel(
        ((total + threads - 1) // threads,), (threads,),
        (xp.ascontiguousarray(value), fftfreq, fftfreq if valid is None else valid,
         xp.ascontiguousarray(offsets, dtype=xp.int64).reshape(-1), sums, weights,
         np.int64(total), np.int64(points), np.int64(fftfreq.size),
         np.int32(2 if value.dtype.kind == "c" else 1), np.int32(valid is not None),
         ct.type(start), ct.type(span), ct.type(cutoff[0]), ct.type(cutoff[1]), np.int64(n_shells)),
    )


def _bin(xp, value, fftfreq, valid, start, span, cutoff, n_shells: int, out_index, out_real, sums, weights):
    """Add to ``sums`` and ``weights`` the two contributions of every element (array expressions)."""
    ct = fftfreq.dtype.type
    max_shell = n_shells - 1
    n_point_axes = value.ndim - out_index.ndim

    # fftfreq to output index (noa: in the coordinate precision).
    with np.errstate(all="ignore"):  # an empty range divides by zero; handled below
        scaled = (fftfreq - start) / span
        radius = scaled * ct(max_shell)
        radius_floor = xp.floor(radius)
        fraction_high = radius - radius_floor
        fraction_low = ct(1) - fraction_high

    # noa skips "fftfreq < cutoff[0] or fftfreq > cutoff[1]". A frequency or a bin coordinate
    # that is not finite (a CTF without spherical aberration, an empty output range) is undefined
    # behaviour in noa, where it is converted to an integer; here it contributes nothing.
    keep = (fftfreq >= cutoff[0]) & (fftfreq <= cutoff[1]) & xp.isfinite(radius)
    if valid is not None:
        keep = keep & valid
    shell_low = xp.where(keep, radius_floor, ct(0)).astype(xp.int64)
    shell_high = shell_low + 1

    offsets = xp.asarray(out_index.reshape(out_index.shape + (1,) * n_point_axes) * n_shells)
    size = int(sums.size)

    for shell, fraction in ((shell_low, fraction_low), (shell_high, fraction_high)):
        inside = keep & (shell >= 0) & (shell <= max_shell)
        # The weight is cast to the real type of the output before the product, as in noa.
        weight = xp.where(inside, fraction, ct(0)).astype(out_real, copy=False)
        index = xp.broadcast_to(xp.where(inside, shell, 0) + offsets, value.shape).ravel()
        contribution = (value * weight).ravel()
        if contribution.dtype.kind == "c":  # bincount takes real weights only
            sums += (xp.bincount(index, weights=contribution.real.copy(), minlength=size)
                     + 1j * xp.bincount(index, weights=contribution.imag.copy(), minlength=size))
        else:
            sums += xp.bincount(index, weights=contribution, minlength=size)
        weights += xp.bincount(
            index, weights=xp.broadcast_to(weight, value.shape).ravel(), minlength=size)


def _lerp_and_add(xp, value, fftfreq, valid, start, span, cutoff, n_shells: int,
                  out_batch: tuple[int, ...], out_index, out_dtype, average: bool):
    """Bin ``value`` (B.., P..) at the frequencies ``fftfreq`` (broadcastable to it).

    ``out_index`` (NumPy, shape B..) is the flat output batch of every input batch. Returns the
    sums or averages ``(out_batch.., n_shells)`` and the weights.
    """
    out_real = real_dtype(out_dtype)
    n_out = int(np.prod(out_batch, dtype=np.int64))
    size = n_out * n_shells
    sums = xp.zeros(size, dtype=np.complex128 if out_dtype.kind == "c" else np.float64)
    weights = xp.zeros(size, dtype=np.float64)

    if xp is not np and value.size:  # one kernel launch in place of the four bincounts
        _bin_gpu(xp, value.astype(out_dtype, copy=False), fftfreq, valid,
                 xp.asarray(out_index.reshape(-1) * n_shells), sums, weights, start, span, cutoff, n_shells,
                 out_real)
    else:
        _bin(xp, value, fftfreq, valid, start, span, cutoff, n_shells, out_index, out_real, sums, weights)

    shape = tuple(out_batch) + (n_shells,)
    output = sums.astype(out_dtype).reshape(shape)
    weights = weights.astype(out_real).reshape(shape)
    if average:  # some shells can be empty: noa divide_safe
        nonzero = xp.abs(weights) >= np.finfo(out_real).eps
        quotient = output / xp.where(nonzero, weights, out_real.type(1))
        output = xp.where(nonzero, quotient, out_dtype.type(0)).astype(out_dtype, copy=False)
    return output, weights


def _ctf_grid(ctf, kind, batch_shape: tuple[int, ...], what: str, *, exact: bool):
    """A single CTF, or an object array of CTFs with (or broadcastable to) ``batch_shape``."""
    if isinstance(ctf, kind):
        return ctf
    if isinstance(ctf, (CTFIsotropic, CTFAnisotropic)):
        raise TypeError(f"{what}: expected a {kind.__name__}, but got a {type(ctf).__name__}")
    ctfs = np.asarray(ctf, dtype=object)
    if ctfs.size == 0 or not all(isinstance(c, kind) for c in ctfs.ravel()):
        raise TypeError(f"{what}: expected a {kind.__name__} or a non-empty (nested) sequence of them")
    ok = ctfs.shape == batch_shape
    if not ok and not exact:
        ok = ctfs.ndim == len(batch_shape) and all(
            c in (1, b) for c, b in zip(ctfs.shape, batch_shape))
    if not ok:
        raise ValueError(
            f"{what}: the CTFs should match the batch axes, but got ctf:shape={ctfs.shape} "
            f"and batches={batch_shape}")
    return ctfs if exact else np.broadcast_to(ctfs, batch_shape)


def _ctf_fftfreq_at(ctf: CTFIsotropic, phase):
    """``CTFIsotropic.fftfreq_at`` for a NumPy array of phases: (frequencies, has_value).

    The method of the class takes one phase; this is the same arithmetic, in double precision as
    in noa, on an array. ``has_value`` is False where noa returns no value (negative
    discriminant).
    """
    a = float(ctf._k2)
    b = float(ctf._k1) * float(ctf._defocus_angstroms)
    c = -(np.asarray(phase, dtype=np.float64) + float(ctf._phase_shift) + float(ctf._k3))
    with np.errstate(all="ignore"):
        d = b * b - 4 * a * c
        has_value = ~(d < 0)
        sqrt_d = np.sqrt(np.where(has_value, d, 0.0))
        numerator = -b + np.copysign(sqrt_d, b)
        denominator = np.float64(2 * a)
        fftfreq = np.sqrt(np.abs(numerator / denominator)) * float(ctf._pixel_size)
    return fftfreq, has_value


def _check_rescale_range(name: str, fftfreq_range):
    start, stop, endpoint = _parse_range(fftfreq_range)
    if not (start >= 0 and start < stop):
        raise ValueError(f"invalid {name} fftfreq range: start={start}, stop={stop}")
    return start, stop, endpoint


# -- rotational averages --------------------------------------------------------------------------
def _launch_rotational_average(layout, input, shape, ctf, *, rank, n_shells, input_fftfreq,
                               output_fftfreq, average, dtype, reduce_batch_axes):
    layout = _parse_layout(layout)
    xp = array_namespace(input)
    shape = tuple(int(s) for s in shape)
    if input.size == 0 or any(s < 1 for s in shape):
        raise ValueError("empty array detected")
    if rank is not None and 1 <= int(rank) <= 3 and int(rank) > len(shape):
        raise ValueError(f"a rank of {rank} needs at least {rank} axes, but the shape is {shape}")
    r = rank_checked(shape, rank)
    if r not in (2, 3):
        raise ValueError(f"rotational averages are for spectra of rank 2 or 3, but got rank {r}")
    if ctf is not None and r != 2:
        raise ValueError("only spectra of rank 2 are supported with anisotropic CTFs")

    is_rfft = layout.is_hx2xx
    expected = rfft_shape(shape) if is_rfft else shape
    if tuple(input.shape) != expected:
        raise ValueError(
            "the input array does not match the logical shape. Got "
            f"input:shape={tuple(input.shape)}, shape={shape}, layout={layout}")
    out_dtype, power = _output_dtypes(input, dtype)
    ct = real_dtype(out_dtype).type  # noa: coord_t, the real type of the output

    batch, shape_r = shape[:len(shape) - r], shape[len(shape) - r:]
    n_shells = min(shape_r) // 2 + 1 if n_shells is None else int(n_shells)
    if n_shells < 1:
        raise ValueError(f"the number of shells should be at least 1, but got {n_shells}")

    in_start, in_stop, in_endpoint = _parse_range(input_fftfreq)
    if not abs(in_start) <= 1e-6:  # noa: allclose(start, 0.)
        raise ValueError(f"the starting fftfreq should be 0, but got {in_start}")
    in_stop = ct(in_stop)

    # If the input stop is negative or zero, it is the highest frequency of each axis.
    max_input_fftfreq = ct(-1)
    fftfreq_nd = []
    for k, n in zip(frequency_grid(shape_r, xp=xp, rfft=is_rfft, centered=layout.is_xc2xx), shape_r):
        fftfreq_end = ct(n // 2) / ct(n) if in_stop <= 0 else in_stop
        max_input_fftfreq = max(max_input_fftfreq, fftfreq_end)
        step = _linspace_step(ct(0), fftfreq_end, in_endpoint, n // 2 + 1)
        fftfreq_nd.append(k.astype(ct) * step)

    start, span, cutoff = _output_range(output_fftfreq, n_shells, ct, default_stop=max_input_fftfreq)

    if ctf is None:
        dot = fftfreq_nd[0] * fftfreq_nd[0]
        for f in fftfreq_nd[1:]:
            dot = dot + f * f
        fftfreq = xp.sqrt(dot)
    else:
        # Correct for the anisotropic field (pixel size and defocus). The CTF computes in its own
        # precision and the result is cast to the coordinate precision, as in noa.
        ctfs = _ctf_grid(ctf, CTFAnisotropic, batch, "input_ctf", exact=True)
        pair = (fftfreq_nd[0], fftfreq_nd[1])
        if isinstance(ctfs, CTFAnisotropic):
            fftfreq = ctfs.isotropic_fftfreq(pair).astype(ct, copy=False)
        else:
            per_batch = [c.isotropic_fftfreq(pair).astype(ct, copy=False) for c in ctfs.ravel()]
            fftfreq = xp.stack(per_batch).reshape(batch + per_batch[0].shape)

    value = _cast_or_abs_squared(input, out_dtype, power)
    out_batch, out_index = _batch_reduction(batch, reduce_batch_axes)
    return _lerp_and_add(xp, value, fftfreq, None, start, span, cutoff, n_shells,
                         out_batch, out_index, out_dtype, bool(average))


def rotational_average(layout, input, shape: Sequence[int], *, rank: int | None = None,
                       n_shells: int | None = None, input_fftfreq=FFTFREQ_DEFAULT,
                       output_fftfreq=FFTFREQ_DEFAULT, average: bool = True, dtype=None,
                       reduce_batch_axes=()):
    """Rotational sum or average of 2-D or 3-D spectra.

    Parameters
    ----------
    layout:
        Layout of the input: ``"h2h"``, ``"hc2h"``, ``"f2h"`` or ``"fc2h"`` (or ``"h"``,
        ``"hc"``, ``"f"``, ``"fc"``). The output is a vector of shells either way.
    input:
        Spectra ``(B.., H, W)`` or ``(B.., D, H, W)`` in that layout, real or complex.
    shape:
        Logical shape of the input, batch axes included.
    rank:
        2 or 3: the number of trailing axes of a spectrum. Required for 3-D shapes
        (``DHW`` or ``BHW``?); read from the ``B..DHW`` convention for 4 or more axes.
    n_shells:
        Number of output shells. noa reads it from the output array; the default here is the
        one noa's documentation and tests use, ``min(spectrum shape) // 2 + 1``.
    input_fftfreq:
        ``(start, stop[, endpoint])``: the frequency range, in cycles/pixel, the input spans
        along each axis from index 0 to index ``n // 2`` (``endpoint=False``: ``n // 2 + 1``).
        The start should be 0. A stop that is negative or zero (the default) is the highest
        frequency of each axis, ``(n // 2) / n``: the only correct choice for spectra with both
        odd and even sizes.
    output_fftfreq:
        ``(start, stop[, endpoint])``: the frequencies of the first and of the last shell
        (``endpoint=False``: the last shell is one step before the stop). A negative start is
        0. A stop that is negative or zero is the highest of the input stops, so that the
        default is ``[0, max((n // 2) / n)]``.
    average:
        Divide the sums by the weights; shells without weight are 0. False: return the sums.
    dtype:
        dtype of the output. The default is the dtype of the input. A real dtype with a
        complex input gives the average of the power spectrum, ``|input| ** 2``. A real input
        cannot give a complex output. The frequencies are computed in this precision.
    reduce_batch_axes:
        Batch axes over which the spectra are reduced together; they are kept with a size of 1
        (in noa: output batch axes of size 1).

    Returns
    -------
    ``(output, weights)``, each ``(Bo.., n_shells)``. The weights are the sums of the linear
    weights, a real array of the precision of the output; with ``average=False`` they are what
    the sums have to be divided by.

    See the module docstring for the binning, the half layouts and the precision.
    """
    return _launch_rotational_average(
        layout, input, shape, None, rank=rank, n_shells=n_shells, input_fftfreq=input_fftfreq,
        output_fftfreq=output_fftfreq, average=average, dtype=dtype,
        reduce_batch_axes=reduce_batch_axes)


def rotational_average_2d(layout, input, shape, **options):
    return rotational_average(layout, input, shape, rank=2, **options)


def rotational_average_3d(layout, input, shape, **options):
    return rotational_average(layout, input, shape, rank=3, **options)


def equiphase_average(layout, input, shape: Sequence[int], input_ctf, *,
                      n_shells: int | None = None, input_fftfreq=FFTFREQ_DEFAULT,
                      output_fftfreq=FFTFREQ_DEFAULT, average: bool = True, dtype=None,
                      reduce_batch_axes=()):
    """Rotational sum or average of 2-D spectra, corrected for the anisotropy of their CTFs.

    Same as :func:`rotational_average` for spectra of rank 2, except that each element is
    binned at ``input_ctf.isotropic_fftfreq((fy, fx))`` instead of at the magnitude of its
    frequency: the anisotropic pixel size and the astigmatism are accounted for, so that the
    result is the 1-D spectrum of the astigmatism-free CTF at the mean pixel size.

    ``input_ctf`` is a :class:`~noa_python.signal.ctf.CTFAnisotropic`, used for every batch, or
    a (nested) sequence of them of the shape of the batch axes ``(B..)``. The CTF computes in
    its own precision (``dtype=`` of the CTF); the result is cast to the precision of the
    output. A CTF without spherical aberration has no finite isotropic frequency (as in noa)
    and nothing is binned.
    """
    if input_ctf is None:
        raise TypeError("equiphase_average needs a CTFAnisotropic, or one per batch")
    return _launch_rotational_average(
        layout, input, shape, input_ctf, rank=2, n_shells=n_shells, input_fftfreq=input_fftfreq,
        output_fftfreq=output_fftfreq, average=average, dtype=dtype,
        reduce_batch_axes=reduce_batch_axes)


def equiphase_average_2d(layout, input, shape, input_ctf, **options):
    return equiphase_average(layout, input, shape, input_ctf, **options)


# -- 1-D equiphase operations ---------------------------------------------------------------------
def equiphase_rescale_and_average_1d(input, input_fftfreq, input_ctf, output_fftfreq, output_ctf,
                                     *, n_shells: int | None = None, average: bool = True,
                                     dtype=None, reduce_batch_axes=()):
    """Stretch 1-D spectra so that the phases of their CTFs match a target CTF, and sum them.

    An input element at the frequency ``f`` has the phase ``input_ctf.phase_at(f)``; it is
    binned (linear weights, see the module docstring) at the frequency where the output CTF has
    that phase, ``output_ctf.fftfreq_at(phase)``. Elements whose phase the output CTF does not
    reach are dropped.

    Parameters
    ----------
    input:
        Spectra ``(B.., W)``, real or complex.
    input_fftfreq:
        ``(start, stop[, endpoint])``: the frequencies, in cycles/pixel, of the first and last
        input elements. ``0 <= start < stop``; nothing is defaulted.
    input_ctf:
        A :class:`~noa_python.signal.ctf.CTFIsotropic`, or a (nested) sequence of them of shape
        ``(B..)``. Each input value is multiplied by the scale of its CTF.
    output_fftfreq:
        ``(start, stop[, endpoint])``: the frequencies of the first and last output shells.
    output_ctf:
        The target CTF, or a (nested) sequence of them that broadcasts to ``(B..)`` (so, one
        per output batch along the reduced axes).
    n_shells:
        Number of output elements. Default: the number of input elements.
    average, dtype, reduce_batch_axes:
        As for :func:`rotational_average`. Reduce the batch axes to fuse several spectra.

    Returns
    -------
    ``(output, weights)``, each ``(Bo.., n_shells)``.

    As in noa, the scale of the input CTF multiplies the values but not the weights: the average
    is ``sum(scale * value * w) / sum(w)``.
    """
    xp = array_namespace(input)
    if input.ndim < 1 or input.size == 0:
        raise ValueError("empty array detected")
    out_dtype, power = _output_dtypes(input, dtype)
    out_real = real_dtype(out_dtype)
    ct = out_real.type
    batch, n_input = tuple(input.shape[:-1]), int(input.shape[-1])
    n_shells = n_input if n_shells is None else int(n_shells)
    if n_shells < 1:
        raise ValueError(f"the number of shells should be at least 1, but got {n_shells}")

    in_start, in_stop, in_endpoint = _check_rescale_range("input", input_fftfreq)
    _check_rescale_range("output", output_fftfreq)
    in_start, in_stop = ct(in_start), ct(in_stop)
    in_step = _linspace_step(in_start, in_stop, in_endpoint, n_input)
    start, span, cutoff = _output_range(output_fftfreq, n_shells, ct)

    input_ctfs = _ctf_grid(input_ctf, CTFIsotropic, batch, "input_ctf", exact=True)
    output_ctfs = _ctf_grid(output_ctf, CTFIsotropic, batch, "output_ctf", exact=False)

    # The frequencies depend on the parameters only: they are computed on the host, then moved.
    input_freq = in_start + np.arange(n_input).astype(ct) * in_step

    def one(ctf_in, ctf_out):
        fftfreq, has_value = _ctf_fftfreq_at(ctf_out, ctf_in.phase_at(input_freq))
        return fftfreq.astype(ct), has_value

    single = isinstance(input_ctfs, CTFIsotropic) and isinstance(output_ctfs, CTFIsotropic)
    if single:
        fftfreq, has_value = one(input_ctfs, output_ctfs)
        scale = out_real.type(input_ctfs.scale)
    else:
        if isinstance(input_ctfs, CTFIsotropic):
            input_ctfs = np.broadcast_to(np.asarray(input_ctfs, dtype=object), batch)
        if isinstance(output_ctfs, CTFIsotropic):
            output_ctfs = np.broadcast_to(np.asarray(output_ctfs, dtype=object), batch)
        fftfreq = np.empty(batch + (n_input,), dtype=ct)
        has_value = np.empty(batch + (n_input,), dtype=bool)
        scale = np.empty(batch + (1,), dtype=out_real)
        for index in np.ndindex(*batch):
            fftfreq[index], has_value[index] = one(input_ctfs[index], output_ctfs[index])
            scale[index] = input_ctfs[index].scale
        scale = xp.asarray(scale)

    value = _cast_or_abs_squared(input, out_dtype, power) * scale
    out_batch, out_index = _batch_reduction(batch, reduce_batch_axes)
    return _lerp_and_add(xp, value, xp.asarray(fftfreq), xp.asarray(has_value), start, span,
                         cutoff, n_shells, out_batch, out_index, out_dtype, bool(average))


def _round_half_away(xp, x):
    """``std::round``: to nearest, halves away from zero."""
    truncated = xp.trunc(x)
    away = truncated + xp.copysign(xp.ones_like(x), x)
    return xp.where(xp.abs(x - truncated) >= 0.5, away, truncated)


def equiphase_rescale_1d(input, input_fftfreq, input_ctf, output_fftfreq, output_ctf, *,
                         n_shells: int | None = None, interp=Interp.LINEAR, dtype=None):
    """Stretch 1-D spectra so that the phases of their CTFs match a target CTF.

    An output element at the frequency ``f`` has the phase ``output_ctf.phase_at(f)``; it is
    read from the input, by interpolation, at the frequency where the input CTF has that
    phase. It is 0 where the input CTF does not reach the phase, and samples of the
    interpolation window beyond the last input element are read as 0. The input is read as a
    half (rFFT) spectrum: a sample at a negative index is the conjugate of the one at the
    opposite index.

    Parameters
    ----------
    input:
        Spectra ``(Bi.., W)``, real or complex. The batch axes broadcast to those of the output.
    input_fftfreq, output_fftfreq:
        ``(start, stop[, endpoint])``: the frequencies of the first and last elements of the
        input and of the output. ``0 <= start < stop``.
    input_ctf, output_ctf:
        A :class:`~noa_python.signal.ctf.CTFIsotropic` each, or (nested) sequences of them with
        as many axes as the input has batch axes. The output batch axes are the broadcast of the
        input batch axes and of these.
    n_shells:
        Number of output elements. Default: the number of input elements.
    interp:
        NEAREST, LINEAR (the default), CUBIC, CUBIC_BSPLINE or LANCZOS4/6/8. As in noa, nothing
        is prefiltered for CUBIC_BSPLINE.
    dtype:
        dtype of the output; a real dtype with a complex input gives ``|interpolated| ** 2``.

    Returns
    -------
    A new array ``(Bo.., n_shells)``. The scale of the CTFs is not used.
    """
    xp = array_namespace(input)
    if input.ndim < 1 or input.size == 0:
        raise ValueError("empty array detected")
    interp = Interp.parse(interp).erase_fast()
    out_dtype, power = _output_dtypes(input, dtype)
    ct = real_dtype(out_dtype).type
    in_real = real_dtype(input.dtype)
    in_batch, n_input = tuple(input.shape[:-1]), int(input.shape[-1])
    n_shells = n_input if n_shells is None else int(n_shells)
    if n_shells < 1:
        raise ValueError(f"the number of shells should be at least 1, but got {n_shells}")

    in_start, in_stop, in_endpoint = _check_rescale_range("input", input_fftfreq)
    out_start, out_stop, out_endpoint = _check_rescale_range("output", output_fftfreq)
    in_start, in_stop, out_start, out_stop = ct(in_start), ct(in_stop), ct(out_start), ct(out_stop)
    in_step = _linspace_step(in_start, in_stop, in_endpoint, n_input)
    out_step = _linspace_step(out_start, out_stop, out_endpoint, n_shells)

    # Output batch axes: the broadcast of the input batch axes and of the CTF grids.
    grids = []
    for name, ctf in (("input_ctf", input_ctf), ("output_ctf", output_ctf)):
        if isinstance(ctf, CTFIsotropic):
            grids.append(ctf)
            continue
        if isinstance(ctf, CTFAnisotropic):
            raise TypeError(f"{name}: expected a CTFIsotropic, but got a CTFAnisotropic")
        ctfs = np.asarray(ctf, dtype=object)
        if ctfs.size == 0 or not all(isinstance(c, CTFIsotropic) for c in ctfs.ravel()):
            raise TypeError(f"{name}: expected a CTFIsotropic or a non-empty (nested) sequence of them")
        if ctfs.ndim != len(in_batch):
            raise ValueError(
                f"{name}: the CTFs should have as many axes as the input has batch axes, but got "
                f"ctf:shape={ctfs.shape} and input:batches={in_batch}")
        grids.append(ctfs)
    try:
        out_batch = np.broadcast_shapes(in_batch, *[g.shape for g in grids if isinstance(g, np.ndarray)])
    except ValueError:
        raise ValueError(
            "the batch axes of the input and of the CTFs do not broadcast: "
            f"input:batches={in_batch}, "
            f"ctfs={[g.shape for g in grids if isinstance(g, np.ndarray)]}") from None

    # The coordinates depend on the parameters only: they are computed on the host, then moved.
    output_freq = out_start + np.arange(n_shells).astype(ct) * out_step

    def one(ctf_in, ctf_out):
        fftfreq, has_value = _ctf_fftfreq_at(ctf_in, ctf_out.phase_at(output_freq))
        with np.errstate(all="ignore"):
            return (fftfreq.astype(ct) - in_start) / in_step, has_value

    if all(isinstance(g, CTFIsotropic) for g in grids):
        coordinate, has_value = one(*grids)
    else:
        grids = [np.broadcast_to(np.asarray(g, dtype=object), out_batch) for g in grids]
        coordinate = np.empty(out_batch + (n_shells,), dtype=ct)
        has_value = np.empty(out_batch + (n_shells,), dtype=bool)
        for index in np.ndindex(*out_batch):
            coordinate[index], has_value[index] = one(grids[0][index], grids[1][index])
    # A coordinate that is not finite (a CTF without spherical aberration) is undefined behaviour
    # in noa, where it is converted to an integer; here the output is 0 there.
    has_value = has_value & np.isfinite(coordinate)
    coordinate = np.where(has_value, coordinate, ct(0))
    coordinate = xp.asarray(np.broadcast_to(coordinate, out_batch + (n_shells,)))
    has_value = xp.asarray(np.broadcast_to(has_value, out_batch + (n_shells,)))

    source = xp.broadcast_to(input, out_batch + (n_input,))
    zero = input.dtype.type(0)
    is_complex = input.dtype.kind == "c"
    last = n_input - 1  # noa: frequency bounds [0, logical_size / 2], logical_size = 2 * (W - 1)

    def read(index, conjugate):
        """Input at integer frequencies; 0 past the end, the conjugate where ``conjugate``."""
        inbound = (index >= 0) & (index <= last)
        value = xp.take_along_axis(source, xp.where(inbound, index, 0), axis=-1)
        value = xp.where(inbound, value, zero)
        if is_complex and conjugate is not None:
            value = xp.where(conjugate, xp.conj(value), value)
        return value

    if interp is Interp.NEAREST:
        index = _round_half_away(xp, coordinate).astype(xp.int64)
        flipped = index < 0
        value = read(xp.abs(index), flipped)
    elif interp.window_size() == 2:
        # The frequency is flipped once, before the window is read (noa: FLIP_EARLY).
        flipped = coordinate < 0
        coordinate = xp.abs(coordinate)
        floored = xp.floor(coordinate)
        index = floored.astype(xp.int64)
        weights = interpolation_weights(interp, coordinate - floored, dtype=in_real)
        value = read(index, None) * weights[0] + read(index + 1, None) * weights[1]
        if is_complex:
            value = xp.where(flipped, xp.conj(value), value)
    else:
        # Every sample of the window is flipped on its own (noa: FLIP_PER_INDEX).
        size = interp.window_size()
        first = -((size - 1) // 2)
        floored = xp.floor(coordinate)
        index = floored.astype(xp.int64)
        weights = interpolation_weights(interp, coordinate - floored, dtype=in_real)
        value = None
        for k in range(size):
            tap = index + (first + k)
            term = read(xp.abs(tap), tap < 0) * weights[k]
            value = term if value is None else value + term

    value = xp.where(has_value, value, zero).astype(input.dtype, copy=False)
    return xp.ascontiguousarray(_cast_or_abs_squared(value, out_dtype, power))
