# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/FilterSpectrum.hpp.
"""Filter spectra with a function of the normalised frequency.

The filter is a callable. noa evaluates it once per element, with the frequency of that element
as a ``Vec<coord, R>``; here it is called once, with one broadcastable array per transformed
axis, in ``(z, y, x)`` order.
"""
from __future__ import annotations

import inspect
from typing import Callable, NamedTuple, Sequence

import numpy as np

from ..backend import array_namespace, complex_dtype, real_dtype
from ..fft.frequency import frequency_grid, rank_checked, rfft_shape
from ..fft.layout import Layout
from ..fft.remap import remap


class Linspace(NamedTuple):
    """A range of normalised frequencies (noa ``Linspace<f64>``)."""

    start: float = 0.0
    stop: float = -1.0
    endpoint: bool = True


#: noa's default ``FilterSpectrumOptions::fftfreq_range``: the whole range of each axis.
FFTFREQ_RANGE_DEFAULT = Linspace(0.0, -1.0, True)


# -- helpers shared with bandpass.py -------------------------------------------------------------
def checked_layout(layout: Layout | str) -> Layout:
    """Parse a layout and require both sides to be half, or both full (noa: HX2HX or FX2FX)."""
    layout = Layout.parse(layout)
    if not (layout.is_hx2hx or layout.is_fx2fx):
        raise ValueError(f"the layout should be hx2hx or fx2fx, but got {layout}")
    return layout


def checked_rank(shape: Sequence[int], rank: int | None) -> int:
    """The rank, deduced as in ``fft.rank_checked`` when not given.

    noa takes the rank as a template argument and refuses, at compile time, an array with fewer
    axes; so a given rank that exceeds the number of axes is an error here, not clamped.
    """
    if rank is not None and 1 <= int(rank) <= 3 and int(rank) > len(shape):
        raise ValueError(f"a rank of {rank} needs at least {rank} axes, but the shape is {tuple(shape)}")
    return rank_checked(shape, rank)


def spectrum_fftfreq(
    shape: Sequence[int],
    *,
    xp,
    rfft: bool,
    centered: bool,
    dtype,
    fftfreq_range: Linspace = FFTFREQ_RANGE_DEFAULT,
):
    """Normalised frequency of every element of a spectrum, as noa's ``FilterSpectrum`` computes it.

    ``shape`` is the logical shape of the transformed axes only. One broadcastable array per axis
    is returned, of the given real ``dtype``. All the arithmetic is done in that precision, as in
    noa: the range is cast to it first, the step along an axis of size ``n`` is
    ``(stop - start) / max(1, n // 2 + 1 - endpoint)``, where a ``stop <= 0`` stands for the
    highest frequency of the axis, ``(n // 2) / n``, and the frequency is ``index_frequency * step``
    (``+ start`` for rank 1). With the default range this is ``k / n`` up to rounding.
    """
    ct = np.dtype(real_dtype(dtype)).type
    fftfreq_range = Linspace(*fftfreq_range)
    start, stop = ct(fftfreq_range.start), ct(fftfreq_range.stop)
    endpoint = bool(fftfreq_range.endpoint)
    shape = tuple(int(n) for n in shape)
    rank = len(shape)
    out = []
    for k, n in zip(frequency_grid(shape, xp=xp, rfft=rfft, centered=centered), shape):
        end = ct(n // 2) / ct(n) if stop <= 0 else stop
        count = max(1, n // 2 + 1 - int(endpoint))
        step = (end - start) / ct(count)  # a scalar of the coordinate precision
        f = k.astype(ct) * step
        if rank == 1:
            f = f + start
        out.append(f)
    return tuple(out)


def _batch_indices(batch_shape: tuple[int, ...], rank: int, xp):
    nb = len(batch_shape)
    return tuple(
        xp.arange(b, dtype=xp.int64).reshape((1,) * j + (b,) + (1,) * (nb - 1 - j + rank))
        for j, b in enumerate(batch_shape)
    )


def _call_filter(filter: Callable, fftfreq, batch):
    """Call the filter in the form its signature asks for (see :func:`filter_spectrum`)."""
    try:
        params = list(inspect.signature(filter).parameters.values())
    except (TypeError, ValueError):  # no introspectable signature: the simplest form
        return filter(fftfreq)
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    required = sum(1 for p in params if p.kind in positional and p.default is p.empty)
    variadic = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    if variadic:
        if required > 1 + len(batch):
            raise TypeError(f"the filter needs {required} arguments, but there are {len(batch)} batch axes")
        return filter(fftfreq, *batch)
    if required <= 1:
        return filter(fftfreq)
    if required == 2:  # noa's first choice: the batch indices as one vector
        return filter(fftfreq, batch)
    if required == 1 + len(batch):
        return filter(fftfreq, *batch)
    raise TypeError(
        f"the filter should take (fftfreq), (fftfreq, batch_indices) or (fftfreq, *batch_indices) with "
        f"{len(batch)} batch indices, but it requires {required} positional arguments"
    )


def _filter_as_array(value, xp, coord_dtype):
    """The value returned by the filter as an array of ``xp``, real or complex, f32 or f64."""
    if isinstance(value, (bool, int, float)):
        return xp.asarray(value, dtype=coord_dtype)
    if isinstance(value, complex):
        return xp.asarray(value, dtype=complex_dtype(coord_dtype))
    if isinstance(value, np.generic):
        value = xp.asarray(value)
    elif array_namespace(value) is not xp:
        raise TypeError("the filter should return an array of the same backend as its arguments")
    if value.dtype.kind in "biu":
        return value.astype(coord_dtype)
    real_dtype(value.dtype)  # rejects anything that is not f32/f64/c64/c128
    return value


# -- public --------------------------------------------------------------------------------------
def filter_spectrum(
    layout: Layout | str,
    x,
    shape: Sequence[int],
    filter: Callable,
    *,
    rank: int | None = None,
    fftfreq_range: Linspace | tuple = FFTFREQ_RANGE_DEFAULT,
    dtype=None,
    fftfreq_dtype=None,
    xp=None,
):
    """Filter spectra, or compute the filter itself.

    Parameters
    ----------
    layout:
        Layouts of the input and output: ``hx2hx`` or ``fx2fx``, e.g. ``"h"``, ``"h2hc"``,
        ``"fc2f"``.
    x:
        Spectrum, real or complex, of shape ``(B.., R)`` in the input layout, where ``R`` is
        ``W``, ``HW`` or ``DHW``. ``None`` to get the filter itself.
    shape:
        Logical shape of ``x`` and of the result (the shape of the real-space array), batch
        axes included.
    filter:
        A callable returning the filter, real or complex, as something that broadcasts to the
        shape of ``x``. As in noa, one of three forms is called, chosen from the number of
        positional parameters the callable requires:

        - ``filter(fftfreq)``;
        - ``filter(fftfreq, batch_indices)``, when it requires two;
        - ``filter(fftfreq, *batch_indices)``, when it requires one per batch axis (and more
          than one), or takes ``*args``.

        ``fftfreq`` is a tuple of ``rank`` broadcastable arrays, the normalised frequencies
        (cycles per pixel) along ``(z, y, x)``, laid out as the **input** layout; see
        :func:`spectrum_fftfreq`. ``batch_indices`` is a tuple of one broadcastable ``int64``
        index array per batch axis.
    rank:
        Number of trailing axes that are transformed. Required for 2-D and 3-D arrays.
    fftfreq_range:
        ``(start, stop, endpoint)``: the frequency range the spectrum spans along each axis,
        from index 0 to index ``n // 2``. A ``stop <= 0`` (the default) selects the highest
        frequency of each axis, so that the frequencies are the usual ``k / n``. For rank 2 and
        3 the start must be 0.
    dtype:
        Only without ``x``: the dtype of the returned filter. The default is float32 or
        complex64, whichever the filter returns.
    fftfreq_dtype:
        Precision of the frequencies given to the filter. The default is the precision of
        ``x`` (or of ``dtype``), as in noa, which does all the frequency arithmetic in it.
    xp:
        Only without ``x``: ``numpy`` (the default) or ``cupy``.

    Returns
    -------
    A new array in the output layout. With ``x``, it has the precision of ``x`` and is complex
    if ``x`` or the filter is. The product is computed in double precision if either is double,
    as in noa.

    Notes
    -----
    noa can also write the power spectrum, when the product is complex and the output array is
    real. This port has no output argument: take ``abs(result) ** 2``.
    """
    layout = checked_layout(layout)
    shape = tuple(int(s) for s in shape)
    rank = checked_rank(shape, rank)
    physical = rfft_shape(shape) if layout.is_hx2hx else shape
    batch_shape, ranked_shape = shape[: len(shape) - rank], shape[len(shape) - rank:]

    if x is None:
        xp = np if xp is None else xp
        if any(s < 1 for s in shape):
            raise ValueError("empty array detected")
        precision = real_dtype(np.float32 if dtype is None else dtype)
    else:
        xp = array_namespace(x)
        if dtype is not None:
            raise ValueError("dtype= only applies when x is None: the result has the precision of x")
        if x.size == 0:
            raise ValueError("empty array detected")
        if tuple(x.shape) != physical:
            raise ValueError(
                f"given the logical shape {shape} and the {layout} layout, the input is expected to have "
                f"a shape of {physical}, but got {tuple(x.shape)}"
            )
        precision = real_dtype(x.dtype)

    fftfreq_range = Linspace(*fftfreq_range)
    if rank > 1 and abs(float(fftfreq_range.start)) > 1e-6:
        raise ValueError(
            f"for multidimensional cases, the starting fftfreq should be 0, but got {fftfreq_range.start}"
        )

    coord_dtype = precision if fftfreq_dtype is None else real_dtype(fftfreq_dtype)
    fftfreq = spectrum_fftfreq(
        ranked_shape,
        xp=xp,
        rfft=layout.is_hx2hx,
        centered=layout.is_xc2xx,
        dtype=coord_dtype,
        fftfreq_range=fftfreq_range,
    )
    flt = _call_filter(filter, fftfreq, _batch_indices(batch_shape, rank, xp))
    flt = _filter_as_array(flt, xp, coord_dtype)
    flt_is_complex = flt.dtype.kind == "c"

    if x is None:
        if dtype is None:
            out_dtype = complex_dtype(precision) if flt_is_complex else precision
        else:
            out_dtype = np.dtype(dtype)
            if flt_is_complex and out_dtype.kind != "c":
                raise TypeError(
                    "the filter is complex and dtype is real: noa would write the power spectrum; "
                    "ask for a complex dtype and take abs() ** 2"
                )
        out = xp.broadcast_to(flt.astype(out_dtype, copy=False), physical)
    else:
        x_is_complex = x.dtype.kind == "c"
        out_dtype = complex_dtype(precision) if (x_is_complex or flt_is_complex) else precision
        # noa multiplies in f64 if the input or the filter is f64, then casts to the output type.
        double = np.dtype(np.float64) in (precision, real_dtype(flt.dtype))
        work = np.dtype(np.float64) if double else np.dtype(np.float32)
        xw = x.astype(complex_dtype(work) if x_is_complex else work, copy=False)
        fw = flt.astype(complex_dtype(work) if flt_is_complex else work, copy=False)
        out = (xw * fw).astype(out_dtype, copy=False)

    return remap(layout, out, shape, rank=rank)  # always a new array


def filter_spectrum_1d(layout, x, shape, filter, **options):
    return filter_spectrum(layout, x, shape, filter, rank=1, **options)


def filter_spectrum_2d(layout, x, shape, filter, **options):
    return filter_spectrum(layout, x, shape, filter, rank=2, **options)


def filter_spectrum_3d(layout, x, shape, filter, **options):
    return filter_spectrum(layout, x, shape, filter, rank=3, **options)
