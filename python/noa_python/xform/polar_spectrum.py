# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/PolarTransformSpectrum.hpp.
"""Resample 2-D spectra on a polar grid.

The polar array is ``(B.., Hp, Wp)``: **the angle phi runs along the height, the radius rho along
the width**. Element ``[i, j]`` holds the spectrum interpolated at

    phi = phi_start + i * phi_step          (radians)
    rho = rho_start + j * rho_step          (cycles per pixel)
    (fy, fx) = (rho * sin(phi), rho * cos(phi))

so phi is measured from the ``x`` axis towards the ``y`` axis (counterclockwise on the unit
circle, with ``y`` up), and row 0 with the default range is the positive ``x`` half-axis. The
steps are those of noa's ``Linspace``: ``(stop - start) / (size - 1)`` with the endpoint,
``(stop - start) / size`` without.

Defaults, as in noa: phi covers ``[0, pi)`` (endpoint excluded), half a turn, which is all a
Hermitian spectrum holds; rho covers ``[0, highest frequency]`` (endpoint included), the highest
being the larger of ``(n // 2) / n`` over the two axes, i.e. 0.5 if either is even.

Frequencies outside the spectrum read zero, and the half layouts are read through their
Hermitian mates: see ``interpolation_spectrum``. The output is "fc" in name only: it says the
polar array is a full array that can hold any range of angles.

Not ported: textures as input, and the real output of a complex input (the power spectrum: take
``abs(output) ** 2``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import rfft_shape
from ..fft.layout import Layout
from .interpolation import Interp
from .interpolation_spectrum import interpolate_spectrum

#: The whole spectrum (a stop <= 0 selects the highest frequency of each axis).
SPECTRUM_FFTFREQ_DEFAULT = (0.0, -1.0, True)
#: From 0 to the stop of the spectrum range.
RHO_RANGE_DEFAULT = (0.0, -1.0, True)
#: Half a turn, endpoint excluded.
PHI_RANGE_DEFAULT = (0.0, float(np.pi), False)


def _linspace(values, ct):
    """``(start, stop, endpoint)`` with the two numbers cast to ``ct`` (noa ``Linspace::as``)."""
    values = tuple(values)
    if len(values) == 2:
        start, stop, endpoint = values[0], values[1], True
    elif len(values) == 3:
        start, stop, endpoint = values
    else:
        raise ValueError(f"a range is (start, stop) or (start, stop, endpoint), but got {values}")
    return ct(start), ct(stop), bool(endpoint)


def _step(start, stop, endpoint: bool, size: int, ct):
    """noa ``Linspace::for_size(size).step``."""
    count = max(1, int(size) - int(endpoint))
    return (stop - start) / ct(count)


def _polar2frequency(xp, rho, phi):
    """(fy, fx) of the polar coordinates (noa ``rho * sincos(phi)``, i.e. ``polar2cartesian``)."""
    return rho * xp.sin(phi), rho * xp.cos(phi)


def spectrum2polar(
    layout: Layout | str,
    spectrum,
    spectrum_shape: Sequence[int],
    polar_shape: Sequence[int],
    *,
    spectrum_fftfreq=SPECTRUM_FFTFREQ_DEFAULT,
    rho_range=RHO_RANGE_DEFAULT,
    phi_range=PHI_RANGE_DEFAULT,
    interp: Interp | str = Interp.LINEAR,
):
    """Transform 2-D (r)FFTs to polar coordinates (noa ``spectrum2polar``).

    Parameters
    ----------
    layout:
        ``"h2fc"``, ``"hc2fc"``, ``"f2fc"`` or ``"fc2fc"``: the layout of the spectrum, and "fc"
        for the polar array, as noa requires.
    spectrum:
        ``(B.., Hi, Wi)`` spectra, real (e.g. power spectra, CTFs) or complex; float32/64 or
        complex64/128.
    spectrum_shape:
        Logical shape of the spectra, batch axes included: ``(B.., Hi, Wl)``.
    polar_shape:
        ``(Hp, Wp)``: the number of angles and the number of radii.
    spectrum_fftfreq:
        ``(start, stop[, endpoint])``: the frequency range, in cycles per pixel, that the
        spectrum covers along its axes, from index 0 to index ``n // 2``. The start must be 0.
        A stop that is negative or zero (the default) is the highest frequency of each axis,
        ``(n // 2) / n``, which is the range of an FFT. Another stop is for spectra computed on
        a stretched grid (e.g. a CTF simulated up to 0.4): radii are then converted to samples
        as ``rho / stop * (n // 2)``. Without the endpoint, the stop is the frequency of the
        (absent) index ``n // 2 + 1``.
    rho_range:
        ``(start, stop[, endpoint])`` of the radii, in cycles per pixel, along the width of the
        polar array. A negative start is 0; a stop that is negative or zero is the largest stop
        of the spectrum range over the two axes.
    phi_range:
        ``(start, stop[, endpoint])`` of the angles, in radians, along the height of the polar
        array. Default ``(0, pi, False)``. Any range is allowed, e.g. ``(-pi, pi)``.
    interp:
        Interpolation method (default LINEAR). Elements out of the spectrum read zero.

    Returns
    -------
    A new array ``(B.., Hp, Wp)`` of the dtype of ``spectrum``.

    The ranges are computed in the precision of the data (float32 for float32/complex64), as in
    noa, where the coordinate type is the larger of float32 and the precision of the arrays.
    """
    layout = Layout.parse(layout)
    if not (layout.is_xx2fx and layout.is_xx2xc):
        raise ValueError(f"the layout should be xx2fc (h2fc, hc2fc, f2fc or fc2fc), but got {layout}")
    xp = array_namespace(spectrum)
    interp = Interp.parse(interp)
    if spectrum.size == 0:
        raise ValueError("empty array detected")
    spectrum_shape = tuple(int(s) for s in spectrum_shape)
    polar_shape = tuple(int(s) for s in polar_shape)
    if len(polar_shape) != 2 or any(s <= 0 for s in polar_shape):
        raise ValueError(f"polar_shape should be two positive sizes (Hp, Wp), but got {polar_shape}")
    if len(spectrum_shape) < 2 or spectrum.ndim != len(spectrum_shape):
        raise ValueError(
            f"the logical shape {spectrum_shape} should have one entry per axis of the {spectrum.ndim}-D "
            "spectrum, and at least two"
        )
    expected = rfft_shape(spectrum_shape) if layout.is_hx2xx else spectrum_shape
    if tuple(int(s) for s in spectrum.shape) != expected:
        raise ValueError(
            f"the logical shape does not match the spectrum shape: got logical shape {spectrum_shape}, "
            f"spectrum shape {tuple(spectrum.shape)}, layout {layout}"
        )
    shape_r = spectrum_shape[-2:]

    ct = real_dtype(spectrum.dtype).type
    spectrum_start, spectrum_stop_option, spectrum_endpoint = _linspace(spectrum_fftfreq, ct)
    rho_start, rho_stop, rho_endpoint = _linspace(rho_range, ct)
    phi_start, phi_stop, phi_endpoint = _linspace(phi_range, ct)
    if abs(float(tuple(spectrum_fftfreq)[0])) > 1e-6:
        raise ValueError(
            f"for multidimensional cases, the starting fftfreq should be 0, but got {tuple(spectrum_fftfreq)[0]}"
        )

    # From a radius in cycles per pixel to a frequency in samples, along each axis.
    spectrum_stop = ct(0)
    scale = []
    for n in shape_r:
        max_sample_size = n // 2 + 1
        highest_fftfreq = ct(n // 2) / ct(n)
        stop = spectrum_stop_option
        if stop <= 0:  # default to the highest fftfreq
            stop = highest_fftfreq
        if not spectrum_endpoint:  # convert to endpoint=true
            stop = stop - _step(spectrum_start, stop, False, max_sample_size, ct)
        spectrum_stop = max(spectrum_stop, stop)
        polar2spectrum = highest_fftfreq / stop
        scale.append(polar2spectrum * ct(n))

    if rho_start < 0:  # the polar start defaults to the input start, which is always 0
        rho_start = ct(0)
    if rho_stop <= 0:  # the polar stop defaults to the input stop
        rho_stop = spectrum_stop
    rho_step = _step(rho_start, rho_stop, rho_endpoint, polar_shape[1], ct)
    phi_step = _step(phi_start, phi_stop, phi_endpoint, polar_shape[0], ct)

    phi = xp.arange(polar_shape[0], dtype=ct).reshape(-1, 1) * phi_step + phi_start
    rho = xp.arange(polar_shape[1], dtype=ct).reshape(1, -1) * rho_step + rho_start
    fy, fx = _polar2frequency(xp, rho, phi)
    frequency = xp.stack([fy * scale[0], fx * scale[1]], axis=-1)  # (Hp, Wp, 2), in samples
    return interpolate_spectrum(layout, spectrum, frequency, shape_r, interp)
