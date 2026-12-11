# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/core/Window.hpp and src/noa/signal/Window.hpp.
"""Window functions: gaussian, blackman and sinc.

A window of ``n_elements`` samples is evaluated at the indices ``0 .. n_elements - 1``. Its
centre is the coordinate ``(n_elements - 1) / 2``, which is a sample for odd sizes and falls
between the two middle samples for even sizes (noa writes it ``n // 2``, minus 0.5 if even).

- gaussian: ``exp(-(i - centre)^2 / (2 * stddev^2))``
- blackman: ``0.42 - 0.5 * cos(2 pi i / (n - 1)) + 0.08 * cos(4 pi i / (n - 1))``
- sinc: ``sin(pi * constant * (i - centre)) / (pi * (i - centre))``, and ``constant`` at the centre

Options, as in noa's ``WindowOptions``:

- ``half_window``: only the second half is computed, the samples ``n // 2 .. n - 1``, that is
  ``(n - 1) // 2 + 1`` of them. For an odd size the first one is the centre.
- ``normalize``: the samples that are returned are divided by their sum. With ``half_window``
  that is the sum of the half-window, not of the full one.

The samples are computed in double precision and then cast to ``dtype``; the normalisation
divides in ``dtype`` by the double-precision sum cast to ``dtype``. This is what noa does.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import array_namespace, is_cupy

__all__ = [
    "window_gaussian",
    "window_blackman",
    "window_sinc",
    "window_gaussian_sample",
    "window_blackman_sample",
    "window_sinc_sample",
]


def _real_type(dtype):
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"a window is float32 or float64, but got dtype {dt}")
    return dt.type


def _center(n_elements: int) -> float:
    half = float(n_elements // 2)
    if n_elements % 2 == 0:
        half -= 0.5
    return half


def _offset(n_elements: int, half_window: bool) -> int:
    return n_elements // 2 if half_window else 0


def _gaussian(xp, i, n_elements, stddev):
    sig2 = 2 * float(stddev) * float(stddev)
    i = i - _center(n_elements)
    with np.errstate(divide="ignore", invalid="ignore"):  # stddev == 0, as in C++
        return xp.exp(-(i * i) / np.float64(sig2))


def _blackman(xp, i, n_elements):
    norm = np.float64(n_elements - 1)
    if norm == 0:
        return i * 0.0 + 1.0  # a single-element window, as in NumPy and SciPy
    return (0.42
            - 0.5 * xp.cos(2 * math.pi * i / norm)
            + 0.08 * xp.cos(4 * math.pi * i / norm))


def _sinc(xp, i, n_elements, constant):
    constant = float(constant)
    i = i - _center(n_elements)
    is_center = i == 0
    safe = xp.where(is_center, 1.0, i)  # any non-zero value: these samples are replaced below
    return xp.where(is_center, constant, xp.sin(math.pi * safe * constant) / (math.pi * safe))


def _generate(sampler, n_elements: int, normalize: bool, half_window: bool, dtype, xp):
    T = _real_type(dtype)
    xp = np if xp is None else xp
    n_elements = int(n_elements)
    if n_elements < 0:
        raise ValueError(f"the number of elements should be positive, but got {n_elements}")
    if n_elements == 0:
        if half_window:
            # noa allocates (0 - 1) / 2 + 1 = 1 element here and leaves it uninitialised.
            raise NotImplementedError("a half-window of a window of 0 elements is undefined in noa")
        return xp.empty(0, dtype=T)

    offset = _offset(n_elements, half_window)
    i = xp.arange(offset, n_elements, dtype=xp.float64)
    window = sampler(xp, i)  # float64
    output = window.astype(T)
    if normalize:
        # noa accumulates the sum in double precision, in index order. The array libraries sum
        # in another order (and Python's sum() compensates), which can move the last place.
        total = 0.0
        for sample in window.tolist():
            total += sample
        output = output / T(total)
    return output


def _sample(sampler, index, n_elements: int, half_window: bool):
    n_elements = int(n_elements)
    is_array = isinstance(index, np.ndarray) or is_cupy(index)
    if n_elements <= 0:
        if is_array:
            xp = array_namespace(index)
            return xp.zeros(index.shape, dtype=xp.float64)
        return 0.0
    offset = _offset(n_elements, half_window)
    if is_array:
        xp = array_namespace(index)
        return sampler(xp, (index + offset).astype(xp.float64))
    return float(sampler(np, np.float64(int(index) + offset)))


# -- (half-)windows -----------------------------------------------------------------------------
def window_gaussian(n_elements: int, stddev: float, *, normalize: bool = False,
                    half_window: bool = False, dtype=np.float32, xp=None):
    """Gaussian (half-)window of ``n_elements`` samples and standard deviation ``stddev``.

    Returns a 1-D array of ``n_elements`` samples, or ``(n_elements - 1) // 2 + 1`` with
    ``half_window``, of the given ``dtype``, made with ``xp`` (NumPy by default).
    """
    return _generate(lambda m, i: _gaussian(m, i, int(n_elements), stddev),
                     n_elements, normalize, half_window, dtype, xp)


def window_blackman(n_elements: int, *, normalize: bool = False, half_window: bool = False,
                    dtype=np.float32, xp=None):
    """Blackman (half-)window of ``n_elements`` samples.

    A window of one element is NaN, as in noa (the formula divides by ``n_elements - 1``).
    """
    return _generate(lambda m, i: _blackman(m, i, int(n_elements)),
                     n_elements, normalize, half_window, dtype, xp)


def window_sinc(n_elements: int, constant: float, *, normalize: bool = False,
                half_window: bool = False, dtype=np.float32, xp=None):
    """Sinc (half-)window: ``sin(constant * pi * x) / (pi * x)`` with ``x`` from the centre."""
    return _generate(lambda m, i: _sinc(m, i, int(n_elements), constant),
                     n_elements, normalize, half_window, dtype, xp)


# -- single samples -----------------------------------------------------------------------------
# noa overloads the window_*() names for these; Python cannot, hence the suffix. They return
# double precision, are never normalised, and do not check the index. With ``half_window`` the
# index counts from the start of the half-window.
def window_gaussian_sample(index, n_elements: int, stddev: float, *, half_window: bool = False):
    """The gaussian window at ``index`` (an integer, or an integer NumPy/CuPy array)."""
    return _sample(lambda m, i: _gaussian(m, i, int(n_elements), stddev),
                   index, n_elements, half_window)


def window_blackman_sample(index, n_elements: int, *, half_window: bool = False):
    """The blackman window at ``index`` (an integer, or an integer NumPy/CuPy array)."""
    return _sample(lambda m, i: _blackman(m, i, int(n_elements)), index, n_elements, half_window)


def window_sinc_sample(index, n_elements: int, constant: float, *, half_window: bool = False):
    """The sinc window at ``index`` (an integer, or an integer NumPy/CuPy array)."""
    return _sample(lambda m, i: _sinc(m, i, int(n_elements), constant),
                   index, n_elements, half_window)
