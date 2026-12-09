# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/fft/core/Layout.hpp.
"""FFT layouts.

A spectrum is stored in one of four layouts: ``f`` (full, DC at index 0), ``fc`` (full, DC at
index ``n // 2``), ``h`` (half, i.e. the rFFT, DC at index 0) and ``hc`` (half, centred along
every transformed axis except the last, which holds frequencies ``0 .. n // 2`` either way).

An operation that reads one layout and writes another is named ``<input>2<output>``, for
example ``h2hc``. A single name (``"hc"``) means the input and output layouts are the same.

Positions of the Fourier components along one axis::

    n=8: f:  u=[ 0, 1, 2, 3,-4,-3,-2,-1]    n=9: f:  u=[ 0, 1, 2, 3, 4,-4,-3,-2,-1]
         h:  u=[ 0, 1, 2, 3, 4]                  h:  u=[ 0, 1, 2, 3, 4]
         fc: u=[-4,-3,-2,-1, 0, 1, 2, 3]         fc: u=[-4,-3,-2,-1, 0, 1, 2, 3, 4]
         hc: u=[ 0, 1, 2, 3, 4]                  hc: u=[ 0, 1, 2, 3, 4]
"""
from __future__ import annotations

import enum

_SRC_FULL = 0b0001
_DST_FULL = 0b0010
_SRC_CENTERED = 0b0100
_DST_CENTERED = 0b1000


class Layout(enum.IntEnum):
    """The layout of an FFT operation's input and output. Values match noa's bitset."""

    H2H = 0
    H2HC = _DST_CENTERED
    H2F = _DST_FULL
    H2FC = _DST_FULL | _DST_CENTERED

    HC2H = _SRC_CENTERED
    HC2HC = _SRC_CENTERED | _DST_CENTERED
    HC2F = _SRC_CENTERED | _DST_FULL
    HC2FC = _SRC_CENTERED | _DST_FULL | _DST_CENTERED

    F2H = _SRC_FULL
    F2HC = _SRC_FULL | _DST_CENTERED
    F2F = _SRC_FULL | _DST_FULL
    F2FC = _SRC_FULL | _DST_FULL | _DST_CENTERED

    FC2H = _SRC_FULL | _SRC_CENTERED
    FC2HC = _SRC_FULL | _SRC_CENTERED | _DST_CENTERED
    FC2F = _SRC_FULL | _SRC_CENTERED | _DST_FULL
    FC2FC = _SRC_FULL | _SRC_CENTERED | _DST_FULL | _DST_CENTERED

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def parse(cls, value: "Layout | str") -> "Layout":
        """Accept a :class:`Layout` or its name, in either case (``"h2hc"``, ``"HC"``)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            name = value.upper()
            if name in ("H", "HC", "F", "FC"):
                name = f"{name}2{name}"
            try:
                return cls[name]
            except KeyError:
                pass
        raise ValueError(f"invalid layout: {value!r}")

    def __str__(self) -> str:
        return self.name.lower()

    # -- queries, named as in noa: f/h = full/half, c = centred, x = either ---------------------
    @property
    def has_layout_change(self) -> bool:
        return self not in (Layout.H2H, Layout.HC2HC, Layout.F2F, Layout.FC2FC)

    @property
    def is_fx2xx(self) -> bool:
        return bool(self & _SRC_FULL)

    @property
    def is_xx2fx(self) -> bool:
        return bool(self & _DST_FULL)

    @property
    def is_hx2xx(self) -> bool:
        return not self.is_fx2xx

    @property
    def is_xx2hx(self) -> bool:
        return not self.is_xx2fx

    @property
    def is_hx2hx(self) -> bool:
        return self.is_hx2xx and self.is_xx2hx

    @property
    def is_fx2fx(self) -> bool:
        return self.is_fx2xx and self.is_xx2fx

    @property
    def is_hx2fx(self) -> bool:
        return self.is_hx2xx and self.is_xx2fx

    @property
    def is_fx2hx(self) -> bool:
        return self.is_fx2xx and self.is_xx2hx

    @property
    def is_xc2xx(self) -> bool:
        return bool(self & _SRC_CENTERED)

    @property
    def is_xx2xc(self) -> bool:
        return bool(self & _DST_CENTERED)

    @property
    def is_xc2xc(self) -> bool:
        return self.is_xc2xx and self.is_xx2xc

    # -- conversions --------------------------------------------------------------------------
    def to_xx2x(self) -> "Layout":
        """Same input, non-centred output."""
        return Layout(self & ~_DST_CENTERED)

    def to_xx2xc(self) -> "Layout":
        """Same input, centred output."""
        return Layout(self | _DST_CENTERED)

    def to_x2xx(self) -> "Layout":
        """Non-centred input, same output."""
        return Layout(self & ~_SRC_CENTERED)

    def to_xc2xx(self) -> "Layout":
        """Centred input, same output."""
        return Layout(self | _SRC_CENTERED)

    def flip(self) -> "Layout":
        """Swap input and output."""
        out = 0
        if self & _SRC_FULL:
            out |= _DST_FULL
        if self & _DST_FULL:
            out |= _SRC_FULL
        if self & _SRC_CENTERED:
            out |= _DST_CENTERED
        if self & _DST_CENTERED:
            out |= _SRC_CENTERED
        return Layout(out)

    def erase_input(self) -> "Layout":
        """The output layout, as both input and output."""
        out = 0
        if self & _DST_FULL:
            out |= _SRC_FULL | _DST_FULL
        if self & _DST_CENTERED:
            out |= _SRC_CENTERED | _DST_CENTERED
        return Layout(out)

    def erase_output(self) -> "Layout":
        """The input layout, as both input and output."""
        out = 0
        if self & _SRC_FULL:
            out |= _SRC_FULL | _DST_FULL
        if self & _SRC_CENTERED:
            out |= _SRC_CENTERED | _DST_CENTERED
        return Layout(out)


#: noa calls this type ``Remap`` in older releases and in its docs.
Remap = Layout
