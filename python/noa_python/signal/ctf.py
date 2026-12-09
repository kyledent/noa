# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/core/CTF.hpp and src/noa/signal/CTF.hpp.
"""Contrast transfer functions: the CTF models and the functions that fill spectra with them.

Conventions, all read from noa:

- Units: pixel size in A/pixel, defocus and astigmatism in micrometres, voltage in kV, spherical
  aberration in mm, phase shift and astigmatism angle in radians, B-factor in A^2.
- A positive defocus is underfocus. With ``s = fftfreq / pixel_size`` (1/A)::

      chi   = pi * lambda * s^2 * (defocus - 0.5 * cs * lambda^2 * s^2)       (lengths in A)
      phase = -(chi + phase_shift + asin(amplitude))                          phase_at()
      value = -sin(phase) * exp(bfactor / 4 * s^2) * scale                    value_at()

  so the value at the zero frequency is ``+amplitude`` and an underfocused CTF starts positive.
  A negative B-factor is a decay.
- Frequencies (``fftfreq``) are in cycles per pixel. For the anisotropic CTF they are ``(y, x)``
  pairs, in the order of the ``(H, W)`` axes, as are the two pixel sizes.
- The astigmatic defocus along the direction ``phi = atan2(y, x)`` is
  ``value + astigmatism * cos(2 * (phi - angle))``: it is ``value + astigmatism`` along the
  width (x) axis when ``angle`` is 0.

Precision. noa's CTF classes are templates over ``f32``/``f64``; here that is the ``dtype``
argument of the classes (float64 by default). As in noa, a CTF computes in its own precision
whatever the precision of the frequencies it is given, the electron wavelength is always
computed in double precision, and the array functions compute the frequencies and the CTF in
the CTF's precision before casting to the precision of the spectrum.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import NamedTuple, Sequence

import numpy as np

from ..backend import array_namespace, is_cupy, real_dtype
from ..fft.frequency import frequency_grid, rank_checked, rfft_shape
from ..fft.layout import Layout
from ..fft.remap import remap as _remap

__all__ = [
    "relativistic_electron_wavelength",
    "DefocusAstigmatic",
    "CTFIsotropic",
    "CTFAnisotropic",
    "ctf_isotropic",
    "ctf_isotropic_1d",
    "ctf_isotropic_2d",
    "ctf_isotropic_3d",
    "ctf_anisotropic",
    "ctf_anisotropic_2d",
]

# noa/base/Math.hpp, Constant<f64>.
_PLANCK = 6.62607015e-34  # J.Hz-1
_SPEED_OF_LIGHT = 299792458.0  # m.s-1
_ELECTRON_MASS = 9.1093837015e-31  # kg
_ELEMENTARY_CHARGE = 1.602176634e-19  # C


def relativistic_electron_wavelength(energy: float) -> float:
    """Relativistic electron wavelength, in metres, for an acceleration potential in volts.

    Always double precision, as in noa.
    """
    h = _PLANCK
    c = _SPEED_OF_LIGHT
    m0 = _ELECTRON_MASS
    e = _ELEMENTARY_CHARGE
    v = float(energy)
    ev = e * v

    numerator = h * c
    denominator = math.sqrt(ev * (2 * m0 * c * c + ev))
    if denominator == 0:  # C++ gives h*c/0 = inf; Python would raise.
        return math.inf
    return numerator / denominator


# -- helpers ------------------------------------------------------------------------------------
def _value_type(dtype):
    dt = np.dtype(dtype)
    if dt == np.dtype(np.float32):
        return np.float32
    if dt == np.dtype(np.float64):
        return np.float64
    raise TypeError(f"a CTF is single or double precision, but got dtype {dt}")


def _is_array(x) -> bool:
    return isinstance(x, np.ndarray) or is_cupy(x)


def _operand(value, T):
    """A frequency (or angle) cast to the CTF's precision, and what to give back.

    Returns ``(operand, kind)`` with ``kind`` one of ``"array"`` (NumPy/CuPy array in, the same
    out), ``"numpy"`` (NumPy scalar in, NumPy scalar out) or ``"python"`` (float out).
    """
    if _is_array(value):
        return value.astype(T, copy=False), "array"
    if isinstance(value, np.generic):
        return T(value), "numpy"
    return T(value), "python"


def _join_kinds(*kinds):
    if "array" in kinds:
        return "array"
    return "numpy" if "numpy" in kinds else "python"


def _restore(result, kind):
    return float(result) if kind == "python" else result


def _namespace(*operands):
    arrays = [o for o in operands if _is_array(o)]
    return array_namespace(*arrays) if arrays else np


def _setter(prop: property, method_name: str) -> property:
    """Make ``obj.x = v`` call noa's ``obj.set_x(v)``."""

    def fset(self, value):
        getattr(self, method_name)(value)

    return prop.setter(fset)


# The functions below evaluate a CTF on operands that are already in the CTF's precision. ``p``
# is either a CTF object (members are NumPy scalars of that precision) or a bundle of arrays of
# shape (B.., 1, ..) holding one CTF per batch. Arrays are kept on the left of every product
# so that the scalar members never drive the type promotion; the pairs are commutative, so the
# order of the floating-point operations is noa's.
def _phase(r2, defocus, p):
    r4 = r2 * r2
    return (r2 * p._k1 * defocus) + (r4 * p._k2) - p._phase_shift - p._k3


def _value(xp, r2, defocus, p):
    ctf = -xp.sin(_phase(r2, defocus, p))
    if p._has_bfactor:
        # noa skips this when bfactor == 0. For a batch with some zero B-factors the factor is
        # exp(0) = 1 exactly, so multiplying everywhere gives the same values.
        ctf = ctf * xp.exp(r2 * p._bfactor_forth)
    return ctf * p._scale


def _envelope(xp, r2, p):
    return xp.exp(r2 * p._bfactor_forth) * p._scale


def _polar(xp, fy, fx, p):
    """phi and rho of a (y, x) frequency, after scaling by the (H, W) pixel sizes."""
    sy = fy / p._pixel_size[0]
    sx = fx / p._pixel_size[1]
    phi = xp.arctan2(sy, sx)  # noa: cartesian2phi<false>, in [-pi, pi]
    rho = xp.sqrt(sy * sy + sx * sx)
    return phi, rho


def _phi2defocus(xp, phi, p):
    value, astigmatism, angle = p._defocus_angstroms
    ellipse_angle = phi - angle
    return xp.cos(ellipse_angle * phi.dtype.type(2)) * astigmatism + value


class DefocusAstigmatic(NamedTuple):
    """Astigmatic defocus.

    ``value``: defocus in micrometres, positive is underfocus. ``astigmatism``: amount of
    astigmatism in micrometres. ``angle``: angle of astigmatism in radians, positive is
    counterclockwise when looking at the origin.

    With ``angle=0``, ``height=v``, ``width=u``: ``defocus_u = value + astigmatism`` and
    ``defocus_v = value - astigmatism``.
    """

    value: float
    astigmatism: float
    angle: float


class _CTFBase:
    """What the isotropic and anisotropic CTFs share: everything but pixel size and defocus."""

    __slots__ = (
        "_T", "_pixel_size", "_defocus_angstroms", "_phase_shift", "_cs_angstroms",
        "_voltage_volts", "_amplitude", "_bfactor_forth", "_scale", "_k1", "_k2", "_k3",
    )

    # -- getters ------------------------------------------------------------------------------
    @property
    def dtype(self) -> np.dtype:
        """The precision the CTF computes in (noa's ``value_type``)."""
        return np.dtype(self._T)

    @property
    def phase_shift(self) -> float:
        return float(self._phase_shift)

    @property
    def amplitude(self) -> float:
        return float(self._amplitude)

    @property
    def scale(self) -> float:
        return float(self._scale)

    @property
    def bfactor(self) -> float:
        return float(self._bfactor_forth * self._T(4))

    @property
    def cs(self) -> float:
        return float(self._cs_angstroms * self._T(1e-7))  # angstroms -> millimetres

    @property
    def voltage(self) -> float:
        return float(self._voltage_volts * self._T(1e-3))  # volts -> kilovolts

    @property
    def wavelength(self) -> float:
        """Electron wavelength in angstroms (``k1 / pi``, in the CTF's precision)."""
        return float(self._k1 / self._T(math.pi))

    @property
    def sampling_rate(self):
        return self.pixel_size

    @property
    def _has_bfactor(self) -> bool:
        return bool(self._bfactor_forth != 0)

    # -- setters: properties, and noa's chainable set_*() ---------------------------------------
    def set_sampling_rate(self, sampling_rate):
        return self.set_pixel_size(sampling_rate)

    def set_phase_shift(self, phase_shift):
        self._phase_shift = self._T(phase_shift)
        return self

    def set_scale(self, scale):
        self._scale = self._T(scale)
        return self

    def set_bfactor(self, bfactor):
        self._bfactor_forth = self._T(bfactor) / self._T(4)
        return self

    def set_cs(self, cs):
        """Not available: noa's ``set_cs`` does not compile, and would leave the CTF unchanged.

        ``cs * *static_cast<value_type>(1e7)`` dereferences a number, and the function does not
        recompute the Cs term of the phase (``k2``). Build a new CTF instead.
        """
        raise NotImplementedError(
            "noa's set_cs() is defective (it does not compile and does not update the Cs term); "
            "construct a new CTF with the new cs"
        )

    def set_voltage(self, voltage):
        self._voltage_volts = self._T(voltage) * self._T(1e3)
        self._set_lambda_and_cs()
        return self

    def set_amplitude(self, amplitude):
        self._amplitude = self._T(amplitude)
        self._set_amplitude_fraction()
        return self

    phase_shift = _setter(phase_shift, "set_phase_shift")
    scale = _setter(scale, "set_scale")
    bfactor = _setter(bfactor, "set_bfactor")
    voltage = _setter(voltage, "set_voltage")
    amplitude = _setter(amplitude, "set_amplitude")

    # -- derived constants --------------------------------------------------------------------
    def _set_lambda_and_cs(self):
        # Double precision whatever the CTF's precision, as in noa.
        voltage = float(self._voltage_volts)
        lam = relativistic_electron_wavelength(voltage) * 1e10  # angstroms
        self._k1 = self._T(math.pi * lam)
        self._k2 = self._T(math.pi * 0.5 * float(self._cs_angstroms) * lam * lam * lam)

    def _set_amplitude_fraction(self):
        a = self._amplitude
        with np.errstate(divide="ignore", invalid="ignore"):  # amplitude == 1 gives atan(inf)
            self._k3 = np.arctan(a / np.sqrt(self._T(1) - a * a))

    def _init_common(self, dtype, voltage, amplitude, cs, phase_shift, bfactor, scale):
        T = self._T = _value_type(dtype)
        self._phase_shift = T(phase_shift)
        self._cs_angstroms = T(cs) * T(1e7)  # mm -> angstroms
        self._voltage_volts = T(voltage) * T(1e3)  # kV -> V
        self._amplitude = T(amplitude)
        self._scale = T(scale)
        self.set_bfactor(bfactor)
        self._set_lambda_and_cs()
        self._set_amplitude_fraction()

    def _cast_members(self, out, T):
        out._T = T
        for name in ("_phase_shift", "_cs_angstroms", "_voltage_volts", "_amplitude",
                     "_bfactor_forth", "_scale", "_k1", "_k2", "_k3"):
            setattr(out, name, T(getattr(self, name)))

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return all(getattr(self, n) == getattr(other, n) for n in _CTFBase.__slots__)

    __hash__ = None


class CTFIsotropic(_CTFBase):
    """Isotropic CTF (noa ``CTFIsotropic<T>``).

    Parameters
    ----------
    pixel_size: pixel size in A/pixel.
    defocus: defocus in micrometres, positive is underfocus.
    voltage: acceleration voltage in kV.
    amplitude: fraction of amplitude contrast, in [0, 1].
    cs: spherical aberration in mm.
    phase_shift: phase shift in radians.
    bfactor: B-factor in A^2, negative is decay.
    scale: post-processing scaling factor.
    dtype: float32 or float64, the precision the CTF is stored and evaluated in.
    """

    __slots__ = ()

    def __init__(self, pixel_size, defocus, voltage, amplitude, cs, phase_shift, bfactor, scale,
                 *, dtype=np.float64):
        T = _value_type(dtype)
        self._pixel_size = T(pixel_size)
        self._defocus_angstroms = -T(defocus) * T(1e4)  # micrometres -> angstroms
        self._init_common(T, voltage, amplitude, cs, phase_shift, bfactor, scale)

    @classmethod
    def from_anisotropic_ctf(cls, ctf_anisotropic: "CTFAnisotropic") -> "CTFIsotropic":
        """The isotropic CTF of an anisotropic one: mean pixel size, astigmatism ignored.

        noa spells this as a constructor, ``CTFIsotropic(ctf_anisotropic)``.
        """
        c = ctf_anisotropic
        T = c._T
        mean_pixel_size = (c._pixel_size[0] + c._pixel_size[1]) / T(2)
        return cls(mean_pixel_size, c.defocus.value, c.voltage, c.amplitude, c.cs,
                   c.phase_shift, c.bfactor, c.scale, dtype=T)

    # -- getters / setters ----------------------------------------------------------------------
    @property
    def pixel_size(self) -> float:
        return float(self._pixel_size)

    @property
    def defocus(self) -> float:
        return float(-self._defocus_angstroms * self._T(1e-4))  # angstroms -> micrometres

    def set_pixel_size(self, pixel_size):
        self._pixel_size = self._T(pixel_size)
        return self

    def set_defocus(self, defocus):
        self._defocus_angstroms = -self._T(defocus) * self._T(1e4)
        return self

    pixel_size = _setter(pixel_size, "set_pixel_size")
    defocus = _setter(defocus, "set_defocus")

    def astype(self, dtype) -> "CTFIsotropic":
        """The same CTF in another precision (noa ``as<U>()``): the stored members are cast."""
        T = _value_type(dtype)
        out = object.__new__(CTFIsotropic)
        out._pixel_size = T(self._pixel_size)
        out._defocus_angstroms = T(self._defocus_angstroms)
        self._cast_members(out, T)
        return out

    def __repr__(self):
        return (f"CTFIsotropic(pixel_size={self.pixel_size!r}, defocus={self.defocus!r}, "
                f"voltage={self.voltage!r}, amplitude={self.amplitude!r}, cs={self.cs!r}, "
                f"phase_shift={self.phase_shift!r}, bfactor={self.bfactor!r}, "
                f"scale={self.scale!r}, dtype={self.dtype.name})")

    # -- evaluation -----------------------------------------------------------------------------
    def phase_at(self, fftfreq):
        """Phase, in radians, at a frequency in cycles/pixel (a float or a NumPy/CuPy array)."""
        f, kind = _operand(fftfreq, self._T)
        r1 = f / self._pixel_size
        return _restore(_phase(r1 * r1, self._defocus_angstroms, self), kind)

    def value_at(self, fftfreq):
        """CTF value at a frequency in cycles/pixel (a float or a NumPy/CuPy array)."""
        f, kind = _operand(fftfreq, self._T)
        r1 = f / self._pixel_size
        return _restore(_value(_namespace(f), r1 * r1, self._defocus_angstroms, self), kind)

    def envelope_at(self, fftfreq):
        """B-factor envelope times the scale at a frequency in cycles/pixel."""
        f, kind = _operand(fftfreq, self._T)
        if not self._has_bfactor:
            if kind == "array":
                return _namespace(f).full(f.shape, self._scale, dtype=self._T)
            return _restore(self._scale, kind)
        r1 = f / self._pixel_size
        return _restore(_envelope(_namespace(f), r1 * r1, self), kind)

    def fftfreq_at(self, phase: float):
        """The frequency, in cycles/pixel, at which the CTF reaches ``phase``, or ``None``.

        The n-th zero of an underfocused CTF is at ``phase = -n * pi``. Computed in double
        precision, as in noa. With ``cs == 0`` the result is NaN, as in noa.
        """
        a = float(self._k2)
        b = float(self._k1) * float(self._defocus_angstroms)
        c = -(float(phase) + float(self._phase_shift) + float(self._k3))

        d = b * b - 4 * a * c
        if d < 0:
            return None

        # Choose the root based on the sign of the defocus.
        sqrt_d = math.sqrt(d)
        numerator = -b + math.copysign(sqrt_d, b)
        denominator = 2 * a
        with np.errstate(divide="ignore", invalid="ignore"):  # IEEE division, as in C++
            fftfreq = np.sqrt(np.abs(np.float64(numerator) / np.float64(denominator)))
        return float(fftfreq * float(self._pixel_size))


class CTFAnisotropic(_CTFBase):
    """Anisotropic (astigmatic) CTF (noa ``CTFAnisotropic<T>``).

    Parameters
    ----------
    pixel_size: ``(height, width)`` pixel sizes in A/pixel.
    defocus: :class:`DefocusAstigmatic`, or ``(value, astigmatism, angle)``.
    voltage, amplitude, cs, phase_shift, bfactor, scale, dtype: as for :class:`CTFIsotropic`.
    """

    __slots__ = ()

    def __init__(self, pixel_size, defocus, voltage, amplitude, cs, phase_shift, bfactor, scale,
                 *, dtype=np.float64):
        self._T = _value_type(dtype)
        self.set_pixel_size(pixel_size)
        self.set_defocus(defocus)
        self._init_common(self._T, voltage, amplitude, cs, phase_shift, bfactor, scale)

    @classmethod
    def from_isotropic_ctf(cls, ctf_isotropic: CTFIsotropic, defocus_astigmatic_value=0.0,
                           defocus_astigmatic_angle=0.0) -> "CTFAnisotropic":
        c = ctf_isotropic
        return cls(
            (c.pixel_size, c.pixel_size),
            DefocusAstigmatic(c.defocus, defocus_astigmatic_value, defocus_astigmatic_angle),
            c.voltage, c.amplitude, c.cs, c.phase_shift, c.bfactor, c.scale, dtype=c._T,
        )

    # -- getters / setters ----------------------------------------------------------------------
    @property
    def pixel_size(self) -> tuple[float, float]:
        return (float(self._pixel_size[0]), float(self._pixel_size[1]))

    @property
    def defocus(self) -> DefocusAstigmatic:
        value, astigmatism, angle = self._defocus_angstroms
        T = self._T
        return DefocusAstigmatic(
            float(-value * T(1e-4)),  # angstroms -> micrometres
            float(-astigmatism * T(1e-4)),
            float(angle),
        )

    def set_pixel_size(self, pixel_size):
        height, width = pixel_size
        self._pixel_size = (self._T(height), self._T(width))
        return self

    def set_defocus(self, defocus):
        value, astigmatism, angle = defocus
        T = self._T
        self._defocus_angstroms = (
            -T(value) * T(1e4),  # micrometres -> angstroms
            -T(astigmatism) * T(1e4),
            T(angle),
        )
        return self

    pixel_size = _setter(pixel_size, "set_pixel_size")
    defocus = _setter(defocus, "set_defocus")

    def astype(self, dtype) -> "CTFAnisotropic":
        """The same CTF in another precision (noa ``as<U>()``): the stored members are cast."""
        T = _value_type(dtype)
        out = object.__new__(CTFAnisotropic)
        out._pixel_size = tuple(T(v) for v in self._pixel_size)
        out._defocus_angstroms = tuple(T(v) for v in self._defocus_angstroms)
        self._cast_members(out, T)
        return out

    def __repr__(self):
        return (f"CTFAnisotropic(pixel_size={self.pixel_size!r}, defocus={self.defocus!r}, "
                f"voltage={self.voltage!r}, amplitude={self.amplitude!r}, cs={self.cs!r}, "
                f"phase_shift={self.phase_shift!r}, bfactor={self.bfactor!r}, "
                f"scale={self.scale!r}, dtype={self.dtype.name})")

    # -- evaluation -----------------------------------------------------------------------------
    def _split(self, fftfreq):
        """(fy, fx, kind) from a ``(y, x)`` pair, or from an array whose last axis is ``(y, x)``."""
        if _is_array(fftfreq):
            if fftfreq.ndim < 1 or fftfreq.shape[-1] != 2:
                raise ValueError(
                    "an array of 2-D frequencies should have a last axis of size 2 holding "
                    f"(y, x), but got shape {tuple(fftfreq.shape)}"
                )
            f = fftfreq.astype(self._T, copy=False)
            if f.ndim == 1:
                return f[0], f[1], "numpy" if not is_cupy(f) else "array"
            return f[..., 0], f[..., 1], "array"
        fy, fx = fftfreq
        fy, kind_y = _operand(fy, self._T)
        fx, kind_x = _operand(fx, self._T)
        return fy, fx, _join_kinds(kind_y, kind_x)

    def phase_at(self, fftfreq):
        """Phase, in radians, at a 2-D frequency in cycles/pixel.

        ``fftfreq`` is a ``(y, x)`` pair of floats or of broadcastable NumPy/CuPy arrays, or one
        array whose last axis is ``(y, x)``.
        """
        fy, fx, kind = self._split(fftfreq)
        xp = _namespace(fy, fx)
        phi, rho = _polar(xp, fy, fx, self)
        return _restore(_phase(rho * rho, _phi2defocus(xp, phi, self), self), kind)

    def value_at(self, fftfreq):
        """CTF value at a 2-D frequency in cycles/pixel (see :meth:`phase_at` for the forms)."""
        fy, fx, kind = self._split(fftfreq)
        xp = _namespace(fy, fx)
        phi, rho = _polar(xp, fy, fx, self)
        return _restore(_value(xp, rho * rho, _phi2defocus(xp, phi, self), self), kind)

    def envelope_at(self, fftfreq):
        """B-factor envelope times the scale at a 2-D frequency in cycles/pixel."""
        fy, fx, kind = self._split(fftfreq)
        xp = _namespace(fy, fx)
        if not self._has_bfactor:
            if kind == "array":
                shape = np.broadcast_shapes(getattr(fy, "shape", ()), getattr(fx, "shape", ()))
                return xp.full(shape, self._scale, dtype=self._T)
            return _restore(self._scale, kind)
        _, rho = _polar(xp, fy, fx, self)
        return _restore(_envelope(xp, rho * rho, self), kind)

    def isotropic_fftfreq(self, fftfreq_2d):
        """The frequency at which the astigmatism-free CTF has the phase this one has here.

        Corrects the anisotropic pixel size in Cartesian space, then the magnitude for the
        astigmatism (doi:10.1016/j.ultramic.2014.01.009), and scales back with the mean pixel
        size. With ``cs == 0`` the result is not finite, as in noa.
        """
        fy, fx, kind = self._split(fftfreq_2d)
        xp = _namespace(fy, fx)
        T = self._T
        phi, rho = _polar(xp, fy, fx, self)

        r2 = rho * rho
        r4 = r2 * r2
        l1 = self._k1 / T(math.pi)  # wavelength()
        l2 = l1 * l1
        l4 = l2 * l2
        c1 = self._cs_angstroms
        c2 = c1 * c1
        d1 = abs(self._defocus_angstroms[0])
        d2 = d1 * d1
        da = _phi2defocus(xp, phi, self)

        with np.errstate(divide="ignore", invalid="ignore"):
            # noa: abs(d2 + c2 * l4 * r4 + 2 * da * c1 * l2 * r2), with the arrays on the left.
            t0 = xp.abs(r4 * (c2 * l4) + d2 + da * T(2) * c1 * l2 * r2)
            # noa: abs((d1 - sqrt(t0)) / (c1 * l2)); the sign of the difference is dropped by abs.
            t1 = xp.abs((xp.sqrt(t0) - d1) / (c1 * l2))
            rho_corrected = xp.sqrt(t1)

        mean_pixel_size = (self._pixel_size[0] + self._pixel_size[1]) / T(2)
        return _restore(rho_corrected * mean_pixel_size, kind)

    def defocus_at(self, phi):
        """Defocus, in micrometres, along the direction ``phi`` (radians)."""
        phi, kind = _operand(phi, self._T)
        return _restore(-_phi2defocus(_namespace(phi), phi, self) * self._T(1e-4), kind)


# -- array functions (src/noa/signal/CTF.hpp) -----------------------------------------------------
def _parse_fftfreq_range(fftfreq_range):
    """(start, stop, endpoint) from a tuple of 2 or 3, or an object with these attributes."""
    if hasattr(fftfreq_range, "start") and hasattr(fftfreq_range, "stop"):
        return (float(fftfreq_range.start), float(fftfreq_range.stop),
                bool(getattr(fftfreq_range, "endpoint", True)))
    values = tuple(fftfreq_range)
    if len(values) == 2:
        return float(values[0]), float(values[1]), True
    if len(values) == 3:
        return float(values[0]), float(values[1]), bool(values[2])
    raise ValueError("fftfreq_range should be (start, stop) or (start, stop, endpoint)")


def _stack_ctfs(ctfs: np.ndarray, xp, T, rank: int, isotropic: bool):
    """One bundle of arrays of shape (B.., 1 * rank) from an object array of CTFs."""
    flat = list(ctfs.ravel())
    shape = ctfs.shape + (1,) * rank

    def stacked(get):
        return xp.asarray(np.array([get(c) for c in flat], dtype=T).reshape(shape))

    bundle = SimpleNamespace()
    for name in ("_phase_shift", "_bfactor_forth", "_scale", "_k1", "_k2", "_k3"):
        setattr(bundle, name, stacked(lambda c, n=name: getattr(c, n)))
    bundle._has_bfactor = any(c._has_bfactor for c in flat)
    if isotropic:
        bundle._pixel_size = stacked(lambda c: c._pixel_size)
        bundle._defocus_angstroms = stacked(lambda c: c._defocus_angstroms)
    else:
        bundle._pixel_size = tuple(stacked(lambda c, i=i: c._pixel_size[i]) for i in range(2))
        bundle._defocus_angstroms = tuple(
            stacked(lambda c, i=i: c._defocus_angstroms[i]) for i in range(3))
    return bundle


def _launch_ctf(layout, isotropic: bool, input, shape, ctf, *, rank, fftfreq_range, ctf_abs,
                ctf_squared, dtype, xp, static_rank=None):
    layout = Layout.parse(layout)
    if not (layout.is_hx2hx or layout.is_fx2fx):
        raise ValueError(f"the layout should be h(c)2h(c) or f(c)2f(c), but got {layout}")
    shape = tuple(int(s) for s in shape)
    ndim = len(shape)
    kind = CTFIsotropic if isotropic else CTFAnisotropic

    # An empty input array means "no input", as in noa.
    if input is not None:
        if xp is not None and xp is not array_namespace(input):
            raise ValueError("xp= is only for calls without an input array")
        xp = array_namespace(input)
        if input.size == 0:
            input = None
            layout = layout.erase_input()
    elif xp is None:
        xp = np
    if input is not None and dtype is not None and np.dtype(dtype) != input.dtype:
        raise ValueError(
            "dtype= is only for calls without an input array: the output has the input's dtype")

    if ndim == 0 or any(s <= 0 for s in shape):
        raise ValueError(f"empty array detected (shape={shape})")
    if static_rank is not None and ndim < static_rank:
        raise ValueError(f"a shape of {ndim} axes cannot hold spectra of rank {static_rank}")

    # A single CTF, or one CTF per batch.
    if isinstance(ctf, _CTFBase):
        if not isinstance(ctf, kind):
            raise TypeError(f"expected a {kind.__name__}, but got a {type(ctf).__name__}")
        r = rank_checked(shape, rank)
        T = ctf._T
        params = ctf
    else:
        if _is_array(ctf) and ctf.dtype != object:
            raise TypeError("the CTFs should be CTF objects, or a (nested) sequence of them")
        ctfs = np.asarray(ctf, dtype=object)
        if ctfs.size == 0 or not all(isinstance(c, kind) for c in ctfs.ravel()):
            raise TypeError(f"expected a {kind.__name__} or a non-empty (nested) sequence of them")
        n_batch = ctfs.ndim
        if not (1 <= n_batch < ndim) or ctfs.shape != shape[:n_batch]:
            raise ValueError(
                "the CTFs should match the batch axes of the output array, but got "
                f"ctf:shape={ctfs.shape} and shape={shape}"
            )
        r = ndim - n_batch
        if r > 3:
            raise ValueError(f"spectra have a rank of 1, 2 or 3, but the CTFs leave {r} axes")
        if rank not in (None, 0) and int(rank) != r:
            raise ValueError(f"rank={rank} does not match the {r} axes the CTFs leave")
        T = ctfs.flat[0]._T
        if any(c._T is not T for c in ctfs.ravel()):
            raise ValueError("the CTFs of a batch should all have the same precision")
        params = _stack_ctfs(ctfs, xp, T, r, isotropic)

    if not isotropic and r != 2:
        raise ValueError(
            f"only spectra of rank 2 are supported with anisotropic CTFs, but got rank={r} "
            f"(shape={shape})"
        )

    start, stop, endpoint = _parse_fftfreq_range(fftfreq_range)
    # noa: allclose(start, 0.), i.e. within 1e-6 of zero.
    if r != 1 and not (math.isfinite(start) and abs(start) <= 1e-6):
        raise ValueError(f"for rank > 1, the starting fftfreq should be 0, but got {start}")

    is_rfft = layout.is_hx2hx
    out_shape = rfft_shape(shape) if is_rfft else shape
    if input is not None:
        if tuple(input.shape) != out_shape:
            raise ValueError(
                "the input shape doesn't match the expected shape. Got "
                f"input:shape={tuple(input.shape)} and expected_shape={out_shape}"
            )
        out_dtype = input.dtype
    else:
        out_dtype = np.dtype(np.float32 if dtype is None else dtype)
    out_real = real_dtype(out_dtype).type

    # Frequency of every output index, in the CTF's precision (noa: coord_type).
    # If the stop is negative or zero, it is the highest frequency of each axis.
    shape_r = shape[ndim - r:]
    start_t = T(start)
    stop_t = T(stop)
    integer_frequency = frequency_grid(shape_r, xp=xp, rfft=is_rfft, centered=layout.is_xx2xc)
    fftfreq = []
    for freq, n in zip(integer_frequency, shape_r):
        max_sample_size = n // 2 + 1
        frequency_stop = T(n // 2) / T(n) if stop_t <= 0 else stop_t
        count = max(1, max_sample_size - int(endpoint))  # Linspace::for_size
        step = (frequency_stop - start_t) / T(count)
        f = freq.astype(T) * step
        if r == 1:
            f = f + start_t
        fftfreq.append(f)

    if not isotropic:
        phi, rho = _polar(xp, fftfreq[0], fftfreq[1], params)
        value = _value(xp, rho * rho, _phi2defocus(xp, phi, params), params)
    else:
        if r == 1:
            magnitude = fftfreq[0]
        else:  # norm(fftfreq)
            dot = fftfreq[0] * fftfreq[0]
            for f in fftfreq[1:]:
                dot = dot + f * f
            magnitude = xp.sqrt(dot)
        r1 = magnitude / params._pixel_size
        value = _value(xp, r1 * r1, params._defocus_angstroms, params)

    if ctf_squared:
        value = value * value
    elif ctf_abs:
        value = xp.abs(value)
    value = value.astype(out_real, copy=False)

    if input is None:
        out = xp.empty(out_shape, dtype=out_dtype)
        out[...] = value
        return out
    if layout.has_layout_change:
        out = _remap(layout, input, shape, rank=r)  # a new array, in the output layout
        out *= value
        return out
    return input * value


def ctf_isotropic(layout, input, shape: Sequence[int], ctf, *, rank: int | None = None,
                  fftfreq_range=(0.0, -1.0, True), ctf_abs: bool = False,
                  ctf_squared: bool = False, dtype=None, xp=None):
    """Compute isotropic CTF(s) over FFT or rFFT spectra, or multiply spectra by them.

    Parameters
    ----------
    layout:
        ``"h"``, ``"hc"``, ``"f"`` or ``"fc"`` (the layout of the output), or a remap between two
        half or two full layouts (``"h2hc"``, ``"fc2f"``, ..) when ``input`` is in another one.
    input:
        ``None`` to get the CTF itself. Otherwise the spectra to multiply, real or complex, of
        the same shape as the output; the result has its dtype.
    shape:
        Logical shape of the output, batch axes included: ``(B.., R)`` with ``R`` being ``W``,
        ``HW`` or ``DHW``. A half layout gives an output of ``rfft_shape(shape)``.
    ctf:
        A :class:`CTFIsotropic`, applied to every batch, or a (nested) sequence of them (or an
        object array) of shape ``(B..)``, one per batch. In the second case the rank is the
        number of remaining axes.
    rank:
        Number of trailing axes of the spectra, for a single CTF. Required for 2-D and 3-D
        shapes; read from the ``B..DHW`` convention for 4 or more axes.
    fftfreq_range:
        ``(start, stop)`` or ``(start, stop, endpoint)``, in cycles/pixel: the frequencies
        of index 0 and of index ``n // 2`` along each axis (``endpoint=False``: of index
        ``n // 2 + 1``). A stop that is negative or zero selects the highest frequency of each
        axis, i.e. the whole spectrum. For rank 2 and 3 the start should be 0.
    ctf_abs, ctf_squared:
        Compute ``|ctf|`` or ``ctf ** 2``. ``ctf_squared`` wins if both are set.
    dtype, xp:
        Without an input: the dtype of the output (float32 by default; complex allowed) and the
        array module to create it with (NumPy by default).

    Notes
    -----
    The frequencies and the CTF are computed in the precision of the CTF object, then cast to
    the precision of the spectrum, as in noa.
    """
    return _launch_ctf(layout, True, input, shape, ctf, rank=rank, fftfreq_range=fftfreq_range,
                       ctf_abs=ctf_abs, ctf_squared=ctf_squared, dtype=dtype, xp=xp)


def ctf_isotropic_1d(layout, input, shape, ctf, **options):
    options["rank"] = 1
    return _launch_ctf(layout, True, input, shape, ctf, static_rank=1, **_options(options))


def ctf_isotropic_2d(layout, input, shape, ctf, **options):
    options["rank"] = 2
    return _launch_ctf(layout, True, input, shape, ctf, static_rank=2, **_options(options))


def ctf_isotropic_3d(layout, input, shape, ctf, **options):
    options["rank"] = 3
    return _launch_ctf(layout, True, input, shape, ctf, static_rank=3, **_options(options))


def ctf_anisotropic(layout, input, shape: Sequence[int], ctf, *, rank: int | None = None,
                    fftfreq_range=(0.0, -1.0, True), ctf_abs: bool = False,
                    ctf_squared: bool = False, dtype=None, xp=None):
    """Compute anisotropic CTF(s) over 2-D FFT or rFFT spectra, or multiply spectra by them.

    Same as :func:`ctf_isotropic` with :class:`CTFAnisotropic` objects, except that the rank
    of the spectra must be 2.

    As noa notes for its half/full remaps, an astigmatic CTF with an angle that is not a
    multiple of pi/2 is not Hermitian-consistent at the Nyquist frequency of even sizes: the
    half-layout result is then not the remap of the full-layout one there.
    """
    return _launch_ctf(layout, False, input, shape, ctf, rank=rank, fftfreq_range=fftfreq_range,
                       ctf_abs=ctf_abs, ctf_squared=ctf_squared, dtype=dtype, xp=xp)


def ctf_anisotropic_2d(layout, input, shape, ctf, **options):
    options["rank"] = 2
    return _launch_ctf(layout, False, input, shape, ctf, static_rank=2, **_options(options))


_OPTION_DEFAULTS = dict(rank=None, fftfreq_range=(0.0, -1.0, True), ctf_abs=False,
                        ctf_squared=False, dtype=None, xp=None)


def _options(options: dict) -> dict:
    unknown = set(options) - set(_OPTION_DEFAULTS)
    if unknown:
        raise TypeError(f"unexpected option(s): {sorted(unknown)}")
    return {**_OPTION_DEFAULTS, **options}
