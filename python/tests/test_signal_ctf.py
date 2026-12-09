# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/core/CTF.hpp and src/noa/signal/CTF.hpp
# (tests: tests/noa/signal/TestSignalCTF.cpp).
"""CTF models and CTF spectra against references written here, in double precision.

The references share no code with the library:

- the electron wavelength from the textbook form ``h / sqrt(2 m0 e V (1 + e V / (2 m0 c^2)))``
  and from published values;
- the CTF from ``chi = pi lambda s^2 (dz - 0.5 Cs lambda^2 s^2)`` and
  ``sqrt(1 - A^2) sin(chi + phase_shift) + A cos(chi + phase_shift)``, times the envelope
  ``exp(B s^2 / 4)`` and the scale (noa: positive defocus is underfocus, the CTF is ``+A`` at the
  zero frequency);
- the zeros by bracketing and root finding on that reference;
- the spectra by a loop over output indices, each mapped to its frequency from the definition
  of the layout.

Tolerances. A double-precision CTF agrees to rounding: phases reach a few hundred radians, so
1e-10 absolute is thousands of units in the last place and far below any error of convention
(those are of order 1). A double-precision CTF written to float32 is rounded once (2e-6 after
the scale). A single-precision CTF carries about 1e-4 rad of rounding at these phases: 2e-3.
"""
import math

import numpy as np
import pytest
from conftest import to_np
from scipy.optimize import brentq

from noa_python.signal import ctf as nc

# CODATA 2018.
H = 6.62607015e-34
C = 299792458.0
M0 = 9.1093837015e-31
E = 1.602176634e-19

P_UNDER = dict(pixel_size=2.1, defocus=2.5, voltage=300.0, amplitude=0.1, cs=2.7,
               phase_shift=0.0, bfactor=10.0, scale=1.0)  # noa's own test CTF
P_FULL = dict(pixel_size=1.34, defocus=1.83, voltage=200.0, amplitude=0.07, cs=2.0,
              phase_shift=0.4, bfactor=-45.0, scale=1.5)
P_OVER = dict(pixel_size=2.1, defocus=-1.2, voltage=120.0, amplitude=0.1, cs=2.7,
              phase_shift=0.0, bfactor=0.0, scale=1.0)
P_NOCS = dict(pixel_size=3.0, defocus=0.8, voltage=100.0, amplitude=0.0, cs=0.0,
              phase_shift=0.0, bfactor=0.0, scale=-1.0)
ISO_PARAMS = {"under": P_UNDER, "full": P_FULL, "over": P_OVER, "nocs": P_NOCS}

P_ANISO = dict(pixel_size=(2.1, 1.9), defocus=(2.0, 0.3, 0.6), voltage=300.0, amplitude=0.07,
               cs=2.7, phase_shift=0.2, bfactor=-25.0, scale=1.2)

TOL64 = 1e-10
TOL64_AS_32 = 2e-6
TOL32 = 2e-3


# -- references -------------------------------------------------------------------------------------
def ref_wavelength(kv):
    """Angstroms."""
    v = kv * 1e3
    return H / math.sqrt(2 * M0 * E * v * (1 + E * v / (2 * M0 * C * C))) * 1e10


def ref_chi(s, p, defocus=None):
    """``s`` in 1/A; float or array."""
    lam = ref_wavelength(p["voltage"])
    dz = (p["defocus"] if defocus is None else defocus) * 1e4
    cs = p["cs"] * 1e7
    return math.pi * lam * s ** 2 * (dz - 0.5 * cs * lam ** 2 * s ** 2)


def ref_ctf(s, p, defocus=None):
    g = ref_chi(s, p, defocus) + p["phase_shift"]
    a = p["amplitude"]
    return (math.sqrt(1 - a * a) * np.sin(g) + a * np.cos(g)) * np.exp(p["bfactor"] / 4 * s ** 2) * p["scale"]


def ref_phase(s, p, defocus=None):
    return -(ref_chi(s, p, defocus) + p["phase_shift"] + math.asin(p["amplitude"]))


def ref_envelope(s, p):
    return np.exp(p["bfactor"] / 4 * s ** 2) * p["scale"]


def ref_aniso_polar(fy, fx, p):
    sy = fy / p["pixel_size"][0]
    sx = fx / p["pixel_size"][1]
    phi = np.arctan2(sy, sx)
    value, astigmatism, angle = p["defocus"]
    return np.hypot(sy, sx), value + astigmatism * np.cos(2 * (phi - angle))


def ref_ctf_aniso(fy, fx, p):
    s, dz = ref_aniso_polar(fy, fx, p)
    return ref_ctf(s, p, defocus=dz)


def ref_phase_aniso(fy, fx, p):
    s, dz = ref_aniso_polar(fy, fx, p)
    return ref_phase(s, p, defocus=dz)


def freq_of(index, n, centered):
    """Frequency, in samples, stored at an index of a full axis."""
    return index - n // 2 if centered else (index if index < (n + 1) // 2 else index - n)


def ref_axis_fftfreq(k, n, start, stop, endpoint):
    """cycles/pixel at integer frequency ``k``: index 0 is ``start``, index n//2 is ``stop``."""
    if stop <= 0:  # the whole spectrum: k / n
        stop = (n // 2) / n
    last = max(n // 2 if endpoint else n // 2 + 1, 1)
    return k * (stop - start) / last


def ref_spectrum(layout, shape_r, value_fn, fftfreq_range=(0.0, -1.0, True)):
    """Loop over the output indices of a spectrum; ``value_fn`` takes the frequency vector."""
    start, stop, endpoint = fftfreq_range
    half = layout in ("h", "hc")
    centered = layout in ("hc", "fc")
    rank = len(shape_r)
    out_shape = tuple(shape_r[:-1]) + (shape_r[-1] // 2 + 1,) if half else tuple(shape_r)
    out = np.empty(out_shape)
    for idx in np.ndindex(*out_shape):
        f = []
        for axis, (i, n) in enumerate(zip(idx, shape_r)):
            k = i if (half and axis == rank - 1) else freq_of(i, n, centered)
            f.append(ref_axis_fftfreq(k, n, start, stop, endpoint) + (start if rank == 1 else 0.0))
        out[idx] = value_fn(f)
    return out


def iso_fn(p):
    return lambda f: ref_ctf(math.sqrt(sum(v * v for v in f)) / p["pixel_size"], p)


def aniso_fn(p):
    return lambda f: ref_ctf_aniso(f[0], f[1], p)


def host_remap(layout, a, rank):
    """NumPy only: move a host array from the input to the output layout of a same-kind remap."""
    full_axes = tuple(range(a.ndim - rank, a.ndim))
    src, _, dst = layout.partition("2")
    if not dst or src == dst:
        return a
    axes = full_axes[:-1] if src.startswith("h") else full_axes
    if not axes:
        return a
    return np.fft.fftshift(a, axes=axes) if dst.endswith("c") else np.fft.ifftshift(a, axes=axes)


def output_layout(layout):
    return layout.split("2")[-1]


def iso(p, dtype=np.float64):
    return nc.CTFIsotropic(**p, dtype=dtype)


def aniso(p, dtype=np.float64):
    return nc.CTFAnisotropic(**p, dtype=dtype)


# -- electron wavelength ----------------------------------------------------------------------------
PUBLISHED_WAVELENGTHS = [(300, 0.019687), (200, 0.025079), (120, 0.033492), (100, 0.037014)]  # kV, A


@pytest.mark.parametrize("kv, published", PUBLISHED_WAVELENGTHS)
def test_wavelength_published_values(kv, published):
    lam = nc.relativistic_electron_wavelength(kv * 1e3) * 1e10
    assert type(lam) is float
    # The published values are rounded to 1e-6 A.
    assert lam == pytest.approx(published, rel=0, abs=1e-6)
    assert lam == pytest.approx(ref_wavelength(kv), rel=1e-14)


def test_wavelength_of_a_ctf():
    for p in ISO_PARAMS.values():
        assert iso(p).wavelength == pytest.approx(ref_wavelength(p["voltage"]), rel=1e-14)
        # Single precision keeps about 7 digits.
        assert iso(p, np.float32).wavelength == pytest.approx(ref_wavelength(p["voltage"]), rel=1e-6)
    assert aniso(P_ANISO).wavelength == pytest.approx(ref_wavelength(300.0), rel=1e-14)


def test_control_non_relativistic_wavelength_is_detected():
    """The published-value check can fail: the non-relativistic wavelength is 13 % longer at 300 kV."""
    v = 300e3
    non_relativistic = H / math.sqrt(2 * M0 * E * v) * 1e10
    assert abs(non_relativistic - 0.019687) > 2e-3


# -- isotropic CTF: scalars -------------------------------------------------------------------------
FREQS = [0.0, 0.003, 0.05, 0.11, 0.25, 0.3721, 0.5, -0.2]


@pytest.mark.parametrize("name", list(ISO_PARAMS))
@pytest.mark.parametrize("dtype, tol", [(np.float64, TOL64), (np.float32, TOL32)])
def test_isotropic_scalars(name, dtype, tol):
    p = ISO_PARAMS[name]
    ctf = iso(p, dtype)
    for f in FREQS:
        s = f / p["pixel_size"]
        phase, value, envelope = ctf.phase_at(f), ctf.value_at(f), ctf.envelope_at(f)
        assert type(phase) is float and type(value) is float and type(envelope) is float
        assert phase == pytest.approx(ref_phase(s, p), rel=0, abs=tol)
        assert value == pytest.approx(ref_ctf(s, p), rel=0, abs=tol * 2)
        assert envelope == pytest.approx(ref_envelope(s, p), rel=1e-6 if dtype == np.float32 else 1e-13)


def test_isotropic_sign_and_amplitude_conventions():
    p = dict(P_UNDER, bfactor=0.0)
    ctf = iso(p)
    # At the zero frequency the CTF is +amplitude; underfocus makes it grow from there.
    assert ctf.value_at(0.0) == pytest.approx(0.1, rel=0, abs=1e-15)
    assert ctf.value_at(0.02) > ctf.value_at(0.0) > 0
    # Overfocus: it decreases from +amplitude.
    over = iso(dict(p, defocus=-2.5))
    assert over.value_at(0.02) < over.value_at(0.0)
    # A phase shift adds to the argument of the sine: pi/2 without amplitude contrast gives 1.
    plate = iso(dict(p, amplitude=0.0, phase_shift=math.pi / 2))
    assert plate.value_at(0.0) == pytest.approx(1.0, rel=0, abs=1e-15)
    # A negative B-factor is a decay, a positive one a growth.
    assert iso(dict(p, bfactor=-50.0)).envelope_at(0.4) < 1 < iso(dict(p, bfactor=50.0)).envelope_at(0.4)
    assert iso(dict(p, bfactor=-50.0)).envelope_at(0.4) == pytest.approx(
        math.exp(-12.5 * (0.4 / 2.1) ** 2), rel=1e-13)
    # Without a B-factor the envelope is the scale.
    assert iso(dict(p, scale=3.0)).envelope_at(0.3) == 3.0


def test_control_opposite_defocus_sign_is_detected():
    """The reference check can fail: flipping the defocus sign changes the CTF by order 1."""
    ctf = iso(P_FULL)
    flipped = dict(P_FULL, defocus=-P_FULL["defocus"])
    f = np.linspace(0.05, 0.5, 64)
    diff = np.abs(ctf.value_at(f) - ref_ctf(f / P_FULL["pixel_size"], flipped))
    assert diff.max() > 0.5
    np.testing.assert_allclose(ctf.value_at(f), ref_ctf(f / P_FULL["pixel_size"], P_FULL), rtol=0, atol=TOL64)


# -- isotropic CTF: arrays ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(ISO_PARAMS))
@pytest.mark.parametrize("ctf_dtype, tol", [(np.float64, TOL64), (np.float32, TOL32)])
@pytest.mark.parametrize("freq_dtype", [np.float32, np.float64])
def test_isotropic_arrays(xp, rng, name, ctf_dtype, tol, freq_dtype):
    p = ISO_PARAMS[name]
    ctf = iso(p, ctf_dtype)
    f_host = rng.uniform(-0.7, 0.7, (3, 17)).astype(freq_dtype)
    f_host[0, 0] = 0.0
    f = xp.asarray(f_host)
    # The reference takes the frequencies as stored (a float32 frequency is exact in double).
    s = f_host.astype(np.float64) / p["pixel_size"]
    for got, ref in ((ctf.phase_at(f), ref_phase(s, p)),
                     (ctf.value_at(f), ref_ctf(s, p)),
                     (ctf.envelope_at(f), ref_envelope(s, p))):
        # noa: the result has the CTF's precision, whatever the precision of the frequency.
        assert isinstance(got, xp.ndarray) and got.dtype == ctf_dtype and got.shape == f.shape
        np.testing.assert_allclose(to_np(got), ref, rtol=1e-6, atol=tol * 2)
    # The input is not modified and not returned.
    np.testing.assert_array_equal(to_np(f), f_host)


def test_isotropic_numpy_scalar_and_integer_inputs():
    ctf = iso(P_UNDER)
    out = ctf.value_at(np.float32(0.25))
    assert isinstance(out, np.float64)
    assert float(out) == pytest.approx(ref_ctf(0.25 / 2.1, P_UNDER), rel=0, abs=TOL64)
    assert ctf.value_at(0) == pytest.approx(0.1, rel=0, abs=1e-15)
    out = iso(P_UNDER, np.float32).value_at(np.float64(0.25))
    assert isinstance(out, np.float32)


# -- zeros --------------------------------------------------------------------------------------------
def ref_g(f, p):
    """Argument of the sine of the reference CTF at ``f`` cycles/pixel."""
    return ref_chi(f / p["pixel_size"], p) + p["phase_shift"] + math.asin(p["amplitude"])


@pytest.mark.parametrize("name", ["under", "full"])
@pytest.mark.parametrize("dtype, tol", [(np.float64, 1e-10), (np.float32, 1e-6)])
def test_zeros_of_an_underfocused_ctf(name, dtype, tol):
    p = ISO_PARAMS[name]
    ctf = iso(p, dtype)
    n_zeros = int(ref_g(0.5, p) / math.pi)
    assert n_zeros > 20  # the argument grows monotonically up to Nyquist for these parameters
    previous = 0.0
    for n in range(1, n_zeros + 1):
        expected = brentq(lambda f: ref_g(f, p) - n * math.pi, 0.0, 0.5, xtol=1e-15, rtol=1e-15)
        got = ctf.fftfreq_at(-n * math.pi)  # the n-th zero is where the phase is -n pi
        assert type(got) is float
        assert got == pytest.approx(expected, rel=0, abs=tol)
        assert previous < got <= 0.5
        if dtype == np.float64:
            assert abs(ctf.value_at(got)) < 1e-9
            assert abs(ref_ctf(got / p["pixel_size"], p)) < 1e-9
            # Between zeros n - 1 and n the CTF has the sign (-1)^(n - 1) (the scale is positive).
            assert math.copysign(1.0, ctf.value_at(0.5 * (previous + got))) == (-1.0) ** (n - 1)
        previous = got


def test_zeros_of_an_overfocused_ctf():
    p = P_OVER
    ctf = iso(p)
    n_zeros = int(-ref_g(0.5, p) / math.pi)
    assert n_zeros > 5
    # The argument starts at asin(A) > 0 and decreases: the first zero is where it crosses 0.
    for n in range(0, n_zeros + 1):
        expected = brentq(lambda f: ref_g(f, p) + n * math.pi, 0.0, 0.5, xtol=1e-15, rtol=1e-15)
        got = ctf.fftfreq_at(n * math.pi)
        assert got == pytest.approx(expected, rel=0, abs=1e-10)
        assert abs(ctf.value_at(got)) < 1e-9


def test_fftfreq_at_inverts_phase_at():
    for p in (P_UNDER, P_FULL, P_OVER):
        ctf = iso(p)
        for f in (0.01, 0.1, 0.33, 0.5):
            assert ctf.fftfreq_at(ctf.phase_at(f)) == pytest.approx(f, rel=0, abs=1e-9)


def test_fftfreq_at_without_solution():
    ctf = iso(P_UNDER)
    # The phase of an underfocused CTF has a minimum of about -pi dz^2 / (2 Cs lambda) = -1847 rad.
    lam = ref_wavelength(300.0)
    minimum = -math.pi * 2.5e4 ** 2 / (2 * 2.7e7 * lam)
    assert ctf.fftfreq_at(minimum * 1.01) is None
    assert ctf.fftfreq_at(minimum * 0.99) is not None
    # cs == 0: noa divides by zero (a TODO in its source), the result is NaN.
    assert math.isnan(iso(P_NOCS).fftfreq_at(-math.pi))


def test_fftfreq_at_reproduces_noa_for_a_phase_above_the_starting_phase():
    """noa returns sqrt(|x|) of a negative root: a frequency, but not one with that phase."""
    ctf = iso(P_UNDER)
    assert ctf.phase_at(0.0) < 0 < 5.0
    got = ctf.fftfreq_at(5.0)
    lam = ref_wavelength(300.0)
    a = 0.5 * math.pi * 2.7e7 * lam ** 3
    b = -math.pi * lam * 2.5e4
    c = -(5.0 + math.asin(0.1))
    root = (-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)
    assert root < 0
    assert got == pytest.approx(math.sqrt(-root) * 2.1, rel=1e-9)
    assert abs(ctf.phase_at(got) - 5.0) > 1.0


# -- getters, setters, precision -----------------------------------------------------------------------
@pytest.mark.parametrize("dtype, rel", [(np.float64, 1e-13), (np.float32, 1e-6)])
def test_isotropic_getters(dtype, rel):
    ctf = iso(P_FULL, dtype)
    assert ctf.dtype == dtype
    for name, value in P_FULL.items():
        got = getattr(ctf, name)
        assert type(got) is float
        assert got == pytest.approx(value, rel=rel)
    assert ctf.sampling_rate == ctf.pixel_size


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_isotropic_setters_match_construction(dtype):
    changes = dict(pixel_size=1.7, defocus=-0.9, voltage=200.0, amplitude=0.2, phase_shift=1.1,
                   bfactor=-80.0, scale=0.25)
    for name, value in changes.items():
        expected = iso(dict(P_UNDER, **{name: value}), dtype)
        by_method = iso(P_UNDER, dtype)
        assert getattr(by_method, f"set_{name}")(value) is by_method  # chainable, as in noa
        assert by_method == expected
        by_property = iso(P_UNDER, dtype)
        setattr(by_property, name, value)
        assert by_property == expected
        assert by_property != iso(P_UNDER, dtype)
        assert by_property.value_at(0.3) == expected.value_at(0.3)
    ctf = iso(P_UNDER, dtype)
    assert ctf.set_sampling_rate(1.7) == iso(dict(P_UNDER, pixel_size=1.7), dtype)


def test_set_cs_refreshes_the_cached_term():
    """set_cs must give the CTF that is built with that Cs: the Cs term of the phase is cached."""
    f = np.linspace(0.02, 0.5, 25)
    changed = iso(P_UNDER).set_cs(0.01)
    built = iso({**P_UNDER, "cs": 0.01})
    assert changed.cs == pytest.approx(0.01)
    np.testing.assert_array_equal(changed.value_at(f), built.value_at(f))
    assert abs(changed.value_at(f) - iso(P_UNDER).value_at(f)).max() > 1e-3  # control: Cs matters here
    changed = aniso(P_ANISO).set_cs(0.01)
    built = aniso({**P_ANISO, "cs": 0.01})
    grid = (f[:, None], f[None, :])
    np.testing.assert_array_equal(changed.value_at(grid), built.value_at(grid))
    with pytest.raises(AttributeError):
        iso(P_UNDER).cs = 2.0


def test_astype_casts_the_stored_members():
    ctf64 = iso(P_FULL)
    assert ctf64.astype(np.float64) == ctf64
    ctf32 = ctf64.astype(np.float32)
    assert ctf32.dtype == np.float32
    f = np.linspace(0, 0.5, 33)
    out = ctf32.value_at(f)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ref_ctf(f / P_FULL["pixel_size"], P_FULL), rtol=0, atol=TOL32)
    a32 = aniso(P_ANISO).astype(np.float32)
    assert a32.dtype == np.float32
    assert a32.value_at((0.1, 0.2)) == pytest.approx(ref_ctf_aniso(0.1, 0.2, P_ANISO), rel=0, abs=TOL32)
    with pytest.raises(TypeError):
        nc.CTFIsotropic(**P_FULL, dtype=np.complex64)
    with pytest.raises(TypeError):
        ctf64.astype(np.int32)


# -- anisotropic CTF -------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype, tol", [(np.float64, TOL64), (np.float32, TOL32)])
def test_anisotropic_scalars(dtype, tol):
    ctf = aniso(P_ANISO, dtype)
    for fy, fx in [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1), (0.21, -0.37), (-0.5, 0.5), (-0.33, -0.02)]:
        phase, value = ctf.phase_at((fy, fx)), ctf.value_at((fy, fx))
        assert type(phase) is float and type(value) is float
        assert phase == pytest.approx(float(ref_phase_aniso(fy, fx, P_ANISO)), rel=0, abs=tol)
        assert value == pytest.approx(float(ref_ctf_aniso(fy, fx, P_ANISO)), rel=0, abs=tol * 2)
        s, _ = ref_aniso_polar(fy, fx, P_ANISO)
        assert ctf.envelope_at((fy, fx)) == pytest.approx(
            float(ref_envelope(s, P_ANISO)), rel=1e-6 if dtype == np.float32 else 1e-13)


@pytest.mark.parametrize("dtype, tol", [(np.float64, TOL64), (np.float32, TOL32)])
def test_anisotropic_arrays(xp, rng, dtype, tol):
    ctf = aniso(P_ANISO, dtype)
    fy_host = rng.uniform(-0.5, 0.5, (5, 1))
    fx_host = rng.uniform(-0.5, 0.5, (1, 7))
    fy_host[0, 0] = fx_host[0, 0] = 0.0
    ref_value = ref_ctf_aniso(fy_host, fx_host, P_ANISO)
    ref_ph = ref_phase_aniso(fy_host, fx_host, P_ANISO)

    # A (y, x) pair of broadcastable arrays.
    pair = (xp.asarray(fy_host), xp.asarray(fx_host))
    value, phase = ctf.value_at(pair), ctf.phase_at(pair)
    assert isinstance(value, xp.ndarray) and value.dtype == dtype and value.shape == (5, 7)
    np.testing.assert_allclose(to_np(value), ref_value, rtol=0, atol=tol * 2)
    np.testing.assert_allclose(to_np(phase), ref_ph, rtol=0, atol=tol)
    envelope = ctf.envelope_at(pair)
    assert envelope.shape == (5, 7)
    s_host, _ = ref_aniso_polar(fy_host, fx_host, P_ANISO)
    np.testing.assert_allclose(to_np(envelope), ref_envelope(s_host, P_ANISO),
                               rtol=1e-6 if dtype == np.float32 else 1e-13)

    # One array whose last axis is (y, x).
    stacked = np.stack(np.broadcast_arrays(fy_host, fx_host), axis=-1)
    value = ctf.value_at(xp.asarray(stacked))
    assert isinstance(value, xp.ndarray) and value.shape == (5, 7)
    np.testing.assert_allclose(to_np(value), ref_value, rtol=0, atol=tol * 2)
    with pytest.raises(ValueError):
        ctf.value_at(xp.zeros((4, 3)))

    # Without a B-factor the envelope is the scale everywhere.
    flat = aniso(dict(P_ANISO, bfactor=0.0), dtype).envelope_at(pair)
    assert flat.shape == (5, 7) and flat.dtype == dtype
    np.testing.assert_array_equal(to_np(flat), np.full((5, 7), dtype(1.2)))


def test_anisotropic_reduces_to_isotropic_without_astigmatism(xp, rng):
    for p in (P_UNDER, P_FULL, P_OVER):
        ctf_iso = iso(p)
        ctf_aniso = nc.CTFAnisotropic.from_isotropic_ctf(ctf_iso)
        assert ctf_aniso.pixel_size == (p["pixel_size"], p["pixel_size"])
        assert ctf_aniso.defocus.astigmatism == 0.0 and ctf_aniso.defocus.angle == 0.0
        fy = rng.uniform(-0.5, 0.5, 200)
        fx = rng.uniform(-0.5, 0.5, 200)
        got = ctf_aniso.value_at((xp.asarray(fy), xp.asarray(fx)))
        expected = ctf_iso.value_at(xp.asarray(np.hypot(fy, fx)))
        np.testing.assert_allclose(to_np(got), to_np(expected), rtol=0, atol=TOL64)
        reference = ref_ctf(np.hypot(fy, fx) / p["pixel_size"], p)
        np.testing.assert_allclose(to_np(got), reference, rtol=0, atol=TOL64)
        # The angle is irrelevant without astigmatism.
        turned = nc.CTFAnisotropic.from_isotropic_ctf(ctf_iso, 0.0, 1.234)
        np.testing.assert_allclose(to_np(turned.value_at((xp.asarray(fy), xp.asarray(fx)))), to_np(got),
                                   rtol=0, atol=TOL64)


@pytest.mark.parametrize("angle", [0.0, 0.6, -1.1, math.pi / 2, 2.5])
def test_anisotropic_principal_axes(angle):
    value, astigmatism = 2.0, 0.3
    base = dict(P_UNDER, defocus=value)
    ctf = nc.CTFAnisotropic.from_isotropic_ctf(iso(base), astigmatism, angle)
    assert ctf.defocus == pytest.approx((value, astigmatism, angle), rel=1e-13)
    along = iso(dict(base, defocus=value + astigmatism))
    across = iso(dict(base, defocus=value - astigmatism))
    between = iso(base)
    for f in (0.05, 0.17, 0.31, 0.5):
        for direction, expected in ((angle, along), (angle + math.pi / 2, across),
                                    (angle + math.pi / 4, between), (angle + math.pi, along),
                                    (angle - math.pi / 4, between)):
            point = (f * math.sin(direction), f * math.cos(direction))  # (y, x)
            assert ctf.value_at(point) == pytest.approx(expected.value_at(f), rel=0, abs=1e-9)
            assert ctf.phase_at(point) == pytest.approx(expected.phase_at(f), rel=0, abs=1e-9)
    assert ctf.defocus_at(angle) == pytest.approx(value + astigmatism, rel=1e-12)
    assert ctf.defocus_at(angle + math.pi / 2) == pytest.approx(value - astigmatism, rel=1e-12)
    assert ctf.defocus_at(angle + math.pi / 4) == pytest.approx(value, rel=1e-12)


def test_anisotropic_axes_at_zero_angle_are_width_then_height():
    """noa: with angle=0, defocus_u (width) = value + astigmatism, defocus_v (height) = value - it."""
    base = dict(P_UNDER, defocus=2.0)
    ctf = nc.CTFAnisotropic.from_isotropic_ctf(iso(base), 0.3, 0.0)
    largest_difference = 0.0
    for f in (0.11, 0.2, 0.31, 0.42, 0.5):
        width = iso(dict(base, defocus=2.3)).value_at(f)
        height = iso(dict(base, defocus=1.7)).value_at(f)
        largest_difference = max(largest_difference, abs(width - height))
        assert ctf.value_at((0.0, f)) == pytest.approx(width, rel=0, abs=1e-9)
        assert ctf.value_at((f, 0.0)) == pytest.approx(height, rel=0, abs=1e-9)
    assert largest_difference > 0.5  # the two axes are distinguishable at these frequencies


def test_control_wrong_angle_sign_and_swapped_axes_are_detected():
    """The anisotropic reference can fail: a mirrored angle or swapped (y, x) is order 1 away."""
    ctf = aniso(P_ANISO)
    fy, fx = np.meshgrid(np.linspace(-0.5, 0.5, 21), np.linspace(-0.5, 0.5, 23), indexing="ij")
    got = ctf.value_at((fy, fx))
    np.testing.assert_allclose(got, ref_ctf_aniso(fy, fx, P_ANISO), rtol=0, atol=TOL64)
    mirrored = dict(P_ANISO, defocus=(2.0, 0.3, -0.6))
    assert np.abs(got - ref_ctf_aniso(fy, fx, mirrored)).max() > 0.5
    assert np.abs(got - ref_ctf_aniso(fx, fy, P_ANISO)).max() > 0.5


def test_anisotropic_getters_setters_and_conversion():
    ctf = aniso(P_ANISO)
    assert ctf.pixel_size == pytest.approx(P_ANISO["pixel_size"], rel=1e-13)
    assert isinstance(ctf.defocus, nc.DefocusAstigmatic)
    assert tuple(ctf.defocus) == pytest.approx(P_ANISO["defocus"], rel=1e-13)
    for name in ("voltage", "amplitude", "cs", "phase_shift", "bfactor", "scale"):
        assert getattr(ctf, name) == pytest.approx(P_ANISO[name], rel=1e-13)

    changed = aniso(P_ANISO)
    assert changed.set_defocus(nc.DefocusAstigmatic(1.0, 0.1, 0.2)) is changed
    changed.pixel_size = (1.5, 1.6)
    assert changed == aniso(dict(P_ANISO, defocus=(1.0, 0.1, 0.2), pixel_size=(1.5, 1.6)))

    # noa: the isotropic CTF of an anisotropic one has the mean pixel size and no astigmatism.
    reduced = nc.CTFIsotropic.from_anisotropic_ctf(ctf)
    assert reduced.pixel_size == pytest.approx(2.0, rel=1e-13)
    assert reduced.defocus == pytest.approx(2.0, rel=1e-13)
    for name in ("voltage", "amplitude", "cs", "phase_shift", "bfactor", "scale"):
        assert getattr(reduced, name) == pytest.approx(P_ANISO[name], rel=1e-12)
    assert nc.CTFIsotropic.from_anisotropic_ctf(aniso(P_ANISO, np.float32)).dtype == np.float32


@pytest.mark.parametrize("defocus", [2.0, -1.4])
def test_isotropic_fftfreq_gives_the_same_phase_on_the_isotropic_ctf(xp, rng, defocus):
    p = dict(P_ANISO, defocus=(defocus, 0.25, 0.6))
    ctf = aniso(p)
    reduced = nc.CTFIsotropic.from_anisotropic_ctf(ctf)
    fy = rng.uniform(-0.5, 0.5, 300)
    fx = rng.uniform(-0.5, 0.5, 300)
    keep = np.hypot(fy, fx) > 0.02
    fy, fx = fy[keep], fx[keep]
    pair = (xp.asarray(fy), xp.asarray(fx))
    corrected = ctf.isotropic_fftfreq(pair)
    assert isinstance(corrected, xp.ndarray) and corrected.shape == fy.shape
    # The corrected magnitude solves a quadratic by a difference of nearly equal terms
    # (|defocus| - sqrt(..): 2e4 A against as little as 1 A at the lowest frequencies kept),
    # which costs up to 5 of the 16 digits: 1e-8 rad on phases of up to 200 rad.
    got = to_np(reduced.phase_at(corrected))
    np.testing.assert_allclose(got, ref_phase_aniso(fy, fx, p), rtol=0, atol=1e-8)
    # Scalars too.
    one = ctf.isotropic_fftfreq((float(fy[0]), float(fx[0])))
    assert type(one) is float
    assert one == pytest.approx(float(to_np(corrected)[0]), rel=1e-9)


# -- spectra: isotropic -----------------------------------------------------------------------------------
LAYOUTS = ["h", "hc", "f", "fc"]
SHAPES = [
    (8,), (9,), (1,), (2,), (64,),
    (6, 8), (5, 7), (6, 7), (5, 8), (1, 8), (8, 1), (1, 1),
    (4, 6, 8), (5, 7, 9), (4, 5, 6), (1, 6, 8), (4, 1, 5), (3, 4, 1),
]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_isotropic_spectrum_is_the_ctf_at_the_frequency_of_each_index(xp, layout, shape):
    rank = len(shape)
    for p in (P_UNDER, P_FULL):
        expected = ref_spectrum(layout, shape, iso_fn(p))
        out = nc.ctf_isotropic(layout, None, shape, iso(p), rank=rank, dtype=np.float64, xp=xp)
        assert isinstance(out, xp.ndarray) and out.dtype == np.float64 and out.shape == expected.shape
        np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL64)
        # float32 is the default output; the CTF is still computed in double precision.
        out = nc.ctf_isotropic(layout, None, shape, iso(p), rank=rank, xp=xp)
        assert out.dtype == np.float32
        np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL64_AS_32)
        # A single-precision CTF computes the frequencies and the CTF in single precision.
        out = nc.ctf_isotropic(layout, None, shape, iso(p, np.float32), rank=rank, xp=xp)
        assert out.dtype == np.float32
        np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL32)


def test_control_wrong_centre_of_a_centred_layout_is_detected(xp):
    """The spectrum check can fail: a centre at (n - 1) // 2 moves an even axis by one sample."""
    shape = (8, 8)

    def wrong(layout):
        out = np.empty(shape)
        for i, j in np.ndindex(*shape):
            f = math.hypot((i - (8 - 1) // 2) / 8, (j - (8 - 1) // 2) / 8)
            out[i, j] = ref_ctf(f / P_UNDER["pixel_size"], P_UNDER)
        return out

    out = to_np(nc.ctf_isotropic("fc", None, shape, iso(P_UNDER), rank=2, dtype=np.float64, xp=xp))
    assert np.abs(out - wrong("fc")).max() > 0.5
    np.testing.assert_allclose(out, ref_spectrum("fc", shape, iso_fn(P_UNDER)), rtol=0, atol=TOL64)
    # The zero frequency is at n // 2, where the CTF is +amplitude.
    assert out[4, 4] == pytest.approx(0.1, rel=0, abs=1e-14)
    out = to_np(nc.ctf_isotropic("f", None, shape, iso(P_UNDER), rank=2, dtype=np.float64, xp=xp))
    assert out[0, 0] == pytest.approx(0.1, rel=0, abs=1e-14)


def test_isotropic_spectrum_batches_and_rank(xp):
    ctf = iso(P_FULL)
    expected = ref_spectrum("hc", (6, 8), iso_fn(P_FULL))
    out = nc.ctf_isotropic("hc", None, (3, 6, 8), ctf, rank=2, dtype=np.float64, xp=xp)
    assert out.shape == (3, 6, 5)
    for b in range(3):
        np.testing.assert_allclose(to_np(out[b]), expected, rtol=0, atol=TOL64)
    out[0, 0, 0] = 7.0  # a real array, not a broadcast view
    assert float(out[1, 0, 0]) != 7.0

    # rank=1 over the same shape: every row is a 1-D spectrum.
    out = nc.ctf_isotropic_1d("h", None, (3, 6, 8), ctf, dtype=np.float64, xp=xp)
    expected_1d = ref_spectrum("h", (8,), iso_fn(P_FULL))
    assert out.shape == (3, 6, 5)
    np.testing.assert_allclose(to_np(out), np.broadcast_to(expected_1d, (3, 6, 5)), rtol=0, atol=TOL64)

    # The named-rank functions.
    out = nc.ctf_isotropic_2d("hc", None, (3, 6, 8), ctf, dtype=np.float64, xp=xp)
    np.testing.assert_allclose(to_np(out), np.broadcast_to(expected, (3, 6, 5)), rtol=0, atol=TOL64)
    out = nc.ctf_isotropic_3d("fc", None, (2, 4, 5, 6), ctf, dtype=np.float64, xp=xp)
    expected_3d = ref_spectrum("fc", (4, 5, 6), iso_fn(P_FULL))
    np.testing.assert_allclose(to_np(out[1]), expected_3d, rtol=0, atol=TOL64)

    # Four or more axes: the rank is read from the B..DHW convention (here D == 1: rank 2).
    out = nc.ctf_isotropic("hc", None, (2, 1, 6, 8), ctf, dtype=np.float64, xp=xp)
    np.testing.assert_allclose(to_np(out[1, 0]), expected, rtol=0, atol=TOL64)
    # One axis: rank 1. Two or three axes: ambiguous, as in noa.
    assert nc.ctf_isotropic("h", None, (8,), ctf, xp=xp).shape == (5,)
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", None, (6, 8), ctf, xp=xp)
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", None, (3, 6, 8), ctf, xp=xp)
    with pytest.raises(ValueError):
        nc.ctf_isotropic_2d("h", None, (8,), ctf, xp=xp)


def test_isotropic_spectrum_output_dtype_and_backend(xp):
    ctf = iso(P_UNDER)
    out = nc.ctf_isotropic("h", None, (8,), ctf)
    assert isinstance(out, np.ndarray) and out.dtype == np.float32  # NumPy, float32 by default
    expected = ref_spectrum("h", (8,), iso_fn(P_UNDER))
    out = nc.ctf_isotropic("h", None, (8,), ctf, dtype=np.complex64, xp=xp)
    assert isinstance(out, xp.ndarray) and out.dtype == np.complex64
    np.testing.assert_allclose(to_np(out).real, expected, rtol=0, atol=TOL64_AS_32)
    np.testing.assert_array_equal(to_np(out).imag, 0.0)
    out = nc.ctf_isotropic("h", None, (8,), ctf, dtype=np.complex128, xp=xp)
    np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL64)
    with pytest.raises(TypeError):
        nc.ctf_isotropic("h", None, (8,), ctf, dtype=np.int32, xp=xp)


@pytest.mark.parametrize("flags, transform", [
    (dict(ctf_abs=True), np.abs),
    (dict(ctf_squared=True), np.square),
    (dict(ctf_abs=True, ctf_squared=True), np.square),  # noa: squared wins
], ids=["abs", "squared", "both"])
def test_isotropic_spectrum_abs_and_squared(xp, flags, transform):
    expected = ref_spectrum("fc", (6, 7), iso_fn(P_FULL))
    assert expected.min() < -0.5  # the transform matters
    out = nc.ctf_isotropic("fc", None, (6, 7), iso(P_FULL), rank=2, dtype=np.float64, xp=xp, **flags)
    np.testing.assert_allclose(to_np(out), transform(expected), rtol=0, atol=TOL64)


# -- spectra: frequency range --------------------------------------------------------------------------------
@pytest.mark.parametrize("endpoint", [True, False])
def test_isotropic_range_port_of_noa_test(xp, endpoint):
    """noa's "signal::ctf_isotropic, range": a sub-range equals the same slice of the full range."""
    p = dict(pixel_size=2.1, defocus=2.67, voltage=300.0, amplitude=0.07, cs=2.7,
             phase_shift=0.0, bfactor=0.0, scale=1.0)
    ctf = iso(p)
    full = nc.ctf_isotropic("h2h", None, (512,), ctf, ctf_squared=True, xp=xp)
    assert full.shape == (257,) and full.dtype == np.float32

    resolution_range = (40.0, 10.0)
    index_cutoff = [round(2.1 / r * 512) for r in resolution_range]
    assert index_cutoff == [27, 108]
    frequency_cutoff = list(index_cutoff)
    if endpoint:
        frequency_cutoff[1] -= 1
    fftfreq = [k / 512 for k in frequency_cutoff]
    new_size = index_cutoff[1] - index_cutoff[0]
    new_logical_size = (new_size - 1) * 2

    out = nc.ctf_isotropic("h2h", None, (new_logical_size,), ctf, ctf_squared=True, xp=xp,
                           fftfreq_range=(fftfreq[0], fftfreq[1], endpoint))
    assert out.shape == (new_size,)
    # noa uses 1e-4. Both sides are the same double-precision values rounded to float32.
    np.testing.assert_allclose(to_np(out), to_np(full)[27:108], rtol=0, atol=1e-6)
    # And against the reference at the frequencies k / 512.
    k = np.arange(27, 108)
    np.testing.assert_allclose(to_np(out), ref_ctf(k / 512 / 2.1, p) ** 2, rtol=0, atol=TOL64_AS_32)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", [(8,), (9,), (6, 8), (5, 7), (4, 5, 6)], ids=str)
@pytest.mark.parametrize("endpoint", [True, False])
def test_isotropic_range_stop_is_reached_at_index_n_over_2(xp, layout, shape, endpoint):
    rank = len(shape)
    fftfreq_range = (0.0, 0.31, endpoint)
    expected = ref_spectrum(layout, shape, iso_fn(P_FULL), fftfreq_range)
    out = nc.ctf_isotropic(layout, None, shape, iso(P_FULL), rank=rank, dtype=np.float64, xp=xp,
                           fftfreq_range=fftfreq_range)
    np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL64)
    if endpoint and layout == "h" and rank == 1:
        # Index n // 2 holds the CTF at the stop frequency.
        at_stop = ref_ctf(0.31 / P_FULL["pixel_size"], P_FULL)
        assert float(out[shape[0] // 2]) == pytest.approx(at_stop, rel=0, abs=TOL64)


def test_isotropic_range_forms_and_rank_1_start(xp):
    ctf = iso(P_FULL)
    expected = ref_spectrum("h", (16,), iso_fn(P_FULL), (0.1, 0.4, True))
    assert expected[0] == pytest.approx(ref_ctf(0.1 / P_FULL["pixel_size"], P_FULL))
    assert expected[8] == pytest.approx(ref_ctf(0.4 / P_FULL["pixel_size"], P_FULL))

    class Range:  # anything with noa's Linspace members
        start, stop, endpoint = 0.1, 0.4, True

    for fftfreq_range in ((0.1, 0.4), (0.1, 0.4, True), [0.1, 0.4], Range()):
        out = nc.ctf_isotropic("h", None, (16,), ctf, dtype=np.float64, xp=xp, fftfreq_range=fftfreq_range)
        np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL64)

    # noa adds the start to index * step for every index of a full layout, negative frequencies
    # included, so the two halves are not mirror images when the start is not 0. Reproduced.
    out = to_np(nc.ctf_isotropic("f", None, (16,), ctf, dtype=np.float64, xp=xp, fftfreq_range=(0.1, 0.4)))
    expected_full = ref_spectrum("f", (16,), iso_fn(P_FULL), (0.1, 0.4, True))
    np.testing.assert_allclose(out, expected_full, rtol=0, atol=TOL64)
    step = (0.4 - 0.1) / 8
    assert out[15] == pytest.approx(ref_ctf((0.1 - step) / P_FULL["pixel_size"], P_FULL), rel=0, abs=TOL64)
    assert abs(out[15] - out[1]) > 1e-3

    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", None, (16,), ctf, xp=xp, fftfreq_range=(0.1,))


def test_isotropic_range_start_must_be_zero_above_rank_1(xp):
    ctf = iso(P_FULL)
    for shape in ((6, 8), (4, 6, 8)):
        with pytest.raises(ValueError):
            nc.ctf_isotropic("h", None, shape, ctf, rank=len(shape), xp=xp, fftfreq_range=(0.05, 0.4))
    # noa's test is allclose(start, 0) with an absolute tolerance of 1e-6.
    nc.ctf_isotropic("h", None, (6, 8), ctf, rank=2, xp=xp, fftfreq_range=(5e-7, 0.4))


# -- spectra: multiplying an input -------------------------------------------------------------------
REMAPS = ["h", "hc", "f", "fc", "h2h", "fc2fc", "h2hc", "hc2h", "f2fc", "fc2f"]


@pytest.mark.parametrize("layout", REMAPS)
@pytest.mark.parametrize("shape, rank", [((3, 9), 1), ((2, 8), 1), ((2, 6, 8), 2), ((2, 5, 7), 2),
                                         ((4, 6, 8), 3), ((2, 5, 6, 7), 3)], ids=str)
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
def test_input_is_remapped_then_multiplied(xp, rng, layout, shape, rank, dtype):
    out_layout = output_layout(layout)
    half = out_layout.startswith("h")
    physical = shape[:-1] + (shape[-1] // 2 + 1,) if half else shape
    x_host = rng.normal(-5, 5, physical)
    if np.issubdtype(dtype, np.complexfloating):
        x_host = x_host + 1j * rng.normal(-5, 5, physical)
    x_host = x_host.astype(dtype)
    x = xp.asarray(x_host)

    ctf = iso(P_FULL)
    out = nc.ctf_isotropic(layout, x, shape, ctf, rank=rank)
    assert isinstance(out, xp.ndarray) and out.dtype == dtype and out.shape == physical
    assert out is not x
    np.testing.assert_array_equal(to_np(x), x_host)  # the input is left alone

    spectrum = ref_spectrum(out_layout, shape[len(shape) - rank:], iso_fn(P_FULL))
    x_double = x_host.astype(np.complex128 if np.iscomplexobj(x_host) else np.float64)
    expected = host_remap(layout, x_double, rank) * spectrum
    # Values reach about 30 in magnitude: 1e-9 in double precision, 2e-5 in single.
    single = dtype in (np.float32, np.complex64)
    np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=2e-5 if single else 1e-9)


def test_input_of_ones_gives_the_ctf_port_of_noa_test(xp):
    """noa's "signal::ctf_isotropic, default range": ones in, the CTF out, for every rank."""
    ctf = iso(P_UNDER)
    for shape, rank in (((3, 16), 1), ((3, 14, 16), 2), ((2, 6, 7, 8), 3)):
        ones = xp.ones(shape, dtype=np.float32)
        out = nc.ctf_isotropic("fc2fc", ones, shape, ctf, rank=rank)
        expected = nc.ctf_isotropic("fc2fc", None, shape, ctf, rank=rank, xp=xp)
        np.testing.assert_allclose(to_np(out), to_np(expected), rtol=0, atol=1e-6)


def test_input_errors_and_empty_input(xp):
    ctf = iso(P_UNDER)
    x = xp.zeros((6, 5), dtype=np.float32)
    assert nc.ctf_isotropic("h", x, (6, 8), ctf, rank=2).shape == (6, 5)
    with pytest.raises(ValueError):
        nc.ctf_isotropic("f", x, (6, 8), ctf, rank=2)  # a full layout needs a (6, 8) input
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h2f", x, (6, 8), ctf, rank=2)  # half to full is not a same-kind remap
    with pytest.raises(ValueError):
        nc.ctf_isotropic("fc2h", xp.zeros((6, 8), dtype=np.float32), (6, 8), ctf, rank=2)
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", x, (6, 8), ctf, rank=2, dtype=np.float64)  # dtype= is for no input
    with pytest.raises(TypeError):
        nc.ctf_isotropic("h", xp.zeros((6, 5), dtype=np.int32), (6, 8), ctf, rank=2)
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", None, (6, 0), ctf, rank=2, xp=xp)
    with pytest.raises(TypeError):
        nc.ctf_isotropic("h", None, (6, 8), aniso(P_ANISO), rank=2, xp=xp)
    with pytest.raises(TypeError):
        nc.ctf_isotropic_2d("h", None, (6, 8), ctf, xp=xp, squared=True)  # not an option
    # An empty input array means "no input" (noa), and the layout is then the output's.
    out = nc.ctf_isotropic("h2hc", xp.zeros((0,), dtype=np.float32), (6, 8), ctf, rank=2)
    assert isinstance(out, xp.ndarray) and out.dtype == np.float32
    expected = ref_spectrum("hc", (6, 8), iso_fn(P_UNDER))
    np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL64_AS_32)


# -- spectra: one CTF per batch ----------------------------------------------------------------------
def batch_params(n):
    return [dict(P_UNDER, defocus=1.0 + 0.05 * i, pixel_size=2.1 + 0.1 * i, scale=1.0 + i,
                 bfactor=0.0 if i % 2 else -20.0, phase_shift=0.1 * i) for i in range(n)]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape_r", [(9,), (6, 8), (4, 5, 6)], ids=str)
def test_isotropic_one_ctf_per_batch(xp, layout, shape_r):
    params = batch_params(3)
    ctfs = [iso(p) for p in params]
    shape = (3,) + shape_r
    out = nc.ctf_isotropic(layout, None, shape, ctfs, dtype=np.float64, xp=xp)
    assert isinstance(out, xp.ndarray) and out.shape[0] == 3
    for b, p in enumerate(params):
        expected = ref_spectrum(layout, shape_r, iso_fn(p))
        np.testing.assert_allclose(to_np(out[b]), expected, rtol=0, atol=TOL64 * 3)
        single = nc.ctf_isotropic(layout, None, shape_r, ctfs[b], rank=len(shape_r), dtype=np.float64, xp=xp)
        np.testing.assert_allclose(to_np(out[b]), to_np(single), rtol=0, atol=1e-12)
    # The rank is what the CTFs leave; a matching rank= is accepted, another is an error.
    same = nc.ctf_isotropic(layout, None, shape, ctfs, rank=len(shape_r), dtype=np.float64, xp=xp)
    np.testing.assert_array_equal(to_np(same), to_np(out))
    with pytest.raises(ValueError):
        nc.ctf_isotropic(layout, None, shape, ctfs, rank=len(shape_r) % 3 + 1, xp=xp)


def test_isotropic_nested_batches_object_arrays_and_input(xp, rng):
    params = batch_params(6)
    nested = [[iso(p) for p in params[:3]], [iso(p) for p in params[3:]]]
    shape = (2, 3, 6, 8)
    out = nc.ctf_isotropic("h", None, shape, nested, dtype=np.float64, xp=xp)
    assert out.shape == (2, 3, 6, 5)
    for b, p in enumerate(params):
        np.testing.assert_allclose(to_np(out[b // 3, b % 3]), ref_spectrum("h", (6, 8), iso_fn(p)),
                                   rtol=0, atol=TOL64 * 6)
    # A NumPy object array of CTFs is the same thing.
    as_array = np.empty((2, 3), dtype=object)
    for b in range(6):
        as_array[b // 3, b % 3] = iso(params[b])
    from_array = nc.ctf_isotropic("h", None, shape, as_array, dtype=np.float64, xp=xp)
    np.testing.assert_array_equal(to_np(from_array), to_np(out))
    # Six 1-D batches by a flat list, with a remapped input and abs.
    flat = [iso(p) for p in params]
    x_host = rng.normal(0, 1, (6, 9)).astype(np.float64)
    got = nc.ctf_isotropic("f2fc", xp.asarray(x_host), (6, 9), flat, ctf_abs=True)
    for b, p in enumerate(params):
        expected = np.fft.fftshift(x_host[b]) * np.abs(ref_spectrum("fc", (9,), iso_fn(p)))
        np.testing.assert_allclose(to_np(got[b]), expected, rtol=0, atol=1e-9)
    # Single-precision CTFs.
    out32 = nc.ctf_isotropic("h", None, (6, 6, 8), [iso(p, np.float32) for p in params], xp=xp)
    assert out32.dtype == np.float32
    for b, p in enumerate(params):
        expected = ref_spectrum("h", (6, 8), iso_fn(p))
        np.testing.assert_allclose(to_np(out32[b]), expected, rtol=0, atol=TOL32 * 6)


def test_batched_ctf_errors(xp):
    ctfs = [iso(p) for p in batch_params(3)]
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", None, (4, 6, 8), ctfs, xp=xp)  # 3 CTFs, 4 batches
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", None, (3,), ctfs, xp=xp)  # no axis left for the spectra
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", None, (3, 2, 4, 6, 8), ctfs, xp=xp)  # four axes left
    with pytest.raises(ValueError):
        nc.ctf_isotropic("h", None, (3, 6, 8), [ctfs[0], ctfs[1], ctfs[2].astype(np.float32)], xp=xp)
    with pytest.raises(TypeError):
        nc.ctf_isotropic("h", None, (3, 6, 8), [ctfs[0], ctfs[1], aniso(P_ANISO)], xp=xp)
    with pytest.raises(TypeError):
        nc.ctf_isotropic("h", None, (3, 6, 8), [], xp=xp)
    with pytest.raises(TypeError):
        nc.ctf_isotropic("h", None, (3, 6, 8), np.zeros(3), xp=xp)


# -- spectra: anisotropic ----------------------------------------------------------------------------
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", [(6, 8), (5, 7), (6, 7), (5, 8), (1, 8), (8, 1)], ids=str)
def test_anisotropic_spectrum_is_the_ctf_at_the_frequency_of_each_index(xp, layout, shape):
    expected = ref_spectrum(layout, shape, aniso_fn(P_ANISO))
    out = nc.ctf_anisotropic(layout, None, shape, aniso(P_ANISO), rank=2, dtype=np.float64, xp=xp)
    assert isinstance(out, xp.ndarray) and out.shape == expected.shape
    np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL64)
    out = nc.ctf_anisotropic_2d(layout, None, (2,) + shape, aniso(P_ANISO), xp=xp)
    assert out.dtype == np.float32
    np.testing.assert_allclose(to_np(out[1]), expected, rtol=0, atol=TOL64_AS_32)
    out = nc.ctf_anisotropic_2d(layout, None, shape, aniso(P_ANISO, np.float32), xp=xp)
    np.testing.assert_allclose(to_np(out), expected, rtol=0, atol=TOL32)
    # With a range.
    fftfreq_range = (0.0, 0.3, False)
    out = nc.ctf_anisotropic(layout, None, shape, aniso(P_ANISO), rank=2, dtype=np.float64, xp=xp,
                             fftfreq_range=fftfreq_range, ctf_squared=True)
    np.testing.assert_allclose(to_np(out), ref_spectrum(layout, shape, aniso_fn(P_ANISO), fftfreq_range) ** 2,
                               rtol=0, atol=TOL64)


def test_control_anisotropic_spectrum_axes_are_height_then_width(xp):
    """The spectrum check can fail: swapping the roles of the two axes is order 1 away."""
    shape = (8, 8)
    out = to_np(nc.ctf_anisotropic("fc", None, shape, aniso(P_ANISO), rank=2, dtype=np.float64, xp=xp))
    swapped = ref_spectrum("fc", shape, lambda f: ref_ctf_aniso(f[1], f[0], P_ANISO))
    assert np.abs(out - swapped).max() > 0.5


def test_anisotropic_spectrum_vs_isotropic_port_of_noa_test(xp):
    """noa's "signal::ctf_anisotropic, default range, vs isotropic"."""
    ctf_iso = iso(P_UNDER)
    ctf_aniso = nc.CTFAnisotropic.from_isotropic_ctf(ctf_iso)
    shape = (3, 14, 16)
    ones = xp.ones(shape, dtype=np.float32)
    out = nc.ctf_anisotropic("fc2fc", ones, shape, ctf_aniso, rank=2)
    expected = nc.ctf_anisotropic("fc2fc", None, shape, ctf_aniso, rank=2, xp=xp)
    np.testing.assert_allclose(to_np(out), to_np(expected), rtol=0, atol=1e-6)
    for layout in LAYOUTS:
        isotropic = nc.ctf_isotropic(layout, None, shape, ctf_iso, rank=2, dtype=np.float64, xp=xp)
        anisotropic = nc.ctf_anisotropic(layout, None, shape, ctf_aniso, rank=2, dtype=np.float64, xp=xp)
        np.testing.assert_allclose(to_np(isotropic), to_np(anisotropic), rtol=0, atol=TOL64)


def test_anisotropic_input_batches_and_errors(xp, rng):
    params = [dict(P_ANISO, defocus=(1.5 + 0.2 * i, 0.1 * i, 0.3 * i), pixel_size=(2.0 + 0.1 * i, 2.2),
                   bfactor=0.0 if i == 1 else -30.0) for i in range(3)]
    ctfs = [aniso(p) for p in params]
    shape = (3, 6, 8)
    out = nc.ctf_anisotropic("f", None, shape, ctfs, dtype=np.float64, xp=xp)
    for b, p in enumerate(params):
        expected = ref_spectrum("f", (6, 8), aniso_fn(p))
        np.testing.assert_allclose(to_np(out[b]), expected, rtol=0, atol=TOL64 * 3)

    x_host = (rng.normal(0, 1, (3, 6, 5)) + 1j * rng.normal(0, 1, (3, 6, 5))).astype(np.complex64)
    got = nc.ctf_anisotropic("h2hc", xp.asarray(x_host), shape, ctfs)
    assert got.dtype == np.complex64
    for b, p in enumerate(params):
        shifted = np.fft.fftshift(x_host[b].astype(np.complex128), axes=0)
        expected = shifted * ref_spectrum("hc", (6, 8), aniso_fn(p))
        np.testing.assert_allclose(to_np(got[b]), expected, rtol=0, atol=2e-5)

    ctf = ctfs[0]
    with pytest.raises(ValueError):
        nc.ctf_anisotropic("h", None, (8,), ctf, xp=xp)  # rank 1
    with pytest.raises(ValueError):
        nc.ctf_anisotropic("h", None, (4, 6, 8), ctf, rank=3, xp=xp)
    with pytest.raises(ValueError):
        nc.ctf_anisotropic("h", None, (3, 4, 6, 8), ctfs, xp=xp)  # the CTFs leave rank 3
    with pytest.raises(TypeError):
        nc.ctf_anisotropic("h", None, (6, 8), iso(P_UNDER), rank=2, xp=xp)


def test_anisotropic_half_and_full_layouts_agree_on_the_shared_half(xp):
    """The half layouts hold the columns of non-negative x frequency of the full ones.

    This is what noa's asset test checks with fc2h/fc2hc remaps for a zero astigmatism angle;
    stated on the columns, it holds for any angle, except at the x Nyquist column of an even
    width (stored as +N/2 in the half layout and -N/2 in the full one, which an astigmatic CTF
    at an oblique angle tells apart).
    """
    ctf = aniso(P_ANISO)
    for shape in ((6, 8), (5, 7), (6, 7)):
        h, w = shape
        full_c = to_np(nc.ctf_anisotropic("fc", None, shape, ctf, rank=2, dtype=np.float64, xp=xp))
        full = to_np(nc.ctf_anisotropic("f", None, shape, ctf, rank=2, dtype=np.float64, xp=xp))
        half_c = to_np(nc.ctf_anisotropic("hc", None, shape, ctf, rank=2, dtype=np.float64, xp=xp))
        half = to_np(nc.ctf_anisotropic("h", None, shape, ctf, rank=2, dtype=np.float64, xp=xp))
        n_shared = (w + 1) // 2  # x frequencies 0 .. (w - 1) // 2 are stored identically
        np.testing.assert_allclose(half[:, :n_shared], full[:, :n_shared], rtol=0, atol=1e-12)
        shared_c = full_c[:, w // 2: w // 2 + n_shared]
        np.testing.assert_allclose(half_c[:, :n_shared], shared_c, rtol=0, atol=1e-12)
        if w % 2 == 0:
            assert np.abs(half[:, w // 2] - full[:, w // 2]).max() > 1e-3
