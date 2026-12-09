# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/RotationalAverage.hpp
# (tests: tests/noa/xform/TestXformPolarSpectrum.cpp).
"""Rotational averages and the 1-D equiphase operations, against references written here.

The references share no code with the library:

- the rotational sums by a loop over every stored element of the spectrum: the element's
  frequency from the definition of the layout, its bin coordinate, and the two linear weights;
- the iso-phase frequencies by root finding (``brentq``) on a CTF phase written here from
  ``chi = pi lambda s^2 (dz - 0.5 Cs lambda^2 s^2)``, ``phase = -(chi + phase_shift + asin(A))``;
- interpolation by loops, with the linear and Catmull-Rom weights written out.

What "exact" means for the linear rasterisation. An element is split between the two nearest
shells, so a radial function sampled on the shell centres is *not* returned exactly: a shell
averages the elements within one shell width on both sides, and their weighted mean frequency
is not the shell centre. What is exact, and tested: a constant spectrum; elements that sit on
a shell centre (deltas on the axes or on a 3-4-5 triangle); and the two identities of linear
weights, ``sum(weights) == number of elements`` and ``sum(k * weights[k]) == sum(radius)``, when
the shells cover every element. For a linear radial function the deviation is bounded by half
a shell width times the slope, which is tested too.

Tolerances. Double precision: 1e-10 relative to the largest value, far above rounding (sums of
a few hundred terms) and far below any error of convention. Single precision: the bin
coordinate is computed in float32 (about 1e-6 of a shell), which moves that much weight between
neighbouring shells: 1e-4 relative to the largest value. Averages are compared only on shells
whose reference weight is above 0.05: a shell that receives nothing but a rounding crumb of
weight (above the machine epsilon) reports the value of that element, in noa too.
"""
import importlib
import math

import numpy as np
import pytest
from conftest import to_np
from scipy.optimize import brentq

from noa_python.signal import ctf as nc
from noa_python.xform.interpolation import Interp

ra = importlib.import_module("noa_python.xform.rotational_average")

TOL64 = 1e-10
TOL32 = 1e-4
LAYOUTS = ("h", "hc", "f", "fc")


def tol_of(dtype):
    return TOL32 if np.dtype(dtype) in (np.dtype(np.float32), np.dtype(np.complex64)) else TOL64


# -- references -------------------------------------------------------------------------------------
def axis_frequency(index, size, centered):
    """Frequency, in samples, at an index of a full axis."""
    if centered:
        return index - size // 2
    return index if index < (size + 1) // 2 else index - size


def ref_bins(out_range, n_shells, default_stop=None):
    """(start, inclusive stop, (lowest, highest) frequency that is looked at)."""
    start, stop, endpoint = out_range
    if default_stop is not None:
        if start < 0:
            start = 0.0
        if stop <= 0:
            stop = default_stop
    if not endpoint:
        stop -= (stop - start) / max(1, n_shells)
    last = n_shells - 1
    step = (stop - start) / max(1, last)
    return start, stop, (start - step, stop + last * step)


def ref_add(sums, weights, value, freq, bins):
    """Split one element between the two nearest shells."""
    start, stop, (lowest, highest) = bins
    n_shells = len(weights)
    if not lowest <= freq <= highest:
        return 0.0
    radius = (freq - start) / (stop - start) * (n_shells - 1)
    low = math.floor(radius)
    t = radius - low
    for shell, w in ((low, 1.0 - t), (low + 1, t)):
        if 0 <= shell <= n_shells - 1:
            sums[shell] += value * w
            weights[shell] += w
    return radius


def ref_rotational(layout, data, shape_r, n_shells, in_range=(0.0, -1.0, True),
                   out_range=(0.0, -1.0, True), power=False, iso=None):
    """Sums and weights (B.., n_shells) by a loop over every stored element."""
    half, centered = layout in ("h", "hc"), layout in ("hc", "fc")
    r = len(shape_r)
    _, in_stop, in_endpoint = in_range
    steps, highest = [], -1.0
    for n in shape_r:
        end = (n // 2) / n if in_stop <= 0 else in_stop
        highest = max(highest, end)
        steps.append(end / max(1, n // 2 + 1 - int(in_endpoint)))
    bins = ref_bins(out_range, n_shells, default_stop=highest)
    batch = data.shape[:data.ndim - r]
    sums = np.zeros(batch + (n_shells,), dtype=np.complex128)
    weights = np.zeros(batch + (n_shells,), dtype=np.float64)
    for b in np.ndindex(*batch):
        for index in np.ndindex(*data.shape[data.ndim - r:]):
            f = []
            for axis, (i, n) in enumerate(zip(index, shape_r)):
                k = i if (half and axis == r - 1) else axis_frequency(i, n, centered)
                f.append(k * steps[axis])
            freq = math.sqrt(sum(x * x for x in f)) if iso is None else iso(b, f)
            value = complex(data[b + index])
            if power:
                value = abs(value) ** 2
            ref_add(sums[b], weights[b], value, freq, bins)
    return sums, weights


def reduce_ref(sums, weights, axes):
    if axes:
        sums = sums.sum(axis=tuple(axes), keepdims=True)
        weights = weights.sum(axis=tuple(axes), keepdims=True)
    return sums, weights


def check(result, ref_sums, ref_weights, average, tol):
    out, weights = (to_np(a) for a in result)
    assert out.shape == ref_sums.shape and weights.shape == ref_weights.shape
    if out.dtype.kind != "c":
        assert np.abs(ref_sums.imag).max() <= 1e-9 * max(1.0, np.abs(ref_sums).max())
        ref_sums = ref_sums.real
    np.testing.assert_allclose(weights, ref_weights, rtol=0, atol=tol * max(1.0, ref_weights.max()))
    if average:
        solid = ref_weights > 0.05
        ref_average = ref_sums[solid] / ref_weights[solid]
        np.testing.assert_allclose(out[solid], ref_average, rtol=0,
                                   atol=tol * max(1.0, np.abs(ref_average).max()))
        assert np.all(np.isfinite(out))
        assert np.all(out[weights == 0] == 0)  # empty shells are 0, not NaN
    else:
        np.testing.assert_allclose(out, ref_sums, rtol=0, atol=tol * max(1.0, np.abs(ref_sums).max()))


def spectra(rng, batch, shape_r, dtype=np.complex128):
    """The four layouts of the transform of real noise, built with NumPy only."""
    r = len(shape_r)
    axes = tuple(range(-r, 0))
    full = np.fft.fftn(rng.standard_normal(tuple(batch) + tuple(shape_r)), axes=axes)
    half = full[..., : shape_r[-1] // 2 + 1]
    out = {
        "f": full,
        "fc": np.fft.fftshift(full, axes=axes),
        "h": half,
        "hc": np.fft.fftshift(half, axes=axes[:-1]),
    }
    return {k: np.ascontiguousarray(v).astype(dtype) for k, v in out.items()}


# CTF phase, from the textbook form. CODATA 2018.
H = 6.62607015e-34
C = 299792458.0
M0 = 9.1093837015e-31
E = 1.602176634e-19


def ref_wavelength(kv):
    """Angstroms."""
    ev = E * kv * 1e3
    return H * C / math.sqrt(ev * (2 * M0 * C * C + ev)) * 1e10


def ref_phase(s2, defocus_um, p):
    """Phase at a squared spatial frequency (1/A^2), for a defocus in micrometres."""
    lam = ref_wavelength(p["voltage"])
    chi = math.pi * lam * s2 * (defocus_um * 1e4 - 0.5 * p["cs"] * 1e7 * lam * lam * s2)
    return -(chi + p["phase_shift"] + math.asin(p["amplitude"]))


def ref_phase_iso(f, p):
    s = f / p["pixel_size"]
    return ref_phase(s * s, p["defocus"], p)


def ref_fftfreq_at(phase, p, upper=2.0):
    """Frequency (cycles/pixel) in [0, upper] where an underfocused CTF reaches ``phase``."""
    at_zero = ref_phase_iso(0.0, p) - phase
    if abs(at_zero) < 1e-13:
        return 0.0
    if at_zero < 0 or ref_phase_iso(upper, p) - phase > 0:
        return None
    return brentq(lambda f: ref_phase_iso(f, p) - phase, 0.0, upper, xtol=1e-15, rtol=1e-15)


def ref_isotropic_fftfreq(fy, fx, p):
    """Where the astigmatism-free CTF at the mean pixel size has the phase of the anisotropic one."""
    value, astigmatism, angle = p["defocus"]
    sy, sx = fy / p["pixel_size"][0], fx / p["pixel_size"][1]
    phi = math.atan2(sy, sx)
    target = ref_phase(sy * sy + sx * sx, value + astigmatism * math.cos(2 * (phi - angle)), p)
    iso = dict(p, pixel_size=0.5 * (p["pixel_size"][0] + p["pixel_size"][1]), defocus=value)
    return ref_fftfreq_at(target, iso, upper=3.0)


ISO = dict(pixel_size=3.0, defocus=2.0, voltage=300.0, amplitude=0.7, cs=2.7,
           phase_shift=1.570796327, bfactor=0.0, scale=1.0)  # noa's own test CTF
ANISO = dict(pixel_size=(2.1, 1.9), defocus=(2.0, 0.4, 0.6), voltage=300.0, amplitude=0.07,
             cs=2.7, phase_shift=0.2, bfactor=0.0, scale=1.0)


# -- rotational_average: against the loop ---------------------------------------------------------------
@pytest.mark.parametrize("shape_r", [(8, 8), (9, 9), (8, 9), (9, 8), (7, 10), (6, 7, 8), (5, 6, 5)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_layouts_against_the_loop(xp, rng, shape_r, dtype):
    data = spectra(rng, (), shape_r, dtype)
    n_shells = min(shape_r) // 2 + 1
    results = {}
    for layout in LAYOUTS:
        ref = ref_rotational(layout, data[layout], shape_r, n_shells)
        got = ra.rotational_average(layout, xp.asarray(data[layout]), shape_r, rank=len(shape_r))
        assert got[0].dtype == dtype and got[1].dtype == np.zeros(1, dtype).real.dtype
        assert type(got[0]) is type(xp.zeros(1)) and got[0].shape == (n_shells,)
        check(got, *ref, True, tol_of(dtype))
        got_sum = ra.rotational_average(f"{layout}2h", xp.asarray(data[layout]), shape_r,
                                        rank=len(shape_r), average=False)
        check(got_sum, *ref, False, tol_of(dtype))
        results[layout] = [to_np(a) for a in got_sum]

    # The centring changes the order of the elements, not the elements.
    tol = tol_of(dtype) * np.abs(results["f"][0]).max()
    for a, b in (("h", "hc"), ("f", "fc")):
        np.testing.assert_allclose(results[a][0], results[b][0], rtol=0, atol=tol)
        np.testing.assert_allclose(results[a][1], results[b][1], rtol=0, atol=tol)


@pytest.mark.parametrize("shape_r", [(8, 8), (9, 8), (8, 9), (6, 7, 8), (6, 7, 7)])
def test_half_and_full_layouts_differ_by_the_redundant_elements(xp, rng, shape_r):
    """Every stored element is binned once: the full layouts hold the mates of the half ones.

    The power spectrum of the full layout sums to that of the half layout with the elements of
    0 < x < Nyquist counted twice (their Hermitian mates are stored in the full layout only);
    the x = 0 column, and the Nyquist column of an even width, hold their own mates.
    """
    r = len(shape_r)
    data = spectra(rng, (2,), shape_r)
    shape = (2,) + shape_r
    width = shape_r[-1]
    multiplicity = np.full(width // 2 + 1, 2.0)
    multiplicity[0] = 1.0
    if width % 2 == 0:
        multiplicity[-1] = 1.0

    kw = dict(rank=r, average=False, dtype=np.float64)
    full, full_w = ra.rotational_average("f", xp.asarray(data["f"]), shape, **kw)
    half, half_w = ra.rotational_average("h", xp.asarray(data["h"]), shape, **kw)
    doubled, _ = ra.rotational_average(
        "h", xp.asarray(np.abs(data["h"]) ** 2 * multiplicity), shape, rank=r, average=False)
    full, full_w, half, half_w, doubled = (to_np(a) for a in (full, full_w, half, half_w, doubled))
    scale = full.max()
    np.testing.assert_allclose(doubled, full, rtol=0, atol=TOL64 * scale)

    # Controls: neither the sums nor the averages of the two layouts are the same thing, and a
    # uniform doubling of the half spectrum is not the full spectrum.
    assert np.abs(full - 2 * half).max() > 1e-3 * scale
    assert np.abs(full - half).max() > 1e-3 * scale
    average_f = full / full_w
    average_h = half / half_w
    assert np.abs(average_f - average_h).max() > 1e-3 * np.abs(average_f).max()

    # A complex average of the full layout of Hermitian data is real: mates are conjugates.
    out, _ = ra.rotational_average("f", xp.asarray(data["f"]), shape, rank=r)
    out = to_np(out)
    assert np.abs(out.imag).max() <= 1e-9 * np.abs(out.real).max()


def test_control_the_wrong_centre_is_a_different_answer(xp, rng):
    shape = (8, 9)
    data = spectra(rng, (), shape)
    right, _ = ra.rotational_average_2d("hc", xp.asarray(data["hc"]), shape, dtype=np.float64)
    wrong, _ = ra.rotational_average_2d("h", xp.asarray(data["hc"]), shape, dtype=np.float64)
    right, wrong = to_np(right), to_np(wrong)
    assert np.abs(right - wrong).max() > 1e-2 * right.max()
    right, _ = ra.rotational_average_2d("fc", xp.asarray(data["fc"]), shape, dtype=np.float64)
    wrong, _ = ra.rotational_average_2d("f", xp.asarray(data["fc"]), shape, dtype=np.float64)
    right, wrong = to_np(right), to_np(wrong)
    assert np.abs(right - wrong).max() > 1e-2 * right.max()


@pytest.mark.parametrize("in_dtype,out_dtype", [
    (np.float32, None), (np.float64, None), (np.complex64, np.float32),
    (np.complex128, np.float64), (np.complex64, np.float64), (np.float32, np.float64),
    (np.complex128, np.complex64),
])
def test_dtypes_and_power_spectrum(xp, rng, in_dtype, out_dtype):
    shape = (7, 8)
    data = spectra(rng, (), shape)["hc"]
    data = (data.real if np.dtype(in_dtype).kind == "f" else data).astype(in_dtype)
    expected_dtype = np.dtype(in_dtype if out_dtype is None else out_dtype)
    power = np.dtype(in_dtype).kind == "c" and expected_dtype.kind == "f"
    ref = ref_rotational("hc", data, shape, 4, power=power)
    for average in (True, False):
        got = ra.rotational_average("hc", xp.asarray(data), shape, rank=2, average=average,
                                    dtype=out_dtype)
        assert got[0].dtype == expected_dtype
        assert got[1].dtype == np.zeros(1, expected_dtype).real.dtype
        check(got, *ref, average, max(tol_of(in_dtype), tol_of(expected_dtype)))


RANGES = [
    dict(output_fftfreq=(0.1, 0.4, True)),
    dict(output_fftfreq=(0.1, 0.4, False)),
    dict(output_fftfreq=(-1.0, 0.3, True)),
    dict(output_fftfreq=(0.2, -1.0, True)),
    dict(output_fftfreq=(0.0, 0.75, True), n_shells=20),
    dict(output_fftfreq=(0.1, 0.33, True), n_shells=1),
    dict(n_shells=1),
    dict(n_shells=3),
    dict(input_fftfreq=(0.0, 0.4, True)),
    dict(input_fftfreq=(0.0, 0.4, False)),
    dict(input_fftfreq=(0.0, -1.0, False)),
    dict(input_fftfreq=(0.0, 0.3, False), output_fftfreq=(0.05, 0.25, False), n_shells=7),
]


@pytest.mark.parametrize("options", RANGES)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_frequency_ranges(xp, rng, options, dtype):
    for shape in ((8, 9), (9, 8), (4, 5, 6)):
        r = len(shape)
        n_shells = options.get("n_shells", min(shape) // 2 + 1)
        for layout in ("hc", "f"):
            data = spectra(rng, (), shape, dtype)[layout]
            ref = ref_rotational(
                layout, data, shape, n_shells,
                in_range=options.get("input_fftfreq", (0.0, -1.0, True)),
                out_range=options.get("output_fftfreq", (0.0, -1.0, True)))
            for average in (True, False):
                got = ra.rotational_average(layout, xp.asarray(data), shape, rank=r,
                                            average=average, **options)
                check(got, *ref, average, tol_of(dtype))


def test_ranges_accept_objects_and_pairs(xp, rng):
    from noa_python.signal.filter_spectrum import Linspace

    shape = (8, 8)
    data = xp.asarray(spectra(rng, (), shape)["h"])
    a = ra.rotational_average_2d("h", data, shape, output_fftfreq=(0.1, 0.4, True))
    b = ra.rotational_average_2d("h", data, shape, output_fftfreq=(0.1, 0.4))
    c = ra.rotational_average_2d("h", data, shape, output_fftfreq=Linspace(0.1, 0.4, True))
    for other in (b, c):
        # Not bit for bit: on the GPU the order of the additions changes from call to call.
        np.testing.assert_allclose(to_np(other[0]), to_np(a[0]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(to_np(other[1]), to_np(a[1]), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("axes", [(), (0,), (1,), (0, 1), (-1,)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_batches_and_reduction(xp, rng, axes, dtype):
    batch, shape_r = (2, 3), (6, 7)
    shape = batch + shape_r
    data = spectra(rng, batch, shape_r, dtype)["h"]
    ref = ref_rotational("h", data, shape_r, 4)
    ref = reduce_ref(*ref, [a % 2 for a in axes])
    for average in (True, False):
        got = ra.rotational_average("h", xp.asarray(data), shape, rank=2, average=average,
                                    reduce_batch_axes=axes)
        check(got, *ref, average, tol_of(dtype))


def test_rank_is_read_from_four_axes_and_3d_batches(xp, rng):
    batch, shape_r = (2,), (4, 5, 6)
    shape = batch + shape_r
    data = spectra(rng, batch, shape_r)["fc"]
    ref = ref_rotational("fc", data, shape_r, 3)
    check(ra.rotational_average("fc", xp.asarray(data), shape), *ref, True, TOL64)
    check(ra.rotational_average_3d("fc", xp.asarray(data), shape), *ref, True, TOL64)
    check(ra.rotational_average_3d("fc", xp.asarray(data), shape, reduce_batch_axes=0),
          *reduce_ref(*ref, [0]), True, TOL64)


def test_size_one_axis(xp, rng):
    shape = (1, 8)
    for layout in LAYOUTS:
        data = spectra(rng, (), shape)[layout]
        # The default is one shell, min(shape) // 2 + 1: everything up to the highest frequency.
        got = ra.rotational_average_2d(layout, xp.asarray(data), shape)
        assert got[0].shape == (1,)
        np.testing.assert_allclose(to_np(got[0])[0], data.mean(), rtol=0, atol=1e-12)
        assert to_np(got[1])[0] == pytest.approx(data.size)
        ref = ref_rotational(layout, data, shape, 5)
        check(ra.rotational_average_2d(layout, xp.asarray(data), shape, n_shells=5), *ref, True, TOL64)


# -- rotational_average: known answers --------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_deltas_land_where_the_definition_says(xp, dtype):
    """16 x 16, 9 shells over [0, 0.5]: shell k is the frequency k / 16, i.e. k samples."""
    n, tol = 16, 1e-5 if dtype is np.float32 else 1e-12
    sqrt2 = math.sqrt(2.0)
    cases = [
        ((0, 0), {0: 1.0}),
        ((3, 4), {5: 1.0}),                      # 3-4-5: on a shell centre
        ((-4, 3), {5: 1.0}),
        ((0, 7), {7: 1.0}),
        ((-8, 0), {8: 1.0}),                     # Nyquist, the last shell
        ((1, 1), {1: 2 - sqrt2, 2: sqrt2 - 1}),  # split linearly between shells 1 and 2
        ((-8, -1), {8: 9 - math.sqrt(65.0)}),    # beyond the last shell: its lower half is kept
        ((-8, -8), {}),                          # more than one shell beyond: dropped
    ]
    for (ky, kx), expected in cases:
        image = np.zeros((n, n), dtype=dtype)
        image[ky + n // 2, kx + n // 2] = 3.0
        ref = np.zeros(n // 2 + 1)
        for shell, weight in expected.items():
            ref[shell] = weight
        layouts = {"fc": image, "f": np.fft.ifftshift(image)}
        if kx >= 0:
            half = image[:, n // 2:]
            half = np.concatenate([half, np.zeros((n, 1), dtype=dtype)], axis=1)
            layouts["hc"] = half
            layouts["h"] = np.fft.ifftshift(half, axes=0)
        for layout, data in layouts.items():
            out, weights = ra.rotational_average_2d(layout, xp.asarray(data), (n, n), average=False)
            assert out.dtype == dtype
            np.testing.assert_allclose(to_np(out), 3.0 * ref, rtol=0, atol=3 * tol, err_msg=layout)
        if not expected:  # nothing binned: the average of an empty shell is 0
            out, _ = ra.rotational_average_2d("fc", xp.asarray(image), (n, n))
            assert np.all(to_np(out) == 0)


@pytest.mark.parametrize("shape_r", [(16, 16), (15, 17), (8, 9, 10)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_is_returned_exactly_and_weights_count_the_elements(xp, shape_r, dtype):
    r = len(shape_r)
    tol = 1e-5 if dtype is np.float32 else 1e-12
    for layout in LAYOUTS:
        physical = shape_r if layout in ("f", "fc") else shape_r[:-1] + (shape_r[-1] // 2 + 1,)
        data = xp.full(physical, 2.5, dtype=dtype)
        out, weights = ra.rotational_average(layout, data, shape_r, rank=r)
        out, weights = to_np(out), to_np(weights)
        assert np.all(weights > 0.5)
        np.testing.assert_allclose(out, 2.5, rtol=0, atol=2.5 * tol)

        # Shells that cover every element: each element gives a total weight of exactly 1, and
        # the linear weights reproduce its bin coordinate.
        n_shells, stop = 40, 0.95
        out, weights = ra.rotational_average(layout, data, shape_r, rank=r, n_shells=n_shells,
                                             output_fftfreq=(0.0, stop), average=False)
        out, weights = to_np(out).astype(np.float64), to_np(weights).astype(np.float64)
        n_elements = int(np.prod(physical))
        assert weights.sum() == pytest.approx(n_elements, abs=n_elements * tol)
        assert out.sum() == pytest.approx(2.5 * n_elements, abs=2.5 * n_elements * tol)
        radius_sum = 0.0
        for index in np.ndindex(*physical):
            f2 = 0.0
            for axis, (i, n) in enumerate(zip(index, shape_r)):
                half_axis = layout in ("h", "hc") and axis == r - 1
                k = i if half_axis else axis_frequency(i, n, layout in ("hc", "fc"))
                f2 += (k / n) ** 2
            radius_sum += math.sqrt(f2) / stop * (n_shells - 1)
        first_moment = (np.arange(n_shells) * weights).sum()
        assert first_moment == pytest.approx(radius_sum, abs=radius_sum * 10 * tol)


@pytest.mark.parametrize("n", [32, 33])
def test_linear_radial_function_within_half_a_shell(xp, n):
    """Not exact with linear weights (see the module docstring): bounded by slope * step / 2."""
    slope = 3.0
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.fftfreq(n)[None, :]
    data = 1.0 + slope * np.sqrt(ky * ky + kx * kx)
    out, _ = ra.rotational_average_2d("f", xp.asarray(data), (n, n))
    out = to_np(out)
    n_shells = n // 2 + 1
    centres = np.linspace(0.0, (n // 2) / n, n_shells)
    step = centres[1] - centres[0]
    deviation = np.abs(out - (1.0 + slope * centres))
    assert deviation[0] <= 1e-12  # only the zero frequency reaches shell 0 with a weight
    assert deviation.max() <= 0.5 * slope * step
    # Control: the bound is not loose by orders of magnitude, so a shift of one shell fails it.
    shifted = np.abs(out[1:] - (1.0 + slope * centres[:-1]))
    assert shifted.max() > 0.5 * slope * step


def test_noa_range_within_the_full_range(xp):
    """noa's own test: a range that starts and stops on shells of the full range gives those shells.

    The first and last shells differ, because the full range also collects, by the linear
    weights, the elements just outside of the range. noa compares with a tolerance of 1e-3.
    """
    for size, (start, stop), n_range, first in ((64, (0.125, 0.3125), 13, 8), (65, (0.2, 0.4), 14, 13)):
        centre = size // 2
        y = np.arange(size)[:, None] - centre
        x = np.arange(size)[None, :] - centre
        distance = np.sqrt(y * y + x * x)
        # A smooth radial bump (noa draws a sphere of radius 0 with a soft edge of size // 2).
        image = np.where(distance < centre, 0.5 * (1 + np.cos(np.pi * distance / centre)), 0.0)
        image = np.broadcast_to(image.astype(np.float32), (3, size, size))
        half = np.ascontiguousarray(image[..., centre:])
        if size % 2 == 0:  # the half spectrum of an even size has one more column: Nyquist
            half = np.concatenate([half, image[..., :1]], axis=-1)
        shape = (3, size, size)
        full_out, full_w = ra.rotational_average("hc2h", xp.asarray(half), shape, rank=2)
        part_out, part_w = ra.rotational_average("hc2h", xp.asarray(half), shape, rank=2,
                                                 n_shells=n_range, output_fftfreq=(start, stop))
        assert full_out.shape == (3, size // 2 + 1) and part_out.shape == (3, n_range)
        crop = slice(first + 1, first + n_range - 1)
        np.testing.assert_allclose(to_np(part_out)[:, 1:-1], to_np(full_out)[:, crop], rtol=0, atol=1e-3)
        np.testing.assert_allclose(to_np(part_w)[:, 1:-1], to_np(full_w)[:, crop], rtol=0, atol=1e-3)
        # Control: one shell off is not the same.
        off = slice(first + 2, first + n_range)
        assert np.abs(to_np(part_out)[:, 1:-1] - to_np(full_out)[:, off]).max() > 1e-3


def test_errors(xp, rng):
    shape = (8, 8)
    data = spectra(rng, (), shape)
    h = xp.asarray(data["h"])
    for layout in ("h2hc", "f2f", "fc2fc", "h2f", "nope"):
        with pytest.raises(ValueError):
            ra.rotational_average(layout, h, shape, rank=2)
    with pytest.raises(ValueError):  # the shape of the other layout
        ra.rotational_average("f", h, shape, rank=2)
    with pytest.raises(ValueError):  # ambiguous rank
        ra.rotational_average("h", h, shape)
    with pytest.raises(ValueError):  # rank 1
        ra.rotational_average("h", h, shape, rank=1)
    with pytest.raises(ValueError):
        ra.rotational_average("h", h, shape, rank=2, input_fftfreq=(0.1, 0.5))
    with pytest.raises(ValueError):
        ra.rotational_average("h", h, shape, rank=2, n_shells=0)
    with pytest.raises(ValueError):
        ra.rotational_average("h", h, shape, rank=2, reduce_batch_axes=(0,))
    with pytest.raises(TypeError):  # real in, complex out
        ra.rotational_average("h", h.real.copy(), shape, rank=2, dtype=np.complex128)
    with pytest.raises(TypeError):
        ra.rotational_average("h", h.real.astype(np.int32), shape, rank=2)


# -- equiphase_average --------------------------------------------------------------------------------
def aniso_ctf(p, **changes):
    return nc.CTFAnisotropic(**{**p, **changes})


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_equiphase_average_against_the_loop(xp, rng, layout, dtype):
    """Per-batch CTFs; every element binned at the root-found iso-phase frequency."""
    batch, shape_r = (3,), (8, 9)
    shape = batch + shape_r
    params = [
        ANISO,
        dict(ANISO, defocus=(1.5, 0.3, -1.1), pixel_size=(2.0, 2.0)),
        dict(ANISO, defocus=(2.4, 0.0, 0.0), pixel_size=(1.8, 2.2), phase_shift=0.0),
    ]
    ctfs = [aniso_ctf(p) for p in params]
    data = spectra(rng, batch, shape_r, dtype)[layout]
    n_shells = 6

    def iso(b, f):
        return ref_isotropic_fftfreq(f[0], f[1], params[b[0]])

    ref = ref_rotational(layout, data, shape_r, n_shells, iso=iso)
    for average in (True, False):
        got = ra.equiphase_average(layout, xp.asarray(data), shape, ctfs, n_shells=n_shells,
                                   average=average)
        assert got[0].dtype == dtype and got[0].shape == batch + (n_shells,)
        check(got, *ref, average, tol_of(dtype))
    got = ra.equiphase_average_2d(layout, xp.asarray(data), shape, ctfs, n_shells=n_shells,
                                  reduce_batch_axes=(0,), output_fftfreq=(0.05, 0.45), dtype=None)
    ref = ref_rotational(layout, data, shape_r, n_shells, iso=iso, out_range=(0.05, 0.45, True))
    check(got, *reduce_ref(*ref, [0]), True, tol_of(dtype))

    # A single CTF is used for every batch.
    ref = ref_rotational(layout, data, shape_r, n_shells,
                         iso=lambda b, f: ref_isotropic_fftfreq(f[0], f[1], params[0]))
    got = ra.equiphase_average(layout, xp.asarray(data), shape, ctfs[0], n_shells=n_shells)
    check(got, *ref, True, tol_of(dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_equiphase_average_without_astigmatism_is_the_rotational_average(xp, rng, dtype):
    shape = (2, 16, 17)
    data = xp.asarray(rng.standard_normal((2, 16, 9)).astype(dtype))
    ctf = nc.CTFAnisotropic.from_isotropic_ctf(nc.CTFIsotropic(**ISO))
    expected = ra.rotational_average("h", data, shape, rank=2, average=False)
    got = ra.equiphase_average("h", data, shape, ctf, average=False)
    scale = float(np.abs(to_np(expected[0])).max())
    # The iso-phase frequency of an isotropic CTF is the frequency, up to the rounding of
    # sqrt(d^2 + ..) - d (about 1e-11 of a shell in double precision, 1e-6 in single).
    tol = 1e-4 if dtype is np.float32 else 1e-8
    np.testing.assert_allclose(to_np(got[0]), to_np(expected[0]), rtol=0, atol=tol * scale)
    np.testing.assert_allclose(to_np(got[1]), to_np(expected[1]), rtol=0, atol=tol * 20)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_function_of_the_iso_frequency_averages_back(xp, dtype):
    """A spectrum g(isotropic_fftfreq) gives back g on the shell centres; without the CTF it does not.

    g oscillates 4 times per cycle/pixel, 0.2 rad per shell here. A shell averages g over one
    shell width on both sides (0.3 % of attenuation), around a weighted mean frequency that is
    within about a tenth of a shell of its centre (0.02): 5e-2.
    """
    n = 128
    ctf = aniso_ctf(ANISO, pixel_size=(2.0, 2.0), defocus=(2.0, 0.8, 0.6))

    def g(f):
        return np.cos(2 * np.pi * 4 * f)

    for layout in ("h", "fc"):
        ky = np.fft.fftfreq(n)
        kx = np.fft.rfftfreq(n) if layout == "h" else np.fft.fftshift(np.fft.fftfreq(n))
        if layout == "fc":
            ky = np.fft.fftshift(ky)
        iso = ctf.isotropic_fftfreq((ky[:, None], kx[None, :]))
        data = xp.asarray(g(iso).astype(dtype))
        out, weights = ra.equiphase_average(layout, data, (n, n), ctf)
        plain, _ = ra.rotational_average(layout, data, (n, n), rank=2)
        out, plain = to_np(out), to_np(plain)
        centres = np.linspace(0.0, 0.5, n // 2 + 1)
        inner = slice(5, 46)  # shells that are sampled in every direction
        assert np.abs(out[inner] - g(centres[inner])).max() < 5e-2
        # Control: ignoring the astigmatism (40 % of the defocus) smears the oscillation.
        assert np.abs(plain[inner] - g(centres[inner])).max() > 0.2


def test_noa_equiphase_average_vs_rotational_average(xp):
    """noa's own test: simulated CTFs with six astigmatisms all average to the same 1-D CTF."""
    shape = (1024, 1024)
    n_shells = 513
    ctf_iso = nc.CTFIsotropic(**ISO)
    simulated = nc.ctf_isotropic_2d("h", None, shape, ctf_iso, dtype=np.float32, xp=xp)
    result, _ = ra.rotational_average("h2h", simulated, shape, rank=2)
    expected, _ = ra.equiphase_average("h2h", simulated, shape,
                                       nc.CTFAnisotropic.from_isotropic_ctf(ctf_iso))
    assert result.shape == (n_shells,)
    np.testing.assert_allclose(to_np(result), to_np(expected), rtol=0, atol=1e-4)

    astigmatisms = [(0.0, 0.0), (0.1, 0.0), (0.2, 0.43), (0.3, 2.97), (0.4, 0.52), (0.5, 1.24)]
    ctfs = [nc.CTFAnisotropic.from_isotropic_ctf(ctf_iso, a, angle) for a, angle in astigmatisms]
    batched = (len(ctfs),) + shape
    simulated = nc.ctf_anisotropic_2d("h", None, batched, ctfs, dtype=np.float32, xp=xp)
    averages, _ = ra.equiphase_average("h2h", simulated, batched, ctfs)
    averages = to_np(averages)
    assert averages.shape == (len(ctfs), n_shells)
    for i in range(1, len(ctfs)):
        np.testing.assert_allclose(averages[i], averages[0], rtol=0, atol=1e-3)

    # Control: the plain rotational average of the astigmatic CTFs is not that 1-D CTF.
    plain, _ = ra.rotational_average("h2h", simulated, batched, rank=2)
    assert np.abs(to_np(plain)[3] - averages[0]).max() > 0.1


def test_equiphase_average_errors_and_cs_zero(xp, rng):
    shape = (2, 8, 8)
    data = xp.asarray(rng.standard_normal((2, 8, 5)))
    ctf = aniso_ctf(ANISO)
    with pytest.raises(TypeError):
        ra.equiphase_average("h", data, shape, nc.CTFIsotropic(**ISO))
    with pytest.raises(TypeError):
        ra.equiphase_average("h", data, shape, None)
    with pytest.raises(ValueError):  # one CTF per batch: (2,), not (3,)
        ra.equiphase_average("h", data, shape, [ctf, ctf, ctf])
    # Without spherical aberration the iso-phase frequency is not finite: nothing is binned.
    out, weights = ra.equiphase_average("h", data, shape, aniso_ctf(ANISO, cs=0.0))
    assert np.all(to_np(out) == 0) and np.all(to_np(weights) == 0)


# -- 1-D equiphase operations -------------------------------------------------------------------------
INPUTS_1D = [
    dict(pixel_size=1.80, defocus=2.15, voltage=300.0, amplitude=0.1, cs=2.7, phase_shift=0.50,
         bfactor=0.0, scale=1.0),
    dict(pixel_size=2.40, defocus=2.90, voltage=300.0, amplitude=0.1, cs=2.7, phase_shift=0.75,
         bfactor=0.0, scale=0.5),
    dict(pixel_size=2.00, defocus=2.40, voltage=300.0, amplitude=0.1, cs=2.7, phase_shift=0.55,
         bfactor=0.0, scale=2.0),
]
TARGET_1D = dict(pixel_size=2.1, defocus=2.45, voltage=300.0, amplitude=0.1, cs=2.7,
                 phase_shift=0.5, bfactor=0.0, scale=1.0)


def test_fftfreq_at_on_arrays_is_the_method_of_the_class():
    for p in INPUTS_1D + [TARGET_1D, dict(TARGET_1D, defocus=-1.0), dict(TARGET_1D, defocus=0.05)]:
        ctf = nc.CTFIsotropic(**p)
        phases = np.concatenate([np.linspace(-40.0, 1.0, 83), ctf.phase_at(np.linspace(0, 0.5, 9))])
        fftfreq, has_value = ra._ctf_fftfreq_at(ctf, phases)
        for phase, f, ok in zip(phases, fftfreq, has_value):
            expected = ctf.fftfreq_at(float(phase))
            assert (expected is not None) == bool(ok)
            if ok:
                assert f == pytest.approx(expected, rel=1e-14, abs=1e-300)


def ref_rescale_and_average(data, in_range, in_params, out_range, out_param, n_shells, power=False):
    """Loop over every input element: its phase, where the target CTF has it, linear binning."""
    n_input = data.shape[-1]
    in_start, in_stop, in_endpoint = in_range
    in_step = (in_stop - in_start) / max(1, n_input - int(in_endpoint))
    bins = ref_bins(out_range, n_shells)
    batch = data.shape[:-1]
    sums = np.zeros(batch + (n_shells,), dtype=np.complex128)
    weights = np.zeros(batch + (n_shells,), dtype=np.float64)
    for b in np.ndindex(*batch):
        p = in_params[b[0]]
        for i in range(n_input):
            phase = ref_phase_iso(in_start + i * in_step, p)
            f = ref_fftfreq_at(phase, out_param)
            assert f is not None  # the test CTFs are chosen so that the target reaches every phase
            value = complex(data[b + (i,)])
            if power:
                value = abs(value) ** 2
            ref_add(sums[b], weights[b], value * p["scale"], f, bins)
    return sums, weights


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("out_range", [(0.05, 0.4, True), (0.05, 0.4, False)])
def test_equiphase_rescale_and_average_against_the_loop(xp, rng, dtype, out_range):
    n_input, n_shells = 65, 48
    data = rng.standard_normal((3, n_input)) + 1j * rng.standard_normal((3, n_input))
    data = (data if np.dtype(dtype).kind == "c" else data.real).astype(dtype)
    in_range = (0.0, 0.5, True)
    ctfs = [nc.CTFIsotropic(**p) for p in INPUTS_1D]
    target = nc.CTFIsotropic(**TARGET_1D)
    ref = ref_rescale_and_average(data, in_range, INPUTS_1D, out_range, TARGET_1D, n_shells)
    # 1e-6: at the zero frequency the quadratic of fftfreq_at is solved to about 1e-9 only.
    tol = max(tol_of(dtype), 1e-6)

    for axes in ((), (0,)):
        for average in (True, False):
            got = ra.equiphase_rescale_and_average_1d(
                xp.asarray(data), in_range, ctfs, out_range, target, n_shells=n_shells,
                average=average, reduce_batch_axes=axes)
            assert got[0].dtype == dtype
            check(got, *reduce_ref(*ref, list(axes)), average, tol)

    # The target as one CTF per output batch, and as one per input batch.
    for targets in ([target], [target] * 3):
        got = ra.equiphase_rescale_and_average_1d(
            xp.asarray(data), in_range, ctfs, out_range, targets, n_shells=n_shells,
            reduce_batch_axes=(0,))
        check(got, *reduce_ref(*ref, [0]), True, tol)

    # A single input CTF for every batch.
    ref = ref_rescale_and_average(data, in_range, [INPUTS_1D[1]] * 3, out_range, TARGET_1D, n_shells)
    got = ra.equiphase_rescale_and_average_1d(
        xp.asarray(data), in_range, ctfs[1], out_range, target, n_shells=n_shells)
    check(got, *ref, True, tol)

    # The scale multiplies the values, not the weights (as in noa).
    unit = [nc.CTFIsotropic(**dict(p, scale=1.0)) for p in INPUTS_1D]
    a = ra.equiphase_rescale_and_average_1d(xp.asarray(data), in_range, ctfs, out_range, target)
    b = ra.equiphase_rescale_and_average_1d(xp.asarray(data), in_range, unit, out_range, target)
    np.testing.assert_allclose(to_np(a[1]), to_np(b[1]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(to_np(a[0])[1], 0.5 * to_np(b[0])[1], rtol=1e-5, atol=1e-6)


def test_equiphase_rescale_and_average_power_and_unbatched(xp, rng):
    n = 40
    data = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ctf, target = nc.CTFIsotropic(**INPUTS_1D[0]), nc.CTFIsotropic(**TARGET_1D)
    ref = ref_rescale_and_average(data[None], (0.0, 0.5, True), INPUTS_1D[:1], (0.05, 0.45, True),
                                  TARGET_1D, n, power=True)
    got = ra.equiphase_rescale_and_average_1d(xp.asarray(data), (0.0, 0.5), ctf, (0.05, 0.45), target,
                                              dtype=np.float64)
    assert got[0].shape == (n,) and got[0].dtype == np.float64
    check(got, ref[0][0], ref[1][0], True, 1e-6)
    with pytest.raises(ValueError):
        ra.equiphase_rescale_and_average_1d(xp.asarray(data), (0.3, 0.2), ctf, (0.05, 0.45), target)
    with pytest.raises(ValueError):
        ra.equiphase_rescale_and_average_1d(xp.asarray(data), (0.0, 0.5), ctf, (-0.1, 0.45), target)
    with pytest.raises(ValueError):  # one CTF per batch, but there is no batch axis
        ra.equiphase_rescale_and_average_1d(xp.asarray(data), (0.0, 0.5), [ctf, ctf], (0.05, 0.45), target)


def simulate_1d(params, n, fftfreq_range, xp):
    """CTF values on a 1-D grid, from the phase written in this file."""
    start, stop = fftfreq_range
    f = np.linspace(start, stop, n)
    rows = [[-math.sin(ref_phase_iso(x, p)) * p["scale"] for x in f] for p in params]
    return xp.asarray(np.array(rows))


NOA_INPUTS = [dict(INPUTS_1D[i], phase_shift=ps, scale=1.0) for i, ps in enumerate((0.45, 0.75, 0.55))]


def test_noa_equiphase_rescale_and_average_1d(xp):
    """noa's own test: three CTFs of different spacing and defocus fuse into the target CTF (5e-2)."""
    n = 1025
    data = simulate_1d(NOA_INPUTS, n, (0.0, 0.5), xp)
    target = to_np(simulate_1d([TARGET_1D], n, (0.1, 0.4), xp))[0]
    out, _ = ra.equiphase_rescale_and_average_1d(
        data, (0.0, 0.5), [nc.CTFIsotropic(**p) for p in NOA_INPUTS],
        (0.1, 0.4), nc.CTFIsotropic(**TARGET_1D), reduce_batch_axes=(0,))
    assert out.shape == (1, n)
    np.testing.assert_allclose(to_np(out)[0], target, rtol=0, atol=5e-2)
    # Control: without the rescaling the inputs are not the target.
    assert np.abs(to_np(data)[0] - target).max() > 0.5


def test_noa_equiphase_rescale_1d(xp):
    """noa's own test: each of the three CTFs is rescaled onto the target CTF (5e-2)."""
    n = 1025
    data = simulate_1d(NOA_INPUTS, n, (0.0, 0.5), xp)
    target = to_np(simulate_1d([TARGET_1D], n, (0.1, 0.4), xp))[0]
    out = ra.equiphase_rescale_1d(
        data, (0.0, 0.5), [nc.CTFIsotropic(**p) for p in NOA_INPUTS],
        (0.1, 0.4), nc.CTFIsotropic(**TARGET_1D))
    assert out.shape == (3, n)
    np.testing.assert_allclose(to_np(out), np.broadcast_to(target, (3, n)), rtol=0, atol=5e-2)


def ref_read(row, index):
    """A half spectrum at an integer frequency: conjugate mirror below 0, zero past the end."""
    if index < 0:
        return np.conj(row[-index]) if -index < len(row) else 0.0
    return row[index] if index < len(row) else 0.0


def ref_interpolate(row, c, interp):
    if interp == "nearest":
        return ref_read(row, int(math.floor(abs(c) + 0.5)) * (1 if c >= 0 else -1))
    if interp == "linear":  # flipped as a whole
        a = abs(c)
        low = math.floor(a)
        t = a - low
        value = ref_read(row, low) * (1 - t) + ref_read(row, low + 1) * t
        return np.conj(value) if c < 0 else value
    low = math.floor(c)  # the wider windows: every sample is flipped on its own
    t = c - low
    if interp == "cubic":  # Catmull-Rom
        first = -1
        w = [-0.5 * t**3 + t**2 - 0.5 * t, 1.5 * t**3 - 2.5 * t**2 + 1.0,
             -1.5 * t**3 + 2.0 * t**2 + 0.5 * t, 0.5 * t**3 - 0.5 * t**2]
    elif interp == "cubic_bspline":  # the B-spline basis, on the samples as they are
        first = -1
        w = [(1 - t) ** 3 / 6, 2 / 3 - 0.5 * t * t * (2 - t),
             2 / 3 - 0.5 * (1 - t) ** 2 * (1 + t), t**3 / 6]
    else:  # sinc(d) sinc(d / 4) on 4, 6 or 8 samples, normalised to a sum of one
        size = int(interp[-1])
        first = -(size // 2 - 1)
        w = [np.sinc(t - (first + k)) * np.sinc((t - (first + k)) / 4) for k in range(size)]
        w = [x / sum(w) for x in w]
    return sum(ref_read(row, low + first + k) * w[k] for k in range(len(w)))


def ref_rescale(data, in_range, in_params, out_range, out_params, n_shells, interp):
    """Loop over every output element: its phase, where the input CTF has it, interpolation."""
    n_input = data.shape[-1]
    in_start, in_stop, in_endpoint = in_range
    in_step = (in_stop - in_start) / max(1, n_input - int(in_endpoint))
    out_start, out_stop, out_endpoint = out_range
    out_step = (out_stop - out_start) / max(1, n_shells - int(out_endpoint))
    n_batch = max(len(in_params), len(out_params), data.shape[0])
    out = np.zeros((n_batch, n_shells), dtype=np.complex128)
    for b in range(n_batch):
        p_in = in_params[b % len(in_params)]
        p_out = out_params[b % len(out_params)]
        row = data[b % data.shape[0]]
        for i in range(n_shells):
            phase = ref_phase_iso(out_start + i * out_step, p_out)
            f = ref_fftfreq_at(phase, p_in)
            assert f is not None
            out[b, i] = ref_interpolate(row, (f - in_start) / in_step, interp)
    return out


@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "cubic_bspline", "lanczos4",
                                    "lanczos6", "lanczos8"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_equiphase_rescale_against_the_loop(xp, rng, interp, dtype):
    n_input, n_shells = 60, 51
    data = rng.standard_normal((3, n_input)) + 1j * rng.standard_normal((3, n_input))
    data = (data if np.dtype(dtype).kind == "c" else data.real).astype(dtype)
    # The input starts at 0.1: outputs that map below it read the conjugate mirror. Outputs that
    # map beyond the last input element read zeros. The output starts where every input CTF
    # reaches the phase of the target (their phase shifts are larger).
    in_range, out_range = (0.1, 0.45, True), (0.04, 0.5, False)
    # Nearest is discontinuous: single precision may round a coordinate to the other side.
    tol = max(tol_of(dtype), 1e-6)

    def compare(got, ref):
        got = to_np(got)
        assert got.dtype == dtype and got.shape == ref.shape
        if np.dtype(dtype).kind != "c":
            ref = ref.real
        single = tol_of(dtype) == TOL32
        # Single-precision Lanczos weights lose digits for fractions close to 0 and 1.
        limit = 1e-2 if single and interp.startswith("lanczos") else tol * 10
        wrong = np.abs(got - ref) > limit
        if interp == "nearest" and single:
            assert wrong.mean() < 0.05
        else:
            assert not wrong.any()

    ctfs = [nc.CTFIsotropic(**p) for p in INPUTS_1D]
    target = nc.CTFIsotropic(**TARGET_1D)
    got = ra.equiphase_rescale_1d(xp.asarray(data), in_range, ctfs, out_range, target,
                                  n_shells=n_shells, interp=interp)
    compare(got, ref_rescale(data, in_range, INPUTS_1D, out_range, [TARGET_1D], n_shells, interp))

    # One input broadcast to three targets, by name and by enum.
    targets = [TARGET_1D, dict(TARGET_1D, defocus=2.0), dict(TARGET_1D, pixel_size=1.7)]
    got = ra.equiphase_rescale_1d(
        xp.asarray(data[:1]), in_range, ctfs[0], out_range, [nc.CTFIsotropic(**p) for p in targets],
        n_shells=n_shells, interp=Interp.parse(interp))
    compare(got, ref_rescale(data[:1], in_range, INPUTS_1D[:1], out_range, targets, n_shells, interp))


@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic"])
def test_equiphase_rescale_with_the_same_ctf_is_the_identity(xp, rng, interp):
    """Same CTF, same range: the coordinates are the indices, and these kernels interpolate.

    The Lanczos kernels are left to the loop test: here the fractions are of the order of 1e-10,
    not zero, where the closed form of their weights loses its digits.
    """
    n = 64
    data = rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))
    ctf = nc.CTFIsotropic(**TARGET_1D)
    out = ra.equiphase_rescale_1d(xp.asarray(data), (0.0, 0.5), ctf, (0.0, 0.5), ctf, interp=interp)
    np.testing.assert_allclose(to_np(out), data, rtol=0, atol=1e-6)
    # Power spectrum on request, computed after the interpolation.
    power = ra.equiphase_rescale_1d(xp.asarray(data), (0.0, 0.5), ctf, (0.0, 0.5), ctf,
                                    interp=interp, dtype=np.float64)
    assert power.dtype == np.float64
    np.testing.assert_allclose(to_np(power), np.abs(data) ** 2, rtol=0, atol=1e-5)
    # Control: another defocus is not the identity.
    other = nc.CTFIsotropic(**dict(TARGET_1D, defocus=1.5))
    moved = ra.equiphase_rescale_1d(xp.asarray(data), (0.0, 0.5), other, (0.0, 0.5), ctf, interp=interp)
    assert np.abs(to_np(moved) - data).max() > 0.5


def test_equiphase_rescale_is_zero_where_the_input_ctf_never_reaches_the_phase(xp, rng):
    n = 64
    data = xp.asarray(rng.standard_normal(n) + 2.0)
    # 50 nm of defocus: the phase of the input CTF turns back after 0.74 rad.
    shallow = dict(TARGET_1D, pixel_size=2.0, defocus=0.05)
    out_range = (0.0, 0.5, True)
    out = to_np(ra.equiphase_rescale_1d(data, (0.0, 0.5), nc.CTFIsotropic(**shallow), out_range,
                                        nc.CTFIsotropic(**TARGET_1D)))
    grid = np.linspace(0.0, 2.0, 200001)
    lowest = min(ref_phase_iso(f, shallow) for f in grid[::50])
    target_phase = np.array([ref_phase_iso(f, TARGET_1D) for f in np.linspace(0.0, 0.5, n)])
    unreachable = target_phase < lowest - 1e-3
    reachable = target_phase > lowest + 1e-3
    assert unreachable.sum() > n // 2 and reachable.sum() >= 3
    assert np.all(out[unreachable] == 0)
    assert np.all(out[reachable] != 0)


def test_equiphase_rescale_errors(xp, rng):
    data = xp.asarray(rng.standard_normal((2, 16)))
    ctf = nc.CTFIsotropic(**TARGET_1D)
    with pytest.raises(ValueError):
        ra.equiphase_rescale_1d(data, (0.0, 0.5), ctf, (0.4, 0.1), ctf)
    with pytest.raises(ValueError):  # three CTFs do not broadcast with two spectra
        ra.equiphase_rescale_1d(data, (0.0, 0.5), [ctf] * 3, (0.0, 0.5), ctf)
    with pytest.raises(TypeError):
        ra.equiphase_rescale_1d(data, (0.0, 0.5), aniso_ctf(ANISO), (0.0, 0.5), ctf)
    with pytest.raises(TypeError):
        ra.equiphase_rescale_1d(data, (0.0, 0.5), ctf, (0.0, 0.5), ctf, dtype=np.complex128)
