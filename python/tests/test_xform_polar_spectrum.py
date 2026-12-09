# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/PolarTransformSpectrum.hpp and
# tests/noa/xform/TestXformPolarSpectrum.cpp ("xform::spectrum2polar").
"""spectrum2polar against closed forms.

The conventions under test: the angle runs along the height of the polar array and the radius
along its width; element ``[i, j]`` is the spectrum at ``(fy, fx) = (rho_j sin(phi_i),
rho_j cos(phi_i))`` cycles per pixel; the defaults are ``phi`` in ``[0, pi)`` and ``rho`` in
``[0, highest frequency]``.

Known answers: a spectrum that is a polynomial of the frequency is reproduced exactly by the
interpolation (degree 1 by LINEAR, degree 2 by CUBIC), so the polar array is that polynomial at
the polar frequencies, computed here with NumPy; and with radii that fall on samples, rows of the
polar array are rows and columns of the spectrum itself.
"""
import numpy as np
import pytest
from conftest import to_np

from noa_python.signal import ctf as nc
from noa_python.xform import polar_spectrum as nps

LAYOUTS = ["h", "hc", "f", "fc"]


def stored(full, layout):
    """A full non-centred 2-D spectrum ``(.., H, W)`` stored in another layout, with NumPy only."""
    if layout == "f":
        return full.copy()
    if layout == "fc":
        return np.fft.fftshift(full, axes=(-2, -1))
    half = full[..., : full.shape[-1] // 2 + 1].copy()
    return half if layout == "h" else np.fft.fftshift(half, axes=(-2,))


def frequencies(shape, stop=None, endpoint=True):
    """Frequencies of the "f" layout. With ``stop``, the grid is stretched so that the index
    ``n // 2`` (``n // 2 + 1`` without the endpoint) holds the frequency ``stop``."""
    axes = []
    for n in shape:
        k = np.fft.fftfreq(n) * n  # integer frequencies
        axes.append(k / n if stop is None else k * stop / (n // 2 + (0 if endpoint else 1)))
    return np.meshgrid(*axes, indexing="ij", sparse=True)


def polar_grid(polar_shape, rho_range, phi_range):
    """(phi, rho) of every element, from the definition: phi along the height, rho along the width."""
    (rho_start, rho_stop, rho_endpoint), (phi_start, phi_stop, phi_endpoint) = rho_range, phi_range
    height, width = polar_shape
    phi = np.array([phi_start + i * (phi_stop - phi_start) / max(1, height - phi_endpoint) for i in range(height)])
    rho = np.array([rho_start + j * (rho_stop - rho_start) / max(1, width - rho_endpoint) for j in range(width)])
    return phi[:, None], rho[None, :]


def plane(fy, fx):
    return 2.0 + 3.0 * fy - 5.0 * fx


def quadric(fy, fx):
    return 1.0 + 2.0 * fy**2 - 3.0 * fy * fx + 4.0 * fx**2


# -- conventions --------------------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["f", "fc"])
def test_linear_reproduces_a_plane(xp, layout):
    # A plane is not Hermitian: full layouts only (LINEAR does not flip anything there).
    for shape in [(16, 18), (15, 17), (20, 14)]:
        spectrum = plane(*frequencies(shape))
        for polar_shape, rho_range, phi_range in (
            ((12, 9), (0.0, 0.4, True), (0.0, np.pi, False)),
            ((7, 10), (0.05, 0.38, False), (-np.pi, np.pi, True)),
            ((1, 5), (0.1, 0.3, True), (0.7, 0.7, True)),
        ):
            phi, rho = polar_grid(polar_shape, rho_range, phi_range)
            expected = plane(rho * np.sin(phi), rho * np.cos(phi))
            for dtype, tolerance in ((np.float64, 1e-12), (np.float32, 2e-5)):
                got = nps.spectrum2polar(
                    f"{layout}2fc", xp.asarray(stored(spectrum, layout).astype(dtype)), shape, polar_shape,
                    rho_range=rho_range, phi_range=phi_range,
                )
                assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == polar_shape
                np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=tolerance)
            # Controls: phi and rho exchanged, and sine and cosine exchanged, are different arrays.
            if polar_shape[0] > 1:
                swapped = plane(rho * np.cos(phi), rho * np.sin(phi))
                assert abs(to_np(got) - swapped).max() > 0.5
                other_phi, other_rho = polar_grid(polar_shape[::-1], rho_range, phi_range)
                transposed = plane(other_rho * np.sin(other_phi), other_rho * np.cos(other_phi)).T
                assert abs(to_np(got) - transposed).max() > 0.5


@pytest.mark.parametrize("layout", LAYOUTS)
def test_cubic_reproduces_a_quadric_in_every_layout(xp, layout):
    # An even polynomial is the spectrum of a real array: the half layouts hold it, and the
    # frequencies with fx < 0 (phi beyond pi / 2) are read through their mates.
    for shape in [(16, 18), (17, 16), (21, 19)]:
        spectrum = quadric(*frequencies(shape))
        for polar_shape, rho_range, phi_range in (
            ((16, 8), (0.0, 0.35, True), (0.0, np.pi, False)),
            ((9, 6), (0.1, 0.3, True), (-np.pi, np.pi, True)),
        ):
            phi, rho = polar_grid(polar_shape, rho_range, phi_range)
            expected = quadric(rho * np.sin(phi), rho * np.cos(phi))
            got = nps.spectrum2polar(
                f"{layout}2fc", xp.asarray(stored(spectrum, layout)), shape, polar_shape,
                rho_range=rho_range, phi_range=phi_range, interp="CUBIC",
            )
            np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)
            # LINEAR does not reproduce a quadric: the check above is not vacuous.
            linear = nps.spectrum2polar(
                f"{layout}2fc", xp.asarray(stored(spectrum, layout)), shape, polar_shape,
                rho_range=rho_range, phi_range=phi_range,
            )
            assert abs(to_np(linear) - expected).max() > 1e-4


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rows_of_the_polar_array_are_axes_of_the_spectrum(xp, rng, layout):
    # 17x17 samples, default rho range [0, 8/17] on 9 radii: radius j is j samples. With phi in
    # [-pi/2, pi/2] on three rows: the -y half-axis, the +x half-axis and the +y half-axis.
    n = 17
    image = rng.uniform(-1, 1, (n, n))
    full = np.fft.fft2(image) / n
    data = xp.asarray(stored(full, layout))
    got = to_np(nps.spectrum2polar(f"{layout}2fc", data, (n, n), (3, 9), phi_range=(-np.pi / 2, np.pi / 2, True)))
    assert got.dtype == np.complex128
    j = np.arange(9)
    np.testing.assert_allclose(got[0], full[-j, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got[1], full[0, j], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got[2], full[j, 0], rtol=0, atol=1e-12)
    # The default phi range, [0, pi) on 4 rows: +x, the diagonal, +y, the other diagonal (fx < 0).
    got = to_np(nps.spectrum2polar(f"{layout}2fc", data, (n, n), (4, 9)))
    np.testing.assert_allclose(got[0], full[0, j], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got[2], full[j, 0], rtol=0, atol=1e-12)
    assert abs(got[2] - got[0])[1:].max() > 0.1  # control: the two axes hold different values
    # On the diagonals a radius of sqrt(2) j' samples is the sample (j', j'): radii 0 and 8 / 17
    # on 9 points do not fall there, so ask for them.
    diagonal = (0.0, 5 * np.sqrt(2) / n, True)
    got = to_np(nps.spectrum2polar(f"{layout}2fc", data, (n, n), (4, 6), rho_range=diagonal))
    k = np.arange(6)
    np.testing.assert_allclose(got[1], full[k, k], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got[3], full[k, -k], rtol=0, atol=1e-12)  # (fy, fx) = (+k, -k)


def test_defaults_are_the_documented_ranges(xp, rng):
    for shape, highest in (((16, 21), 0.5), ((15, 21), 10 / 21), ((21, 15), 10 / 21)):
        data = xp.asarray(stored(np.fft.fft2(rng.uniform(-1, 1, shape)), "hc"))
        default = nps.spectrum2polar("hc2fc", data, shape, (10, 7))
        explicit = nps.spectrum2polar(
            "hc2fc", data, shape, (10, 7), spectrum_fftfreq=(0.0, 0.0, True),
            rho_range=(-3.0, highest, True), phi_range=(0.0, np.pi, False),
        )
        np.testing.assert_array_equal(to_np(default), to_np(explicit))
        two_values = nps.spectrum2polar("hc2fc", data, shape, (10, 7), rho_range=(0.0, highest), phi_range=(0.0, np.pi, False))
        np.testing.assert_array_equal(to_np(default), to_np(two_values))
        with_endpoint = nps.spectrum2polar("hc2fc", data, shape, (10, 7), phi_range=(0.0, np.pi, True))
        assert abs(to_np(with_endpoint) - to_np(default)).max() > 1e-3


@pytest.mark.parametrize("endpoint", [True, False])
def test_spectrum_range_of_a_stretched_grid(xp, endpoint):
    # The samples hold a plane computed on a grid that reaches `stop` at the index n // 2 (or
    # n // 2 + 1 without the endpoint) instead of the frequencies of an FFT.
    stop = 0.4
    for shape in [(16, 18), (15, 20)]:
        spectrum = plane(*frequencies(shape, stop, endpoint))
        rho_range, phi_range = (0.05, 0.3, True), (-np.pi, np.pi, False)
        phi, rho = polar_grid((8, 6), rho_range, phi_range)
        expected = plane(rho * np.sin(phi), rho * np.cos(phi))
        got = nps.spectrum2polar(
            "fc2fc", xp.asarray(stored(spectrum, "fc")), shape, (8, 6),
            spectrum_fftfreq=(0.0, stop, endpoint), rho_range=rho_range, phi_range=phi_range,
        )
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)
        # Control: read as an ordinary FFT grid, the same samples give another answer.
        plain = nps.spectrum2polar("fc2fc", xp.asarray(stored(spectrum, "fc")), shape, (8, 6),
                                   rho_range=rho_range, phi_range=phi_range)
        assert abs(to_np(plain) - expected).max() > 0.05
        # The default rho stop is the stop of the spectrum range (its largest over the two axes).
        largest = max(stop if endpoint else stop * (n // 2) / (n // 2 + 1) for n in shape)
        a = nps.spectrum2polar("fc2fc", xp.asarray(stored(spectrum, "fc")), shape, (8, 6),
                               spectrum_fftfreq=(0.0, stop, endpoint))
        b = nps.spectrum2polar("fc2fc", xp.asarray(stored(spectrum, "fc")), shape, (8, 6),
                               spectrum_fftfreq=(0.0, stop, endpoint), rho_range=(0.0, largest, True))
        np.testing.assert_allclose(to_np(a), to_np(b), rtol=0, atol=1e-12)


def test_isotropic_ctf_rotational_average(xp):
    # tests/noa/xform/TestXformPolarSpectrum.cpp, "xform::spectrum2polar": the polar transform of
    # a 2-D isotropic CTF, averaged over the angles, is the 1-D CTF over the same radii (5e-4).
    ctf = nc.CTFIsotropic(pixel_size=3.0, defocus=2.0, voltage=300.0, amplitude=0.7, cs=2.7,
                          phase_shift=1.570796327, bfactor=0.0, scale=1.0)
    spectrum = nc.ctf_isotropic_2d("h", None, (256, 256), ctf, fftfreq_range=(0.0, 0.4, True), xp=xp)
    assert spectrum.dtype == np.float32 and spectrum.shape == (256, 129)
    polar = nps.spectrum2polar(
        "h2fc", spectrum, (256, 256), (256, 129),
        spectrum_fftfreq=(0.0, 0.4, True), rho_range=(0.1, 0.35, True), interp="CUBIC",
    )
    assert type(polar) is xp.ndarray and polar.dtype == np.float32 and polar.shape == (256, 129)
    average = to_np(polar).astype(np.float64).mean(axis=0)
    expected = to_np(nc.ctf_isotropic_1d("h", None, (256,), ctf, fftfreq_range=(0.1, 0.35, True), xp=xp))
    assert expected.shape == (129,) and np.ptp(expected) > 1.5
    np.testing.assert_allclose(average, expected, rtol=0, atol=5e-4)
    # Every row is the same curve, to the interpolation error: the transform is isotropic.
    assert abs(to_np(polar) - expected).max() < 5e-3


# -- outside, batches, precision, errors ------------------------------------------------------------
def test_radii_beyond_the_spectrum_read_zero(xp, rng):
    shape = (16, 16)
    data = xp.asarray(stored(np.fft.fft2(rng.uniform(-1, 1, shape)), "fc"))
    for interp in ("NEAREST", "LINEAR", "CUBIC", "LANCZOS8"):
        along_x = nps.spectrum2polar("fc2fc", data, shape, (1, 5), rho_range=(0.8, 1.2, True),
                                     phi_range=(0.0, 0.0, True), interp=interp)
        assert along_x.shape == (1, 5) and not np.any(to_np(along_x))
    inside = nps.spectrum2polar("fc2fc", data, shape, (1, 5), rho_range=(0.1, 0.3, True), phi_range=(0.0, 0.0, True))
    assert np.all(to_np(inside) != 0)


def test_batches_and_precision(xp, rng):
    shape = (12, 14)
    full = np.fft.fft2(rng.uniform(-1, 1, (2, 3) + shape)) / 12
    for layout in LAYOUTS:
        data = xp.asarray(stored(full, layout))
        got = nps.spectrum2polar(f"{layout}2fc", data, (2, 3) + shape, (6, 5), interp="CUBIC")
        assert got.shape == (2, 3, 6, 5) and got.dtype == np.complex128
        for b in np.ndindex(2, 3):
            one = nps.spectrum2polar(f"{layout}2fc", data[b], shape, (6, 5), interp="CUBIC")
            np.testing.assert_array_equal(to_np(got[b]), to_np(one))
        single = nps.spectrum2polar(f"{layout}2fc", data.astype(np.complex64), (2, 3) + shape, (6, 5), interp="CUBIC")
        assert single.dtype == np.complex64
        # float32 ranges and coordinates: 1e-6 of a sample, on a spectrum of order 1.
        np.testing.assert_allclose(to_np(single), to_np(got), rtol=0, atol=1e-4)
    # All four layouts of one spectrum give one polar array, away from the edges.
    results = [
        to_np(nps.spectrum2polar(f"{layout}2fc", xp.asarray(stored(full, layout)), (2, 3) + shape, (6, 5),
                                 rho_range=(0.0, 0.3, True), interp="LANCZOS4"))
        for layout in LAYOUTS
    ]
    for other in results[1:]:
        np.testing.assert_allclose(other, results[0], rtol=0, atol=1e-12)
    power = xp.asarray((abs(stored(full, "h")) ** 2).astype(np.float32))
    assert nps.spectrum2polar("h2fc", power, (2, 3) + shape, (4, 4)).dtype == np.float32


def test_errors(xp, rng):
    data = xp.asarray(stored(np.fft.fft2(rng.uniform(-1, 1, (8, 9))), "h"))
    for layout in ("h", "h2h", "h2hc", "fc2f", "f2h"):
        with pytest.raises(ValueError):
            nps.spectrum2polar(layout, data, (8, 9), (4, 4))
    with pytest.raises(ValueError):  # the start of the spectrum range must be 0
        nps.spectrum2polar("h2fc", data, (8, 9), (4, 4), spectrum_fftfreq=(0.1, 0.5, True))
    with pytest.raises(ValueError):  # a half array given as a full layout
        nps.spectrum2polar("f2fc", data, (8, 9), (4, 4))
    with pytest.raises(ValueError):
        nps.spectrum2polar("h2fc", data, (8, 9), (4, 4, 4))
    with pytest.raises(ValueError):
        nps.spectrum2polar("h2fc", data, (8, 9), (4, 4), rho_range=(0.1,))
