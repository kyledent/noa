# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/TransformSpectrum.hpp and
# tests/noa/xform/TestXformTransformSpectrum.cpp (the parts that need no asset file).
"""transform_spectrum_2d/3d against closed forms and against real-space rotation.

The test images are sums of Gaussians, which are band-limited to rounding and whose spectra are
known in closed form: a Gaussian of weight ``a`` and width ``sigma`` at position ``d`` has the
spectrum ``a' exp(-2 pi^2 sigma^2 |f|^2) exp(-2 pi i dot(f, d))`` at the frequency ``f`` in
cycles per pixel. Rotating the image moves the positions; nothing else changes.

Linear interpolation of a spectrum is a coarse operation (it multiplies the image by a
sinc^2 window as wide as the image), so the comparisons with the truth carry tolerances of a few
percent, which the interpolation methods with a wider window improve on. The exact tests
(identity, quarter turns, phase factors, batches) carry tight ones.
"""
import itertools

import numpy as np
import pytest
from conftest import to_np

from noa_python.fft.remap import remap
from noa_python.signal.phase_shift import phase_shift
from noa_python.xform import geometry as g
from noa_python.xform import transform_spectrum as nts

HALF_OR_FULL = ["h", "hc", "f", "fc"]
ALL_LAYOUTS = [f"{a}2{b}" for a in HALF_OR_FULL for b in HALF_OR_FULL]
BLOBS_2D = [(1.0, 2.5, (1.5, -2.0)), (0.7, 3.0, (-2.5, 1.0)), (0.5, 2.0, (0.5, 3.0))]
BLOBS_3D = [(1.0, 2.0, (1.0, -1.5, 0.5)), (0.6, 1.8, (-1.5, 0.5, 1.0)), (0.5, 2.0, (0.5, 1.0, -1.5))]


# -- helpers, NumPy only ----------------------------------------------------------------------------
def stored(full, layout, rank):
    """A full non-centred spectrum ``(B.., R)`` stored in another layout."""
    axes = tuple(range(full.ndim - rank, full.ndim))
    if layout == "f":
        return full.copy()
    if layout == "fc":
        return np.fft.fftshift(full, axes=axes)
    half = full[..., : full.shape[-1] // 2 + 1].copy()
    return half if layout == "h" else np.fft.fftshift(half, axes=axes[:-1])


def fftfreq_axes(shape):
    """Normalised frequencies of the full non-centred layout, one broadcastable array per axis."""
    return np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij", sparse=True)


def blobs_spectrum(shape, blobs, matrix=None):
    """Closed-form spectrum of a sum of Gaussians, evaluated at ``matrix @ f`` ("f" layout)."""
    f = fftfreq_axes(shape)
    if matrix is not None:
        f = [sum(matrix[r][c] * f[c] for c in range(len(shape))) for r in range(len(shape))]
    f = np.broadcast_arrays(*f)
    norm_sqd = sum(x * x for x in f)
    out = 0
    for weight, sigma, position in blobs:
        phase = sum(x * p for x, p in zip(f, position))
        out = out + weight * np.exp(-2 * np.pi**2 * sigma**2 * norm_sqd) * np.exp(-2j * np.pi * phase)
    return out


def blobs_image(shape, blobs, centre, linear=None):
    """Sum of Gaussians sampled on the pixel grid: ``sum a exp(-|inverse(linear) (r - c - d)|^2 / 2 sigma^2)``
    is what the image ``sum a exp(-|r - c - d0|^2 / 2 sigma^2)`` becomes under the real-space map
    ``linear`` about ``c``, where ``d = linear @ d0`` is passed in ``blobs``."""
    grids = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij", sparse=True)
    inverse = None if linear is None else np.linalg.inv(linear)
    out = 0
    for weight, sigma, position in blobs:
        r = [x - c - p for x, c, p in zip(grids, centre, position)]
        if inverse is not None:
            r = [sum(inverse[i][j] * r[j] for j in range(len(shape))) for i in range(len(shape))]
        out = out + weight * np.exp(-sum(x * x for x in r) / (2 * sigma**2))
    return np.asarray(out)


def rotation_yx(angle):
    """Real-space rotation of (y, x) vectors by ``angle``, turning x towards y. Written out here."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])


def rotation_zyx(a, b):
    """A 3-D rotation of (z, y, x) vectors: a turn about z, then one about y. Any orthogonal
    matrix would do for these tests."""
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    about_z = np.array([[1, 0, 0], [0, ca, sa], [0, -sa, ca]])
    about_y = np.array([[cb, 0, -sb], [0, 1, 0], [sb, 0, cb]])
    return about_y @ about_z


def moved(blobs, linear):
    return [(w, s, tuple(linear @ np.asarray(p))) for w, s, p in blobs]


def hermitian_spectrum(rng, shape, batch=()):
    image = rng.uniform(-1, 1, tuple(batch) + tuple(shape))
    return np.fft.fftn(image, axes=tuple(range(len(batch), image.ndim))) / np.sqrt(np.prod(shape))


def frequency_masks(shape):
    """In the "f" layout: where the output is kept (within the cutoff of 0.5, with a margin for
    rounding), where it is zeroed, and where no edge rule of the spectrum applies."""
    f = fftfreq_axes(shape)
    norm_sqd = sum(x * x for x in np.broadcast_arrays(*f))
    interior = np.ones(shape, dtype=bool)
    for x in np.broadcast_arrays(*f):
        interior &= abs(x) < 0.5 - 1e-9
    return norm_sqd < 0.25 * (1 - 1e-6), norm_sqd > 0.25 * (1 + 1e-6), interior


# -- the transform is output(f) = input(matrix @ f) ---------------------------------------------------
@pytest.mark.parametrize("layout", ALL_LAYOUTS)
def test_matrix_maps_output_frequencies_to_input_frequencies_2d(xp, capsys, layout):
    src, dst = layout.split("2")
    report = []
    for shape in [(64, 64), (56, 72), (65, 63)]:
        peak = abs(blobs_spectrum(shape, BLOBS_2D)).max()
        for matrix in (rotation_yx(0.6), rotation_yx(-2.1) @ np.diag([0.9, 1.15])):
            data = xp.asarray(stored(blobs_spectrum(shape, BLOBS_2D), src, 2))
            expected = stored(blobs_spectrum(shape, BLOBS_2D, matrix), dst, 2)
            wrong = stored(blobs_spectrum(shape, BLOBS_2D, matrix.T), dst, 2)
            errors = {}
            for interp, tolerance in (("LINEAR", 0.03), ("CUBIC", 0.003), ("LANCZOS8", 0.004)):
                got = nts.transform_spectrum_2d(layout, data, shape, matrix, interp=interp)
                assert type(got) is xp.ndarray and got.dtype == np.complex128 and got.shape == expected.shape
                errors[interp] = abs(to_np(got) - expected).max() / peak
                assert errors[interp] < tolerance
                # Control: the transposed matrix (the other direction) is far from this answer.
                assert abs(to_np(got) - wrong).max() / peak > 0.15
            assert errors["CUBIC"] < errors["LINEAR"]
            report.append(f"{shape} " + " ".join(f"{k}={v:.1e}" for k, v in errors.items()))
    if layout in ("hc2h", "fc2fc"):
        with capsys.disabled():
            print(f"\ntransform_spectrum_2d {layout} {xp.__name__}, max error / peak: " + "; ".join(report), end="")


@pytest.mark.parametrize("layout", ["h2h", "hc2h", "fc2fc", "f2hc", "h2fc"])
def test_matrix_maps_output_frequencies_to_input_frequencies_3d(xp, capsys, layout):
    src, dst = layout.split("2")
    report = []
    for shape in [(40, 40, 40), (36, 41, 44)]:
        peak = abs(blobs_spectrum(shape, BLOBS_3D)).max()
        matrix = rotation_zyx(0.5, -0.8) @ np.diag([1.1, 0.9, 1.0])
        data = xp.asarray(stored(blobs_spectrum(shape, BLOBS_3D), src, 3))
        expected = stored(blobs_spectrum(shape, BLOBS_3D, matrix), dst, 3)
        wrong = stored(blobs_spectrum(shape, BLOBS_3D, matrix.T), dst, 3)
        errors = {}
        for interp, tolerance in (("LINEAR", 0.06), ("CUBIC", 0.006)):
            got = nts.transform_spectrum_3d(layout, data, shape, matrix, interp=interp)
            assert got.dtype == np.complex128 and got.shape == expected.shape
            errors[interp] = abs(to_np(got) - expected).max() / peak
            assert errors[interp] < tolerance
            assert abs(to_np(got) - wrong).max() / peak > 0.15
        assert errors["CUBIC"] < errors["LINEAR"]
        report.append(f"{shape} " + " ".join(f"{k}={v:.1e}" for k, v in errors.items()))
    if layout == "hc2h":
        with capsys.disabled():
            print(f"\ntransform_spectrum_3d {layout} {xp.__name__}, max error / peak: " + "; ".join(report), end="")


# -- rotating the spectrum is rotating the image ----------------------------------------------------
@pytest.mark.parametrize("layout", ["h2h", "hc2h", "h2hc", "f2f", "fc2fc", "fc2h", "h2fc"])
def test_rotated_spectrum_is_the_spectrum_of_the_rotated_image_2d(xp, capsys, layout):
    src, dst = layout.split("2")
    report = []
    for shape, centre in (((64, 64), (32.0, 32.0)), ((60, 72), (33.5, 34.25)), ((63, 65), (29.0, 35.5))):
        for angle, shift in ((0.7, (0.0, 0.0)), (-1.9, (2.5, -4.0))):
            forward = rotation_yx(angle)  # the image is rotated by `angle` about `centre`, then shifted
            image = blobs_image(shape, BLOBS_2D, centre)
            target_centre = tuple(c + s for c, s in zip(centre, shift))
            rotated = blobs_image(shape, moved(BLOBS_2D, forward), target_centre)
            peak = abs(np.fft.fft2(image)).max()

            # Bring the rotation centre to the origin with a phase ramp written here, rotate with
            # the inverse matrix, and let the function shift back (and further by `shift`).
            fy, fx = fftfreq_axes(shape)
            centred = np.fft.fft2(image) * np.exp(2j * np.pi * (fy * centre[0] + fx * centre[1]))
            inverse = np.linalg.inv(forward)
            expected = stored(np.fft.fft2(rotated), dst, 2)
            errors = {}
            for interp, tolerance in (("LINEAR", 0.03), ("CUBIC", 0.003), ("LANCZOS6", 0.03)):
                got = nts.transform_spectrum_2d(
                    layout, xp.asarray(stored(centred, src, 2)), shape, inverse, target_centre, interp=interp
                )
                errors[interp] = abs(to_np(got) - expected).max() / peak
                assert errors[interp] < tolerance
            report.append(f"{shape} " + " ".join(f"{k}={v:.1e}" for k, v in errors.items()))

            # Controls: the forward matrix, a shift 3 pixels off, and the shift with the other sign.
            data = xp.asarray(stored(centred, src, 2))
            other_way = nts.transform_spectrum_2d(layout, data, shape, forward, target_centre)
            assert abs(to_np(other_way) - expected).max() / peak > 0.08
            off_centre = nts.transform_spectrum_2d(layout, data, shape, inverse, tuple(c + 3 for c in target_centre))
            assert abs(to_np(off_centre) - expected).max() / peak > 0.3
            if shape != (64, 64):  # there, a shift of -32 is a shift of +32
                other_sign = nts.transform_spectrum_2d(layout, data, shape, inverse, tuple(-c for c in target_centre))
                assert abs(to_np(other_sign) - expected).max() / peak > 0.3

            if layout == "h2h":  # and back in real space
                back = np.fft.irfft2(to_np(nts.transform_spectrum_2d(layout, data, shape, inverse, target_centre,
                                                                    interp="CUBIC")), s=shape)
                assert abs(back - rotated).max() < 0.03 * rotated.max()
    if layout == "hc2h":
        with capsys.disabled():
            print(f"\nrotated image 2d {layout} {xp.__name__}, max error / peak: " + "; ".join(report), end="")


def test_rotated_spectrum_is_the_spectrum_of_the_rotated_image_3d(xp, capsys):
    shape, centre, shift = (40, 44, 42), (20.0, 21.5, 22.0), (1.5, -2.0, 3.0)
    forward = rotation_zyx(0.9, 0.4)
    image = blobs_image(shape, BLOBS_3D, centre)
    target_centre = tuple(c + s for c, s in zip(centre, shift))
    rotated = blobs_image(shape, moved(BLOBS_3D, forward), target_centre)
    peak = abs(np.fft.fftn(image)).max()
    fz, fy, fx = fftfreq_axes(shape)
    centred = np.fft.fftn(image) * np.exp(2j * np.pi * (fz * centre[0] + fy * centre[1] + fx * centre[2]))
    for layout in ("hc2h", "fc2fc"):
        src, dst = layout.split("2")
        data = xp.asarray(stored(centred, src, 3))
        expected = stored(np.fft.fftn(rotated), dst, 3)
        got = nts.transform_spectrum_3d(layout, data, shape, forward.T, target_centre)
        error = abs(to_np(got) - expected).max() / peak
        with capsys.disabled():
            print(f"\nrotated image 3d {layout} {xp.__name__}: max error / peak = {error:.1e}", end="")
        assert error < 0.05
        assert abs(to_np(nts.transform_spectrum_3d(layout, data, shape, forward, target_centre)) - expected).max() > 0.15 * peak


def test_general_linear_map_takes_the_transpose_and_the_determinant(xp):
    # g(r) = f(inverse(A) r) has the spectrum |det A| F(transpose(A) k): the matrix to pass is
    # transpose(A), as noa's tests do with inverse(rotate(a) @ scale(1 / s)).
    shape, centre = (72, 64), (36.0, 32.0)
    scale, angle = np.array([0.85, 1.2]), 0.8
    linear = rotation_yx(angle) @ np.diag(scale)  # scale, then rotate
    image = blobs_image(shape, BLOBS_2D, centre)
    mapped = blobs_image(shape, moved(BLOBS_2D, linear), centre, linear=linear)
    fy, fx = fftfreq_axes(shape)
    centred = np.fft.fft2(image) * np.exp(2j * np.pi * (fy * centre[0] + fx * centre[1]))
    as_noa = np.linalg.inv(to_np(g.rotate(angle)) @ to_np(g.scale(1 / scale)))
    np.testing.assert_allclose(as_noa, linear.T, rtol=0, atol=1e-12)
    got = nts.transform_spectrum_2d("h2h", xp.asarray(stored(centred, "h", 2)), shape, as_noa, centre, interp="CUBIC")
    expected = stored(np.fft.fft2(mapped), "h", 2)
    peak = abs(expected).max()
    assert abs(to_np(got) * abs(np.linalg.det(linear)) - expected).max() < 0.03 * peak
    assert abs(to_np(got) - expected).max() > 0.01 * peak  # the determinant is not applied by the function


# -- exact cases --------------------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ALL_LAYOUTS)
def test_identity_is_a_remap_within_the_cutoff(xp, rng, layout):
    src, dst = layout.split("2")
    for shape in [(7, 9), (8, 8), (9, 6), (5, 7, 9), (6, 5, 8)]:
        rank = len(shape)
        full = hermitian_spectrum(rng, shape)
        kept, zeroed, interior = (stored(m, dst, rank) for m in frequency_masks(shape))
        expected = stored(full, dst, rank)
        for interp, tolerance in (("NEAREST", 1e-13), ("LINEAR", 1e-9), ("CUBIC", 1e-9), ("LANCZOS4", 1e-9)):
            got = to_np(nts.transform_spectrum(
                layout, xp.asarray(stored(full, src, rank)), shape, np.eye(rank), rank=rank, interp=interp))
            assert got.shape == expected.shape and got.dtype == np.complex128
            # Frequencies beyond 0.5 cycles per pixel (the corners) are zeroed.
            assert not np.any(got[zeroed])
            # Elsewhere the spectrum is copied. The lowest frequency of an even axis is left out:
            # its Hermitian mate is out of bounds (see test_xform_interpolation_spectrum).
            check = kept & interior
            assert check.sum() > 0.25 * check.size
            np.testing.assert_allclose(got[check], expected[check], rtol=0, atol=tolerance)


@pytest.mark.parametrize("layout", ["fc2fc", "f2f", "h2h", "hc2h", "h2fc", "fc2hc"])
def test_quarter_turn_permutes_the_spectrum(xp, rng, layout):
    # matrix = [[0, 1], [-1, 0]]: output(ky, kx) = input(kx, -ky). On an odd square grid that is
    # a permutation of the samples, which nearest reads exactly.
    src, dst = layout.split("2")
    n = 9
    full = hermitian_spectrum(rng, (n, n))
    expected = np.empty_like(full)
    for iy, ix in itertools.product(range(n), repeat=2):
        ky, kx = (iy + n // 2) % n - n // 2, (ix + n // 2) % n - n // 2
        expected[iy, ix] = full[kx % n, (-ky) % n]
    matrix = np.array([[0.0, 1.0], [-1.0, 0.0]])
    kept = stored(frequency_masks((n, n))[0], dst, 2)
    for dtype, tolerance in ((np.complex128, 1e-13), (np.complex64, 1e-6)):
        m = matrix.astype(np.float32) if dtype is np.complex64 else matrix
        got = to_np(nts.transform_spectrum_2d(layout, xp.asarray(stored(full, src, 2).astype(dtype)), (n, n), m,
                                              interp="NEAREST"))
        assert got.dtype == dtype
        np.testing.assert_allclose(got[kept], stored(expected, dst, 2)[kept], rtol=0, atol=tolerance)
        # Control: the transposed matrix turns the other way.
        other = to_np(nts.transform_spectrum_2d(layout, xp.asarray(stored(full, src, 2).astype(dtype)), (n, n), m.T,
                                                interp="NEAREST"))
        assert abs(other - stored(expected, dst, 2))[kept].max() > 0.1
    # A real spectrum is turned the same way, without conjugation.
    power = abs(full) ** 2
    got = to_np(nts.transform_spectrum_2d(layout, xp.asarray(stored(power, src, 2)), (n, n), matrix, interp="NEAREST"))
    assert got.dtype == np.float64
    np.testing.assert_allclose(got[kept], stored(abs(expected) ** 2, dst, 2)[kept], rtol=0, atol=1e-13)


# -- post-shifts --------------------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["h", "hc", "f", "fc", "h2hc", "fc2f"])
def test_post_shift_is_the_phase_shift_of_signal(xp, rng, layout):
    parts = layout.split("2")
    src, dst = parts[0], parts[-1]
    for shape, shift in (((9, 7), (1.3, -2.6)), ((5, 7, 9), (0.4, -1.7, 2.2))):
        rank = len(shape)
        full = hermitian_spectrum(rng, shape)
        kept = stored(frequency_masks(shape)[0], dst, rank)
        # Written here: exp(-2 pi i dot(shift, f)), which moves the image by +shift.
        ramp = np.exp(-2j * np.pi * sum(s * f for s, f in zip(shift, fftfreq_axes(shape))))
        for dtype, ct, tolerance in ((np.complex128, np.float64, 1e-12), (np.complex64, np.float32, 2e-5)):
            data = xp.asarray(stored(full, src, rank).astype(dtype))
            eye = np.eye(rank, dtype=ct)
            vector = np.asarray(shift, dtype=ct)
            got = nts.transform_spectrum(layout, data, shape, eye, vector, rank=rank, interp="NEAREST")
            assert got.dtype == dtype
            np.testing.assert_allclose(to_np(got)[kept], stored(full * ramp, dst, rank)[kept], rtol=0, atol=tolerance)
            from_signal = phase_shift(layout, data, shape, vector, 0.5)
            np.testing.assert_allclose(to_np(got)[kept], to_np(from_signal)[kept], rtol=0, atol=tolerance)
            # No shift, a zero shift and an empty array of shifts are the same thing.
            plain = to_np(nts.transform_spectrum(layout, data, shape, eye, rank=rank, interp="NEAREST"))
            zero = nts.transform_spectrum(layout, data, shape, eye, np.zeros(rank, ct), rank=rank, interp="NEAREST")
            empty = nts.transform_spectrum(layout, data, shape, eye, xp.zeros((0, rank), ct), rank=rank, interp="NEAREST")
            np.testing.assert_array_equal(to_np(zero), plain)
            np.testing.assert_array_equal(to_np(empty), plain)
            assert abs(to_np(got) - plain).max() > 0.1  # control: the shift does something


def test_post_shift_is_ignored_for_real_input(xp, rng):
    power = xp.asarray(abs(hermitian_spectrum(rng, (9, 8))[:, :5]) ** 2)
    a = nts.transform_spectrum_2d("h", power, (9, 8), rotation_yx(0.3), (3.0, -2.0))
    b = nts.transform_spectrum_2d("h", power, (9, 8), rotation_yx(0.3))
    assert a.dtype == np.float64
    np.testing.assert_array_equal(to_np(a), to_np(b))


# -- cutoff -------------------------------------------------------------------------------------------
def test_cutoff(xp, rng):
    shape = (12, 13)
    full = hermitian_spectrum(rng, shape)
    data = xp.asarray(stored(full, "hc", 2))
    matrix = rotation_yx(0.4)
    reference = to_np(nts.transform_spectrum_2d("hc2fc", data, shape, matrix))
    fy, fx = (np.fft.fftshift(np.broadcast_to(f, shape)) for f in fftfreq_axes(shape))
    norm = np.sqrt(fy**2 + fx**2)
    assert not np.any(reference[norm > 0.5 + 1e-6]) and np.all(reference[norm < 0.5 - 1e-6] != 0)
    low = to_np(nts.transform_spectrum_2d("hc2fc", data, shape, matrix, fftfreq_cutoff=0.3))
    assert not np.any(low[norm > 0.3 + 1e-6])
    np.testing.assert_array_equal(low[norm < 0.3 - 1e-6], reference[norm < 0.3 - 1e-6])
    # Clamped to [0, 0.5]: above, the whole disc; below, the zero frequency only.
    np.testing.assert_array_equal(to_np(nts.transform_spectrum_2d("hc2fc", data, shape, matrix, fftfreq_cutoff=3)),
                                  reference)
    only_dc = to_np(nts.transform_spectrum_2d("hc2fc", data, shape, matrix, fftfreq_cutoff=-1))
    assert only_dc[6, 6] == reference[6, 6] != 0
    only_dc[6, 6] = 0
    assert not np.any(only_dc)


# -- batches (and noa's "remap" tests) --------------------------------------------------------------
@pytest.mark.parametrize("ct", [np.float32, np.float64])
def test_centred_and_non_centred_outputs_agree_2d(xp, rng, ct):
    # tests/noa/xform/TestXformTransformSpectrum.cpp, "transform_spectrum_2d(), remap": one input,
    # broadcast, one matrix and one shift per output batch; HC2H against HC2HC remapped (1e-7).
    cdtype = np.complex64 if ct is np.float32 else np.complex128
    shape = (2, 3, 44, 51)
    angles = rng.uniform(-3, 3, (2, 3))
    matrices = np.stack([
        np.linalg.inv(to_np(g.rotate(a)) @ to_np(g.scale(1 / np.array([0.9, 1.1])))) for a in angles.ravel()
    ]).reshape(2, 3, 2, 2).astype(ct)
    shifts = (rng.uniform(-3, 3, (2, 3, 2)) * 10).astype(ct)
    image = rng.uniform(-3, 3, (1, 1, 44, 51))
    data = xp.asarray((np.fft.rfft2(image) / image.size).astype(cdtype))

    out = nts.transform_spectrum_2d("hc2h", data, shape, xp.asarray(matrices), xp.asarray(shifts))
    assert type(out) is xp.ndarray and out.shape == (2, 3, 44, 26) and out.dtype == cdtype
    centred = nts.transform_spectrum_2d("hc2hc", data, shape, xp.asarray(matrices), xp.asarray(shifts))
    np.testing.assert_allclose(to_np(remap("hc2h", centred, shape, rank=2)), to_np(out), rtol=0, atol=1e-7)

    # Each batch element is the single transform with its matrix and shift.
    for b in np.ndindex(2, 3):
        one = nts.transform_spectrum_2d("hc2h", data[0, 0], (44, 51), matrices[b], shifts[b])
        np.testing.assert_array_equal(to_np(out[b]), to_np(one))
    assert abs(to_np(out[0, 0]) - to_np(out[1, 2])).max() > 1e-3
    # One matrix for all, one shift per batch; and matrices that broadcast over a batch axis.
    mixed = nts.transform_spectrum_2d("hc2h", data, shape, matrices[0, 0], xp.asarray(shifts))
    np.testing.assert_array_equal(
        to_np(mixed[1, 2]), to_np(nts.transform_spectrum_2d("hc2h", data[0, 0], (44, 51), matrices[0, 0], shifts[1, 2])))
    per_row = nts.transform_spectrum_2d("hc2h", data, shape, xp.asarray(matrices[0]), shifts[0, 0])
    assert per_row.shape == (2, 3, 44, 26)
    np.testing.assert_array_equal(to_np(per_row[1, 1]), to_np(
        nts.transform_spectrum_2d("hc2h", data[0, 0], (44, 51), matrices[0, 1], shifts[0, 0])))
    # No batch in the parameters: the single input is repeated over the output batch.
    repeated = nts.transform_spectrum_2d("hc2h", data, shape, matrices[0, 0])
    assert repeated.shape == (2, 3, 44, 26)
    np.testing.assert_array_equal(to_np(repeated[1, 2]), to_np(repeated[0, 0]))


@pytest.mark.parametrize("ct", [np.float32, np.float64])
def test_centred_and_non_centred_outputs_agree_3d(xp, rng, ct):
    # "transform_spectrum_3d(), remap" of the same file.
    cdtype = np.complex64 if ct is np.float32 else np.complex128
    shape = (3, 30, 33, 36)
    matrices = np.stack([
        np.linalg.inv(rotation_zyx(*rng.uniform(-3, 3, 2)) @ np.diag(1 / np.array([0.9, 1.1, 0.85])))
        for _ in range(3)
    ]).astype(ct)
    shifts = (rng.uniform(-3, 3, (3, 3)) * 10).astype(ct)
    image = rng.uniform(-3, 3, (1, 30, 33, 36))
    data = xp.asarray((np.fft.rfftn(image, axes=(1, 2, 3)) / image.size).astype(cdtype))
    out = nts.transform_spectrum_3d("hc2h", data, shape, xp.asarray(matrices), xp.asarray(shifts))
    assert out.shape == (3, 30, 33, 19) and out.dtype == cdtype
    centred = nts.transform_spectrum_3d("hc2hc", data, shape, xp.asarray(matrices), xp.asarray(shifts))
    np.testing.assert_allclose(to_np(remap("hc2h", centred, shape, rank=3)), to_np(out), rtol=0, atol=1e-7)
    one = nts.transform_spectrum_3d("hc2h", data[0], shape[1:], matrices[2], shifts[2])
    np.testing.assert_array_equal(to_np(out[2]), to_np(one))


# -- precision and errors -----------------------------------------------------------------------------
def test_precision_follows_the_data_and_the_matrices(xp, rng):
    shape = (20, 21)
    full = hermitian_spectrum(rng, shape)
    matrix = rotation_yx(0.37)
    double = to_np(nts.transform_spectrum_2d("hc2h", xp.asarray(stored(full, "hc", 2)), shape, matrix, (1.5, 2.5)))
    data32 = xp.asarray(stored(full, "hc", 2).astype(np.complex64))
    single = nts.transform_spectrum_2d("hc2h", data32, shape, matrix.astype(np.float32), (1.5, 2.5))
    assert single.dtype == np.complex64
    # float32 frequencies: 1e-6 of a sample, times the slope of a random spectrum (order 1 per sample).
    np.testing.assert_allclose(to_np(single), double, rtol=0, atol=2e-4)
    assert abs(to_np(single) - double).max() > 0  # and they are not the double-precision values cast
    # A float64 matrix with single-precision data: double-precision frequencies, single-precision sum.
    mixed = nts.transform_spectrum_2d("hc2h", data32, shape, matrix, (1.5, 2.5))
    assert mixed.dtype == np.complex64
    np.testing.assert_allclose(to_np(mixed), double, rtol=0, atol=2e-5)
    # The matrix may be a nested sequence, or a host array with a device input.
    listed = nts.transform_spectrum_2d("hc2h", data32, shape, matrix.tolist(), [1.5, 2.5])
    np.testing.assert_array_equal(to_np(listed), to_np(mixed))


def test_errors(xp, rng):
    data = xp.asarray(stored(hermitian_spectrum(rng, (8, 9)), "h", 2))
    eye = np.eye(2)
    with pytest.raises(ValueError):  # the full shape given for a half layout
        nts.transform_spectrum_2d("f2h", data, (8, 9), eye)
    with pytest.raises(ValueError):  # an affine matrix
        nts.transform_spectrum_2d("h", data, (8, 9), np.eye(3))
    with pytest.raises(ValueError):  # a 3-D shift for a 2-D transform
        nts.transform_spectrum_2d("h", data, (8, 9), eye, (1.0, 2.0, 3.0))
    with pytest.raises(ValueError):  # matrices that do not broadcast to the output batch
        nts.transform_spectrum_2d("h", data[None], (1, 8, 9), xp.asarray(np.stack([eye, eye])))
    with pytest.raises(ValueError):
        nts.transform_spectrum("h", data, (8, 9), eye, rank=1)
    with pytest.raises(ValueError):  # the input needs the batch axes of the shape
        nts.transform_spectrum_2d("h", data, (2, 8, 9), eye)
