# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Convolution, correlation, polar grids, spectrum transforms and rotational averages against the
C++ library, through the oracle.

Skipped without NOA_ORACLE. Tolerances are those of noa's own tests of each function, scaled by
the largest value where the data is not of order one.
"""
import math

import numpy as np
import pytest
from conftest import _CUPY, to_np
from oracle import oracle_device, requires_oracle, run_oracle

from noa_python import fft as nf
from noa_python import signal as ns
from noa_python import xform as nx

pytestmark = [pytest.mark.oracle, requires_oracle]


def assert_close(got, expected, atol):
    """As assert_allclose with rtol=0, and the failure names the worst elements."""
    diff = abs(got - expected)
    if diff.max() > atol:
        worst = np.argwhere(diff > atol)[:12]
        lines = [f"{tuple(int(v) for v in i)}: got {got[tuple(i)]!r}, noa {expected[tuple(i)]!r}" for i in worst]
        raise AssertionError(f"{(diff > atol).sum()} of {diff.size} beyond {atol:g}, shape {got.shape}:\n" + "\n".join(lines))


def blobs(rng, shape, n=6):
    """A smooth real image: a few Gaussian blobs on a low noise floor. float32."""
    grids = np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape], indexing="ij")
    out = 0.05 * rng.normal(size=shape)
    for _ in range(n):
        centre = [rng.uniform(0.25 * s, 0.75 * s) for s in shape]
        sigma = rng.uniform(2.0, 5.0)
        out += np.exp(-sum((g - c) ** 2 for g, c in zip(grids, centre)) / (2 * sigma * sigma))
    return out.astype(np.float32)


@pytest.mark.parametrize("border", ["zero", "reflect"])
@pytest.mark.parametrize("shape,filter_shape,rank", [
    ((2, 1, 1, 61), (1, 1, 1, 5), 1),
    ((2, 1, 40, 45), (1, 1, 3, 5), 2),
    ((1, 1, 40, 45), (1, 1, 7, 7), 2),
    ((1, 18, 20, 22), (1, 3, 5, 3), 3),
])
def test_convolve_matches_noa(xp, tmp_path, rng, shape, filter_shape, rank, border):
    x = rng.normal(size=shape).astype(np.float32)
    kernel = rng.normal(size=filter_shape).astype(np.float32)
    (expected,), _ = run_oracle(
        tmp_path, "signal.convolve", [x, kernel], [shape], shape=shape, filter_shape=filter_shape, rank=rank,
        border=border,
    )
    got = ns.convolve(xp.asarray(x), xp.asarray(kernel.reshape(filter_shape[4 - rank:])), rank=rank, border=border)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-5 * abs(expected).max())


@pytest.mark.parametrize("mode", ["conventional", "phase", "double_phase", "mutual"])
@pytest.mark.parametrize("shape,rank", [((1, 1, 64, 72), 2), ((2, 1, 63, 65), 2), ((1, 24, 26, 28), 3)])
def test_cross_correlation_map_matches_noa(xp, tmp_path, rng, shape, rank, mode):
    lhs = np.stack([blobs(rng, shape[4 - rank:]) for _ in range(shape[0])]).reshape(shape)
    rhs = np.roll(lhs, (3, -2), axis=(-2, -1)) + 0.02 * rng.normal(size=shape).astype(np.float32)
    lhs_h, rhs_h = (to_np(nf.r2c(a, rank=rank, norm="ortho")) for a in (lhs, rhs))
    (expected,), _ = run_oracle(
        tmp_path, "signal.cross_correlation_map", [lhs_h, rhs_h], [shape], shape=shape, rank=rank, mode=mode,
        norm="ortho",
    )
    got = ns.cross_correlation_map(
        "h2fc", xp.asarray(lhs_h), xp.asarray(rhs_h), shape, rank=rank, mode=mode, ifft_norm="ortho"
    )
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=2e-4 * abs(expected).max())


@pytest.mark.parametrize("radius,maximum_lag", [(1, -1.0), (2, -1.0), (0, -1.0), (1, 8.0)])
@pytest.mark.parametrize("shape", [(64, 72), (63, 65), (24, 26, 28)])
def test_cross_correlation_peak_matches_noa(xp, tmp_path, rng, shape, radius, maximum_lag):
    rank = len(shape)
    centre = np.array(shape) // 2
    peak = centre + np.array([3.3, -2.6, 1.2][:rank])
    grids = np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape], indexing="ij")
    xmap = np.exp(-sum((g - c) ** 2 for g, c in zip(grids, peak)) / (2 * 2.5 * 2.5))
    xmap = (xmap + 0.01 * rng.normal(size=shape)).astype(np.float32)
    shape4 = (1,) * (4 - rank) + tuple(shape)
    (expected,), _ = run_oracle(
        tmp_path, "signal.cross_correlation_peak", [xmap.reshape(shape4)], [(rank + 1,)], shape=shape4, rank=rank,
        registration_radius=[radius] * rank, maximum_lag=[maximum_lag] * rank,
    )
    coordinate, value = ns.cross_correlation_peak(
        "fc2fc", xp.asarray(xmap), registration_radius=radius, maximum_lag=maximum_lag
    )
    np.testing.assert_allclose(to_np(coordinate), expected[:rank], rtol=0, atol=1e-3)
    np.testing.assert_allclose(float(to_np(value)), expected[rank], rtol=0, atol=1e-4)


POLAR_CASES = [
    ((1, 1, 64, 64), (1, 1, 90, 40), [32.0, 32.0], None, None),
    ((2, 1, 60, 70), (2, 1, 72, 33), [28.5, 36.25], [2.0, 27.0, 0], [0.3, 5.5, 1]),
]


@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "lanczos4"])
@pytest.mark.parametrize("shape,polar_shape,center,rho_range,phi_range", POLAR_CASES)
@pytest.mark.parametrize("direction", ["cartesian2polar", "polar2cartesian"])
def test_polar_matches_noa(xp, tmp_path, rng, direction, shape, polar_shape, center, rho_range, phi_range, interp):
    ranges = {}
    if rho_range is not None:
        ranges = dict(rho_range=rho_range, phi_range=phi_range)
    to_polar = direction == "cartesian2polar"
    in_shape, out_shape = (shape, polar_shape) if to_polar else (polar_shape, shape)
    x = np.stack([blobs(rng, in_shape[2:]) for _ in range(in_shape[0])]).reshape(in_shape)
    (expected,), _ = run_oracle(
        tmp_path, f"xform.{direction}", [x], [out_shape], shape=shape, polar_shape=polar_shape, center=center,
        interp=interp, **ranges,
    )
    options = {k: (v[0], v[1], bool(v[2])) for k, v in ranges.items()}
    function = nx.cartesian2polar if to_polar else nx.polar2cartesian
    got = to_np(function(xp.asarray(x), out_shape[2:], center, interp=interp, **options))
    diff = abs(got - expected)
    if interp == "nearest":
        assert (diff > 0).mean() < 5e-3  # a coordinate on a half may round either way
    else:
        assert diff.max() <= 1e-4


@pytest.mark.parametrize("interp", ["linear", "cubic", "lanczos4"])
@pytest.mark.parametrize("with_shift", [False, True])
@pytest.mark.parametrize("rank", [2, 3])
def test_transform_spectrum_matches_noa(xp, tmp_path, rng, rank, with_shift, interp):
    shape = (2, 1, 64, 64) if rank == 2 else (1, 64, 64, 64)
    x = np.stack([blobs(rng, shape[4 - rank:]) for _ in range(shape[0])]).reshape(shape)
    hc = to_np(nf.remap("h2hc", nf.r2c(x, rank=rank), shape, rank=rank))
    rotation = nx.rotate(math.radians(-27.0)) if rank == 2 else nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz")
    inverse = np.linalg.inv(rotation).astype(np.float32)
    shift = [1.5, -2.25, 3.0][:rank] if with_shift else None
    arguments = dict(shape=shape, matrix=[float(v) for v in inverse.ravel()], interp=interp, fftfreq_cutoff=0.45)
    if with_shift:
        arguments["shift"] = shift
    (expected,), _ = run_oracle(tmp_path, "xform.transform_spectrum", [hc], [hc.shape], **arguments)
    got = nx.transform_spectrum.transform_spectrum(
        "hc2h", xp.asarray(hc), shape, inverse, None if shift is None else np.asarray(shift, dtype=np.float32),
        rank=rank, interp=interp, fftfreq_cutoff=0.45,
    )
    assert_close(to_np(got), expected, 1e-4 * abs(hc).max())


@pytest.mark.parametrize("interp", ["nearest_fast", "linear_fast", "cubic_bspline_fast"])
@pytest.mark.parametrize("rank", [2, 3])
def test_transform_spectrum_of_a_texture_matches_noa(tmp_path, rng, rank, interp):
    """Both sides read the centred half spectrum through the texture hardware of the same device."""
    if oracle_device() != "gpu" or _CUPY is None:
        pytest.skip("needs noa on a GPU (NOA_ORACLE_DEVICE=gpu) and CuPy")
    shape = (1, 1, 64, 64) if rank == 2 else (1, 64, 64, 64)
    logical = shape[4 - rank:]
    x = blobs(rng, logical)
    hc = to_np(nf.remap("h2hc", nf.r2c(x, rank=rank), logical, rank=rank))
    rotation = nx.rotate(math.radians(-27.0)) if rank == 2 else nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz")
    inverse = np.linalg.inv(rotation).astype(np.float32)
    (expected,), _ = run_oracle(
        tmp_path, "xform.transform_spectrum", [hc.reshape(nf.rfft_shape(shape))], [nf.rfft_shape(shape)],
        shape=shape, matrix=[float(v) for v in inverse.ravel()], interp=interp, fftfreq_cutoff=0.45, texture=True,
    )
    expected = expected.reshape(hc.shape)
    texture = nx.Texture(_CUPY.asarray(hc), interp, rank=rank, border="zero", prefilter=False)
    assert texture.is_hardware
    got = to_np(nx.transform_spectrum.transform_spectrum(
        "hc2h", texture, logical, inverse, rank=rank, fftfreq_cutoff=0.45))
    diff = abs(got - expected)
    scale = abs(hc).max()
    # As for the real-space textures: a coordinate may differ by a rounding, and where that crosses
    # a step of the 8-bit lerp fraction (or a half, for nearest) the two differ by a step.
    assert (diff > 1e-4 * scale).mean() < 0.02
    if interp != "nearest_fast":
        assert diff.max() <= rank * 2 * scale / 256
    # Control: the plain method on the array is not what the hardware returns.
    plain = to_np(nx.transform_spectrum.transform_spectrum(
        "hc2h", _CUPY.asarray(hc), logical, inverse, rank=rank, interp=interp.replace("_fast", ""), fftfreq_cutoff=0.45))
    if interp != "nearest_fast":
        assert abs(plain - expected).mean() > abs(got - expected).mean()


@pytest.mark.parametrize("interp", ["linear", "cubic"])
@pytest.mark.parametrize("shape,polar_shape,ranges", [
    ((1, 1, 64, 64), (1, 1, 60, 33), {}),
    ((2, 1, 64, 70), (2, 1, 48, 30), dict(rho_range=[0.1, 0.35, 1], phi_range=[-1.0, 2.0, 0])),
])
def test_spectrum2polar_matches_noa(xp, tmp_path, rng, shape, polar_shape, ranges, interp):
    x = np.stack([blobs(rng, shape[2:]) for _ in range(shape[0])]).reshape(shape)
    power = abs(to_np(nf.r2c(x, rank=2, norm="ortho"))).astype(np.float32)
    (expected,), _ = run_oracle(
        tmp_path, "xform.spectrum2polar", [power], [polar_shape], shape=shape, polar_shape=polar_shape,
        interp=interp, **ranges,
    )
    options = {k: (v[0], v[1], bool(v[2])) for k, v in ranges.items()}
    got = nx.spectrum2polar("h2fc", xp.asarray(power), shape, polar_shape[2:], interp=interp, **options)
    # Left out: the rings within two samples of the highest frequency, where noa can read a sample
    # outside the spectrum (see test_transform_spectrum_matches_noa).
    rho = np.linspace(*(ranges["rho_range"][:2] if ranges else (0.0, 0.5)), polar_shape[-1])
    inside = rho * max(shape[2:]) < min(shape[2:]) / 2 - 2
    assert inside.sum() >= 0.8 * inside.size
    assert_close(to_np(got)[..., inside], expected[..., inside], 1e-4 * abs(power).max())


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("shape,rank,n_shells,ranges", [
    ((1, 1, 64, 64), 2, 33, {}),
    ((2, 1, 64, 70), 2, 33, {}),
    ((2, 1, 64, 64), 2, 20, dict(output_fftfreq=[0.1, 0.4, 1])),
    ((1, 30, 32, 34), 3, 16, {}),
])
def test_rotational_average_matches_noa(xp, tmp_path, rng, shape, rank, n_shells, ranges, average):
    x = np.stack([blobs(rng, shape[4 - rank:]) for _ in range(shape[0])]).reshape(shape)
    power = abs(to_np(nf.r2c(x, rank=rank, norm="ortho"))).astype(np.float32)
    out_shape = (shape[0], n_shells)
    arguments = dict(shape=shape, rank=rank, n_shells=n_shells, average=average, **ranges)
    (expected,), _ = run_oracle(tmp_path, "xform.rotational_average", [power], [out_shape], **arguments)
    (expected_weights,), _ = run_oracle(
        tmp_path, "xform.rotational_average", [power], [out_shape], quantity="weights", **arguments
    )
    options = {k: (v[0], v[1], bool(v[2])) for k, v in ranges.items()}
    spectra = xp.asarray(power[:, 0] if rank == 2 else power)
    logical = (shape[0],) + tuple(shape[2:]) if rank == 2 else shape
    got, weights = nx.rotational_average(
        "h2h", spectra, logical, rank=rank, n_shells=n_shells, average=average, **options
    )
    np.testing.assert_allclose(to_np(weights).reshape(out_shape), expected_weights, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        to_np(got).reshape(out_shape), expected, rtol=1e-4, atol=1e-5 * abs(expected).max()
    )


def test_insert_and_extract_rotation_matches_noa(xp, tmp_path, capsys):
    """The inputs of noa's "test rotation" case (one untilted slice, 11 output slices turned about z),
    against the library itself rather than its frozen reference file."""
    from noa_python.xform import fourier_project as fp

    input_shape, output_shape = (1, 256, 256), (11, 256, 256)
    angles = np.zeros((11, 3), dtype=np.float32)
    angles[:, 0] = np.radians(np.arange(11, dtype=np.float32) * 4 - 20)
    output_rotation = to_np(nx.euler2matrix(angles, axes="zyx", intrinsic=False)).astype(np.float32)
    slices = np.linspace(-100, 100, 256 * 129).astype(np.float32).reshape(1, 256, 129)
    (expected,), _ = run_oracle(
        tmp_path, "xform.insert_and_extract_central_slices_3d", [slices.reshape(1, 1, 256, 129)], [(11, 1, 256, 129)],
        shape=(1, 1, 256, 256), output_shape=(11, 1, 256, 256),
        input_rotation=[float(v) for v in np.eye(3).ravel()],
        output_rotations=[float(v) for v in output_rotation.ravel()],
        windowed_sinc=0.002, fftfreq_cutoff=0.498,
    )
    expected = expected.reshape(11, 256, 129)
    got = to_np(fp.insert_and_extract_central_slices_3d(
        "hc2hc", xp.asarray(slices), None, input_shape, output_shape,
        None, np.eye(3, dtype=np.float32), None, xp.asarray(output_rotation),
        input_windowed_sinc=(0.002,), fftfreq_cutoff=0.498))
    difference = np.abs(got - expected)
    with capsys.disabled():
        print(f"\n    insert_and_extract rotation vs the library ({xp.__name__}): largest difference "
              f"{difference.max():.3e}, elements beyond 1e-4: {(difference > 1e-4).sum()} of {difference.size}; "
              f"library output: largest {np.abs(expected).max():.3f}, non-zero {(expected != 0).mean():.3f}", end="")
        for index in np.argwhere(difference > 1e-4)[:40]:
            b, y, x = (int(v) for v in index)
            # Where the input slice is sampled: the output frequency turned by the slice's rotation
            # (the input slice is untilted), then negated if its x is negative (the half layout).
            source = output_rotation[b].astype(np.float64) @ np.array([0.0, y - 128, x])
            flipped = -source if source[2] < 0 else source
            print(f"\n      slice {b} ky {y - 128:+d} kx {x} radius {np.hypot(y - 128, x):.2f} "
                  f"library {expected[b, y, x]:.6f} port {got[b, y, x]:.6f} "
                  f"source (z, y, x) ({source[0]:+.4f}, {source[1]:+.4f}, {source[2]:+.4f}) "
                  f"flipped (y, x) ({flipped[1]:+.4f}, {flipped[2]:+.4f})", end="")
    # The comparison is not of two empty arrays: most elements are inside the cutoff and of order 100.
    assert np.abs(expected).max() > 50 and (expected != 0).mean() > 0.5
    # noa's own criterion for this case (its "allclose_abs_safe"): within 1e-4 absolutely, or relative to
    # the larger of the two values. The CPU library and the port agree absolutely; the CUDA library
    # rounds differently and is up to 7.5e-4 away on values of order 100, which the relative test accepts.
    assert (difference <= 1e-4 * np.maximum(1.0, np.maximum(np.abs(got), np.abs(expected)))).all()


# -- median filter, real-space projections and central slices ----------------------------------------------------


def _rotations(rng, n):
    """n random rotation matrices, float32, in (z, y, x) order."""
    from noa_python.xform.quaternion import quaternion2matrix

    q = rng.normal(size=(n, 4))
    return to_np(quaternion2matrix(q / np.linalg.norm(q, axis=1, keepdims=True))).astype(np.float32)


def _tilts(n, shape, inverse=False):
    """4x4 matrices of n tilts about y through the centre of a (D, H, W) volume, float32."""
    centre = np.array([s // 2 for s in shape], dtype=np.float64)
    out = np.zeros((n, 4, 4))
    for i, angle in enumerate(np.deg2rad(np.linspace(-60, 60, n))):
        c, s = math.cos(angle), math.sin(angle) * (-1 if inverse else 1)
        rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        out[i, :3, :3], out[i, :3, 3], out[i, 3, 3] = rotation, centre - rotation @ centre, 1
    return out.astype(np.float32)


def _flat(matrices):
    return [float(v) for v in np.asarray(matrices).ravel()]


def _spectrum(rng, shape):
    """A random centred half spectrum of the logical BDHW shape, complex64."""
    physical = tuple(shape[:-1]) + (shape[-1] // 2 + 1,)
    return (rng.normal(size=physical) + 1j * rng.normal(size=physical)).astype(np.complex64)


@pytest.mark.parametrize("border", ["zero", "reflect"])
@pytest.mark.parametrize("shape,rank,window", [
    ((2, 1, 1, 61), 1, 7), ((2, 1, 40, 45), 2, 5), ((1, 18, 20, 22), 3, 3),
])
def test_median_filter_matches_noa(xp, tmp_path, rng, shape, rank, window, border):
    x = rng.normal(size=shape).astype(np.float32)
    (expected,), _ = run_oracle(
        tmp_path, "signal.median_filter", [x], [shape], shape=shape, rank=rank, window_size=window, border=border)
    got = ns.median_filter(xp.asarray(x), window, rank=rank, border=border)
    np.testing.assert_array_equal(to_np(got), expected)  # the median is one of the inputs


@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_backward_project_matches_noa(xp, tmp_path, rng, interp):
    volume, n = (20, 48, 44), 7
    images = np.stack([blobs(rng, volume[1:]) for _ in range(n)])
    matrices = _tilts(n, volume)
    (expected,), _ = run_oracle(
        tmp_path, "xform.backward_project_3d", [images[:, None]], [volume], shape=(n, 1) + volume[1:],
        output_shape=(1,) + volume, matrices=_flat(matrices), interp=interp)
    got = nx.backward_project_3d(xp.asarray(images), xp.asarray(matrices), volume, interp=interp)
    assert abs(expected).max() > 1
    assert_close(to_np(got), expected, 1e-4 * abs(expected).max())


@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_forward_project_matches_noa(xp, tmp_path, rng, interp):
    shape, n = (20, 48, 44), 7
    volume = blobs(rng, shape)
    matrices = _tilts(n, shape, inverse=True)
    window = max(nx.forward_projection_window_size(shape, m) for m in matrices)
    (expected,), _ = run_oracle(
        tmp_path, "xform.forward_project_3d", [volume[None]], [(n,) + shape[1:]], shape=(1,) + shape,
        output_shape=(n, 1) + shape[1:], matrices=_flat(matrices), window=window, interp=interp)
    got = nx.forward_project_3d(xp.asarray(volume), xp.asarray(matrices), window, interp=interp)
    assert abs(expected).max() > 1
    assert_close(to_np(got), expected, 1e-4 * abs(expected).max())


# The cutoff falls between grid frequencies, so that rounding cannot move an element across it.
@pytest.mark.parametrize("kind", ["insert", "rasterize", "extract"])
def test_central_slices_match_noa(xp, tmp_path, rng, kind):
    from noa_python.xform import fourier_project as fp

    slices, volume, rotations = (9, 32, 32), (32, 32, 32), _rotations(rng, 9)
    source, target = (volume, slices) if kind == "extract" else (slices, volume)

    def bdhw(shape):
        return (shape[0], 1) + shape[1:] if shape is slices else (1,) + shape

    x = _spectrum(rng, source)
    if kind == "rasterize":
        # noa inserts -value, not conj(value), for a frequency with x < 0: the real part has the wrong sign. The two
        # are the same for imaginary values, with which everything else is compared.
        x = (1j * x.imag).astype(np.complex64)
    (expected,), _ = run_oracle(
        tmp_path, f"xform.{kind}_central_slices_3d", [x.reshape(bdhw(source)[:3] + (17,))], [target[:2] + (17,)],
        shape=bdhw(source), output_shape=bdhw(target), rotations=_flat(rotations), fftfreq_cutoff=0.45)
    got = getattr(fp, f"{kind}_central_slices_3d")(
        "hc2hc", xp.asarray(x), None, source, target, None, xp.asarray(rotations), fftfreq_cutoff=0.45)
    assert (expected != 0).mean() > 0.1
    assert_close(to_np(got), expected, 1e-4 * abs(expected).max())


def test_insert_and_extract_with_many_rotations_matches_noa(xp, tmp_path, rng):
    from noa_python.xform import fourier_project as fp

    source, target = (9, 32, 32), (4, 32, 32)
    r_in, r_out = _rotations(rng, 9), _rotations(rng, 4)
    x = _spectrum(rng, source)
    (expected,), _ = run_oracle(
        tmp_path, "xform.insert_and_extract_central_slices_3d", [x[:, None]], [(4, 32, 17)], shape=(9, 1, 32, 32),
        output_shape=(4, 1, 32, 32), input_rotation=_flat(r_in), output_rotations=_flat(r_out), fftfreq_cutoff=0.45)
    got = fp.insert_and_extract_central_slices_3d(
        "hc2hc", xp.asarray(x), None, source, target, None, xp.asarray(r_in), None, xp.asarray(r_out),
        fftfreq_cutoff=0.45)
    assert (expected != 0).mean() > 0.1
    assert_close(to_np(got), expected, 1e-4 * abs(expected).max())
