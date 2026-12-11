# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""noa_python.signal and noa_python.xform against the C++ library, through the oracle.

Skipped without NOA_ORACLE. The spectrum operations use the ``h`` layout, which is what the
oracle fixes. Tolerances are noa's own, from the C++ tests of each function.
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

CTF = dict(pixel_size=1.5, defocus=2.5, voltage=200.0, amplitude=0.05, cs=2.7, phase_shift=0.25, bfactor=-20.0)
SHAPES = [((1, 1, 64, 72), 2), ((2, 1, 63, 65), 2), ((1, 32, 36, 40), 3)]


def spectrum(rng, shape, rank):
    """The half transform of a noise array: complex64, physical shape rfft_shape(shape)."""
    x = rng.normal(size=shape).astype(np.float32)
    return to_np(nf.r2c(x, rank=rank))


@pytest.mark.parametrize("shape,rank", SHAPES)
def test_ctf_isotropic_matches_noa(xp, tmp_path, rng, shape, rank):
    ctf = ns.CTFIsotropic(**CTF, scale=1.0, dtype=np.float64)
    (expected,), _ = run_oracle(tmp_path, "signal.ctf_isotropic", [], [nf.rfft_shape(shape)], shape=shape, rank=rank, **CTF)
    got = ns.ctf_isotropic("h", None, shape, ctf, rank=rank, dtype=np.float32, xp=xp)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-4)
    h = spectrum(rng, shape, rank)
    (expected,), _ = run_oracle(tmp_path, "signal.ctf_isotropic", [h], [h.shape], shape=shape, rank=rank, **CTF)
    got = ns.ctf_isotropic("h", xp.asarray(h), shape, ctf, rank=rank)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-4 * abs(h).max())


@pytest.mark.parametrize("angle", [0.0, math.radians(30.0)])
def test_ctf_anisotropic_matches_noa(xp, tmp_path, angle):
    shape, parameters = (1, 1, 64, 72), dict(CTF, pixel_size=[1.5, 1.4], defocus=[2.5, 0.3, angle])
    ctf = ns.CTFAnisotropic(
        (1.5, 1.4), ns.DefocusAstigmatic(2.5, 0.3, angle), CTF["voltage"], CTF["amplitude"], CTF["cs"],
        CTF["phase_shift"], CTF["bfactor"], 1.0, dtype=np.float64,
    )
    (expected,), _ = run_oracle(
        tmp_path, "signal.ctf_anisotropic", [], [nf.rfft_shape(shape)], shape=shape, rank=2, **parameters
    )
    got = ns.ctf_anisotropic("h", None, shape, ctf, rank=2, dtype=np.float32, xp=xp)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("op,cutoff,width", [
    ("lowpass", [0.35], [0.1]), ("lowpass", [0.5], [0.0]), ("highpass", [0.2], [0.1]),
    ("bandpass", [0.2, 0.45], [0.1, 0.05]), ("bandpass", [0.1, 0.3], [0.0, 0.1]),
])
@pytest.mark.parametrize("shape,rank", SHAPES)
def test_pass_filters_match_noa(xp, tmp_path, rng, shape, rank, op, cutoff, width):
    functions = {"lowpass": ns.lowpass_3d, "highpass": ns.highpass_3d, "bandpass": ns.bandpass_3d}
    pass_ = (
        ns.Bandpass(cutoff[0], width[0], cutoff[1], width[1]) if op == "bandpass" else ns.Lowpass(cutoff[0], width[0])
    )
    (expected,), _ = run_oracle(
        tmp_path, f"signal.{op}", [], [nf.rfft_shape(shape)], shape=shape, cutoff=cutoff, width=width
    )
    got = functions[op]("h", None, shape, pass_, dtype=np.float32, xp=xp)
    # 1e-6 holds against the CPU build; the CUDA build's cosine differs by up to 1.02e-6 on a few samples.
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=2e-6)
    h = spectrum(rng, shape, 3)
    (expected,), _ = run_oracle(tmp_path, f"signal.{op}", [h], [h.shape], shape=shape, cutoff=cutoff, width=width)
    got = functions[op]("h", xp.asarray(h), shape, pass_)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=2e-6 * abs(h).max())


@pytest.mark.parametrize("shape,shift", [
    ((1, 1, 64, 71), [-32.0, 25.0]), ((1, 1, 125, 126), [12.75, -32.51]), ((1, 1, 64, 128), [32.0, 64.0]),
    ((1, 32, 36, 40), [-11.1, 2.3, 5.4]), ((1, 32, 36, 40), [16.0, 18.0, 20.0]),
])
def test_phase_shift_matches_noa(xp, tmp_path, rng, shape, shift):
    rank = len(shift)
    h = spectrum(rng, shape, rank)
    (expected,), _ = run_oracle(tmp_path, "signal.phase_shift", [h], [h.shape], shape=shape, shift=shift)
    function = ns.phase_shift_2d if rank == 2 else ns.phase_shift_3d
    got = function("h", xp.asarray(h), shape, np.asarray(shift, dtype=np.float32))
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-4 * abs(h).max())


@pytest.mark.parametrize("norm", ["forward", "ortho", "backward"])
@pytest.mark.parametrize("shape,rank", SHAPES)
def test_standardize_ifft_matches_noa(xp, tmp_path, rng, shape, rank, norm):
    h = spectrum(rng, shape, rank)
    (expected,), _ = run_oracle(
        tmp_path, "signal.standardize_ifft", [h], [h.shape], shape=shape, rank=rank, norm=norm
    )
    got = ns.standardize_ifft("h", xp.asarray(h), shape, rank=rank, norm=norm)
    # One float32 sum of N energies and a division: relative agreement at 1e-5 of the largest term.
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-5 * abs(expected).max())


@pytest.mark.parametrize("shape,rank", [((1, 1, 48, 52), 2), ((3, 1, 47, 13), 2), ((1, 20, 22, 24), 3)])
def test_prefilter_matches_noa(xp, tmp_path, rng, shape, rank):
    x = rng.normal(size=shape).astype(np.float32)
    (expected,), _ = run_oracle(tmp_path, "xform.cubic_bspline_prefilter", [x], [shape], shape=shape, rank=rank)
    got = nx.cubic_bspline_prefilter(xp.asarray(x), rank=rank)
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=2e-5)


@pytest.mark.parametrize("border", ["zero", "value", "clamp", "periodic", "mirror", "reflect"])
@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "cubic_bspline", "lanczos4", "lanczos6", "lanczos8"])
@pytest.mark.parametrize("rank", [2, 3])
def test_transform_matches_noa(xp, tmp_path, rng, rank, interp, border):
    shape = (1, 1, 48, 52) if rank == 2 else (1, 20, 22, 24)
    center = np.array(shape[4 - rank:], dtype=np.float64) // 2
    rotation = nx.rotate(math.radians(33.0)) if rank == 2 else nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz")
    forward = (
        nx.translate(center)
        @ nx.translate(np.array([1.5, -2.25, 3.0][:rank]))
        @ nx.affine(rotation)
        @ nx.affine(nx.scale(np.array([0.9, 1.1, 1.2][:rank])))
        @ nx.translate(-center)
    )
    inverse = np.linalg.inv(forward)[:rank].astype(np.float32)
    x = rng.normal(size=shape).astype(np.float32)
    if interp == "cubic_bspline":
        x = to_np(nx.cubic_bspline_prefilter(x, rank=rank))  # the same prefiltered input for both sides
    (expected,), _ = run_oracle(
        tmp_path, "xform.transform", [x], [shape], shape=shape, matrix=[float(v) for v in inverse.ravel()],
        interp=interp, border=border, cvalue=1.3,
    )
    function = nx.transform_2d if rank == 2 else nx.transform_3d
    got = to_np(function(xp.asarray(x[0, 0] if rank == 2 else x[0]), inverse, interp=interp, border=border, cvalue=1.3))
    diff = abs(got - expected.reshape(got.shape))
    if interp == "nearest":
        assert (diff > 0).mean() < 2e-3  # a coordinate on a half may round either way
    else:
        assert diff.max() <= 1e-4


@pytest.mark.parametrize("border", ["zero", "clamp", "periodic", "mirror"])
@pytest.mark.parametrize("interp", ["nearest_fast", "linear_fast", "cubic_bspline_fast"])
@pytest.mark.parametrize("rank", [2, 3])
def test_transform_of_a_texture_matches_noa(tmp_path, rng, rank, interp, border):
    """Both sides read through the texture hardware of the same device."""
    if oracle_device() != "gpu" or _CUPY is None:
        pytest.skip("needs noa on a GPU (NOA_ORACLE_DEVICE=gpu) and CuPy")
    shape = (1, 1, 48, 52) if rank == 2 else (1, 20, 22, 24)
    center = np.array(shape[4 - rank:], dtype=np.float64) // 2
    rotation = nx.rotate(math.radians(33.0)) if rank == 2 else nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz")
    forward = (
        nx.translate(center)
        @ nx.translate(np.array([1.5, -2.25, 3.0][:rank]))
        @ nx.affine(rotation)
        @ nx.affine(nx.scale(np.array([0.9, 1.1, 1.2][:rank])))
        @ nx.translate(-center)
    )
    inverse = np.linalg.inv(forward)[:rank].astype(np.float32)
    x = rng.normal(size=shape).astype(np.float32)
    (expected,), _ = run_oracle(
        tmp_path, "xform.transform", [x], [shape], shape=shape, matrix=[float(v) for v in inverse.ravel()],
        interp=interp, border=border, texture=True,
    )
    texture = nx.Texture(_CUPY.asarray(x[0, 0] if rank == 2 else x[0]), interp, rank=rank, border=border, prefilter=False)
    assert texture.is_hardware
    got = to_np((nx.transform_2d if rank == 2 else nx.transform_3d)(texture, inverse))
    diff = abs(got - expected.reshape(got.shape))
    # noa's kernel contracts multiply-adds, so a coordinate may differ by a rounding: where that
    # crosses a step of the 8-bit lerp fraction (or a half, for nearest) the two differ by a step.
    assert (diff > 1e-4).mean() < 0.02
    if interp != "nearest_fast":
        assert diff.max() <= rank * 2 * abs(x).max() / 256
