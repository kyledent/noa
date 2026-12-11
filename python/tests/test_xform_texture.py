# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Textures. Where no texture hardware is used the result is that of the plain method, to the
bit; where it is, the result is within what 8-bit lerp fractions allow, and exact where the
fractions are multiples of 1/256."""
import math

import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import xform as nx

needs_gpu = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

HARDWARE_BORDERS = ["zero", "clamp", "periodic", "mirror"]
FAST = ["nearest_fast", "linear_fast", "cubic_bspline_fast"]


def sample(rng, shape, dtype=np.float32):
    x = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=shape)
    return x.astype(dtype)


def rotation(rank, dtype=np.float32):
    spatial = (37, 41) if rank == 2 else (17, 19, 23)
    center = np.array(spatial, dtype=np.float64) // 2
    linear = nx.rotate(math.radians(33.0)) if rank == 2 else nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz")
    forward = (
        nx.translate(center) @ nx.translate(np.array([1.5, -2.25, 3.0][:rank]))
        @ nx.affine(linear) @ nx.affine(nx.scale(np.array([0.9, 1.1, 1.2][:rank]))) @ nx.translate(-center)
    )
    return spatial, np.linalg.inv(forward)[:rank].astype(dtype)


def translation(rank, shift):
    matrix = np.zeros((rank, rank + 1), dtype=np.float32)
    matrix[:, :rank] = np.eye(rank)
    matrix[:, rank] = shift
    return matrix


def function(rank):
    return nx.transform_2d if rank == 2 else nx.transform_3d


@pytest.mark.parametrize("border", ["zero", "value", "clamp", "periodic", "mirror", "reflect"])
@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "cubic_bspline", "lanczos4", "cubic_fast",
                                    "lanczos6_fast"])
@pytest.mark.parametrize("rank", [2, 3])
def test_texture_without_hardware_is_the_plain_method(xp, rng, rank, interp, border):
    spatial, inverse = rotation(rank)
    x = xp.asarray(sample(rng, spatial))
    texture = nx.Texture(x, interp, rank=rank, border=border, cvalue=1.3, prefilter=False)
    assert not texture.is_hardware
    got = function(rank)(texture, inverse, interp="lanczos8", border="zero")  # ignored: the texture's are used
    plain = function(rank)(x, inverse, interp=nx.Interp.parse(interp).erase_fast(), border=border, cvalue=1.3)
    np.testing.assert_array_equal(to_np(got), to_np(plain))


@pytest.mark.parametrize("interp", FAST)
@pytest.mark.parametrize("border", ["value", "reflect"])
def test_fast_methods_with_a_software_border_are_the_plain_methods(xp, rng, interp, border):
    spatial, inverse = rotation(2)
    x = xp.asarray(sample(rng, spatial))
    texture = nx.Texture(x, interp, rank=2, border=border, cvalue=-0.7, prefilter=False)
    assert not texture.is_hardware
    plain = nx.transform_2d(x, inverse, interp=nx.Interp.parse(interp).erase_fast(), border=border, cvalue=-0.7)
    np.testing.assert_array_equal(to_np(nx.transform_2d(texture, inverse)), to_np(plain))


@pytest.mark.parametrize("rank", [2, 3])
def test_texture_prefilters_a_copy(xp, rng, rank):
    spatial, inverse = rotation(rank)
    x = xp.asarray(sample(rng, spatial))
    before = to_np(x).copy()
    texture = nx.Texture(x, "cubic_bspline", rank=rank)
    np.testing.assert_array_equal(to_np(x), before)
    plain = function(rank)(nx.cubic_bspline_prefilter(x, rank=rank), inverse, interp="cubic_bspline")
    np.testing.assert_array_equal(to_np(function(rank)(texture, inverse)), to_np(plain))


def test_texture_refusals(xp, rng):
    x = xp.asarray(sample(rng, (9, 11)))
    with pytest.raises(ValueError):
        nx.Texture(x, "linear", rank=1)
    with pytest.raises(ValueError):
        nx.Texture(x, "linear", rank=3)
    with pytest.raises(ValueError):
        nx.Texture(x, "linear", rank=2, border="nothing")
    with pytest.raises(TypeError):
        nx.Texture(x.astype(np.int32), "linear", rank=2)
    with pytest.raises(ValueError):
        nx.transform_3d(nx.Texture(x, "linear", rank=2), translation(3, 0.0))


@needs_gpu
def test_gpu_texture_refusals(rng):
    with pytest.raises(TypeError):
        nx.Texture(_CUPY.asarray(sample(rng, (9, 11), np.float64)), "linear_fast", rank=2)
    with pytest.raises(ValueError):
        nx.Texture(_CUPY.asarray(sample(rng, (2, 5, 9, 11))), "linear_fast", rank=3)
    nx.Texture(_CUPY.asarray(sample(rng, (1, 5, 9, 11))), "linear_fast", rank=3)  # a batch of one is no batch


@needs_gpu
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("border", HARDWARE_BORDERS)
@pytest.mark.parametrize("interp", ["nearest_fast", "linear_fast"])
@pytest.mark.parametrize("rank", [2, 3])
def test_hardware_fetch_is_exact_on_representable_fractions(rng, rank, interp, border, dtype):
    """A shift by a multiple of 1/256 has lerp fractions the texture unit holds exactly, and it
    reads outside the array on one side: the borders are exercised too."""
    spatial = (21, 26) if rank == 2 else (9, 12, 14)
    x = sample(rng, spatial, dtype)
    inverse = translation(rank, np.array([-3.25, 2.75, 5.5][:rank], dtype=np.float32) if interp == "linear_fast"
                          else np.array([-3.25, 2.75, 5.125][:rank], dtype=np.float32))
    texture = nx.Texture(_CUPY.asarray(x), interp, rank=rank, border=border)
    assert texture.is_hardware
    got = to_np(function(rank)(texture, inverse))
    plain = function(rank)(x, inverse, interp=nx.Interp.parse(interp).erase_fast(), border=border)
    assert got.dtype == plain.dtype and got.shape == plain.shape
    np.testing.assert_allclose(got, plain, rtol=0, atol=2e-6 * abs(x).max())


@needs_gpu
@pytest.mark.parametrize("coord_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("border", HARDWARE_BORDERS)
@pytest.mark.parametrize("interp", FAST)
@pytest.mark.parametrize("rank", [2, 3])
def test_hardware_methods_are_close_to_the_plain_ones(rng, rank, interp, border, coord_dtype):
    spatial, inverse = rotation(rank, coord_dtype)
    x = sample(rng, spatial)
    texture = nx.Texture(_CUPY.asarray(x), interp, rank=rank, border=border, prefilter=False)
    assert texture.is_hardware
    got = to_np(function(rank)(texture, inverse))
    plain = function(rank)(x, inverse, interp=nx.Interp.parse(interp).erase_fast(), border=border)
    diff = abs(got - plain)
    peak = abs(x).max()
    if interp == "nearest_fast":
        assert (diff > 0).mean() < 5e-3  # a coordinate on a half, or a rounding apart, picks the other sample
    else:
        # A fraction is off by up to 1/256 between two samples that differ by up to 2 * peak, per axis.
        assert diff.max() <= rank * 2 * peak / 256
        assert diff.max() > 0  # and the hardware was used: the plain kernel would give no difference at all
        assert np.median(diff) < peak / 256


@needs_gpu
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("interp", FAST)
def test_hardware_texture_batches(rng, interp, dtype):
    """Layers: a batch of arrays with one matrix, with one matrix each, and one array under several matrices."""
    x = sample(rng, (3, 21, 26), dtype)
    # No coordinate on a half for nearest: with normalized coordinates the texture unit may take either sample.
    half = 0.25 if interp == "nearest_fast" else 0.5
    shifts = np.array([[-3.25, 2.75], [1.0 + half, -0.25], [0.0, 4.0]], dtype=np.float32)
    matrices = np.stack([translation(2, s) for s in shifts])
    plain_interp = nx.Interp.parse(interp).erase_fast()
    tolerance = 2e-6 * abs(x).max() if interp != "cubic_bspline_fast" else 4 * abs(x).max() / 256

    def close(got, expected):
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=tolerance)

    texture = nx.Texture(_CUPY.asarray(x), interp, rank=2, border="periodic", prefilter=False)
    close(nx.transform_2d(texture, matrices[0]), nx.transform_2d(x, matrices[0], interp=plain_interp, border="periodic"))
    close(nx.transform_2d(texture, _CUPY.asarray(matrices)),
          nx.transform_2d(x, matrices, interp=plain_interp, border="periodic"))
    one = nx.Texture(_CUPY.asarray(x[1:2]), interp, rank=2, border="periodic", prefilter=False)
    close(nx.transform_2d(one, _CUPY.asarray(matrices)),
          nx.transform_2d(x[1:2], matrices, interp=plain_interp, border="periodic"))
    unbatched = nx.Texture(_CUPY.asarray(x[2]), interp, rank=2, border="periodic", prefilter=False)
    got = nx.transform_2d(unbatched, matrices[2], output_shape=(8, 30))
    assert got.shape == (8, 30)
    close(got, nx.transform_2d(x[2], matrices[2], interp=plain_interp, border="periodic", output_shape=(8, 30)))


@needs_gpu
def test_bspline_fast_interpolates_through_the_samples(rng):
    """With the prefilter, the fast B-spline returns the samples at the samples (identity transform)."""
    x = sample(rng, (24, 28))
    texture = nx.Texture(_CUPY.asarray(x), "cubic_bspline_fast", rank=2, border="mirror")
    got = to_np(nx.transform_2d(texture, translation(2, 0.0)))
    np.testing.assert_allclose(got, x, rtol=0, atol=6 * abs(x).max() / 256)
