# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernels of the real-space projections give the arrays the NumPy expressions give. Needs a GPU."""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python.xform import project as npj

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
INTERPS = ["nearest", "linear", "cubic", "cubic_bspline"]


def data(rng, shape, dtype):
    x = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=shape)
    return x.astype(dtype)


def affine(rng, lead, shape, coord, spread=0.25):
    """4x4 matrices near the identity about the centre of ``shape``, so that part of the output is
    out of bounds and part is not."""
    m = np.zeros(lead + (4, 4))
    m[..., :3, :3] = np.eye(3) + spread * rng.normal(size=lead + (3, 3))
    centre = np.array([s / 2 for s in shape])
    m[..., :3, 3] = centre - m[..., :3, :3] @ centre + rng.normal(size=lead + (3,))
    m[..., 3, 3] = 1
    return m.astype(coord)


def same(on_gpu, on_cpu):
    assert on_gpu.dtype == on_cpu.dtype and on_gpu.shape == on_cpu.shape
    np.testing.assert_array_equal(to_np(on_gpu), on_cpu)


@pytest.mark.parametrize("coord", [np.float32, np.float64])
@pytest.mark.parametrize("interp", INTERPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_backward_is_the_same_on_both_backends(rng, dtype, interp, coord):
    images = data(rng, (2, 3, 9, 11), dtype)
    volume_shape = (5, 8, 10)
    matrices = affine(rng, (2, 3), volume_shape, coord)
    for given in (matrices, matrices[:, :, 1:3], matrices[0, 0], matrices[0, 0, 1:3]):
        on_cpu = npj.backward_project_3d(images, given, volume_shape, interp=interp)
        on_device = given if given.ndim == 2 else _CUPY.asarray(given)
        same(npj.backward_project_3d(_CUPY.asarray(images), on_device, volume_shape, interp=interp), on_cpu)


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_backward_added_to_a_volume_is_the_same_on_both_backends(rng, dtype):
    volume_shape = (4, 7, 6)
    images = data(rng, (1, 3, 9, 11), dtype)
    existing = data(rng, (2,) + volume_shape, dtype)
    matrix = affine(rng, (), volume_shape, np.float32)
    on_cpu = npj.backward_project_3d(images, matrix, volume_shape, add_to_output=True, output_volume=existing)
    kept = _CUPY.asarray(existing)
    on_gpu = npj.backward_project_3d(_CUPY.asarray(images), matrix, volume_shape, add_to_output=True,
                                     output_volume=kept)
    same(on_gpu, on_cpu)
    np.testing.assert_array_equal(to_np(kept), existing)  # not modified


@pytest.mark.parametrize("block_points", [None, 150, 1])
@pytest.mark.parametrize("coord", [np.float32, np.float64])
@pytest.mark.parametrize("interp", INTERPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_forward_is_the_same_on_both_backends(rng, monkeypatch, dtype, interp, coord, block_points):
    """With a small block the steps along the projection axis are summed in several partial sums."""
    if block_points is not None:
        monkeypatch.setattr(npj, "_BLOCK_POINTS", block_points)
    volume_shape = (6, 9, 11)
    volume = data(rng, (2,) + volume_shape, dtype)
    matrices = affine(rng, (2, 3), volume_shape, coord)
    window = max(npj.forward_projection_window_size(volume_shape, m) for m in matrices.reshape(-1, 4, 4))
    for given, image_shape in ((matrices, (7, 10)), (matrices[:, :, :3], None), (matrices[0, 0], (8, 5))):
        on_cpu = npj.forward_project_3d(volume, given, window, image_shape=image_shape, interp=interp)
        on_device = given if given.ndim == 2 else _CUPY.asarray(given)
        on_gpu = npj.forward_project_3d(_CUPY.asarray(volume), on_device, window, image_shape=image_shape,
                                        interp=interp)
        same(on_gpu, on_cpu)


def test_forward_added_to_images_is_the_same_on_both_backends(rng):
    volume_shape = (6, 9, 11)
    volume = data(rng, (1,) + volume_shape, np.float32)
    matrices = affine(rng, (2, 3), volume_shape, np.float32)
    existing = data(rng, (2, 3, 7, 10), np.float32)
    on_cpu = npj.forward_project_3d(volume, matrices, 9, image_shape=(7, 10), add_to_output=True,
                                    output_images=existing)
    kept = _CUPY.asarray(existing)
    on_gpu = npj.forward_project_3d(_CUPY.asarray(volume), _CUPY.asarray(matrices), 9, image_shape=(7, 10),
                                    add_to_output=True, output_images=kept)
    same(on_gpu, on_cpu)
    np.testing.assert_array_equal(to_np(kept), existing)


@pytest.mark.parametrize("block_points", [None, 150])
@pytest.mark.parametrize("coord", [np.float32, np.float64])
@pytest.mark.parametrize("interp", INTERPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_is_the_same_on_both_backends(rng, monkeypatch, dtype, interp, coord, block_points):
    if block_points is not None:
        monkeypatch.setattr(npj, "_BLOCK_POINTS", block_points)
    volume_shape = (6, 9, 11)
    images = data(rng, (2, 3, 9, 11), dtype)
    backward = affine(rng, (2, 3), volume_shape, coord)
    forward = affine(rng, (2, 4), volume_shape, coord)
    window = max(npj.forward_projection_window_size(volume_shape, m) for m in forward.reshape(-1, 4, 4))
    for b, f in ((backward, forward), (backward[:, :, 1:3], forward[:, :, :3]), (backward[0, 0], forward)):
        on_cpu = npj.backward_and_forward_project_3d(images, volume_shape, b, f, window, image_shape=(7, 10),
                                                     interp=interp)
        b_device = b if b.ndim == 2 else _CUPY.asarray(b)
        on_gpu = npj.backward_and_forward_project_3d(_CUPY.asarray(images), volume_shape, b_device,
                                                     _CUPY.asarray(f), window, image_shape=(7, 10), interp=interp)
        same(on_gpu, on_cpu)


def test_control_the_comparison_sees_one_unit_in_the_last_place(rng):
    """The comparison is exact: the next representable value is a difference."""
    images = data(rng, (3, 9, 11), np.float32)
    matrix = affine(rng, (), (5, 8, 10), np.float32)
    on_cpu = npj.backward_project_3d(images, matrix, (5, 8, 10))
    on_gpu = to_np(npj.backward_project_3d(_CUPY.asarray(images), matrix, (5, 8, 10)))
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(np.nextafter(on_gpu, np.float32(np.inf)), on_cpu)
