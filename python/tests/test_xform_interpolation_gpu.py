# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernel of the interpolator against the NumPy array expressions. Needs a GPU.

Every method but Lanczos has to give the same array on both backends. The Lanczos weights take a
sine and a cosine, which the device may round differently: those agree to a few hundred rounding errors of the largest sample.
"""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import xform as nx

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

INTERPS = ["nearest", "linear", "cubic", "cubic_bspline", "lanczos4", "lanczos6", "lanczos8"]
BORDERS = ["zero", "value", "clamp", "periodic", "mirror", "reflect"]


def compare(on_gpu, on_cpu, interp, peak):
    assert on_gpu.dtype == on_cpu.dtype and on_gpu.shape == on_cpu.shape
    if interp.startswith("lanczos"):
        eps = np.finfo(on_cpu.real.dtype).eps
        np.testing.assert_allclose(to_np(on_gpu), on_cpu, rtol=0, atol=256 * eps * peak)
    else:
        np.testing.assert_array_equal(to_np(on_gpu), on_cpu)


@pytest.mark.parametrize("coord_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("interp", INTERPS)
@pytest.mark.parametrize("shape,n", [((23,), 1), ((3, 17), 1), ((14, 19), 2), ((2, 3, 9, 1), 2), ((7, 9, 11), 3),
                                     ((2, 6, 1, 8), 3)])
def test_interpolate_is_the_same_on_both_backends(rng, shape, n, interp, border, dtype, coord_dtype):
    x = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=shape)
    x = x.astype(dtype)
    spatial = np.array(shape[len(shape) - n:])
    # Points inside, on the samples, on the edges and several windows outside.
    coordinates = rng.uniform(-2.5 * spatial - 3, 3.5 * spatial + 3, size=(5, 41, n))
    coordinates[0, :20] = np.round(coordinates[0, :20])
    coordinates[1, :20] = np.round(coordinates[1, :20] * 2) / 2
    coordinates[2] = rng.uniform(0, spatial - 1, size=(41, n))
    coordinates = coordinates.astype(coord_dtype)
    options = dict(interp=interp, border=border, cvalue=1.5)
    on_cpu = nx.interpolate(x, coordinates, **options)
    on_gpu = nx.interpolate(_CUPY.asarray(x), _CUPY.asarray(coordinates), **options)
    compare(on_gpu, on_cpu, interp, abs(x).max())


@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic_bspline", "lanczos6"])
@pytest.mark.parametrize("in_batch,coord_batch", [((3,), (3,)), ((1,), (4,)), ((4,), (1,)), ((2, 3), (1, 3)),
                                                  ((2, 1), (2, 5))])
def test_per_batch_coordinates(rng, in_batch, coord_batch, interp):
    x = rng.normal(size=in_batch + (12, 15)).astype(np.float32)
    coordinates = rng.uniform(-4, 18, size=coord_batch + (6, 7, 2)).astype(np.float32)
    on_cpu = nx.interpolate(x, coordinates, interp=interp, border="mirror", per_batch=True)
    on_gpu = nx.interpolate(_CUPY.asarray(x), _CUPY.asarray(coordinates), interp=interp, border="mirror",
                            per_batch=True)
    compare(on_gpu, on_cpu, interp, abs(x).max())


@pytest.mark.parametrize("interp", ["linear", "cubic", "lanczos8"])
def test_views_and_many_blocks(rng, interp):
    x = rng.normal(size=(40, 70, 90)).astype(np.float32)
    coordinates = rng.uniform(-3, 60, size=(130, 110, 100, 3)).astype(np.float32)  # more than one block
    view, points = x[::2, ::-1, 5:60], coordinates[::1, ::-1]
    on_cpu = nx.interpolate(view, points, interp=interp)
    on_gpu = nx.interpolate(_CUPY.asarray(x)[::2, ::-1, 5:60], _CUPY.asarray(coordinates)[::1, ::-1], interp=interp)
    compare(on_gpu, on_cpu, interp, abs(x).max())


@pytest.mark.parametrize("matrix_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("border", ["zero", "value", "mirror", "periodic"])
@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "cubic_bspline", "lanczos4"])
@pytest.mark.parametrize("case", ["2d", "2d batch", "2d matrices", "3d", "3d matrices", "3d one input", "3d output shape"])
def test_transform_is_the_same_on_both_backends(rng, case, interp, border, matrix_dtype):
    rank = 2 if case.startswith("2d") else 3
    spatial = (33, 40) if rank == 2 else (14, 17, 20)
    batch = {"2d": (), "2d batch": (3,), "2d matrices": (2, 3), "3d": (), "3d matrices": (4,), "3d one input": (1,),
             "3d output shape": (2,)}[case]
    matrix_batch = {"2d matrices": (3,), "3d matrices": (4,), "3d one input": (5,)}.get(case, ())
    x = (rng.normal(size=batch + spatial) + 1j * rng.normal(size=batch + spatial)).astype(np.complex64)
    matrices = np.zeros(matrix_batch + (rank + 1, rank + 1))
    matrices[..., :rank, :rank] = np.eye(rank) + rng.uniform(-0.4, 0.4, size=matrix_batch + (rank, rank))
    matrices[..., :rank, rank] = rng.uniform(-6, 6, size=matrix_batch + (rank,))
    matrices[..., rank, rank] = 1
    matrices = matrices.astype(matrix_dtype)
    options = dict(rank=rank, interp=interp, border=border, cvalue=0.5)
    if case == "3d output shape":
        options["output_shape"] = (9, 30, 11)
    transform = nx.transform_2d if rank == 2 else nx.transform_3d
    options.pop("rank")
    on_cpu = transform(x, matrices, **options)
    device_matrices = _CUPY.asarray(matrices) if matrix_batch else matrices  # a single matrix may stay on the host
    on_gpu = transform(_CUPY.asarray(x), device_matrices, **options)
    compare(on_gpu, on_cpu, interp, abs(x).max())
