# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernels of the central-slice functions against the NumPy expressions. Needs a GPU.

The windowed sinc takes a sine and two cosines, which the device may round differently from the
host, and the rasterisation adds to a voxel in no defined order: the comparisons are to a few
units of rounding of the largest value, not exact.
"""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python.xform import fourier_project as fp

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

LAYOUTS = ["h2h", "h2hc", "hc2h", "hc2hc"]


def half(rng, shape, dtype):
    physical = tuple(shape[:-1]) + (shape[-1] // 2 + 1,)
    x = rng.normal(size=physical)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=physical)
    return x.astype(dtype)


def rotations(rng, lead, coord):
    q = rng.normal(size=lead + (4,))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    m = np.empty(lead + (3, 3))
    m[..., 0, 0], m[..., 0, 1], m[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
    m[..., 1, 0], m[..., 1, 1], m[..., 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    m[..., 2, 0], m[..., 2, 1], m[..., 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    return m.astype(coord)


def scalings(rng, lead, coord):
    return (np.eye(2) + 0.1 * rng.normal(size=lead + (2, 2))).astype(coord)


def device(value):
    """The argument on the device: arrays of data and of matrices; a single matrix stays on the host."""
    if isinstance(value, np.ndarray) and not (value.ndim == 2 and value.shape[0] == value.shape[1] <= 3):
        return _CUPY.asarray(value)
    return value


def close(on_gpu, on_cpu, units=64):
    if not isinstance(on_cpu, tuple):
        on_gpu, on_cpu = (on_gpu,), (on_cpu,)
    assert len(on_gpu) == len(on_cpu)
    for got, expected in zip(on_gpu, on_cpu):
        assert got.dtype == expected.dtype and got.shape == expected.shape
        scale = float(np.abs(expected).max()) or 1.0
        eps = float(np.finfo(expected.real.dtype).eps)
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=units * eps * scale)
        assert np.abs(expected).max() > 0  # something was inserted


def both(function, *arguments, **options):
    on_cpu = function(*arguments, **options)
    on_gpu = function(*[device(a) for a in arguments], **{k: device(v) for k, v in options.items()})
    return on_gpu, on_cpu


CASES = [
    dict(),
    dict(interp="cubic"),
    dict(interp="nearest"),
    dict(interp="lanczos4"),
    dict(scaling=True),
    dict(ews_radius=(40.0, -55.0), scaling=True),
    dict(weights=True, return_weight=True),
    dict(return_weight=True, windowed_sinc=(0.15, 0.3)),
    dict(weights=True, return_weight=True, interp="cubic_bspline", fftfreq_cutoff=0.4),
    dict(existing=True, weights=True),
    dict(target_shape=(20, 18, 16)),
]


@pytest.mark.parametrize("case", CASES, ids=[",".join(c) or "plain" for c in CASES])
@pytest.mark.parametrize("dtype,coord", [(np.complex64, np.float32), (np.complex128, np.float64),
                                         (np.float32, np.float64)])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_insert_agrees_on_both_backends(rng, layout, dtype, coord, case):
    case = dict(case)
    slice_shape, volume_shape = (2, 5, 12, 14), (2, 10, 12, 13)
    if case.pop("single_batch", False):
        slice_shape = (1,) + slice_shape[1:]
    slices = half(rng, slice_shape, dtype)
    weights = np.abs(half(rng, slice_shape, np.float64)) if case.pop("weights", False) else None
    scaling = scalings(rng, (2, 5), coord) if case.pop("scaling", False) else None
    if case.pop("existing", False):
        case["volume"] = half(rng, volume_shape, dtype)
        case["volume_weight"] = np.abs(half(rng, volume_shape, np.float32))
    on_gpu, on_cpu = both(fp.insert_central_slices_3d, layout, slices, weights, slice_shape, volume_shape, scaling,
                          rotations(rng, (2, 5), coord), **case)
    close(on_gpu, on_cpu)


def test_insert_broadcasts_one_set_of_slices_and_one_matrix(rng):
    slice_shape, volume_shape = (1, 4, 12, 12), (3, 8, 12, 12)
    slices = half(rng, slice_shape, np.complex64)
    on_gpu, on_cpu = both(fp.insert_central_slices_3d, "hc2hc", slices, None, slice_shape, volume_shape, None,
                          rotations(rng, (), np.float32), return_weight=True)
    close(on_gpu, on_cpu)
    np.testing.assert_array_equal(to_np(on_gpu[0])[0], to_np(on_gpu[0])[2])


EXTRACT_CASES = [
    dict(),
    dict(interp="cubic", return_weight=True),
    dict(weights=True, return_weight=True, input_scaling=True, output_scaling=True),
    dict(ews_radius=35.0, input_windowed_sinc=(0.15, 0.25)),
    dict(w_windowed_sinc=(0.1, 0.3), return_weight=True),
    dict(correct_weights=True),
    dict(correct_weights=True, weights=True, return_weight=True),
    dict(add_to_output=True, existing=True, fftfreq_cutoff=0.35),
]


@pytest.mark.parametrize("case", EXTRACT_CASES, ids=[",".join(c) or "plain" for c in EXTRACT_CASES])
@pytest.mark.parametrize("dtype,coord", [(np.complex64, np.float32), (np.complex128, np.float64),
                                         (np.float32, np.float64)])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_insert_and_extract_agrees_on_both_backends(rng, layout, dtype, coord, case):
    case = dict(case)
    input_shape, output_shape = (2, 6, 12, 14), (2, 3, 10, 12)
    slices = half(rng, input_shape, dtype)
    weights = np.abs(half(rng, input_shape, np.float64)) if case.pop("weights", False) else None
    input_scaling = scalings(rng, (2, 6), coord) if case.pop("input_scaling", False) else None
    output_scaling = scalings(rng, (2, 3), coord) if case.pop("output_scaling", False) else None
    if case.pop("existing", False):
        case["output_slice"] = half(rng, output_shape, dtype)
        case["output_weight"] = np.abs(half(rng, output_shape, np.float32))
    on_gpu, on_cpu = both(
        fp.insert_and_extract_central_slices_3d, layout, slices, weights, input_shape, output_shape,
        input_scaling, rotations(rng, (2, 6), coord), output_scaling, rotations(rng, (2, 3), coord), **case)
    close(on_gpu, on_cpu)


SLICE_CASES = [
    dict(),
    dict(return_weight=True),
    dict(interp="nearest", return_weight=True),
    dict(interp="cubic", weights=True, return_weight=True),
    dict(interp="cubic_bspline", fftfreq_cutoff=0.35),
    dict(interp="lanczos6", weights=True, return_weight=True),
    dict(weights=True, return_weight=True, scaling=True),
    dict(ews_radius=(40.0, -55.0), scaling=True),
    dict(w_windowed_sinc=(0.1, 0.3), return_weight=True),
    dict(w_windowed_sinc=(0.15, 0.25), weights=True, return_weight=True, ews_radius=35.0),
    dict(fftfreq_cutoff=0.9, target_shape=(20, 18, 16)),
]


@pytest.mark.parametrize("case", SLICE_CASES, ids=[",".join(c) or "plain" for c in SLICE_CASES])
@pytest.mark.parametrize("dtype,coord", [(np.complex64, np.float32), (np.complex128, np.float64),
                                         (np.float32, np.float64), (np.complex64, np.float64)])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_extract_agrees_on_both_backends(rng, layout, dtype, coord, case):
    """The windowed sinc is computed on the host: the same bits, but for the weights of Lanczos."""
    case = dict(case)
    volume_shape, slice_shape = (2, 10, 12, 13), (2, 5, 11, 14)
    volume = half(rng, volume_shape, dtype)
    weights = np.abs(half(rng, volume_shape, np.float64)) if case.pop("weights", False) else None
    scaling = scalings(rng, (2, 5), coord) if case.pop("scaling", False) else None
    on_gpu, on_cpu = both(fp.extract_central_slices_3d, layout, volume, weights, volume_shape, slice_shape, scaling,
                          rotations(rng, (2, 5), coord), **case)
    close(on_gpu, on_cpu, units=64 if "lanczos" in case.get("interp", "") else 0)


def test_extract_broadcasts_one_volume_and_one_matrix(rng):
    volume_shape, slice_shape = (1, 1, 12, 12, 12), (2, 3, 4, 12, 12)
    volume = half(rng, volume_shape, np.complex64)
    on_gpu, on_cpu = both(fp.extract_central_slices_3d, "hc2hc", volume, None, volume_shape, slice_shape, None,
                          rotations(rng, (), np.float32))
    close(on_gpu, on_cpu, units=0)
    np.testing.assert_array_equal(to_np(on_gpu)[0, 0, 0], to_np(on_gpu)[1, 2, 3])


def test_extract_reads_the_volume_of_its_batch_and_views(rng):
    """Batch axes of the volume broadcast along one axis only, and an input that is not contiguous."""
    volume_shape, slice_shape = (2, 1, 9, 10, 12), (2, 3, 2, 10, 12)
    volume = half(rng, volume_shape, np.complex64)
    r = rotations(rng, (2, 3, 2), np.float32)
    on_cpu = fp.extract_central_slices_3d("hc2h", volume, None, volume_shape, slice_shape, None, r)
    reversed_twice = _CUPY.asarray(volume[..., ::-1].copy())[..., ::-1]
    on_gpu = fp.extract_central_slices_3d("hc2h", reversed_twice, None, volume_shape, slice_shape, None,
                                          _CUPY.asarray(r))
    close(on_gpu, on_cpu, units=0)


def test_extract_is_one_kernel(rng, monkeypatch):
    """An array on the device never takes the array path."""
    def refuse(*_, **__):
        raise AssertionError("the array path was taken")

    monkeypatch.setattr(fp, "interpolate_spectrum", refuse)
    volume = _CUPY.asarray(half(rng, (12, 12, 12), np.complex64))
    eye = np.eye(3, dtype=np.float32)
    fp.extract_central_slices_3d("hc2hc", volume, None, (12, 12, 12), (1, 12, 12), None, eye, return_weight=True,
                                 w_windowed_sinc=(0.1, 0.3))
    with pytest.raises(AssertionError, match="array path"):
        fp.extract_central_slices_3d("hc2hc", volume.get(), None, (12, 12, 12), (1, 12, 12), None, eye)


RASTER_CASES = [
    dict(),
    dict(weights=True, return_weight=True),
    dict(scaling=True, ews_radius=(30.0, 45.0), return_weight=True),
    dict(existing=True, fftfreq_cutoff=0.3),
    dict(target_shape=(20, 18, 16)),
]


@pytest.mark.parametrize("case", RASTER_CASES, ids=[",".join(c) or "plain" for c in RASTER_CASES])
@pytest.mark.parametrize("dtype,coord", [(np.complex64, np.float32), (np.complex128, np.float64),
                                         (np.float32, np.float64)])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_rasterize_agrees_on_both_backends(rng, layout, dtype, coord, case):
    case = dict(case)
    slice_shape, volume_shape = (7, 12, 14), (11, 12, 13)
    slices = half(rng, slice_shape, dtype)
    weights = np.abs(half(rng, slice_shape, np.float64)) if case.pop("weights", False) else None
    scaling = scalings(rng, (7,), coord) if case.pop("scaling", False) else None
    if case.pop("existing", False):
        case["volume"] = half(rng, volume_shape, dtype)
        case["volume_weight"] = np.abs(half(rng, volume_shape, np.float32))
    on_gpu, on_cpu = both(fp.rasterize_central_slices_3d, layout, slices, weights, slice_shape, volume_shape,
                          scaling, rotations(rng, (7,), coord), **case)
    close(on_gpu, on_cpu)


def test_rasterize_adds_every_repeated_voxel(rng):
    """Many slices on the same voxels: an addition that is not atomic loses some of them."""
    slice_shape, volume_shape = (64, 16, 16), (16, 16, 16)
    slices = np.ones((64, 16, 9), dtype=np.float64)
    identity = np.broadcast_to(np.eye(3), (64, 3, 3)).copy()
    on_gpu, on_cpu = both(fp.rasterize_central_slices_3d, "hc2hc", slices, None, slice_shape, volume_shape, None,
                          identity, return_weight=True)
    close(on_gpu, on_cpu, units=4)
    assert to_np(on_gpu[1]).max() >= 64


def test_control_the_comparison_sees_a_wrong_window(rng):
    """The tolerance is tight enough to see a window 1 % wider."""
    slice_shape, volume_shape = (5, 12, 14), (10, 12, 13)
    slices = half(rng, slice_shape, np.complex128)
    r = rotations(rng, (5,), np.float64)
    reference = fp.insert_central_slices_3d("hc2hc", slices, None, slice_shape, volume_shape, None, r,
                                            windowed_sinc=(0.15, 0.3))
    other = fp.insert_central_slices_3d("hc2hc", _CUPY.asarray(slices), None, slice_shape, volume_shape, None,
                                        _CUPY.asarray(r), windowed_sinc=(0.1515, 0.3))
    with pytest.raises(AssertionError):
        close(other, reference)
