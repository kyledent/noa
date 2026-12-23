# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Textures in the interpolator, the polar transforms and the symmetrisation.

A texture that the hardware does not read gives the plain method on its data, to the bit, on both
backends. A hardware texture (GPU, single precision, a ``_FAST`` method) is read by the texture
unit, whose lerp fractions are multiples of 1/256: it is compared with the plain method within
that, and with ``transform_2d/3d`` of the same texture, exactly, at the same coordinates.
"""
import math

import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import xform as nx
from noa_python.xform.interpolation import interpolate

gpu = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

PLAIN = ["nearest", "linear", "cubic", "cubic_bspline", "lanczos4", "cubic_fast"]
FAST = ["nearest_fast", "linear_fast", "cubic_bspline_fast"]


def sample(rng, shape, dtype=np.float32):
    x = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=shape)
    return x.astype(dtype)


def plain_of(texture_interp):
    return texture_interp.replace("_fast", "")


def data_of(x, interp, rank):
    """What the plain method reads for a texture of ``x``: the B-spline coefficients, or ``x``."""
    return nx.cubic_bspline_prefilter(x, rank=rank) if "bspline" in interp else x


def polar_calls(x):
    height, width = x.shape[-2:]
    centre = (height / 2 - 0.3, width / 2 + 0.4)
    return [
        lambda data, **o: nx.cartesian2polar(data, (40, 24), centre, **o),
        lambda data, **o: nx.polar2cartesian(data, (30, 34), (15.2, 16.9), **o),
    ]


def symmetry_calls(xp, rank, shape):
    centre = np.array(shape[-rank:], dtype=np.float64) // 2
    shift = np.array([0.4, -0.7, 0.9][:rank])
    pre = np.linalg.inv(nx.translate(centre) @ nx.translate(shift) @ nx.translate(-centre)).astype(np.float32)
    symmetry = nx.Symmetry("C3", rank, xp=xp)
    function = nx.symmetrize_2d if rank == 2 else nx.symmetrize_3d
    return [lambda data, **o: function(data, symmetry, pre, **o)]


@pytest.mark.parametrize("interp", PLAIN)
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64])
def test_software_textures_are_the_plain_method(xp, rng, dtype, interp):
    for rank, shape in ((2, (3, 33, 37)), (3, (1, 14, 17, 19))):
        if xp is not np and np.dtype(dtype) == np.float64:
            continue  # a GPU texture takes single precision only
        x = sample(rng, shape, dtype)
        texture = nx.Texture(xp.asarray(x), interp, rank=rank)
        data = xp.asarray(data_of(x, interp, rank))
        calls = symmetry_calls(xp, rank, shape) + (polar_calls(x) if rank == 2 else [])
        for call in calls:
            got, expected = call(texture), call(data, interp=interp)
            assert type(got) is xp.ndarray and got.dtype == np.dtype(dtype)
            np.testing.assert_array_equal(to_np(got), to_np(expected))
        coordinates = xp.asarray(rng.uniform(-2, max(shape) + 2, size=(50, rank)).astype(np.float32))
        np.testing.assert_array_equal(
            to_np(interpolate(texture, coordinates, "nearest", "clamp")),  # these two are ignored
            to_np(interpolate(data, coordinates, interp, "zero")))


def test_the_functions_refuse_another_border(xp, rng):
    x = xp.asarray(sample(rng, (20, 21)))
    texture = nx.Texture(x, "linear", rank=2, border="clamp")
    with pytest.raises(ValueError, match="border"):
        nx.cartesian2polar(texture, (8, 8), (10, 10))
    with pytest.raises(ValueError, match="border"):
        nx.polar2cartesian(texture, (8, 8), (4, 4))
    with pytest.raises(ValueError, match="border"):
        nx.symmetrize_2d(texture, nx.Symmetry("C2", 2, xp=xp), np.eye(3, dtype=np.float32))


def test_symmetrize_without_matrices_reads_the_data_of_the_texture(xp, rng):
    x = xp.asarray(sample(rng, (20, 21)))
    symmetry = nx.Symmetry("C4", 2, xp=xp)
    np.testing.assert_array_equal(to_np(nx.symmetrize_2d(nx.Texture(x, "linear", rank=2), symmetry)),
                                  to_np(nx.symmetrize_2d(x, symmetry)))


@gpu
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("interp", FAST)
@pytest.mark.parametrize("rank", [2, 3])
def test_interpolating_a_hardware_texture_is_transforming_it(rng, rank, interp, dtype):
    """``interpolate`` at the coordinates ``transform`` computes reads the same samples."""
    shape = (3, 31, 37) if rank == 2 else (13, 17, 19)
    x = _CUPY.asarray(sample(rng, shape, dtype))
    for border in ("zero", "clamp", "periodic", "mirror"):
        texture = nx.Texture(x, interp, rank=rank, border=border)
        assert texture.is_hardware
        matrix = (np.eye(rank + 1)[:rank] + 0.2 * rng.normal(size=(rank, rank + 1))).astype(np.float32)
        matrix[:, rank] += 3
        transform = nx.transform_2d if rank == 2 else nx.transform_3d
        expected = to_np(transform(texture, matrix))
        index = np.indices(shape[-rank:], dtype=np.float32)
        components = []
        for r in range(rank):  # matrix @ (index, 1), summed from the left, in single precision
            acc = matrix[r, 0] * index[0]
            for c in range(1, rank):
                acc = acc + matrix[r, c] * index[c]
            components.append(acc + matrix[r, rank])
        coordinates = _CUPY.asarray(np.stack(components, axis=-1))
        np.testing.assert_array_equal(to_np(interpolate(texture, coordinates)), expected)


@gpu
@pytest.mark.parametrize("interp", FAST)
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_hardware_textures_are_close_to_the_plain_method(rng, dtype, interp):
    for rank, shape in ((2, (3, 33, 37)), (3, (1, 14, 17, 19))):
        x = sample(rng, shape, dtype)
        texture = nx.Texture(_CUPY.asarray(x), interp, rank=rank)
        assert texture.is_hardware
        data = _CUPY.asarray(data_of(x, interp, rank))
        peak = float(np.abs(to_np(data)).max())
        calls = symmetry_calls(_CUPY, rank, shape) + (polar_calls(x) if rank == 2 else [])
        for call in calls:
            got, expected = to_np(call(texture)), to_np(call(data, interp=plain_of(interp)))
            assert got.dtype == np.dtype(dtype) and got.shape == expected.shape
            difference = np.abs(got - expected)
            if interp == "nearest_fast":  # the same sample, but for coordinates exactly on a half
                assert (difference > 0).mean() < 0.01
            else:
                # A fraction is off by up to 1/256 between samples that differ by up to 2 * peak, per
                # axis, in each of the three terms of the symmetry.
                assert difference.max() <= 3 * rank * 2 * peak / 256
                assert np.median(difference) < peak / 256
            assert difference.max() > 0 or interp == "nearest_fast"


@gpu
def test_control_a_hardware_texture_differs_from_another_method(rng):
    """The tolerance above tells a linear read from a nearest one."""
    x = sample(rng, (33, 37))
    call = polar_calls(x)[0]
    got = to_np(call(nx.Texture(_CUPY.asarray(x), "linear_fast", rank=2)))
    other = to_np(call(_CUPY.asarray(x), interp="nearest"))
    assert np.abs(got - other).max() > 2 * 2 * np.abs(x).max() / 256


@gpu
@pytest.mark.parametrize("output_shape", [(20, 21), (27, 16)])
@pytest.mark.parametrize("interp", FAST)
def test_symmetrize_a_hardware_texture_without_a_matrix(rng, interp, output_shape):
    texture = nx.Texture(_CUPY.asarray(sample(rng, (20, 21))), interp, rank=2)
    symmetry = nx.Symmetry("C4", 2, xp=_CUPY)
    without = nx.symmetrize_2d(texture, symmetry, output_shape=output_shape)
    expected = nx.symmetrize_2d(texture, symmetry, np.eye(3, dtype=np.float32), output_shape=output_shape)
    np.testing.assert_allclose(to_np(without), to_np(expected), rtol=0, atol=1e-4)


# -- real-space projections ----------------------------------------------------------------------
def projection_calls(xp, rng):
    """(rank of the texture, shape of the data, call) for the three projections."""
    from noa_python.xform import project as npj

    volume_shape = (6, 9, 11)

    def affine(lead):
        m = np.zeros(lead + (4, 4))
        m[..., :3, :3] = np.eye(3) + 0.2 * rng.normal(size=lead + (3, 3))
        centre = np.array([s / 2 for s in volume_shape])
        m[..., :3, 3] = centre - m[..., :3, :3] @ centre + rng.normal(size=lead + (3,))
        m[..., 3, 3] = 1
        return m.astype(np.float32)

    backward, forward = affine((2, 3)), affine((1, 4))
    window = max(npj.forward_projection_window_size(volume_shape, m) for m in forward.reshape(-1, 4, 4))
    backward, forward = xp.asarray(backward), xp.asarray(forward)
    return [
        (2, (2, 3, 9, 11), lambda data, **o: npj.backward_project_3d(data, backward, volume_shape, **o)),
        (3, (1,) + volume_shape, lambda data, **o: npj.forward_project_3d(data, forward, window, **o)),
        (2, (2, 3, 9, 11), lambda data, **o: npj.backward_and_forward_project_3d(
            data, volume_shape, backward, xp.asarray(np.broadcast_to(to_np(forward), (2, 4, 4, 4)).copy()), window,
            image_shape=(7, 10), **o)),
    ]


@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "cubic_bspline"])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_software_textures_in_the_projections_are_the_plain_method(xp, rng, dtype, interp):
    for rank, shape, call in projection_calls(xp, rng):
        x = sample(rng, shape, dtype)
        texture = nx.Texture(xp.asarray(x), interp, rank=rank)
        got, expected = call(texture), call(xp.asarray(data_of(x, interp, rank)), interp=interp)
        assert type(got) is xp.ndarray and got.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(to_np(got), to_np(expected))


def test_the_projections_refuse_another_border_and_the_wrong_rank(xp, rng):
    for rank, shape, call in projection_calls(xp, rng):
        x = xp.asarray(sample(rng, shape))
        with pytest.raises(ValueError, match="border"):
            call(nx.Texture(x, "linear", rank=rank, border="clamp"))
        other = (1,) + shape[-3:] if rank == 2 else shape  # a rank the function does not take
        with pytest.raises(ValueError, match="rank"):
            call(nx.Texture(xp.asarray(sample(rng, other)), "linear", rank=5 - rank))


@gpu
@pytest.mark.parametrize("interp", FAST)
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_hardware_textures_in_the_projections_are_close_to_the_plain_method(rng, dtype, interp):
    for rank, shape, call in projection_calls(_CUPY, rng):
        x = sample(rng, shape, dtype)
        texture = nx.Texture(_CUPY.asarray(x), interp, rank=rank)
        assert texture.is_hardware
        data = _CUPY.asarray(data_of(x, interp, rank))
        got, expected = to_np(call(texture)), to_np(call(data, interp=plain_of(interp)))
        assert got.dtype == np.dtype(dtype) and got.shape == expected.shape
        difference = np.abs(got - expected)
        terms = 16  # at most: images summed per voxel, or steps along a ray that are in the volume
        peak = float(np.abs(to_np(data)).max())
        if interp == "nearest_fast":
            assert (difference > 0).mean() < 0.02
        else:
            assert difference.max() <= terms * rank * 2 * peak / 256
            assert 0 < np.median(difference) < terms * peak / 256


# -- spectra -------------------------------------------------------------------------------------
def half(rng, shape, dtype=np.complex64):
    """A smooth half spectrum (centred or not is the caller's reading of it) of the logical shape."""
    physical = tuple(shape[:-1]) + (shape[-1] // 2 + 1,)
    return sample(rng, physical, dtype)


def spectrum_calls(xp, rng, rank):
    """(layout, logical shape, call) for the functions on spectra, with rotations that keep most
    frequencies in bounds."""
    from noa_python.xform import fourier_project as fp

    calls = []
    for layout in ("hc2hc", "hc2h", "h2h", "h2hc"):
        if rank == 2:
            shape = (2, 24, 26)
            rotation = np.stack([nx.rotate(math.radians(a)) for a in (17.0, -41.0)]).astype(np.float32)
            rotation = xp.asarray(rotation)
            calls.append((layout, shape, lambda data, layout=layout, shape=shape, rotation=rotation, **o:
                          nx.transform_spectrum_2d(layout, data, shape, rotation, **o)))
        else:
            shape = (14, 16, 18)
            rotation = nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz").astype(np.float32)
            calls.append((layout, shape, lambda data, layout=layout, shape=shape, rotation=rotation, **o:
                          nx.transform_spectrum_3d(layout, data, shape, rotation, **o)))
            slices = (3, 16, 18)
            many = xp.asarray(np.stack([rotation, rotation.T, np.eye(3, dtype=np.float32)]))
            calls.append((layout, shape, lambda data, layout=layout, shape=shape, slices=slices, many=many, **o:
                          fp.extract_central_slices_3d(layout, data, None, shape, slices, None, many, **o)))
    if rank == 2:
        for layout in ("hc2fc", "h2fc"):
            shape = (2, 24, 26)
            calls.append((layout, shape, lambda data, layout=layout, shape=shape, **o:
                          nx.spectrum2polar(layout, data, shape, (20, 12), **o)))
    return calls


@pytest.mark.parametrize("interp", PLAIN)
def test_software_textures_of_spectra_are_the_plain_method(xp, rng, interp):
    for rank in (2, 3):
        for layout, shape, call in spectrum_calls(xp, rng, rank):
            x = half(rng, shape)
            texture = nx.Texture(xp.asarray(x), interp, rank=rank)
            got, expected = call(texture), call(xp.asarray(data_of(x, interp, rank)), interp=interp)
            assert type(got) is xp.ndarray and got.dtype == np.complex64
            np.testing.assert_array_equal(to_np(got), to_np(expected))


def test_software_textures_of_slices_are_the_plain_method(xp, rng):
    from noa_python.xform import fourier_project as fp

    slice_shape, volume_shape = (4, 12, 14), (10, 12, 13)
    x = half(rng, slice_shape)
    rotation = xp.asarray(np.broadcast_to(np.eye(3, dtype=np.float32), (4, 3, 3)).copy())
    for interp in ("linear", "cubic"):
        texture = nx.Texture(xp.asarray(x), interp, rank=2)
        got = fp.insert_central_slices_3d("hc2hc", texture, None, slice_shape, volume_shape, None, rotation)
        expected = fp.insert_central_slices_3d("hc2hc", xp.asarray(x), None, slice_shape, volume_shape, None,
                                               rotation, interp=interp)
        np.testing.assert_array_equal(to_np(got), to_np(expected))
        got = fp.insert_and_extract_central_slices_3d("hc2hc", texture, None, slice_shape, (2, 12, 14), None,
                                                      rotation, None, rotation[:2])
        expected = fp.insert_and_extract_central_slices_3d("hc2hc", xp.asarray(x), None, slice_shape, (2, 12, 14),
                                                           None, rotation, None, rotation[:2], interp=interp)
        np.testing.assert_array_equal(to_np(got), to_np(expected))
    with pytest.raises(TypeError, match="texture"):
        fp.rasterize_central_slices_3d("hc2hc", nx.Texture(xp.asarray(x), "linear", rank=2), None, slice_shape,
                                       volume_shape, None, rotation)


def spectrum_of_real_data(rng, shape, rank, centered):
    """Half spectra of real arrays, so that the column x = 0 is Hermitian, which reading a negative
    frequency as the conjugate of its mate relies on."""
    x = np.fft.rfftn(rng.normal(size=shape), axes=tuple(range(-rank, 0))) / math.sqrt(math.prod(shape[-rank:]))
    if centered:
        x = np.fft.fftshift(x, axes=tuple(range(-rank, -1)))
    return x.astype(np.complex64)


@gpu
@pytest.mark.parametrize("interp", FAST)
@pytest.mark.parametrize("rank", [2, 3])
def test_hardware_textures_of_spectra_are_close_to_the_plain_method(rng, rank, interp):
    """In the centred layouts, away from the edges of the spectrum, where the texture reads zeros
    beyond the array and the plain method stops at the frequency bounds. In the non-centred layouts
    the hardware does not wrap around between the highest and the lowest frequency of an axis (noa's
    behaviour), so only most of the output agrees."""
    from noa_python.fft import frequency as nf

    for layout, shape, call in spectrum_calls(_CUPY, rng, rank):
        centered = layout.startswith("hc")
        x = spectrum_of_real_data(rng, shape, rank, centered)
        texture = nx.Texture(_CUPY.asarray(x), interp, rank=rank)
        assert texture.is_hardware
        data = _CUPY.asarray(data_of(x, interp, rank))
        peak = float(np.abs(to_np(data)).max())
        got, expected = to_np(call(texture)), to_np(call(data, interp=plain_of(interp)))
        assert got.dtype == np.complex64 and got.shape == expected.shape
        difference = np.abs(got - expected)
        allowed = rank * 2 * 2 * peak / 256  # two parts, a fraction off by up to 1/256 per axis
        if layout.endswith("fc"):  # polar output: leave the highest radii out
            inner = np.ones(got.shape, dtype=bool)
            inner[..., -3:] = False
        else:  # leave out the output elements beyond 0.3 cycles per pixel
            logical = (shape[-rank:] if got.shape[-rank:-1] == shape[-rank:-1] else shape[-2:])
            grid = nf.frequency_grid(logical, xp=np, rfft=True, centered=layout.endswith("hc"))
            radius = np.sqrt(sum((k / n) ** 2 for k, n in zip(grid, logical)))
            inner = np.broadcast_to(radius < 0.3, got.shape)
        assert inner.mean() > 0.05
        if not centered:
            assert np.median(difference[inner]) <= allowed
        elif interp == "nearest_fast":  # the same sample, but for frequencies exactly on a half
            assert (difference[inner] > 0).mean() < 0.02
        elif interp == "linear_fast":
            assert difference[inner].max() <= allowed
        else:  # see test_bspline_lerps_of_a_half_spectrum_differ_next_to_the_first_column
            assert np.percentile(difference[inner], 75) <= allowed
        assert np.abs(got[inner]).max() > 0.5 * np.abs(expected[inner]).max()


@gpu
def test_bspline_lerps_of_a_half_spectrum_differ_next_to_the_first_column(rng):
    """noa's rule for CUBIC_BSPLINE_FAST on a centred half spectrum: the two samples x = -1 and x = 0
    are one hardware lerp, read as the conjugate of the lerp between x = 0 and x = 1 on the mirrored
    row. That takes the column x = 0 of the B-spline coefficients to be Hermitian, which the
    prefilter of a half spectrum does not make it; the plain method reads that column as it is. So
    the two agree everywhere but for 0 < x < 1."""
    from noa_python.xform.interpolation_spectrum import interpolate_spectrum

    shape = (24, 26)
    x = spectrum_of_real_data(rng, shape, 2, True)
    texture = nx.Texture(_CUPY.asarray(x), "cubic_bspline_fast", rank=2)
    data = _CUPY.asarray(nx.cubic_bspline_prefilter(x, rank=2))
    allowed = 2 * 2 * 2 * float(np.abs(to_np(data)).max()) / 256

    def difference(frequencies):
        f = _CUPY.asarray(np.array(frequencies, dtype=np.float32))
        return np.abs(to_np(interpolate_spectrum("hc", texture, f, shape))
                      - to_np(interpolate_spectrum("hc", data, f, shape, "cubic_bspline")))

    elsewhere = [(y, x) for y in (-5.2, -0.4, 3.3, 6.0) for x in (-7.6, -4.0, -0.3, 1.2, 4.6, 8.5)]
    assert difference(elsewhere).max() <= allowed
    assert difference([(y, 0.3) for y in (-5.2, 3.3, 6.7)]).max() > allowed


@gpu
def test_slices_as_a_hardware_texture_are_refused(rng):
    from noa_python.xform import fourier_project as fp

    x = _CUPY.asarray(half(rng, (4, 12, 14)))
    texture = nx.Texture(x, "linear_fast", rank=2)
    rotation = _CUPY.asarray(np.broadcast_to(np.eye(3, dtype=np.float32), (4, 3, 3)).copy())
    with pytest.raises(NotImplementedError, match="hardware"):
        fp.insert_central_slices_3d("hc2hc", texture, None, (4, 12, 14), (10, 12, 13), None, rotation)


@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "cubic_bspline", "lanczos4"])
@pytest.mark.parametrize("rank", [2, 3])
def test_transform_spectrum_of_a_software_texture_is_the_plain_method(xp, rng, rank, interp):
    from noa_python import fft as nf
    from noa_python.xform.transform_spectrum import transform_spectrum

    logical = (32, 36) if rank == 2 else (16, 18, 20)
    spectrum = xp.asarray(to_np(nf.remap("h2hc", nf.r2c(rng.normal(size=logical).astype(np.float32), rank=rank), logical, rank=rank)))
    rotation = nx.rotate(math.radians(31.0)) if rank == 2 else nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz")
    texture = nx.Texture(spectrum, interp, rank=rank, border="zero", prefilter=False)
    assert not texture.is_hardware
    # The method given with a texture is ignored: the texture's is used.
    got = transform_spectrum("hc2h", texture, logical, rotation, rank=rank, interp="nearest")
    expected = transform_spectrum("hc2h", spectrum, logical, rotation, rank=rank, interp=interp)
    np.testing.assert_array_equal(to_np(got), to_np(expected))


def test_transform_spectrum_refuses_a_texture_of_another_border_or_rank(xp, rng):
    from noa_python.xform.transform_spectrum import transform_spectrum

    spectrum = xp.asarray((rng.normal(size=(32, 17)) + 1j * rng.normal(size=(32, 17))).astype(np.complex64))
    rotation = nx.rotate(0.3)
    with pytest.raises(ValueError, match="border"):
        transform_spectrum("hc2h", nx.Texture(spectrum, "linear", rank=2, border="clamp", prefilter=False),
                           (32, 32), rotation, rank=2)
    with pytest.raises(ValueError, match="2-D texture"):
        transform_spectrum("hc2h", nx.Texture(spectrum, "linear", rank=2, border="zero", prefilter=False),
                           (32, 32), np.eye(3), rank=3)
