# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/Transform.hpp; tests/noa/xform/TestXformTransform2d.cpp
# and TestXformTransform3d.cpp (the parts that need no asset file).
"""transform_2d and transform_3d against known answers.

The matrix given to the transforms maps OUTPUT coordinates to INPUT coordinates:
``output[p] = input(matrix @ p)``. The known answers are NumPy's own index manipulations
(``roll``, ``pad``, ``rot90``, fancy indexing) and ``scipy.ndimage.map_coordinates`` fed with
coordinates computed in the test.
"""
import numpy as np
import pytest
import scipy.ndimage
from conftest import to_np

from noa_python.xform import geometry as g
from noa_python.xform import prefilter as npf
from noa_python.xform import transform as nt
from noa_python.xform.interpolation import Border, Interp

QUARTER = np.pi / 2
# The methods that return a sample exactly when the coordinate is exactly on it.
EXACT = ["NEAREST", "LINEAR", "CUBIC", "LANCZOS4", "LANCZOS6", "LANCZOS8"]
BORDERS = ["ZERO", "VALUE", "CLAMP", "PERIODIC", "MIRROR", "REFLECT"]
PAD_MODE = {
    "ZERO": "constant", "VALUE": "constant", "CLAMP": "edge",
    "PERIODIC": "wrap", "MIRROR": "symmetric", "REFLECT": "reflect",
}
CVALUE = 2.5


def random_data(rng, shape, dtype):
    data = rng.uniform(-5, 5, shape)
    if np.issubdtype(dtype, np.complexfloating):
        data = data + 1j * rng.uniform(-5, 5, shape)
    return data.astype(dtype)


def about(centre, linear):
    """Affine matrix of the linear map ``linear`` applied about ``centre``."""
    centre = np.asarray(centre, dtype=np.float64)
    return g.translate(centre) @ g.affine(linear) @ g.translate(-centre)


def as_ints(shift):
    return tuple(int(s) for s in shift)


# -- identity -------------------------------------------------------------------------------------
@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("interp", EXACT + ["LINEAR_FAST", "LANCZOS6_FAST"])
def test_identity_returns_the_input_exactly(xp, rng, interp, border):
    for rank, shape, dtype in (
        (2, (5, 6), np.float32), (2, (2, 7, 4), np.float64), (2, (2, 3, 4, 5), np.complex64),
        (3, (4, 5, 6), np.float32), (3, (2, 3, 4, 5), np.float64),
    ):
        data = random_data(rng, shape, dtype)
        d = xp.asarray(data)
        for matrix in (
            np.eye(rank + 1, dtype=np.float32), np.eye(rank + 1), np.eye(rank + 1)[:rank], xp.eye(rank + 1),
        ):
            got = nt.transform(d, matrix, rank=rank, interp=interp, border=border, cvalue=CVALUE)
            assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == shape
            assert got is not d
            np.testing.assert_array_equal(to_np(got), data)


def test_identity_of_a_ramp_port_of_the_compile_test(xp):
    # TEST_CASE("xform::transform_2d(), compile"): arange through Mat33<f32>::eye(1), LINEAR and ZERO.
    data = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    got = nt.transform_2d(xp.asarray(data), np.eye(3, dtype=np.float32))
    np.testing.assert_array_equal(to_np(got), data)


@pytest.mark.parametrize("rank,shape", [(2, (16, 18)), (3, (13, 14, 15))])
def test_identity_with_the_cubic_bspline_smooths_unless_prefiltered(xp, rng, rank, shape):
    data = rng.uniform(-5, 5, shape)
    identity = np.eye(rank + 1)
    # Raw data: every axis is convolved with (1, 4, 1) / 6.
    smoothed = data
    for axis in range(rank):
        smoothed = (np.roll(smoothed, 1, axis) + 4 * smoothed + np.roll(smoothed, -1, axis)) / 6
    got = nt.transform(xp.asarray(data), identity, rank=rank, interp="CUBIC_BSPLINE", border="PERIODIC")
    np.testing.assert_allclose(to_np(got), smoothed, rtol=0, atol=1e-13)
    assert np.abs(smoothed - data).max() > 0.5  # so this is not the identity
    # Prefiltered: the identity, exactly (to rounding) away from the edges and, under MIRROR, to
    # the truncation of the prefilter's initial sum at the edges (3e-7 of the largest value per axis).
    coefficients = npf.cubic_bspline_prefilter(xp.asarray(data), rank=rank)
    got = nt.transform(coefficients, identity, rank=rank, interp=Interp.CUBIC_BSPLINE_FAST, border="MIRROR")
    got = to_np(got)
    interior = tuple(slice(1, -1) for _ in shape)
    np.testing.assert_allclose(got[interior], data[interior], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got, data, rtol=0, atol=3e-7 * 5 * rank * 2)


# -- translations ---------------------------------------------------------------------------------
def shifted_reference(data, shift, border, rank):
    """``out[p] = extended_input[p - shift]``: a crop of the padded input, moved by ``shift``."""
    pad = max(abs(s) for s in shift)
    widths = [(0, 0)] * (data.ndim - rank) + [(pad, pad)] * rank
    kwargs = {"constant_values": CVALUE if border == "VALUE" else 0} if PAD_MODE[border] == "constant" else {}
    padded = np.pad(data, widths, mode=PAD_MODE[border], **kwargs)
    crop = tuple(slice(pad - s, pad - s + n) for s, n in zip(shift, data.shape[data.ndim - rank:]))
    return padded[(Ellipsis,) + crop]


@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("interp", EXACT)
def test_integer_translations_are_shifted_crops(xp, rng, interp, border):
    cases = [
        ((6, 7), np.float32, [(2, -3), (-1, 4), (0, 5), (7, -9)]),
        ((2, 5, 6), np.float64, [(1, 1), (-4, 3)]),
        ((4, 5, 6), np.float32, [(1, -2, 3), (-5, 2, 0)]),
    ]
    for shape, dtype, shifts in cases:
        data = random_data(rng, shape, dtype)
        for shift in shifts:
            rank = len(shift)
            # The content moves by +shift, so the inverse matrix translates by -shift.
            inverse = g.translate(-np.array(shift, dtype=np.float64))
            for matrix in (inverse, inverse.astype(np.float32)):
                got = to_np(nt.transform(
                    xp.asarray(data), matrix, rank=rank, interp=interp, border=border, cvalue=CVALUE
                ))
                np.testing.assert_array_equal(got, shifted_reference(data, shift, border, rank))
                if border == "PERIODIC":
                    np.testing.assert_array_equal(got, np.roll(data, shift, axis=tuple(range(-rank, 0))))
                if border == "ZERO":
                    # Spelled out: a shifted crop, zero where the input does not reach.
                    expected = np.zeros_like(data)
                    sizes = shape[-rank:]
                    if all(abs(s) < n for s, n in zip(shift, sizes)):  # otherwise nothing is left
                        dst = tuple(slice(max(s, 0), n + min(s, 0)) for s, n in zip(shift, sizes))
                        src = tuple(slice(max(-s, 0), n + min(-s, 0)) for s, n in zip(shift, sizes))
                        expected[(Ellipsis,) + dst] = data[(Ellipsis,) + src]
                    np.testing.assert_array_equal(got, expected)


def test_control_the_matrix_is_the_inverse_not_the_forward_transform(xp, rng):
    data = random_data(rng, (6, 7), np.float32)
    shift = (2, -3)
    forward = g.translate(np.array(shift, dtype=np.float64))
    got = to_np(nt.transform_2d(xp.asarray(data), forward, border="PERIODIC"))
    # Handing the forward matrix moves the content the other way.
    np.testing.assert_array_equal(got, np.roll(data, (-2, 3), axis=(0, 1)))
    assert not np.array_equal(got, np.roll(data, shift, axis=(0, 1)))


# -- quarter turns --------------------------------------------------------------------------------
@pytest.mark.parametrize("border", ["ZERO", "PERIODIC", "REFLECT"])
@pytest.mark.parametrize("interp", EXACT)
@pytest.mark.parametrize("n", [5, 9])
def test_quarter_turn_about_the_centre_of_an_odd_image_is_rot90(xp, rng, n, interp, border):
    """A forward rotation by +90 degrees turns x towards y: ``output[y, x] = input[n - 1 - x, y]``,
    which is ``numpy.rot90(input, k=-1)`` (the same as ``rot90(input, 1, axes=(1, 0))``: from
    axis 1, x, towards axis 0, y)."""
    data = random_data(rng, (2, n, n), np.float32)
    centre = (n // 2, n // 2)
    inverse = about(centre, g.rotate(-QUARTER))  # the inverse of a rotation by +90 degrees
    yy, xx = np.indices((n, n))
    expected = data[:, n - 1 - xx, yy]
    np.testing.assert_array_equal(expected, np.rot90(data, k=-1, axes=(1, 2)))
    np.testing.assert_array_equal(expected, np.rot90(data, k=1, axes=(2, 1)))
    assert not np.array_equal(expected, np.rot90(data, k=1, axes=(1, 2)))  # control: the other way

    # cos(pi / 2) is 6e-17 in the matrix: round it for a result that is exact to the bit.
    clean = np.round(inverse)
    assert np.abs(clean - inverse).max() < 1e-12
    for matrix in (clean, clean.astype(np.float32), clean[:2]):
        got = to_np(nt.transform_2d(xp.asarray(data), matrix, interp=interp, border=border))
        np.testing.assert_array_equal(got, expected)
    # With the matrix as built: coordinates within 1e-15 of the samples.
    got = to_np(nt.transform_2d(xp.asarray(data), inverse, interp=interp, border=border))
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-5)
    # Control: the forward matrix turns the content the other way.
    forward = np.round(about(centre, g.rotate(QUARTER)))
    got = to_np(nt.transform_2d(xp.asarray(data), forward, interp=interp, border=border))
    np.testing.assert_array_equal(got, np.rot90(data, k=1, axes=(1, 2)))
    # Control: a centre one pixel off does not give rot90.
    off = np.round(about((n // 2 + 1, n // 2), g.rotate(-QUARTER)))
    got = to_np(nt.transform_2d(xp.asarray(data), off, interp=interp, border=border))
    assert not np.array_equal(got, expected)


@pytest.mark.parametrize("interp", ["NEAREST", "LINEAR", "LANCZOS4"])
def test_centre_is_n_over_two_and_not_n_minus_one_over_two(xp, rng, interp):
    """For an odd size the two candidates coincide (n // 2 == (n - 1) / 2), so the convention
    shows on an even size, where they are half a pixel apart.

    About ``n // 2`` a +90 degree turn of an even image sends ``output[y, x]`` to
    ``input[n - x, y]``: it is ``rot90`` moved by one pixel, and its column 0 reads outside the
    input. About ``(n - 1) / 2`` it is ``rot90`` itself. noa's convention is the first.
    """
    n = 8
    data = random_data(rng, (n, n), np.float64)
    d = xp.asarray(data)
    turn = g.rotate(-QUARTER)
    rot = np.rot90(data, k=-1)

    noa_centre = np.round(about((n // 2, n // 2), turn))
    periodic = to_np(nt.transform_2d(d, noa_centre, interp=interp, border="PERIODIC"))
    np.testing.assert_array_equal(periodic, np.roll(rot, 1, axis=1))
    zero = to_np(nt.transform_2d(d, noa_centre, interp=interp, border="ZERO"))
    np.testing.assert_array_equal(zero[:, 1:], rot[:, :-1])
    np.testing.assert_array_equal(zero[:, 0], 0)

    # Control: the other centre gives plain rot90, which the noa-centre result is not.
    other_centre = np.round(about(((n - 1) / 2, (n - 1) / 2), turn) * 2) / 2
    other = to_np(nt.transform_2d(d, other_centre, interp=interp, border="PERIODIC"))
    np.testing.assert_array_equal(other, rot)
    assert not np.array_equal(periodic, rot)
    assert not np.array_equal(other, np.roll(rot, 1, axis=1))

    # Odd size: the two centres are the same number, and the same matrix.
    m = 7
    assert m // 2 == (m - 1) / 2
    np.testing.assert_array_equal(about((m // 2, m // 2), turn), about(((m - 1) / 2, (m - 1) / 2), turn))


@pytest.mark.parametrize("interp", ["NEAREST", "LINEAR", "CUBIC", "LANCZOS8"])
def test_quarter_turns_of_a_volume(xp, rng, interp):
    """A forward +90 degree rotation that turns axis p towards axis q is ``rot90(v, 1, axes=(p, q))``:
    about z, x (2) towards y (1); about x, y (1) towards z (0); about y, z (0) towards x (2)."""
    n = 5
    data = random_data(rng, (n, n, n), np.float32)
    centre = (n // 2,) * 3
    zz, yy, xx = np.indices((n, n, n))
    cases = [
        (g.rotate_z, (2, 1), data[zz, n - 1 - xx, yy]),
        (g.rotate_x, (1, 0), data[n - 1 - yy, zz, xx]),
        (g.rotate_y, (0, 2), data[xx, yy, n - 1 - zz]),
    ]
    for builder, axes, expected in cases:
        np.testing.assert_array_equal(expected, np.rot90(data, 1, axes=axes))
        inverse = np.round(about(centre, builder(-QUARTER)))
        for matrix in (inverse, inverse[:3].astype(np.float32)):
            got = to_np(nt.transform_3d(xp.asarray(data), matrix, interp=interp, border="CLAMP"))
            np.testing.assert_array_equal(got, expected)
        # The same turn through the axis-angle builder.
        axis = {g.rotate_z: [1.0, 0, 0], g.rotate_y: [0, 1.0, 0], g.rotate_x: [0, 0, 1.0]}[builder]
        inverse = np.round(about(centre, g.rotate(axis, -QUARTER)))
        got = to_np(nt.transform_3d(xp.asarray(data), inverse, interp=interp, border="CLAMP"))
        np.testing.assert_array_equal(got, expected)
        # Control: the opposite angle is the opposite turn.
        opposite = np.round(about(centre, builder(QUARTER)))
        got = to_np(nt.transform_3d(xp.asarray(data), opposite, interp=interp, border="CLAMP"))
        np.testing.assert_array_equal(got, np.rot90(data, -1, axes=axes))
        assert not np.array_equal(got, expected)


# -- batches, matrix forms, output shape ----------------------------------------------------------
def test_one_matrix_per_batch_element(xp, rng):
    shifts = np.array([[1, -2], [0, 3], [-4, 1]], dtype=np.float64)
    matrices = g.translate(-shifts)  # (3, 3, 3)
    data = random_data(rng, (3, 6, 7), np.float32)
    d = xp.asarray(data)
    for interp in ("NEAREST", "LINEAR", "CUBIC"):
        got = to_np(nt.transform_2d(d, xp.asarray(matrices), interp=interp, border="PERIODIC"))
        assert got.shape == (3, 6, 7)
        for b in range(3):
            np.testing.assert_array_equal(got[b], np.roll(data[b], as_ints(shifts[b]), axis=(0, 1)))
        # Truncated matrices; one image for all matrices, with and without a batch axis of one.
        for source in (d[:1], d[0]):
            truncated = xp.asarray(matrices[:, :2])
            got = to_np(nt.transform_2d(source, truncated, interp=interp, border="PERIODIC"))
            assert got.shape == (3, 6, 7)
            for b in range(3):
                np.testing.assert_array_equal(got[b], np.roll(data[0], as_ints(shifts[b]), axis=(0, 1)))
        # Two batch axes on the input, one on the matrices: aligned on the right.
        stack = random_data(rng, (2, 3, 6, 7), np.float32)
        got = nt.transform_2d(xp.asarray(stack), xp.asarray(matrices), interp=interp, border="PERIODIC")
        got = to_np(got)
        assert got.shape == (2, 3, 6, 7)
        for a, b in np.ndindex(2, 3):
            np.testing.assert_array_equal(got[a, b], np.roll(stack[a, b], as_ints(shifts[b]), axis=(0, 1)))
        # A batch of matrices of size one is broadcast over the images.
        got = to_np(nt.transform_2d(d, xp.asarray(matrices[1:2]), interp=interp, border="PERIODIC"))
        np.testing.assert_array_equal(got, np.roll(data, (0, 3), axis=(1, 2)))

    volume = random_data(rng, (2, 4, 5, 6), np.float64)
    shifts3 = np.array([[1, 0, -2], [-1, 2, 3]], dtype=np.float64)
    got = to_np(nt.transform_3d(xp.asarray(volume), xp.asarray(g.translate(-shifts3)), border="PERIODIC"))
    for b in range(2):
        np.testing.assert_array_equal(got[b], np.roll(volume[b], as_ints(shifts3[b]), axis=(0, 1, 2)))


def test_the_last_row_of_a_square_matrix_is_not_read(xp, rng):
    data = xp.asarray(random_data(rng, (6, 7), np.float64))
    matrix = about((3, 3), g.rotate(0.3)) @ g.translate([0.4, -1.3])
    expected = to_np(nt.transform_2d(data, matrix, interp="CUBIC", border="MIRROR"))
    odd = matrix.copy()
    odd[2] = [5.0, -7.0, 3.0]
    for other in (matrix[:2], odd, xp.asarray(matrix)):
        got = to_np(nt.transform_2d(data, other, interp="CUBIC", border="MIRROR"))
        np.testing.assert_array_equal(got, expected)


def test_output_window_starts_at_the_same_index_as_the_input(xp, rng):
    data = random_data(rng, (6, 7), np.float32)
    d = xp.asarray(data)
    got = to_np(nt.transform_2d(d, np.eye(3), output_shape=(4, 9)))
    assert got.shape == (4, 9)
    np.testing.assert_array_equal(got[:, :7], data[:4])
    np.testing.assert_array_equal(got[:, 7:], 0)
    # A translation in the (inverse) matrix moves the window: here it starts at (2, 1).
    got = to_np(nt.transform_2d(d, g.translate([2.0, 1.0]), interp="NEAREST", output_shape=(3, 4)))
    np.testing.assert_array_equal(got, data[2:5, 1:5])
    volume = random_data(rng, (2, 4, 5, 6), np.float64)
    got = to_np(nt.transform_3d(xp.asarray(volume), g.translate([1.0, 2.0, 3.0]), output_shape=(2, 3, 2)))
    np.testing.assert_array_equal(got, volume[:, 1:3, 2:5, 3:5])


# -- general affine transforms against SciPy ------------------------------------------------------
def scipy_reference(data, inverse, order, mode, cvalue=0.0, prefilter=False):
    """``output[p] = input(inverse @ (p, 1))``, the coordinates computed here."""
    rank = data.ndim
    grid = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float64) for s in data.shape], indexing="ij"))
    homogeneous = np.concatenate([grid, np.ones((1,) + data.shape)])
    coordinates = np.einsum("ij,j...->i...", inverse[:rank], homogeneous)
    return scipy.ndimage.map_coordinates(
        data, coordinates, order=order, mode=mode, cval=cvalue, prefilter=prefilter
    )


def general_matrix(rng, shape):
    rank = len(shape)
    centre = np.array(shape) / rng.uniform(1.5, 3.0)
    if rank == 2:
        rotation = g.rotate(rng.uniform(-np.pi, np.pi))
    else:
        axis = rng.normal(size=3)
        rotation = g.rotate(axis / np.linalg.norm(axis), rng.uniform(-np.pi, np.pi))
    forward = (
        g.translate(centre) @ g.translate(rng.uniform(-2, 2, rank)) @ g.affine(rotation)
        @ g.affine(g.scale(rng.uniform(0.8, 1.25, rank))) @ g.translate(-centre)
    )
    return np.linalg.inv(forward)


@pytest.mark.parametrize("shape", [(17, 20), (16, 17), (10, 12, 11)])
@pytest.mark.parametrize(
    "interp,border,order,mode",
    [
        ("NEAREST", "ZERO", 0, "grid-constant"),
        ("LINEAR", "ZERO", 1, "grid-constant"),
        ("LINEAR", "VALUE", 1, "grid-constant"),
        ("LINEAR", "CLAMP", 1, "nearest"),
        ("LINEAR", "PERIODIC", 1, "grid-wrap"),
        ("LINEAR", "MIRROR", 1, "reflect"),
        ("LINEAR", "REFLECT", 1, "mirror"),
    ],
)
def test_rotation_scale_and_shift_match_scipy(xp, rng, shape, interp, border, order, mode):
    """Port of the idea of TEST_CASE("xform::transform_2d, vs scipy"), which reads SciPy outputs
    from files: here SciPy is called. Orders 0 and 1 coincide with NEAREST and LINEAR for the
    SciPy mode that extends the samples in the same pattern (see test_xform_interpolation.py)."""
    rank = len(shape)
    data = random_data(rng, shape, np.float64)
    inverse = general_matrix(rng, shape)
    cvalue = CVALUE if border == "VALUE" else 0.0
    expected = scipy_reference(data, inverse, order, mode, cvalue)
    options = {"rank": rank, "interp": interp, "border": border, "cvalue": cvalue}
    got = to_np(nt.transform(xp.asarray(data), inverse, **options))
    if order == 0:
        # A coordinate within rounding of a half may round the other way in the two computations.
        assert (got != expected).mean() < 0.01
    else:
        # 1e-10: the coordinates differ by 1e-14 (order of the sums), the slopes are below 10.
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)

    # Single precision, as noa is used: data and matrix in float32.
    got32 = nt.transform(
        xp.asarray(data.astype(np.float32)), inverse.astype(np.float32),
        rank=rank, interp=interp, border=border, cvalue=cvalue,
    )
    assert got32.dtype == np.float32
    if order == 1:
        # Coordinates up to 40 computed in float32 are good to a few 1e-6 per axis, and the slope
        # of the interpolant is below 10 per axis (noise within +-5). noa's own tests against
        # SciPy outputs, in single precision, use 1e-4.
        np.testing.assert_allclose(to_np(got32), expected, rtol=0, atol=5e-4)
        # The matrix sets the precision of the coordinates: a float64 matrix with float32 data.
        mixed = nt.transform(xp.asarray(data.astype(np.float32)), inverse, **options)
        assert mixed.dtype == np.float32
        np.testing.assert_allclose(to_np(mixed), expected, rtol=0, atol=2e-5)


@pytest.mark.parametrize("shape", [(17, 20), (13, 14, 15)])
def test_prefiltered_cubic_bspline_transform_matches_scipy_order_3(xp, rng, shape):
    """Order 3 with prefilter=True and mode='reflect' against cubic_bspline_prefilter followed
    by CUBIC_BSPLINE under Border.MIRROR. They coincide to the truncation of noa's prefilter
    initialisation (a few 1e-6 here, see test_xform_interpolation.py)."""
    rank = len(shape)
    data = random_data(rng, shape, np.float64)
    inverse = general_matrix(rng, shape)
    expected = scipy_reference(data, inverse, 3, "reflect", prefilter=True)
    coefficients = npf.cubic_bspline_prefilter(xp.asarray(data), rank=rank)
    got = to_np(nt.transform(coefficients, inverse, rank=rank, interp="CUBIC_BSPLINE", border="MIRROR"))
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-5)
    # Control: the transform does not prefilter by itself.
    raw = to_np(nt.transform(xp.asarray(data), inverse, rank=rank, interp="CUBIC_BSPLINE", border="MIRROR"))
    assert np.abs(raw - expected).max() > 0.1


def test_rotation_about_a_centre_keeps_the_centre_and_the_direction(xp):
    """A dot one pixel along +x from the centre, rotated by +90 degrees, ends one pixel along +y."""
    n = 9
    c = n // 2
    data = np.zeros((n, n), dtype=np.float32)
    data[c, c] = 1.0
    data[c, c + 1] = 2.0
    inverse = np.round(about((c, c), g.rotate(-QUARTER)))
    got = to_np(nt.transform_2d(xp.asarray(data), inverse))
    expected = np.zeros_like(data)
    expected[c, c] = 1.0
    expected[c + 1, c] = 2.0
    np.testing.assert_array_equal(got, expected)
    # By +45 degrees the dot goes to (c + 0.707, c + 0.707). The output pixel (c + 1, c + 1) reads
    # the input at the centre plus (0, sqrt(2)), which is sqrt(2) - 1 from the dot along x.
    inverse = about((c, c), g.rotate(-QUARTER / 2))
    got = to_np(nt.transform_2d(xp.asarray(data - (data == 1.0)), inverse))
    assert np.unravel_index(np.argmax(got), got.shape) == (c + 1, c + 1)
    np.testing.assert_allclose(got[c + 1, c + 1], 2.0 * (2.0 - np.sqrt(2.0)), rtol=0, atol=1e-5)
    # Control: by -45 degrees it goes to the other side in y.
    got = to_np(nt.transform_2d(xp.asarray(data - (data == 1.0)), about((c, c), g.rotate(QUARTER / 2))))
    assert np.unravel_index(np.argmax(got), got.shape) == (c - 1, c + 1)


# -- other dtypes, arguments ----------------------------------------------------------------------
def test_complex_data_and_the_border_value(xp, rng):
    data = random_data(rng, (2, 6, 7), np.complex64)
    inverse = (about((3, 3), g.rotate(0.4)) @ g.translate([0.3, 1.7])).astype(np.float32)
    cvalue = 1.5 - 0.5j
    for interp in ("LINEAR", "CUBIC", "LANCZOS4"):
        got = nt.transform_2d(xp.asarray(data), inverse, interp=interp, border=Border.VALUE, cvalue=cvalue)
        assert got.dtype == np.complex64
        options = {"interp": interp, "border": "VALUE"}
        re = nt.transform_2d(xp.asarray(data.real), inverse, cvalue=cvalue.real, **options)
        im = nt.transform_2d(xp.asarray(data.imag), inverse, cvalue=cvalue.imag, **options)
        np.testing.assert_allclose(to_np(got), to_np(re) + 1j * to_np(im), rtol=0, atol=1e-6)
    # Far outside, the output is the border value.
    far = g.translate([100.0, 100.0])
    got = to_np(nt.transform_2d(xp.asarray(data), far, interp="CUBIC", border="VALUE", cvalue=cvalue))
    np.testing.assert_array_equal(got, np.full(data.shape, cvalue, dtype=np.complex64))
    got = to_np(nt.transform_2d(xp.asarray(data), far, interp="CUBIC"))
    np.testing.assert_array_equal(got, 0)


def test_arguments_are_checked(xp):
    image = xp.zeros((6, 7), dtype=np.float32)
    volume = xp.zeros((4, 6, 7), dtype=np.float32)
    with pytest.raises(ValueError):
        nt.transform_2d(image, np.eye(2))  # a linear matrix: wrap it with geometry.affine
    with pytest.raises(ValueError):
        nt.transform_3d(volume, np.eye(3))
    with pytest.raises(ValueError):
        nt.transform_2d(image, np.eye(4))
    with pytest.raises(ValueError):
        nt.transform_3d(image, np.eye(4))  # not enough axes
    with pytest.raises(ValueError):
        nt.transform(image, np.eye(3), rank=1)
    with pytest.raises(ValueError):
        nt.transform_2d(image, np.eye(3), border="NOTHING")
    with pytest.raises(ValueError):
        nt.transform_2d(image, np.eye(3), output_shape=(4, 5, 6))
    with pytest.raises(ValueError):
        nt.transform_2d(image, np.eye(3), output_shape=(0, 5))
    with pytest.raises(ValueError):
        nt.transform_2d(xp.zeros((2, 6, 7), dtype=np.float32), xp.zeros((3, 3, 3)))  # 2 images, 3 matrices
    with pytest.raises(TypeError):
        nt.transform_2d(xp.zeros((6, 7), dtype=np.int16), np.eye(3))
    # volume is fine as a batch of images
    assert nt.transform_2d(volume, np.eye(3)).shape == (4, 6, 7)
    if xp is not np:
        with pytest.raises(TypeError):  # an array of matrices has to be on the device
            nt.transform_2d(volume, np.broadcast_to(np.eye(3), (4, 3, 3)))
        with pytest.raises(TypeError):
            nt.transform_2d(np.zeros((6, 7), dtype=np.float32), xp.eye(3))
