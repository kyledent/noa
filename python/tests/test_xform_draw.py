# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Drawing of geometric shapes (noa_python.xform.draw).

References: scalar, loop-based definitions written here from noa's headers (float64, ``math``);
closed-form values of the raised-cosine edge at known distances; lattice-point counts of the
disc and the ball; symmetries; and the assertions of noa's own tests that need no asset file
(tests/noa/xform/TestXformShape.cpp: "2d matches 3d", "affine", "batched", "radius 0").
"""
import itertools
import math

import numpy as np
import pytest
from conftest import to_np

from noa_python.xform import draw as nd
from noa_python.xform import euler as ne
from noa_python.xform import geometry as ng
from noa_python.xform import quaternion as nq


# --------------------------------------------------------------------------------------------
# Loop references, from src/noa/xform/core/Draw.hpp. ``c`` is the coordinate relative to the centre.
# --------------------------------------------------------------------------------------------
def ref_sphere(c, radius, smoothness, cvalue, invert, smooth=True):
    d2 = sum(v * v for v in c)
    inside, outside = (0.0, cvalue) if invert else (cvalue, 0.0)
    if not smooth:
        return outside if d2 > radius * radius else inside
    if d2 > (radius + smoothness) ** 2:
        return outside
    if d2 <= radius * radius:
        return inside
    weight = math.cos(math.pi * (math.sqrt(d2) - radius) / smoothness)
    if invert:
        weight = -weight
    return (1 + weight) * 0.5 * cvalue


def ref_ellipse(c, radius, smoothness, cvalue, invert, smooth=True):
    radius = [max(r, 1e-6) for r in radius]
    inside, outside = (0.0, cvalue) if invert else (cvalue, 0.0)
    if not smooth:
        rho = sum((v / r) ** 2 for v, r in zip(c, radius))
        return inside if rho <= 1 else outside
    irho = math.sqrt(sum(v * v for v in c))
    if len(c) == 2:
        phi = math.atan2(c[0], c[1])
        erho = 1 / math.sqrt(math.cos(phi) ** 2 / radius[1] ** 2 + math.sin(phi) ** 2 / radius[0] ** 2)
    else:
        phi = math.atan2(c[1], c[2])
        theta = math.atan2(math.hypot(c[1], c[2]), c[0])
        erho = 1 / math.sqrt(
            math.cos(phi) ** 2 * math.sin(theta) ** 2 / radius[2] ** 2
            + math.sin(phi) ** 2 * math.sin(theta) ** 2 / radius[1] ** 2
            + math.cos(theta) ** 2 / radius[0] ** 2
        )
    if irho > erho + smoothness:
        return outside
    if irho <= erho:
        return inside
    cosine = math.cos(math.pi * (irho - erho) / smoothness)
    return (1 - cosine) * 0.5 * cvalue if invert else (1 + cosine) * 0.5 * cvalue


def ref_rectangle(c, radius, smoothness, cvalue, invert, smooth=True):
    a = [abs(v) for v in c]
    inside, outside = (0.0, cvalue) if invert else (cvalue, 0.0)
    if all(v <= r for v, r in zip(a, radius)):
        return inside
    if not smooth:
        return outside
    if any(v > r + smoothness for v, r in zip(a, radius)):
        return outside
    mask = 1.0
    for v, r in zip(a, radius):
        if r < v <= r + smoothness:
            mask *= (1 + math.cos(math.pi * (v - r) / smoothness)) * 0.5
    return (1 - mask) * cvalue if invert else mask * cvalue


def ref_cylinder(c, radius, length, smoothness, cvalue, invert, smooth=True):
    dz = abs(c[0])
    dyx2 = c[1] * c[1] + c[2] * c[2]
    inside, outside = (0.0, cvalue) if invert else (cvalue, 0.0)
    if not smooth:
        return outside if dz > length or dyx2 > radius * radius else inside
    if dz > length + smoothness or dyx2 > (radius + smoothness) ** 2:
        return outside
    mask = 1.0
    if dyx2 > radius * radius:
        mask = (1 + math.cos(math.pi * (math.sqrt(dyx2) - radius) / smoothness)) * 0.5
    if dz > length:
        mask *= (1 + math.cos(math.pi * (dz - length) / smoothness)) * 0.5
    return (1 - mask) * cvalue if invert else mask * cvalue


def ref_draw(shape, center, centered_fn, matrix=None, affine_convention=None):
    """Loop over the indices; ``matrix`` linear (about the centre) or affine (on the coordinates)."""
    n = len(shape)
    out = np.zeros(shape, dtype=np.float64)
    if matrix is not None:
        matrix = np.asarray(matrix, dtype=np.float64)
        is_affine = matrix.shape[1] == n + 1 if affine_convention is None else affine_convention
    for index in itertools.product(*[range(s) for s in shape]):
        if matrix is None:
            c = [index[j] - center[j] for j in range(n)]
        elif is_affine:
            c = [
                sum(matrix[r, k] * index[k] for k in range(n)) + (matrix[r, n] if matrix.shape[1] > n else 0.0)
                - center[r]
                for r in range(n)
            ]
        else:
            c = [sum(matrix[r, k] * (index[k] - center[k]) for k in range(n)) for r in range(n)]
        out[index] = centered_fn(c)
    return out


SHAPES_2D = {
    "sphere": (nd.Sphere((6.3, 7.6), 3.2, 2.5, 1.7), lambda c, s, inv, smooth: ref_sphere(c, 3.2, 2.5, 1.7, inv, smooth)),
    "ellipse": (
        nd.Ellipse((6.3, 7.6), (2.5, 4.4), 2.5, 1.7),
        lambda c, s, inv, smooth: ref_ellipse(c, (2.5, 4.4), 2.5, 1.7, inv, smooth),
    ),
    # Radii chosen so that no grid point lies on the edge: there, float32 and float64 coordinates
    # can fall on different sides (11 - 7.6 is 3.4000001 in single and 3.4000000000000004 in double).
    "rectangle": (
        nd.Rectangle((6.3, 7.6), (2.5, 3.45), 2.5, 1.7),
        lambda c, s, inv, smooth: ref_rectangle(c, (2.5, 3.45), 2.5, 1.7, inv, smooth),
    ),
}
SHAPES_3D = {
    "sphere": (nd.Sphere((4.2, 5.6, 5.1), 2.3, 2.0, -1.5), lambda c, s, inv, smooth: ref_sphere(c, 2.3, 2.0, -1.5, inv, smooth)),
    "ellipse": (
        nd.Ellipse((4.2, 5.6, 5.1), (1.5, 3.4, 2.6), 2.0, -1.5),
        lambda c, s, inv, smooth: ref_ellipse(c, (1.5, 3.4, 2.6), 2.0, -1.5, inv, smooth),
    ),
    "rectangle": (
        nd.Rectangle((4.2, 5.6, 5.1), (1.5, 2.4, 2.6), 2.0, -1.5),
        lambda c, s, inv, smooth: ref_rectangle(c, (1.5, 2.4, 2.6), 2.0, -1.5, inv, smooth),
    ),
    "cylinder": (
        nd.Cylinder((4.2, 5.6, 5.1), 2.4, 1.6, 2.0, -1.5),
        lambda c, s, inv, smooth: ref_cylinder(c, 2.4, 1.6, 2.0, -1.5, inv, smooth),
    ),
}


def with_invert(shape, invert):
    import dataclasses

    return dataclasses.replace(shape, invert=invert)


def transforms_2d():
    # The affine matrix turns about a point near the centre of the shapes, so that they stay in the grid.
    rotation = ng.rotate(math.radians(27.0))
    affine = ng.translate((6.7, 6.9)) @ ng.affine(rotation) @ ng.translate((-6.3, -7.6))
    return {"none": None, "linear": rotation, "affine23": affine[:2], "affine33": affine}


def transforms_3d():
    rotation = ne.euler2matrix(np.radians([20.0, 35.0, -15.0]), axes="zyx")
    affine = ng.translate((4.6, 4.9, 5.3)) @ ng.affine(rotation) @ ng.translate((-4.2, -5.6, -5.1))
    return {"none": None, "linear": rotation, "affine34": affine[:3], "affine44": affine}


@pytest.mark.parametrize("name", sorted(SHAPES_2D))
@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("smooth", [True, False])
@pytest.mark.parametrize("xform", ["none", "linear", "affine23", "affine33"])
def test_2d_shapes_match_the_loop_definition(xp, name, invert, smooth, xform):
    shape, fn = SHAPES_2D[name]
    shape = with_invert(shape, invert)
    matrix = transforms_2d()[xform]
    grid = (13, 16)
    expected = ref_draw(grid, shape.center, lambda c: fn(c, shape, invert, smooth), matrix)
    assert 0 < np.count_nonzero(expected) < expected.size  # the reference is not trivial
    for dtype, tolerance in ((np.float64, 1e-12), (np.float32, 2e-5)):
        # 1e-12: same formula in double precision; 2e-5: float32 coordinates and cosine, values of order 1.
        op = (shape.get if smooth else shape.get_binary)(dtype)
        got = nd.draw_2d(None, op, matrix, shape=grid, dtype=dtype, xp=xp)
        assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == grid
        # (A binary edge could flip where a float32 distance lands on the radius: none do here.)
        assert np.abs(to_np(got) - expected).max() <= tolerance


@pytest.mark.parametrize("name", sorted(SHAPES_3D))
@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("smooth", [True, False])
@pytest.mark.parametrize("xform", ["none", "linear", "affine34", "affine44"])
def test_3d_shapes_match_the_loop_definition(xp, name, invert, smooth, xform):
    shape, fn = SHAPES_3D[name]
    shape = with_invert(shape, invert)
    matrix = transforms_3d()[xform]
    grid = (9, 11, 10)
    expected = ref_draw(grid, shape.center, lambda c: fn(c, shape, invert, smooth), matrix)
    assert 0 < np.count_nonzero(expected) < expected.size
    op = (shape.get if smooth else shape.get_binary)(np.float64)
    got = nd.draw_3d(None, op, matrix, shape=grid, dtype=np.float64, xp=xp)
    assert type(got) is xp.ndarray and got.dtype == np.float64 and got.shape == grid
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)  # same formula in double precision


def test_control_linear_and_affine_conventions_differ(xp):
    # The centre of rotation is the object's centre for a linear matrix and the origin for an
    # affine one. Reading a linear matrix the affine way gives a clearly different drawing.
    shape, fn = SHAPES_2D["ellipse"]
    matrix = transforms_2d()["linear"]
    grid = (13, 16)
    got = to_np(nd.draw_2d(None, shape.get(), matrix, shape=grid, dtype=np.float64, xp=xp))
    right = ref_draw(grid, shape.center, lambda c: fn(c, shape, False, True), matrix)
    wrong = ref_draw(grid, shape.center, lambda c: fn(c, shape, False, True), matrix, affine_convention=True)
    assert np.abs(got - right).max() <= 1e-12
    assert np.abs(got - wrong).max() > 0.5


# --------------------------------------------------------------------------------------------
# Known answers.
# --------------------------------------------------------------------------------------------
def taper(d, smoothness):
    return (1 + math.cos(math.pi * d / smoothness)) / 2


def test_sphere_edge_profile_starts_at_the_radius(xp):
    # Radius 5, smoothness 4, cvalue 2: 2 up to and including distance 5, then the raised cosine
    # over distances (5, 9], 0 beyond.
    out = to_np(nd.draw_2d(None, nd.Sphere((16, 16), 5.0, 4.0, 2.0).get(), shape=(33, 33), dtype=np.float64, xp=xp))
    profile = out[16, 16:28]  # distances 0..11 along x
    expected = [2, 2, 2, 2, 2, 2, 2 * taper(1, 4), 2 * taper(2, 4), 2 * taper(3, 4), 0, 0, 0]
    np.testing.assert_allclose(profile, expected, rtol=0, atol=1e-15)
    assert profile[7] == pytest.approx(1.0, abs=1e-15)  # half-way down, 2 elements beyond the radius
    np.testing.assert_allclose(out[16:28, 16], expected, rtol=0, atol=1e-15)  # same along y
    # Control: a taper centred on the radius (from radius - 2 to radius + 2) would give half the
    # value at the radius, and one that ends at the radius would give 0.
    assert profile[5] == 2.0
    # Inverted: cvalue - drawing.
    inverted = to_np(
        nd.draw_2d(None, nd.Sphere((16, 16), 5.0, 4.0, 2.0, True).get(), shape=(33, 33), dtype=np.float64, xp=xp)
    )
    np.testing.assert_allclose(inverted, 2.0 - out, rtol=0, atol=1e-15)


def test_rectangle_edge_profile_and_corner(xp):
    out = to_np(
        nd.draw_2d(None, nd.Rectangle((16, 16), (3.0, 5.0), 4.0).get(), shape=(33, 33), dtype=np.float64, xp=xp)
    )
    # Along x (radius 5): 1 up to 5, taper over (5, 9].
    np.testing.assert_allclose(
        out[16, 16:28], [1, 1, 1, 1, 1, 1, taper(1, 4), 0.5, taper(3, 4), 0, 0, 0], rtol=0, atol=1e-15
    )
    # Along y (radius 3): 1 up to 3, taper over (3, 7].
    np.testing.assert_allclose(out[16:25, 16], [1, 1, 1, 1, taper(1, 4), 0.5, taper(3, 4), 0, 0], rtol=0, atol=1e-15)
    # In a corner the two tapers are multiplied.
    assert out[16 + 4, 16 + 7] == pytest.approx(taper(1, 4) * taper(2, 4), abs=1e-15)
    assert out[16 - 5, 16 - 6] == pytest.approx(taper(2, 4) * taper(1, 4), abs=1e-15)
    assert out[16 + 8, 16 + 10] == 0  # beyond the taper of both axes


def test_ellipse_edge_profile_along_its_axes(xp):
    out = to_np(
        nd.draw_2d(None, nd.Ellipse((16, 16), (3.0, 6.0), 4.0).get(), shape=(33, 33), dtype=np.float64, xp=xp)
    )
    # 1e-12: the radius in a direction goes through atan2, cos and a square root.
    np.testing.assert_allclose(
        out[16, 16:28], [1, 1, 1, 1, 1, 1, 1, taper(1, 4), 0.5, taper(3, 4), 0, 0], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(out[16:25, 16], [1, 1, 1, 1, taper(1, 4), 0.5, taper(3, 4), 0, 0], rtol=0, atol=1e-12)


def test_cylinder_edge_profiles(xp):
    # Radius 4, half-length 3, smoothness 2, axis along z.
    out = to_np(
        nd.draw_3d(None, nd.Cylinder((10, 10, 10), 4.0, 3.0, 2.0).get(), shape=(21, 21, 21), dtype=np.float64, xp=xp)
    )
    np.testing.assert_allclose(out[10:17, 10, 10], [1, 1, 1, 1, 0.5, 0, 0], rtol=0, atol=1e-15)  # along z
    np.testing.assert_allclose(out[10, 10, 10:18], [1, 1, 1, 1, 1, 0.5, 0, 0], rtol=0, atol=1e-15)  # along x
    np.testing.assert_allclose(out[10, 10:18, 10], [1, 1, 1, 1, 1, 0.5, 0, 0], rtol=0, atol=1e-15)  # along y
    assert out[10 + 4, 10, 10 + 5] == pytest.approx(0.25, abs=1e-15)  # both tapers
    assert out[10 - 3, 10, 10] == 1 and out[10 + 3, 10 - 4, 10] == 1  # the half-length is 3 each side
    binary = to_np(
        nd.draw_3d(
            None, nd.Cylinder((10, 10, 10), 4.0, 3.0, 2.0).get_binary(), shape=(21, 21, 21), dtype=np.float64, xp=xp
        )
    )
    # 7 slices, each a disc of radius 4: 49 lattice points.
    assert binary.sum() == 7 * 49


def test_disc_area_and_ball_volume(xp):
    # Number of lattice points within the radius (Gauss circle problem): 1257 for a radius of 20
    # in the plane, 4169 for a radius of 10 in space. Within 1 % of pi r^2 and 4/3 pi r^3.
    for get in ("get", "get_binary"):
        disc = to_np(nd.draw_2d(None, getattr(nd.Sphere((32, 32), 20.0), get)(), shape=(64, 64), xp=xp))
        assert disc.dtype == np.float32 and disc.sum() == 1257
        assert abs(disc.sum() - math.pi * 400) < 0.01 * math.pi * 400
        ball = to_np(nd.draw_3d(None, getattr(nd.Sphere((12, 12, 12), 10.0), get)(), shape=(25, 25, 25), xp=xp))
        assert ball.sum() == 4169
        assert abs(ball.sum() - 4 / 3 * math.pi * 1000) < 0.01 * 4 / 3 * math.pi * 1000
    # An ellipse of radii (20, 10): area 200 pi, within 2 %. (No exact count: the binary ellipse
    # divides by the radius, and a point on the edge can round to either side.)
    for get in ("get", "get_binary"):
        ellipse = to_np(nd.draw_2d(None, getattr(nd.Ellipse((32, 32), (20.0, 10.0)), get)(), shape=(64, 64), xp=xp))
        assert abs(ellipse.sum() - 200 * math.pi) < 0.02 * 200 * math.pi
    # A box of half-sizes (2, 3, 4) holds 5 x 7 x 9 lattice points.
    box = to_np(nd.draw_3d(None, nd.Rectangle((8, 8, 8), (2.0, 3.0, 4.0)).get(), shape=(17, 17, 17), xp=xp))
    assert box.sum() == 5 * 7 * 9


def test_control_a_wrong_radius_changes_the_area(xp):
    disc = to_np(nd.draw_2d(None, nd.Sphere((32, 32), 19.0).get(), shape=(64, 64), xp=xp))
    assert disc.sum() != 1257


def test_symmetries(xp):
    shapes = [
        nd.Sphere((10, 10), 4.5, 3.0).get(),
        nd.Ellipse((10, 10), (3.5, 6.0), 3.0).get(),
        nd.Rectangle((10, 10), (3.5, 6.0), 3.0).get(),
    ]
    for op in shapes:
        out = to_np(nd.draw_2d(None, op, shape=(21, 21), dtype=np.float64, xp=xp))
        # The centre is index 10 of 21: mirror symmetry along both axes.
        np.testing.assert_allclose(out, out[::-1, :], rtol=0, atol=1e-12)
        np.testing.assert_allclose(out, out[:, ::-1], rtol=0, atol=1e-12)
    disc = to_np(nd.draw_2d(None, shapes[0], shape=(21, 21), dtype=np.float64, xp=xp))
    np.testing.assert_allclose(disc, disc.T, rtol=0, atol=1e-15)
    # A quarter turn swaps the radii.
    for cls in (nd.Ellipse, nd.Rectangle):
        turned = nd.draw_2d(
            None, cls((10, 10), (3.5, 6.0), 3.0).get(), ng.rotate(math.pi / 2), shape=(21, 21), dtype=np.float64, xp=xp
        )
        swapped = nd.draw_2d(None, cls((10, 10), (6.0, 3.5), 3.0).get(), shape=(21, 21), dtype=np.float64, xp=xp)
        np.testing.assert_allclose(to_np(turned), to_np(swapped), rtol=0, atol=1e-9)  # cos(pi / 2) is 6e-17
        assert np.abs(to_np(swapped) - to_np(swapped).T).max() > 0.5  # control: the two radii differ
    # A sphere does not see a rotation about its centre; an off-centre affine rotation moves it.
    turned = nd.draw_2d(None, shapes[0], ng.rotate(0.7), shape=(21, 21), dtype=np.float64, xp=xp)
    np.testing.assert_allclose(to_np(turned), disc, rtol=0, atol=1e-12)
    moved = nd.draw_2d(None, shapes[0], ng.affine(ng.rotate(0.7)), shape=(21, 21), dtype=np.float64, xp=xp)
    assert np.abs(to_np(moved) - disc).max() > 0.5


def test_translation_through_an_affine_matrix(xp):
    # inverse = translate(-s): the drawing moves by +s.
    op = nd.Rectangle((10, 12), (2.0, 4.0), 3.0).get()
    plain = to_np(nd.draw_2d(None, op, shape=(24, 26), dtype=np.float64, xp=xp))
    moved = to_np(nd.draw_2d(None, op, ng.translate((-3.0, 2.0)), shape=(24, 26), dtype=np.float64, xp=xp))
    np.testing.assert_array_equal(moved[3:, :-2], plain[:-3, 2:])


# --------------------------------------------------------------------------------------------
# Inputs, operators, dtypes, batches.
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_default_operator_multiplies_and_keeps_the_dtype(xp, rng, dtype):
    data = rng.standard_normal((3, 14, 15))
    if np.dtype(dtype).kind == "c":
        data = data + 1j * rng.standard_normal((3, 14, 15))
    data = data.astype(dtype)
    op = nd.Ellipse((7, 7), (3.0, 5.0), 3.0).get()
    drawing = nd.draw_2d(None, op, shape=(14, 15), dtype=np.float64, xp=xp)
    got = nd.draw_2d(xp.asarray(data), op)
    assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == data.shape
    expected = data.astype(np.complex128 if np.dtype(dtype).kind == "c" else np.float64) * to_np(drawing)
    # 1e-6 relative: one float32 product.
    np.testing.assert_allclose(to_np(got), expected.astype(dtype), rtol=1e-6, atol=0)
    assert np.count_nonzero(to_np(got)) < got.size  # the drawing is 0 somewhere


def test_integer_input_rounds_the_drawing(xp):
    data = xp.full((21, 21), 7, dtype=xp.int32)
    out = to_np(nd.draw_2d(data, nd.Sphere((10, 10), 4.0, 4.0).get()))
    assert out.dtype == np.int32
    # Distances 0..4: 1; 5: 0.85 -> 1; 6: 0.5 -> 1 (half away from zero); 7: 0.15 -> 0.
    np.testing.assert_array_equal(out[10, 10:19], [7, 7, 7, 7, 7, 7, 7, 0, 0])


def test_binary_operator(xp, rng):
    data = xp.asarray(rng.standard_normal((12, 13)).astype(np.float32))
    op = nd.Rectangle((6, 6), (2.0, 3.0), 2.0, 3.0).get(np.float32)
    drawing = nd.draw_2d(None, op, shape=(12, 13), xp=xp)
    added = nd.draw_2d(data, op, None, lambda lhs, rhs: lhs + rhs)
    assert added.dtype == np.float32
    np.testing.assert_allclose(to_np(added), to_np(data) + to_np(drawing), rtol=0, atol=1e-6)
    # noa's own tests apply an inverted mask as input * (cvalue - mask).
    inverted = nd.draw_2d(data, nd.Rectangle((6, 6), (2.0, 3.0), 2.0, 3.0, True).get(np.float32))
    np.testing.assert_allclose(to_np(inverted), to_np(data) * (3.0 - to_np(drawing)), rtol=0, atol=1e-5)


def test_output_dtype_without_input(xp):
    op = nd.Sphere((5, 5), 3.0, 2.0).get()
    reference = to_np(nd.draw_2d(None, op, shape=(11, 11), dtype=np.float64, xp=xp))
    for dtype in (np.float32, np.float64, np.complex64, np.complex128):
        out = nd.draw_2d(None, op, shape=(11, 11), dtype=dtype, xp=xp)
        assert type(out) is xp.ndarray and out.dtype == dtype
        np.testing.assert_allclose(to_np(out), reference.astype(dtype), rtol=1e-6, atol=0)
    assert nd.draw_2d(None, op, shape=(2, 3, 11, 11), xp=xp).shape == (2, 3, 11, 11)
    assert nd.draw_2d(None, op, shape=(11, 11), xp=xp).dtype == np.float32
    # A float32 operator computes in float32: close to, but not the same as, the float64 one.
    single = to_np(nd.draw_2d(None, nd.Sphere((5, 5), 3.0, 2.0).get(np.float32), shape=(11, 11), dtype=np.float64, xp=xp))
    assert 0 < np.abs(single - reference).max() < 1e-6


def test_input_batches_broadcast_to_the_shape(xp, rng):
    data = xp.asarray(rng.standard_normal((1, 10, 11)).astype(np.float32))
    ops = [nd.Sphere((5, 5), r, 2.0).get(np.float32) for r in (1.0, 2.0, 3.0)]
    out = nd.draw_2d(data, ops, shape=(3, 10, 11))
    assert out.shape == (3, 10, 11)
    for k, op in enumerate(ops):
        np.testing.assert_array_equal(to_np(out[k]), to_np(nd.draw_2d(data[0], op)))
    assert np.abs(to_np(out[0]) - to_np(out[2])).max() > 0.1  # control: the operators differ


def test_quaternion_and_matrix_agree(xp):
    rotation = ne.euler2matrix(np.radians([20.0, 35.0, -15.0]), axes="zyx")
    q = nq.matrix2quaternion(rotation)
    op = nd.Ellipse((7, 8, 9), (2.0, 4.0, 6.0), 3.0).get()
    by_matrix = nd.draw_3d(None, op, rotation, shape=(15, 16, 17), dtype=np.float64, xp=xp)
    by_quaternion = nd.draw_3d(None, op, q, shape=(15, 16, 17), dtype=np.float64, xp=xp, quaternions=True)
    np.testing.assert_allclose(to_np(by_quaternion), to_np(by_matrix), rtol=0, atol=1e-9)
    plain = nd.draw_3d(None, op, shape=(15, 16, 17), dtype=np.float64, xp=xp)
    assert np.abs(to_np(plain) - to_np(by_matrix)).max() > 0.5  # control: the rotation matters


def test_draw_at_and_draw_at_centered(xp, rng):
    op = nd.Ellipse((6.3, 7.6), (2.5, 4.4), 2.5, 1.7).get()
    coordinates = rng.uniform(0, 14, size=(50, 2))
    matrix = transforms_2d()["affine23"]
    got = nd.draw_at(op, xp.asarray(coordinates), matrix)
    assert type(got) is xp.ndarray and got.shape == (50,) and got.dtype == np.float64
    expected = []
    for y, x in coordinates:
        c = matrix @ np.array([y, x, 1.0]) - np.array([6.3, 7.6])
        expected.append(ref_ellipse(list(c), (2.5, 4.4), 2.5, 1.7, False))
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-12)
    centered = op.draw_at_centered(xp.asarray(coordinates - np.array([6.3, 7.6])))
    np.testing.assert_allclose(to_np(centered), to_np(op.draw_at(xp.asarray(coordinates))), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(op.center, [6.3, 7.6])


def test_blocks_do_not_change_the_result(xp, monkeypatch):
    op = nd.Cylinder((6, 7, 8), 3.0, 2.0, 2.0).get()
    matrix = transforms_3d()["affine34"]
    whole = to_np(nd.draw_3d(None, op, matrix, shape=(13, 14, 15), dtype=np.float64, xp=xp))
    monkeypatch.setattr(nd, "_BLOCK_POINTS", 14 * 15 * 2 + 1)  # 2 slices at a time
    blocked = to_np(nd.draw_3d(None, op, matrix, shape=(13, 14, 15), dtype=np.float64, xp=xp))
    np.testing.assert_array_equal(blocked, whole)


def test_errors(xp):
    circle = nd.Sphere((5, 5), 3.0).get()
    with pytest.raises(ValueError):
        nd.draw_3d(None, circle, shape=(4, 11, 11), xp=xp)  # 2 coordinates, rank 3
    with pytest.raises(ValueError):
        nd.draw_2d(None, circle, shape=None, xp=xp)
    with pytest.raises(ValueError):
        nd.draw_2d(None, circle, np.eye(4), shape=(11, 11), xp=xp)  # a 4x4 matrix is for 3-D
    with pytest.raises(ValueError):
        nd.draw_2d(None, [circle, circle], shape=(3, 11, 11), xp=xp)  # 2 operators, 3 batches
    with pytest.raises(ValueError):
        nd.draw_2d(xp.zeros((2, 11, 11), dtype=xp.float32), circle, shape=(3, 11, 11))
    with pytest.raises(ValueError):
        nd.draw_2d(xp.zeros((11, 12), dtype=xp.float32), circle, shape=(11, 11))
    with pytest.raises(ValueError):
        nd.Cylinder((5, 5), 3.0, 2.0).get()  # a cylinder has 3 coordinates
    with pytest.raises(TypeError):
        nd.Sphere((5, 5), 3.0).get(np.int32)
    with pytest.raises(TypeError):
        nd.draw_2d(None, [circle, nd.Sphere((5, 5), 3.0).get(np.float32)], shape=(2, 11, 11), xp=xp)
    # An empty array of transforms is no transformation, as in noa.
    plain = nd.draw_2d(None, circle, shape=(11, 11), xp=xp)
    empty = nd.draw_2d(None, circle, np.zeros((0, 2, 2)), shape=(11, 11), xp=xp)
    np.testing.assert_array_equal(to_np(plain), to_np(empty))


# --------------------------------------------------------------------------------------------
# noa's own tests (tests/noa/xform/TestXformShape.cpp), the ones without asset files.
# --------------------------------------------------------------------------------------------
def test_noa_radius_zero(xp):
    # "draw, radius 0": a single element is drawn.
    for shape in (nd.Ellipse((32.0, 32.0), (0.0, 0.0)), nd.Sphere((32.0, 32.0), 0.0), nd.Rectangle((32.0, 32.0), (0.0, 0.0))):
        for op in (shape.get_binary(), shape.get()):
            array = to_np(nd.draw_2d(None, op, shape=(64, 64), dtype=np.float64, xp=xp))
            assert array.sum() == 1.0 and array[32, 32] == 1.0


def random_input(xp, rng, shape, dtype):
    data = rng.uniform(-5, 5, size=shape)
    if np.dtype(dtype).kind == "c":
        data = data + 1j * rng.uniform(-5, 5, size=shape)
    return xp.asarray(data.astype(dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["sphere", "rectangle", "ellipse"])
@pytest.mark.parametrize("invert", [False, True])
def test_noa_2d_matches_3d(xp, rng, dtype, kind, invert):
    # "xform::sphere/rectangle/ellipse, 2d matches 3d": a (B, 1, H, W) drawing with the centre at
    # z = 0 and a rotation about z is the (B, 1, H, W) 2-D drawing with the in-plane rotation.
    shape = (2, 1, 70, 83)
    center_2d = (35.0, 41.0)
    center_3d = (0.0, 35.0, 41.0)
    angle = math.radians(25.0) if kind == "ellipse" else math.radians(-67.0)
    inv_2d = ng.rotate(-angle)
    inv_3d = np.swapaxes(ne.euler2matrix(np.array([angle, 0.0, 0.0])), -1, -2)
    if kind == "sphere":
        op_2d = nd.Sphere(center_2d, 20.0, 5.0, 1.0, invert).get()
        op_3d = nd.Sphere(center_3d, 20.0, 5.0, 1.0, invert).get()
    elif kind == "rectangle":
        op_2d = nd.Rectangle(center_2d, (20.0, 20.0), 5.0, 1.0, invert).get()
        op_3d = nd.Rectangle(center_3d, (1.0, 20.0, 20.0), 5.0, 1.0, invert).get()
    else:
        op_2d = nd.Ellipse(center_2d, (40.0, 25.0), 5.0, 1.0, invert).get()
        op_3d = nd.Ellipse(center_3d, (1.0, 40.0, 25.0), 5.0, 1.0, invert).get()
    data = random_input(xp, rng, shape, dtype)
    output_2d = nd.draw_2d(data, op_2d, inv_2d)
    output_3d = nd.draw_3d(data, op_3d, inv_3d)
    assert output_2d.dtype == dtype and output_3d.dtype == dtype and output_2d.shape == shape
    assert np.abs(to_np(output_2d) - to_np(output_3d)).max() <= 1e-4  # noa's tolerance
    assert np.abs(to_np(output_2d) - to_np(data)).max() > 1  # control: the drawing changed the input


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_noa_ellipse_2d_affine(xp, rng, dtype):
    shape = (3, 96, 110)
    ellipse = nd.Ellipse((48.0, 55.0), (40.0, 25.0), 5.0)
    angle = math.radians(25.0)
    center = np.asarray(ellipse.center)
    linear = ng.rotate(-angle)
    affine = ng.translate(center) @ ng.affine(ng.rotate(-angle)) @ ng.translate(-center)
    data = random_input(xp, rng, shape, dtype)
    output_linear = nd.draw_2d(data, ellipse.get(), linear)
    output_affine = nd.draw_2d(data, ellipse.get(), affine)
    assert np.abs(to_np(output_linear) - to_np(output_affine)).max() <= 1e-4
    assert np.abs(to_np(output_linear) - to_np(nd.draw_2d(data, ellipse.get()))).max() > 1  # control


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_noa_ellipse_3d_affine(xp, rng, dtype):
    shape = (2, 40, 50, 64)
    ellipse = nd.Ellipse((20.0, 25.0, 32.0), (10.0, 15.0, 25.0), 5.0)
    center = np.asarray(ellipse.center)
    linear = np.swapaxes(ne.euler2matrix(np.radians([25.0, 15.0, 0.0])), -1, -2)
    affine = ng.translate(center) @ ng.affine(linear) @ ng.translate(-center)
    data = random_input(xp, rng, shape, dtype)
    output_linear = nd.draw_3d(data, ellipse.get(), linear)
    output_affine = nd.draw_3d(data, ellipse.get(), affine)
    assert np.abs(to_np(output_linear) - to_np(output_affine)).max() <= 1e-4
    assert np.abs(to_np(output_linear) - to_np(nd.draw_3d(data, ellipse.get()))).max() > 1  # control


def test_noa_draw_2d_batched(xp):
    # "xform::draw, 2d batched": one matrix per batch element equals one call per element.
    shape = (10, 124, 115)
    center = (62.0, 57.5)
    matrices = np.stack([ng.rotate(np.float32(i * 4)) for i in range(shape[0])])
    assert matrices.dtype == np.float32 and matrices.shape == (10, 2, 2)
    operators = {
        "ellipse": nd.Ellipse(center, (42.0, 12.0), 10.0).get(np.float32),
        "sphere": nd.Sphere(center, 126.0, 10.0).get(np.float32),
        "rectangle": nd.Rectangle(center, (42.0, 12.0), 10.0).get(np.float32),
    }
    for name, op in operators.items():
        batched = nd.draw_2d(None, op, xp.asarray(matrices), shape=shape, xp=xp)
        assert batched.shape == shape and batched.dtype == np.float32
        for i in range(shape[0]):
            serial = nd.draw_2d(None, op, matrices[i], shape=shape[1:], xp=xp)
            assert np.abs(to_np(batched[i]) - to_np(serial)).max() <= 1e-6, name
        if name != "sphere":
            assert np.abs(to_np(batched[0]) - to_np(batched[1])).max() > 0.5  # control: the matrices differ


def test_noa_draw_3d_batched(xp):
    shape = (4, 55, 65, 58)
    center = (27.5, 32.5, 29.0)
    matrices = np.stack([ne.euler2matrix(np.array([float(i * 4), 0.0, 0.0]), axes="zyx") for i in range(shape[0])])
    operators = {
        "ellipse": nd.Ellipse(center, (9.0, 21.0, 8.0), 10.0).get(),
        "sphere": nd.Sphere(center, 91.0, 10.0).get(),
        "rectangle": nd.Rectangle(center, (9.0, 21.0, 8.0), 10.0).get(),
        "cylinder": nd.Cylinder(center, 45.0, 71.0, 10.0).get(),
    }
    for name, op in operators.items():
        batched = nd.draw_3d(None, op, xp.asarray(matrices), shape=shape, xp=xp)
        assert batched.shape == shape and batched.dtype == np.float32
        for i in range(shape[0]):
            serial = nd.draw_3d(None, op, matrices[i], shape=shape[1:], xp=xp)
            assert np.abs(to_np(batched[i]) - to_np(serial)).max() <= 1e-6, name
        if name in ("ellipse", "rectangle"):
            assert np.abs(to_np(batched[0]) - to_np(batched[1])).max() > 0.5
