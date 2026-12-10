# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/Symmetry.hpp and src/noa/xform/core/Symmetry.hpp;
# tests/noa/xform/TestXformSymmetry.cpp.
"""Symmetry matrices and symmetrize_2d/3d.

References: group properties of the matrix sets, NumPy's own index manipulations (``rot90``,
reversal) for four-fold and two-fold axes on odd grids, and the mean of copies transformed one
by one with ``transform_2d``/``transform_3d`` and matrices composed in the test in double
precision.

The last two tests read the files of noa's own test-suite (noa-data, assets/xform; keys
``symmetry_2d`` and ``symmetry_3d`` of tests.yaml) and are skipped unless NOA_DATA_PATH is set.
"""
import math

import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python.xform import geometry as g
from noa_python.xform import prefilter as npf
from noa_python.xform import symmetry as ns
from noa_python.xform import transform as nt
from noa_python.xform.euler import euler2matrix
from noa_python.xform.interpolation import Interp


def noise(rng, shape, dtype=np.float32):
    data = rng.uniform(-5, 5, shape)
    if np.issubdtype(dtype, np.complexfloating):
        data = data + 1j * rng.uniform(-5, 5, shape)
    return data.astype(dtype)


def about(centre, linear):
    centre = np.asarray(centre, dtype=np.float64)
    return g.translate(centre) @ g.affine(linear) @ g.translate(-centre)


def rotation(rank, angle):
    return g.rotate(angle) if rank == 2 else g.rotate_z(angle)


def composed_reference(xp, data, rank, order, centre, interp, pre=None, post=None, output_shape=None):
    """Mean of the copies of ``data`` transformed one by one, in double precision.

    Term k samples the input at ``pre @ T(c) @ S_k @ T(-c) @ post @ p`` (S_0 is the identity).
    """
    def square(matrix):
        out = np.eye(rank + 1)
        if matrix is not None:
            out[:rank] = np.asarray(matrix, dtype=np.float64)[:rank]
        return out

    pre, post = square(pre), square(post)
    wide = np.complex128 if np.iscomplexobj(data) else np.float64
    x = xp.asarray(data.astype(wide))
    total = 0
    for k in range(order):
        matrix = pre @ about(centre, rotation(rank, k * 2 * np.pi / order)) @ post
        total = total + to_np(nt.transform(x, matrix, rank=rank, interp=interp, output_shape=output_shape))
    return total / order


# -- SymmetryCode ---------------------------------------------------------------------------------
@pytest.mark.parametrize("text, order, kind, back", [
    ("C3", 3, "C", "C3"),
    ("  c12\t", 12, "C", "C12"),
    ("C", 0, "C", "C"),
    ("o", 0, "O", "O"),
    ("D2", 2, "D", "D2"),
    ("i1", 1, "I", "I1"),
    ("C+4", 4, "C", "C4"),       # one leading '+' is skipped
    ("C 5", 5, "C", "C5"),       # blanks before the number are skipped
    ("C3x", 3, "C", "C3"),       # from_chars reads the leading integer and ignores the rest
    ("C-2", -2, "C", "C-2"),     # parses; Symmetry refuses it
    ("C0", 0, "C", "C"),
    ("C+-3", -3, "C", "C-3"),    # the '+' is skipped, then from_chars reads the sign
])
def test_symmetry_code_parses_as_noa(text, order, kind, back):
    code = ns.SymmetryCode.from_string(text)
    assert code == ns.SymmetryCode(order=order, type=kind)
    assert code.to_string() == back


@pytest.mark.parametrize("text", ["", "   ", "Cx", "C+", "C++3", "C99999999999", "C.5"])
def test_symmetry_code_refuses_what_noa_refuses(text):
    assert ns.SymmetryCode.from_string(text) is None


# -- Symmetry: the matrix sets --------------------------------------------------------------------
@pytest.mark.parametrize("code", ["D2", "D7", "O", "I", "I1", "I2", "T", "C", "C0", "C-3", "X4"])
def test_only_cyclic_symmetries_are_supported_as_in_noa(code):
    with pytest.raises(ValueError, match="not supported"):
        ns.Symmetry(code, 3)
    with pytest.raises(ValueError, match="not supported"):
        ns.Symmetry(ns.SymmetryCode.from_string(code), 2)


def test_unparsable_code_is_an_error():
    with pytest.raises(ValueError, match="parse"):
        ns.Symmetry("Cx", 3)
    with pytest.raises(ValueError, match="rank"):
        ns.Symmetry("C2", 4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6, 7, 12])
def test_cx_matrices_count_order_and_group_properties(xp, order, rank, dtype):
    symmetry = ns.Symmetry(f"c{order}", rank, dtype=dtype, xp=xp)
    assert symmetry.code == ns.SymmetryCode(order=order, type="C")
    assert symmetry.rank == rank and symmetry.dtype == dtype and len(symmetry) == order - 1
    assert symmetry.is_empty() == (order == 1)
    assert type(symmetry.matrices) is xp.ndarray
    m = to_np(symmetry.matrices)
    assert m.shape == (order - 1, rank, rank) and m.dtype == dtype
    tol = 1e-6 if dtype == np.float32 else 1e-14  # one rounding of sin/cos, then a few products
    eye = np.eye(rank)

    # The identity is not stored, and matrix i is the rotation by (i + 1) * 2 pi / order about z:
    # x towards y for a positive angle, i.e. [[cos, sin], [-sin, cos]] in (y, x).
    for i in range(order - 1):
        a = (i + 1) * 2 * math.pi / order
        expected = np.eye(rank)
        expected[-2:, -2:] = [[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]
        np.testing.assert_allclose(m[i], expected, rtol=0, atol=tol)
        assert abs(m[i] - eye).max() > 0.1

    group = np.concatenate([eye[None], m.astype(np.float64)])
    for a in group:
        np.testing.assert_allclose(a @ a.T, eye, rtol=0, atol=4 * tol)       # orthonormal
        assert abs(np.linalg.det(a) - 1) < 4 * tol                           # proper rotation
        np.testing.assert_allclose(np.linalg.matrix_power(a, order), eye, rtol=0, atol=4 * order * tol)
        for b in group:                                                      # closure
            assert min(abs(a @ b - c).max() for c in group) < 4 * tol
    # All the elements are distinct: the set is the whole group of order `order`.
    for i in range(order):
        for j in range(i):
            assert abs(group[i] - group[j]).max() > 0.01


def test_known_matrices(xp):
    np.testing.assert_allclose(to_np(ns.Symmetry("C2", 2, xp=xp).matrices), [[[-1, 0], [0, -1]]], atol=1e-7)
    np.testing.assert_allclose(
        to_np(ns.Symmetry("C4", 2, xp=xp).matrices),
        [[[0, 1], [-1, 0]], [[-1, 0], [0, -1]], [[0, -1], [1, 0]]], atol=2e-7,
    )
    np.testing.assert_allclose(
        to_np(ns.Symmetry("C2", 3, xp=xp).matrices), [[[1, 0, 0], [0, -1, 0], [0, 0, -1]]], atol=1e-7
    )
    c3 = to_np(ns.cx_symmetry_matrices(3, 3, np.float64, xp))
    h, s = 0.5, math.sqrt(3) / 2
    np.testing.assert_allclose(
        c3, [[[1, 0, 0], [0, -h, s], [0, -s, -h]], [[1, 0, 0], [0, -h, -s], [0, s, -h]]], atol=1e-15
    )


def test_from_matrices_and_to(xp):
    symmetry = ns.Symmetry("C5", 3)
    moved = symmetry.to(xp)
    assert type(moved.matrices) is xp.ndarray and moved.code == symmetry.code
    np.testing.assert_array_equal(to_np(moved.matrices), symmetry.matrices)
    back = moved.to(np)
    assert type(back.matrices) is np.ndarray
    np.testing.assert_array_equal(back.matrices, symmetry.matrices)
    imported = ns.Symmetry.from_matrices(xp.asarray(symmetry.matrices[:2]), ns.SymmetryCode(5, "C"))
    assert len(imported) == 2 and imported.rank == 3
    with pytest.raises(ValueError):
        ns.Symmetry.from_matrices(xp.zeros((3, 3), dtype=np.float32), ns.SymmetryCode(5, "C"))
    with pytest.raises(TypeError):
        ns.Symmetry.from_matrices(xp.zeros((1, 3, 3), dtype=np.int32), ns.SymmetryCode(2, "C"))


# -- symmetrize: known answers --------------------------------------------------------------------
@pytest.mark.parametrize("interp", ["NEAREST", "LINEAR", "CUBIC", "LANCZOS4", "LINEAR_FAST"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
def test_c4_and_c2_on_an_odd_grid_are_means_of_rot90(xp, rng, interp, dtype):
    # On an odd n x n grid the centre n // 2 is the middle pixel, so the rotations by multiples
    # of 90 degrees map pixels onto pixels: the symmetrised image is the mean of the rot90 copies.
    # 1e-4: the float32 cos(pi / 2) is 4e-8, so coordinates are off the pixels by ~1e-6, times the
    # slope of noise of amplitude 5.
    data = noise(rng, (2, 9, 9), dtype)
    x = xp.asarray(data)
    for order in (2, 4):
        got = ns.symmetrize_2d(x, ns.Symmetry(f"C{order}", 2, dtype=np.float32, xp=xp), interp=interp)
        assert type(got) is xp.ndarray and got.dtype == dtype and got.shape == data.shape
        step = 4 // order
        expected = sum(np.rot90(data, k * step, axes=(-2, -1)) for k in range(order)) / order
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-4)

    volume = noise(rng, (5, 7, 7), dtype)
    got = ns.symmetrize_3d(xp.asarray(volume), ns.Symmetry("C4", 3, xp=xp), interp=interp)
    assert got.dtype == dtype and got.shape == volume.shape
    expected = sum(np.rot90(volume, k, axes=(1, 2)) for k in range(4)) / 4  # about z: each z plane turns
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-4)
    # The 3-D C2 axis is z, not x or y: z is not reversed.
    got = ns.symmetrize_3d(xp.asarray(volume), ns.Symmetry("C2", 3, xp=xp), interp=interp)
    np.testing.assert_allclose(to_np(got), (volume + volume[:, ::-1, ::-1]) / 2, rtol=0, atol=1e-4)
    assert abs(to_np(got) - (volume + volume[::-1, ::-1, :]) / 2).max() > 0.5  # control: wrong axis


def test_control_the_centre_is_n_floor_2(xp, rng):
    # On an even grid the centre n // 2 is not the middle of the array: C2 is not a plain reversal
    # but a reversal of the array without its first row and column.
    data = noise(rng, (8, 8))
    got = to_np(ns.symmetrize_2d(xp.asarray(data), ns.Symmetry("C2", 2, xp=xp)))
    assert abs(got - (data + data[::-1, ::-1]) / 2).max() > 0.5
    inner = (data[1:, 1:] + data[1:, 1:][::-1, ::-1]) / 2
    np.testing.assert_allclose(got[1:, 1:], inner, rtol=0, atol=1e-4)
    # Row 0 and column 0 map to index 8, out of bounds: only the identity term remains.
    np.testing.assert_allclose(got[0], data[0] / 2, rtol=0, atol=1e-4)
    np.testing.assert_allclose(got[:, 0], data[:, 0] / 2, rtol=0, atol=1e-4)
    # The centre of the geometric middle, given explicitly, is the plain reversal.
    got = to_np(ns.symmetrize_2d(xp.asarray(data), ns.Symmetry("C2", 2, xp=xp), symmetry_center=(3.5, 3.5)))
    np.testing.assert_allclose(got, (data + data[::-1, ::-1]) / 2, rtol=0, atol=1e-4)
    # And a centre off by one pixel is a clearly different image.
    other = to_np(ns.symmetrize_2d(xp.asarray(data), ns.Symmetry("C2", 2, xp=xp), symmetry_center=(4.5, 3.5)))
    assert abs(other - got).max() > 0.5


def test_normalize_false_is_the_plain_sum(xp, rng):
    data = noise(rng, (9, 9))
    symmetry = ns.Symmetry("C4", 2, xp=xp)
    got = to_np(ns.symmetrize_2d(xp.asarray(data), symmetry, normalize=False))
    np.testing.assert_allclose(got, sum(np.rot90(data, k) for k in range(4)), rtol=0, atol=4e-4)
    normalized = to_np(ns.symmetrize_2d(xp.asarray(data), symmetry))
    np.testing.assert_allclose(normalized, got * np.float32(0.25), rtol=0, atol=1e-6)


# -- symmetrize: composed references --------------------------------------------------------------
@pytest.mark.parametrize("interp", ["LINEAR", "CUBIC", "CUBIC_BSPLINE", "LANCZOS6"])
@pytest.mark.parametrize("rank, shape, order", [
    (2, (16, 17), 3), (2, (2, 15, 12), 5), (2, (11, 11), 7),
    (3, (8, 9, 10), 3), (3, (2, 7, 8, 8), 6),
])
def test_symmetrize_is_the_mean_of_the_transformed_copies(xp, rng, interp, rank, shape, order):
    # 5e-4: coordinates are float32 in the library and float64 in the reference; on an axis of
    # ~16 pixels they differ by ~2e-6, times the slope of noise of amplitude 5 and the kernel sum.
    data = noise(rng, shape)
    spatial = shape[-rank:]
    for centre in (None, [s / 2 - 0.3 for s in spatial]):
        got = ns.symmetrize(
            xp.asarray(data), ns.Symmetry(f"C{order}", rank, xp=xp), interp=interp, symmetry_center=centre
        )
        assert type(got) is xp.ndarray and got.dtype == np.float32 and got.shape == shape
        c = [s // 2 for s in spatial] if centre is None else centre
        expected = composed_reference(xp, data, rank, order, c, interp)
        if interp == "CUBIC_BSPLINE":
            # Inherited from noa: without pre/post matrices the identity term is the input sample,
            # not the (smoothing) B-spline value at that sample.
            eye = np.eye(rank + 1)
            smoothed = to_np(nt.transform(xp.asarray(data.astype(np.float64)), eye, rank=rank, interp=interp))
            expected = expected + (data - smoothed) / order
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=5e-4)


def test_float64_symmetry_and_input_agree_with_the_reference_to_double_precision(xp, rng):
    data = noise(rng, (12, 13), np.float64)
    got = ns.symmetrize_2d(xp.asarray(data), ns.Symmetry("C3", 2, dtype=np.float64, xp=xp), interp="CUBIC")
    assert got.dtype == np.float64
    expected = composed_reference(xp, data, 2, 3, (6, 6), "CUBIC")
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-11)  # only the order of the products differs


@pytest.mark.parametrize("interp", ["LINEAR", "CUBIC", "CUBIC_BSPLINE"])
@pytest.mark.parametrize("rank", [2, 3])
def test_pre_and_post_matrices(xp, rng, interp, rank):
    shape = (14, 15) if rank == 2 else (8, 9, 10)
    data = noise(rng, shape)
    centre = [5.25, 6.5] if rank == 2 else [3.5, 4.25, 5.0]
    shift = [1.5, -0.75] if rank == 2 else [0.5, 1.5, -0.75]
    turn = g.rotate(0.3) if rank == 2 else euler2matrix(np.array([0.3, 0.2, -0.4]), axes="zyz")
    pre64 = g.translate(np.asarray(shift))
    post64 = np.linalg.inv(about(centre, turn))
    symmetry = ns.Symmetry("C3", rank, xp=xp)
    x = xp.asarray(data)
    f32 = np.float32
    cases = [
        (pre64, None), (None, post64), (pre64, post64),
        (pre64[:rank], post64[:rank]),  # truncated affine matrices
    ]
    for pre, post in cases:
        got = ns.symmetrize(
            x, symmetry,
            None if pre is None else pre.astype(f32), None if post is None else post.astype(f32),
            symmetry_center=centre, interp=interp,
        )
        assert got.dtype == np.float32 and got.shape == shape
        expected = composed_reference(xp, data, rank, 3, centre, interp, pre, post)
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=5e-4)
    # Control: pre and post do not commute with the symmetry; swapping them is another image.
    swapped = ns.symmetrize(
        x, symmetry, post64.astype(f32), pre64.astype(f32), symmetry_center=centre, interp=interp
    )
    assert abs(to_np(swapped) - expected).max() > 0.5


def test_batched_matrices_broadcast_input_and_output_shape(xp, rng):
    data = noise(rng, (1, 12, 13))  # one image, three sets of matrices: the input is broadcast
    centre = (6.0, 6.5)
    pre = np.stack([g.translate(np.array(s)) for s in ([0.0, 0.0], [1.5, -2.0], [-0.5, 0.25])])
    post = np.stack([np.linalg.inv(about(centre, g.rotate(a))) for a in (0.0, 0.4, -1.1)])
    symmetry = ns.Symmetry("C4", 2, xp=xp)
    out_shape = (10, 16)
    got = ns.symmetrize_2d(
        xp.asarray(data), symmetry, xp.asarray(pre.astype(np.float32)), xp.asarray(post.astype(np.float32)),
        symmetry_center=centre, output_shape=out_shape,
    )
    assert type(got) is xp.ndarray and got.shape == (3,) + out_shape and got.dtype == np.float32
    for b in range(3):
        expected = composed_reference(xp, data[0], 2, 4, centre, "LINEAR", pre[b], post[b], out_shape)
        np.testing.assert_allclose(to_np(got)[b], expected, rtol=0, atol=5e-4)
    # One host matrix for every batch element, whatever the backend.
    data = noise(rng, (2, 3, 12, 13))
    got = ns.symmetrize_2d(xp.asarray(data), symmetry, pre[1].astype(np.float32), symmetry_center=centre)
    assert got.shape == data.shape
    expected = composed_reference(xp, data, 2, 4, centre, "LINEAR", pre[1])
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=5e-4)


def test_smaller_output_without_matrices_is_the_corner_of_the_full_output(xp, rng):
    data = noise(rng, (2, 12, 13))
    symmetry = ns.Symmetry("C3", 2, xp=xp)
    full = to_np(ns.symmetrize_2d(xp.asarray(data), symmetry))
    part = ns.symmetrize_2d(xp.asarray(data), symmetry, output_shape=(7, 5))
    assert part.shape == (2, 7, 5)
    np.testing.assert_array_equal(to_np(part), full[:, :7, :5])  # the centre stays that of the input


# -- behaviours inherited from the C++ ------------------------------------------------------------
def test_pinned_identity_term_is_not_interpolated_without_matrices(xp, rng):
    # Symmetry.hpp, Symmetrize::operator(): with no pre and no post matrix the identity term is
    # input[indices]. With CUBIC_BSPLINE on prefiltered data that term is a B-spline coefficient,
    # while an identity matrix makes it the interpolated value (the original sample).
    data = noise(rng, (15, 15))
    x = xp.asarray(data)
    coefficients = npf.cubic_bspline_prefilter_2d(x)
    symmetry = ns.Symmetry("C4", 2, xp=xp)
    eye = np.eye(3, dtype=np.float32)
    without = to_np(ns.symmetrize_2d(coefficients, symmetry, interp="CUBIC_BSPLINE"))
    with_identity = to_np(ns.symmetrize_2d(coefficients, symmetry, eye, interp="CUBIC_BSPLINE"))
    expected = sum(np.rot90(data, k) for k in range(4)) / 4
    # Away from the edge only: there the B-spline window reaches out of bounds, where it reads
    # zeros (Border.ZERO) and not the mirrored coefficients that the prefilter assumed.
    inner = (slice(1, -1), slice(1, -1))
    np.testing.assert_allclose(with_identity[inner], expected[inner], rtol=0, atol=2e-4)  # what one would expect
    difference = without - with_identity
    np.testing.assert_allclose(
        difference[inner], ((to_np(coefficients) - data) / 4)[inner], rtol=0, atol=2e-4
    )
    assert abs(difference).max() > 0.1
    # Every other method returns the sample at an integer coordinate, so the two calls agree.
    for interp in ("LINEAR", "CUBIC", "LANCZOS8"):
        a = to_np(ns.symmetrize_2d(x, symmetry, interp=interp))
        b = to_np(ns.symmetrize_2d(x, symmetry, eye, interp=interp))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)


def test_pinned_c1_builds_but_cannot_symmetrize(xp, rng):
    # Symmetry.hpp: C1 allocates order - 1 = 0 matrices, and symmetrize() checks
    # `not symmetry.is_empty()`.
    symmetry = ns.Symmetry("C1", 2, xp=xp)
    assert symmetry.is_empty() and len(symmetry) == 0
    with pytest.raises(ValueError, match="empty"):
        ns.symmetrize_2d(xp.asarray(noise(rng, (5, 5))), symmetry)


def test_pinned_larger_output_without_matrices_is_refused(xp, rng):
    # Symmetry.hpp: `value = m_input[batched_indices]` is not bound-checked.
    data = xp.asarray(noise(rng, (6, 6)))
    symmetry = ns.Symmetry("C2", 2, xp=xp)
    with pytest.raises(NotImplementedError):
        ns.symmetrize_2d(data, symmetry, output_shape=(6, 8))
    # With a matrix the output is interpolated, and zero outside of the input.
    got = to_np(ns.symmetrize_2d(data, symmetry, np.eye(3, dtype=np.float32), output_shape=(6, 8)))
    full = to_np(ns.symmetrize_2d(data, symmetry))
    np.testing.assert_allclose(got[:, :6], full, rtol=0, atol=1e-5)
    np.testing.assert_allclose(got[:, 7], 0, rtol=0, atol=1e-5)  # x = 7 and its image x = -1 are both outside


def test_argument_checks(xp, rng):
    data = xp.asarray(noise(rng, (6, 6)))
    sym2, sym3 = ns.Symmetry("C2", 2, xp=xp), ns.Symmetry("C2", 3, xp=xp)
    with pytest.raises(ValueError):
        ns.symmetrize_3d(data, sym2)
    with pytest.raises(ValueError):
        ns.symmetrize_2d(data, sym3)
    with pytest.raises(ValueError):
        ns.symmetrize(data, sym3)  # a 2-D array and a 3-D symmetry
    with pytest.raises(TypeError, match="dtype"):
        ns.symmetrize_2d(data, sym2, np.eye(3))  # float64 matrix, float32 symmetry: refused, as in noa
    with pytest.raises(ValueError):
        ns.symmetrize_2d(data, sym2, np.eye(2, dtype=np.float32))  # a linear matrix is not an affine
    with pytest.raises(ValueError):
        ns.symmetrize_2d(data, sym2, symmetry_center=(1, 2, 3))
    with pytest.raises(TypeError):
        ns.symmetrize_2d(data, "C2")
    with pytest.raises(TypeError):
        ns.symmetrize_2d(xp.zeros((4, 4), dtype=np.int32), sym2)


def test_batched_c3_as_in_the_cpp_cpu_vs_gpu_case(xp, rng):
    # TestXformSymmetry.cpp, "symmetrize batched - cpu vs gpu": the same call on both devices,
    # 5e-4. Here: the backend under test against NumPy (trivial when xp is NumPy).
    for rank, shape in ((2, (3, 40, 33)), (2, (2, 1, 2, 1, 36, 35)), (3, (2, 33, 32, 34)), (3, (1, 2, 2, 32, 33, 35))):
        data = rng.uniform(-10, 10, shape).astype(np.float32)
        got = ns.symmetrize(xp.asarray(data), ns.Symmetry("C3", rank, xp=xp))
        ref = ns.symmetrize(data, ns.Symmetry("C3", rank))
        assert got.shape == shape
        np.testing.assert_allclose(to_np(got), ref, rtol=0, atol=5e-4)


# -- noa's own reference files --------------------------------------------------------------------
NOA_TOLERANCE = 5e-4  # TestXformSymmetry.cpp: "usually around 2e-5, with some outliers"


def asset_index(key):
    return load_asset_index("xform")[key] if assets_path("xform") is not None else {"tests": {}}


def asset_cases(key):
    tests = asset_index(key)["tests"]
    return sorted(tests, key=int) if isinstance(tests, dict) else list(range(len(tests)))


def asset_data(path, rank):
    if not path.exists():
        pytest.skip(f"{path.name} was not shipped with the assets")
    data = read_mrc(path)
    if rank == 2:
        return data.reshape(data.shape[-2:])
    return data.reshape(data.shape[-4] * data.shape[-3], *data.shape[-2:])  # (D, H, W), however it is encoded


def asset_report(capsys, label, got, expected):
    diff = abs(to_np(got).astype(np.float64) - expected.astype(np.float64))
    with capsys.disabled():
        print(f"\n{label}: max |diff| = {diff.max():.3e}, pixels beyond {NOA_TOLERANCE}: "
              f"{int((diff > NOA_TOLERANCE).sum())} of {diff.size}", end="")
    return diff


@pytest.mark.assets
@requires_assets("xform")
@pytest.mark.parametrize("case", asset_cases("symmetry_2d"))
def test_symmetrize_2d_files_written_by_noa(xp, capsys, case):
    param, folder = asset_index("symmetry_2d"), assets_path("xform")
    test = param["tests"][case]
    interp = Interp[test["interp"].split("_", 1)[1]]
    center = np.asarray(test["center"], dtype=np.float64)
    pre_shift = np.asarray(test["pre_shift"], dtype=np.float64)
    post_shift = np.asarray(test["post_shift"], dtype=np.float64)
    inverse_pre = g.translate(-pre_shift).astype(np.float32)
    inverse_post = np.linalg.inv(
        g.translate(center + post_shift) @ g.affine(g.rotate(math.radians(test["angle"]))) @ g.translate(-center)
    ).astype(np.float32)
    x = xp.asarray(asset_data(folder / param["input"], 2))
    expected = asset_data(folder / test["expected"], 2)
    if interp.is_almost_any(Interp.CUBIC_BSPLINE):
        x = npf.cubic_bspline_prefilter_2d(x)
    symmetry = ns.Symmetry(test["symmetry"], 2, xp=xp)
    got = ns.symmetrize_2d(x, symmetry, inverse_pre, inverse_post, symmetry_center=center, interp=interp)
    assert type(got) is xp.ndarray and got.dtype == np.float32
    diff = asset_report(capsys, f"symmetry_2d {case} {test['symmetry']} {interp.name} {xp.__name__}", got, expected)
    assert diff.max() <= NOA_TOLERANCE


@pytest.mark.assets
@requires_assets("xform")
@pytest.mark.parametrize("case", asset_cases("symmetry_3d"))
def test_symmetrize_3d_files_written_by_noa(xp, capsys, case):
    param, folder = asset_index("symmetry_3d"), assets_path("xform")
    test = param["tests"][case]
    interp = Interp[test["interp"].split("_", 1)[1]]
    center = np.asarray(test["center"], dtype=np.float64)
    shift = np.asarray(test["shift"], dtype=np.float64)
    angles = np.radians(np.asarray(test["angles"], dtype=np.float64))
    inverse_pre = g.translate(-shift).astype(np.float32)
    inverse_post = np.linalg.inv(
        g.translate(center) @ g.affine(euler2matrix(angles, axes="zyz")) @ g.translate(-center)
    ).astype(np.float32)
    x = xp.asarray(asset_data(folder / test["input"], 3))
    expected = asset_data(folder / test["expected"], 3)
    if interp.is_almost_any(Interp.CUBIC_BSPLINE):
        # The C++ test prefilters the volume with cubic_bspline_prefilter_2d (plane by plane);
        # no shipped case uses a B-spline, so this branch only mirrors it.
        x = npf.cubic_bspline_prefilter_2d(x)
    symmetry = ns.Symmetry(test["symmetry"], 3, xp=xp)
    got = ns.symmetrize_3d(x, symmetry, inverse_pre, inverse_post, symmetry_center=center, interp=interp)
    assert type(got) is xp.ndarray and got.dtype == np.float32
    diff = asset_report(capsys, f"symmetry_3d {case} {test['symmetry']} {interp.name} {xp.__name__}", got, expected)
    assert diff.max() <= NOA_TOLERANCE
