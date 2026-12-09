# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Euler angles against SciPy's Rotation and by round trip."""
import itertools

import numpy as np
import pytest
from conftest import to_np
from scipy.spatial.transform import Rotation

from noa_python.xform import euler as ne

AXES = ["zyz", "zxz", "zyx", "zxy", "xyz", "xyx", "xzx", "xzy", "yxy", "yxz", "yzx", "yzy"]
OPTIONS = list(itertools.product(AXES, [True, False], [True, False]))


def scipy_zyx(angles, axes, intrinsic, right_handed):
    """SciPy's (x, y, z) matrix with rows and columns reversed, i.e. in (z, y, x) order."""
    angles = np.asarray(angles, dtype=np.float64) * (1 if right_handed else -1)
    matrix = Rotation.from_euler(axes.upper() if intrinsic else axes.lower(), angles).as_matrix()
    return matrix[..., ::-1, ::-1]


@pytest.mark.parametrize("axes,intrinsic,right_handed", OPTIONS)
def test_euler2matrix_is_scipy(xp, rng, axes, intrinsic, right_handed):
    angles = rng.uniform(-np.pi, np.pi, (20, 3))
    got = ne.euler2matrix(xp.asarray(angles), axes=axes, intrinsic=intrinsic, right_handed=right_handed)
    assert type(got) is xp.ndarray and got.shape == (20, 3, 3) and got.dtype == np.float64
    np.testing.assert_allclose(to_np(got), scipy_zyx(angles, axes, intrinsic, right_handed), rtol=0, atol=1e-14)
    single = ne.euler2matrix(xp.asarray(angles.astype(np.float32)), axes=axes, intrinsic=intrinsic,
                             right_handed=right_handed)
    assert single.dtype == np.float32
    # float32 sines and cosines, three matrices multiplied: a few ulp of 1.
    np.testing.assert_allclose(to_np(single), to_np(got), rtol=0, atol=2e-6)
    one = ne.euler2matrix(list(angles[0]), axes=axes, intrinsic=intrinsic, right_handed=right_handed)
    np.testing.assert_allclose(one, to_np(got)[0], rtol=0, atol=1e-15)


def test_controls_for_the_conventions(rng):
    """The comparison above can fail: the other reading of each option gives another matrix."""
    angles = np.radians([10.0, 20.0, 30.0])
    base = ne.euler2matrix(angles, axes="zyx")
    assert abs(base - scipy_zyx(angles, "zyx", True, True)).max() < 1e-14
    assert abs(base - scipy_zyx(angles, "zyx", False, True)).max() > 0.1  # extrinsic
    assert abs(base - scipy_zyx(angles, "zyx", True, False)).max() > 0.1  # left-handed
    assert abs(base - scipy_zyx(angles, "xyz", True, True)).max() > 0.1  # axes read backwards
    assert abs(base - scipy_zyx(angles, "zyx", True, True)[::-1, ::-1]).max() > 0.1  # (x, y, z) order
    # The default is noa's: intrinsic, right-handed "zyx".
    np.testing.assert_array_equal(base, ne.euler2matrix(angles, axes=" ZYX ", intrinsic=True, right_handed=True))
    with pytest.raises(ValueError):
        ne.euler2matrix(angles, axes="zzy")
    with pytest.raises(ValueError):
        ne.euler2matrix(angles[:2])


@pytest.mark.parametrize("axes,intrinsic,right_handed", OPTIONS)
def test_matrix2euler_noa_case(xp, axes, intrinsic, right_handed):
    """noa's own test: the angles (10, 20, 30) degrees give back the same matrix, at 1e-6."""
    options = dict(axes=axes, intrinsic=intrinsic, right_handed=right_handed)
    matrix = ne.euler2matrix(xp.asarray(np.radians([10.0, 20.0, 30.0])), **options)
    angles = ne.matrix2euler(matrix, **options)
    assert type(angles) is xp.ndarray and angles.shape == (3,)
    np.testing.assert_allclose(to_np(ne.euler2matrix(angles, **options)), to_np(matrix), rtol=0, atol=1e-6)


@pytest.mark.parametrize("axes,intrinsic,right_handed", OPTIONS)
def test_matrix2euler_round_trip_on_random_rotations(xp, rng, axes, intrinsic, right_handed):
    """Any rotation away from gimbal lock: decomposing and rebuilding returns the matrix."""
    options = dict(axes=axes, intrinsic=intrinsic, right_handed=right_handed)
    matrices = Rotation.random(200, random_state=20261209).as_matrix()[..., ::-1, ::-1].copy()
    angles = ne.matrix2euler(xp.asarray(matrices), **options)
    assert angles.shape == (200, 3) and angles.dtype == np.float64
    rebuilt = to_np(ne.euler2matrix(angles, **options))
    error = abs(rebuilt - matrices).max(axis=(1, 2))
    # Report rather than hide: how many of the 200 come back, and the worst one.
    assert (error < 1e-9).all(), f"{axes} intrinsic={intrinsic}: {(error >= 1e-9).sum()} of 200 differ, max {error.max():.3g}"
