# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Empty arrays that are not the data. No matrix is refused on both backends, as in noa; no point to interpolate at
gives an empty output. Either way nothing is launched: a kernel cannot be launched over an empty grid.
"""
import numpy as np
import pytest

from noa_python import cuda, xform

EMPTY_4X4 = np.zeros((0, 4, 4), np.float32)


def test_projections_refuse_an_empty_array_of_matrices(xp):
    volume, images = xp.ones((6, 7, 8), xp.float32), xp.ones((3, 7, 8), xp.float32)
    none = xp.asarray(EMPTY_4X4)
    backward = xp.asarray(np.tile(np.eye(4, dtype=np.float32), (3, 1, 1)))
    with pytest.raises(ValueError, match="should not be empty"):
        xform.forward_project_3d(volume, none, 9)
    with pytest.raises(ValueError, match="should not be empty"):
        xform.forward_project_3d(volume, none, 9, add_to_output=True, output_images=xp.zeros((0, 7, 8), xp.float32))
    with pytest.raises(ValueError, match="should not be empty"):
        xform.backward_and_forward_project_3d(images, (6, 7, 8), backward, none, 9)
    with pytest.raises(ValueError, match="should not be empty"):
        xform.backward_project_3d(images[None], xp.zeros((0, 3, 4, 4), xp.float32), (6, 7, 8))


@pytest.mark.parametrize("rank", [2, 3])
def test_transforms_refuse_an_empty_array_of_matrices(xp, rank):
    shape = (1,) + (8, 8, 8)[-rank:]
    function = {2: xform.transform_2d, 3: xform.transform_3d}[rank]
    with pytest.raises(ValueError, match="should not be empty"):
        function(xp.ones(shape, xp.float32), xp.zeros((0, rank + 1, rank + 1), xp.float32))
    function = {2: xform.transform_spectrum_2d, 3: xform.transform_spectrum_3d}[rank]
    with pytest.raises(ValueError, match="batch"):  # the logical shape holds the batch: refused as a mismatch
        function("hc2hc", xp.ones(shape[:-1] + (5,), xp.complex64), shape, xp.zeros((0, rank, rank), xp.float32))


def test_interpolation_at_no_point(xp):
    points = xp.zeros((0, 2), xp.float32)
    values = xform.interpolate(xp.ones((7, 8), xp.float32), points)
    assert isinstance(values, xp.ndarray) and values.shape == (0,) and values.dtype == np.float32
    spectrum = xp.ones((8, 5), xp.complex64)
    values = xform.interpolate_spectrum("h2h", spectrum, points, (8, 8))
    assert isinstance(values, xp.ndarray) and values.shape == (0,) and values.dtype == np.complex64


@pytest.mark.parametrize("output_shape", [(0, 7, 8), (6, 0, 8), (6, 7, 0)])
def test_empty_output_shapes_are_refused(xp, output_shape):
    images = xp.ones((1, 7, 8), xp.float32)
    eye = np.eye(4, dtype=np.float32)
    with pytest.raises(ValueError, match="positive"):
        xform.backward_project_3d(images, eye, output_shape)
    with pytest.raises(ValueError, match="positive"):
        xform.transform_3d(xp.ones((6, 7, 8), xp.float32), eye, output_shape=output_shape)
    with pytest.raises(ValueError, match="positive"):
        xform.insert_central_slices_3d("hc2hc", xp.ones((1, 8, 5), xp.complex64), None, (1, 8, 8), output_shape,
                                       None, np.eye(3, dtype=np.float32))


def test_launch_over_nothing_does_not_call_the_kernel():
    def kernel(*_):
        raise AssertionError("launched")

    cuda.launch(kernel, 0, ())
