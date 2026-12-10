# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Cropping a large half transform gives the same array on both backends.

The Nyquist correction rewrites planes of the output from their own Hermitian pairs, which is the
kind of in-place update that can go wrong only at sizes where a device splits the work. Needs a GPU.
"""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import fft as nf

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")


@pytest.mark.parametrize("correct_nyquist", [True, False])
@pytest.mark.parametrize("shape,rank", [((256, 256, 256), 3), ((1024, 1024), 2), ((3, 250, 254), 2)])
def test_crop_is_the_same_on_both_backends(rng, shape, rank, correct_nyquist):
    x = rng.normal(size=shape).astype(np.float32)
    h = np.fft.rfftn(x, axes=tuple(range(-rank, 0))).astype(np.complex64)
    output_shape = tuple(shape[:len(shape) - rank]) + tuple(s // 2 for s in shape[len(shape) - rank:])
    on_cpu = nf.resize("h", h, shape, output_shape, rank=rank, correct_nyquist=correct_nyquist)
    on_gpu = nf.resize("h", _CUPY.asarray(h), shape, output_shape, rank=rank, correct_nyquist=correct_nyquist)
    np.testing.assert_array_equal(to_np(on_gpu), on_cpu)
