# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""transform_2d/3d work on slabs of the output: the result does not depend on the slab size, and
the peak memory does not grow with the size of the output."""
import importlib
import math
import tracemalloc

import numpy as np
import pytest
from conftest import to_np

from noa_python import xform as nx

transform_module = importlib.import_module("noa_python.xform.transform")


def inverse_matrix(rank, shape, dtype=np.float32):
    center = np.array(shape, dtype=np.float64) // 2
    rotation = nx.rotate(math.radians(33.0)) if rank == 2 else nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz")
    forward = nx.translate(center) @ nx.affine(rotation) @ nx.translate(-center + 0.3)
    return np.linalg.inv(forward)[:rank].astype(dtype)


@pytest.mark.parametrize("block", [1, 7, 100, 1000, 5000])
@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "lanczos4"])
@pytest.mark.parametrize("shape,batched_matrices", [
    ((21, 23), False), ((3, 21, 23), False), ((3, 21, 23), True), ((9, 11, 13), False), ((2, 9, 11, 13), True),
])
def test_result_does_not_depend_on_the_slab_size(xp, rng, monkeypatch, shape, batched_matrices, interp, block):
    rank = 2 if len(shape) == 2 or (len(shape) == 3 and shape[0] == 3) else 3
    x = xp.asarray(rng.normal(size=shape).astype(np.float32))
    matrix = inverse_matrix(rank, shape[-rank:])
    if batched_matrices:
        matrix = np.stack([matrix] * shape[0])
        matrix[1:, :, -1] += 0.5
    matrix = xp.asarray(matrix) if batched_matrices else matrix
    function = nx.transform_2d if rank == 2 else nx.transform_3d
    monkeypatch.setattr(transform_module, "_BLOCK_ELEMENTS", 1 << 40)
    whole = to_np(function(x, matrix, interp=interp, border="mirror"))
    monkeypatch.setattr(transform_module, "_BLOCK_ELEMENTS", block)
    slabs = to_np(function(x, matrix, interp=interp, border="mirror"))
    assert slabs.shape == whole.shape == tuple(shape)
    np.testing.assert_array_equal(slabs, whole)


def test_output_shape_is_kept_with_slabs(monkeypatch, rng):
    x = rng.normal(size=(12, 14)).astype(np.float32)
    matrix = inverse_matrix(2, (12, 14))
    monkeypatch.setattr(transform_module, "_BLOCK_ELEMENTS", 1 << 40)
    whole = nx.transform_2d(x, matrix, output_shape=(20, 9))
    monkeypatch.setattr(transform_module, "_BLOCK_ELEMENTS", 30)
    slabs = nx.transform_2d(x, matrix, output_shape=(20, 9))
    assert slabs.shape == (20, 9)
    np.testing.assert_array_equal(slabs, whole)


def peak_bytes(function):
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_memory_is_that_of_one_slab(monkeypatch, rng, interp):
    """NumPy only (tracemalloc). 8 times the elements must not take 8 times the memory: with slabs
    of 2**14 elements the temporaries are the same, and only the input and the output grow. With one
    thread: every further thread holds the temporaries of one more slab."""
    monkeypatch.setattr(transform_module, "_BLOCK_ELEMENTS", 1 << 14)
    monkeypatch.setenv("NOA_PYTHON_THREADS", "1")
    peaks = {}
    for n in (32, 64):
        x = rng.normal(size=(n, n, n)).astype(np.float32)
        matrix = inverse_matrix(3, (n, n, n))
        peaks[n] = peak_bytes(lambda: nx.transform_3d(x, matrix, interp=interp))
    grown = (peaks[64] - peaks[32]) / (64 ** 3 - 32 ** 3)  # bytes per extra element
    assert grown < 16, f"{grown:.1f} bytes per extra output element (peaks {peaks})"
    # Control: without slabs the temporaries scale with the output.
    monkeypatch.setattr(transform_module, "_BLOCK_ELEMENTS", 1 << 40)
    x = rng.normal(size=(64, 64, 64)).astype(np.float32)
    matrix = inverse_matrix(3, (64, 64, 64))
    whole = peak_bytes(lambda: nx.transform_3d(x, matrix, interp=interp))
    assert whole > 4 * peaks[64], f"whole {whole}, slabs {peaks[64]}"
    print(f"\n{interp}: slabs 32^3 {peaks[32]} B, 64^3 {peaks[64]} B; whole 64^3 {whole} B = {whole / 64 ** 3:.0f} B per element")
