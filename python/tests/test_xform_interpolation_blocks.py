# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The interpolators evaluate large requests in blocks of points: same result, element for element."""
import importlib

import numpy as np
import pytest
from conftest import to_np

interpolation = importlib.import_module("noa_python.xform.interpolation")
interpolation_spectrum = importlib.import_module("noa_python.xform.interpolation_spectrum")

CASES = [
    # input shape, coordinates shape, per_batch
    ((17,), (40, 1), False),
    ((3, 17), (40, 1), False),
    ((12, 14), (9, 11, 2), False),
    ((2, 3, 12, 14), (9, 11, 2), False),
    ((3, 12, 14), (3, 9, 11, 2), True),
    ((3, 12, 14), (1, 9, 11, 2), True),
    ((1, 12, 14), (4, 9, 1, 2), True),
    ((8, 9, 10), (5, 6, 7, 3), False),
    ((2, 8, 9, 10), (2, 5, 6, 7, 3), True),
    ((8, 9, 10), (1, 1, 30, 3), False),
]


@pytest.mark.parametrize("block", [1, 5, 64, 1000])
@pytest.mark.parametrize("interp", ["nearest", "linear", "cubic", "lanczos4"])
@pytest.mark.parametrize("shape,coordinates_shape,per_batch", CASES)
def test_interpolate_blocks(xp, rng, monkeypatch, shape, coordinates_shape, per_batch, interp, block):
    n = coordinates_shape[-1]
    x = xp.asarray((rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64))
    coordinates = xp.asarray(rng.uniform(-2, max(shape[-n:]) + 2, size=coordinates_shape).astype(np.float32))
    monkeypatch.setattr(interpolation, "_BLOCK_ELEMENTS", 1 << 40)
    whole = to_np(interpolation.interpolate(x, coordinates, interp, "mirror", per_batch=per_batch))
    monkeypatch.setattr(interpolation, "_BLOCK_ELEMENTS", block)
    blocks = to_np(interpolation.interpolate(x, coordinates, interp, "mirror", per_batch=per_batch))
    assert blocks.shape == whole.shape and blocks.dtype == whole.dtype
    np.testing.assert_array_equal(blocks, whole)


@pytest.mark.parametrize("block", [1, 64])
@pytest.mark.parametrize("interp", ["linear", "cubic"])
@pytest.mark.parametrize("layout", ["h", "hc", "f", "fc"])
@pytest.mark.parametrize("batched", [False, True])
def test_interpolate_spectrum_blocks(xp, rng, monkeypatch, batched, layout, interp, block):
    logical = (2, 12, 14)
    physical = (2, 12, 14) if layout.startswith("f") else (2, 12, 8)
    x = xp.asarray((rng.normal(size=physical) + 1j * rng.normal(size=physical)).astype(np.complex64))
    frequency_shape = (2, 9, 11, 2) if batched else (9, 11, 2)
    frequency = xp.asarray(rng.uniform(-7, 7, size=frequency_shape).astype(np.float32))
    call = lambda: to_np(  # noqa: E731
        interpolation_spectrum.interpolate_spectrum(layout, x, frequency, logical, interp, per_batch=batched)
    )
    monkeypatch.setattr(interpolation, "_BLOCK_ELEMENTS", 1 << 40)
    whole = call()
    monkeypatch.setattr(interpolation, "_BLOCK_ELEMENTS", block)
    blocks = call()
    assert blocks.shape == whole.shape == (2, 9, 11)
    np.testing.assert_array_equal(blocks, whole)
