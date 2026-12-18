# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The GPU kernel of the phase shift against the NumPy expressions. Needs a GPU.

The factor is a sine and a cosine, which the device may round differently from the host: the
comparison is to a few units of rounding of the largest value, not exact.
"""
import numpy as np
import pytest
from conftest import _CUPY, to_np

from noa_python import signal

pytestmark = pytest.mark.skipif(_CUPY is None, reason="needs CuPy and a device")

CASES = [  # logical shape, rank
    ((3, 33), 1), ((2, 20, 21), 2), ((2, 3, 16, 18), 2), ((12, 13, 14), 3), ((2, 9, 10, 11), 3),
]
LAYOUTS = ["h2h", "hc2hc", "h2hc", "hc2h", "f2f", "fc2fc", "f2fc", "fc2f"]


def spectrum(rng, shape, rank, layout, dtype):
    physical = shape[:-1] + (shape[-1] // 2 + 1,) if layout.startswith("h") else shape
    return (rng.normal(size=physical) + 1j * rng.normal(size=physical)).astype(dtype)


def close(on_gpu, on_cpu):
    assert on_gpu.dtype == on_cpu.dtype and on_gpu.shape == on_cpu.shape
    eps = float(np.finfo(on_cpu.real.dtype).eps)
    np.testing.assert_allclose(to_np(on_gpu), on_cpu, rtol=0, atol=16 * eps * float(np.abs(on_cpu).max()))


@pytest.mark.parametrize("cutoff", [1.0, 0.3])
@pytest.mark.parametrize("dtype,shift_dtype", [(np.complex64, np.float32), (np.complex64, np.float64),
                                               (np.complex128, np.float64)])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_phase_shift_agrees_on_both_backends(rng, layout, dtype, shift_dtype, cutoff):
    for shape, rank in CASES:
        x = spectrum(rng, shape, rank, layout, dtype)
        one = rng.uniform(-4, 4, size=rank).astype(shift_dtype)
        each = rng.uniform(-4, 4, size=shape[:-rank] + (rank,)).astype(shift_dtype)
        for shifts in (one, each):
            on_cpu = signal.phase_shift(layout, x, shape, shifts, cutoff)
            on_device = shifts if shifts.ndim == 1 else _CUPY.asarray(shifts)
            close(signal.phase_shift(layout, _CUPY.asarray(x), shape, on_device, cutoff), on_cpu)


def test_the_input_is_left_alone_and_the_result_is_new(rng):
    x = _CUPY.asarray(spectrum(rng, (2, 20, 21), 2, "h2h", np.complex64))
    before = to_np(x).copy()
    out = signal.phase_shift_2d("h2h", x, (2, 20, 21), np.array([1.5, -2.25], dtype=np.float32))
    np.testing.assert_array_equal(to_np(x), before)
    assert out is not x and not np.array_equal(to_np(out), before)


def test_control_the_comparison_sees_a_shift_of_a_thousandth_of_a_pixel(rng):
    x = spectrum(rng, (2, 20, 21), 2, "h2h", np.complex64)
    reference = signal.phase_shift_2d("h2h", x, (2, 20, 21), np.array([1.5, -2.25], dtype=np.float32))
    other = signal.phase_shift_2d("h2h", _CUPY.asarray(x), (2, 20, 21), np.array([1.501, -2.25], dtype=np.float32))
    with pytest.raises(AssertionError):
        close(other, reference)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_shift_of_half_the_size_is_exact_on_the_device(rng, layout, dtype):
    """The factor is +1 or -1, so the kernel and the NumPy expressions agree to the bit."""
    for shape, rank in CASES:
        x = spectrum(rng, shape, rank, layout, dtype)
        for sign in (1.0, -1.0):
            shifts = [sign * n / 2 for n in shape[len(shape) - rank:]]
            on_cpu = signal.phase_shift(layout, x, shape, shifts)
            on_gpu = signal.phase_shift(layout, _CUPY.asarray(x), shape, shifts)
            assert on_gpu.dtype == on_cpu.dtype
            np.testing.assert_array_equal(to_np(on_gpu), on_cpu)
