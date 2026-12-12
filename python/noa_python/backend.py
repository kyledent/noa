# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Array backends: NumPy on the CPU, CuPy on the GPU.

Every public function takes NumPy or CuPy arrays and returns the same kind. Library code gets
the module that owns its input with :func:`array_namespace` and never converts between the two,
because a hidden ``asnumpy`` would silently move GPU work to the CPU.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:  # CuPy is optional.
    import cupy as _cp
except Exception:  # pragma: no cover - any import failure means "no GPU backend"
    _cp = None


def has_cupy() -> bool:
    """Whether CuPy imported. It does not say whether a CUDA device is usable."""
    return _cp is not None


def is_cupy(x) -> bool:
    return _cp is not None and isinstance(x, _cp.ndarray)


def array_namespace(*arrays):
    """Return ``numpy`` or ``cupy``, whichever owns the given arrays.

    Mixing NumPy and CuPy arrays in one call is an error: the caller must decide where the
    work runs.
    """
    # A texture (xform.Texture) stands for the array it was made from.
    on_gpu = [a.is_gpu if getattr(a, "_is_texture", False) else is_cupy(a)
              for a in arrays if hasattr(a, "dtype") and hasattr(a, "shape")]
    if not on_gpu:
        raise TypeError("expected at least one NumPy or CuPy array")
    if any(on_gpu) and not all(on_gpu):
        raise TypeError("NumPy and CuPy arrays cannot be mixed in one call")
    return _cp if on_gpu[0] else np


def fft_module(xp):
    """The FFT module for a backend, chosen so that single precision stays single precision.

    ``numpy.fft`` promotes float32 to complex128 in NumPy 1.x; ``scipy.fft`` does not, so it is
    used on the CPU. ``cupy.fft`` keeps single precision.
    """
    if xp is np:
        import scipy.fft

        return scipy.fft
    return xp.fft


def real_dtype(dtype) -> np.dtype:
    """float32 for float32/complex64, float64 for float64/complex128."""
    dtype = np.dtype(dtype)
    if dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return np.dtype(np.float32)
    if dtype in (np.dtype(np.float64), np.dtype(np.complex128)):
        return np.dtype(np.float64)
    raise TypeError(f"unsupported dtype {dtype}; expected float32/64 or complex64/128")


def complex_dtype(dtype) -> np.dtype:
    """complex64 for float32/complex64, complex128 for float64/complex128."""
    return np.dtype(np.complex64) if real_dtype(dtype) == np.dtype(np.float32) else np.dtype(np.complex128)


def to_numpy(x) -> np.ndarray:
    """Copy to host memory. For tests and I/O only; library code must not call it."""
    return _cp.asnumpy(x) if is_cupy(x) else np.asarray(x)


_MAX_DEFAULT_THREADS = 8
_threads: int | None = None
_local = threading.local()


def threads() -> int:
    """Number of threads the CPU path uses for work that is done in blocks.

    The value given to :func:`set_threads`, or else the environment variable
    ``NOA_PYTHON_THREADS``, or else the number of CPUs this process may run on, capped at 8.
    """
    if _threads is not None:
        return _threads
    value = os.environ.get("NOA_PYTHON_THREADS", "")
    if value.strip():
        return max(1, int(value))
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # not every platform has it
        available = os.cpu_count() or 1
    return max(1, min(available, _MAX_DEFAULT_THREADS))


def set_threads(count: int | None) -> None:
    """Set the number of threads of the CPU path; ``None`` goes back to the default.

    The results do not depend on it: every block computes the same elements whichever thread
    runs it. Each thread holds the temporaries of one block, so memory grows with the count.
    """
    global _threads
    if count is not None and int(count) < 1:
        raise ValueError(f"the number of threads should be 1 or more, but got {count}")
    _threads = None if count is None else int(count)


_SMALLEST_SPLIT = 1 << 14


def block_elements(xp, total: int, largest: int) -> int:
    """Number of elements per block for ``total`` elements of work.

    ``largest`` bounds the temporaries of one block. On the CPU with several threads a request
    of a few blocks is cut finer, into about one block per thread, so that every thread has
    work; blocks do not go below 2**14 elements (or ``largest`` if that is smaller).
    """
    count = threads()
    if xp is not np or count <= 1 or getattr(_local, "inside", False):
        return largest
    return max(min(largest, -(-int(total) // count)), min(largest, _SMALLEST_SPLIT))


def for_each_block(xp, function, blocks) -> None:
    """Call ``function(block)`` for every block: on several threads on the CPU, in turn on a GPU.

    ``function`` must write to disjoint places. A call made from inside a block runs in turn,
    so that nested block loops do not multiply the threads.
    """
    blocks = list(blocks)
    count = min(threads(), len(blocks))
    if xp is not np or count <= 1 or getattr(_local, "inside", False):
        for block in blocks:
            function(block)
        return

    def run(block):
        _local.inside = True
        try:
            function(block)
        finally:
            _local.inside = False

    with ThreadPoolExecutor(count) as pool:
        list(pool.map(run, blocks))  # the list re-raises the first exception
