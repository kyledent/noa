# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Shared fixtures. Every test that takes ``xp`` runs on NumPy and, when a device is usable, CuPy."""
import os

import numpy as np
import pytest


def _cupy_or_none():
    try:
        import cupy

        cupy.zeros(1).sum().item()  # forces a context: import alone does not prove a device
        return cupy
    except Exception:
        return None


_CUPY = _cupy_or_none()


def pytest_report_header(config):
    gpu = "none"
    if _CUPY is not None:
        dev = _CUPY.cuda.Device()
        gpu = f"cupy {_CUPY.__version__}, device {dev.id}, compute capability {dev.compute_capability}"
    return [f"noa-python backends: numpy {np.__version__}; gpu: {gpu}"]


@pytest.fixture(params=["numpy", "cupy"])
def xp(request):
    if request.param == "numpy":
        return np
    if _CUPY is None:
        if os.environ.get("NOA_PYTHON_REQUIRE_GPU") == "1":
            pytest.fail("NOA_PYTHON_REQUIRE_GPU=1 but CuPy has no usable device")
        pytest.skip("CuPy has no usable device")
    return _CUPY


@pytest.fixture
def rng():
    return np.random.default_rng(20261209)


def to_np(a):
    return _CUPY.asnumpy(a) if _CUPY is not None and isinstance(a, _CUPY.ndarray) else np.asarray(a)
