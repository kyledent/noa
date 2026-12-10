# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""The thread count of the CPU path changes the time taken, never the result."""
import importlib
import threading

import numpy as np
import pytest

from noa_python import backend
from noa_python import xform as nx
from noa_python.xform import interpolation

transform_module = importlib.import_module("noa_python.xform.transform")


@pytest.fixture
def restore_threads():
    yield
    backend.set_threads(None)


def test_thread_count_setting(monkeypatch, restore_threads):
    monkeypatch.delenv("NOA_PYTHON_THREADS", raising=False)
    assert 1 <= backend.threads() <= 8
    monkeypatch.setenv("NOA_PYTHON_THREADS", "3")
    assert backend.threads() == 3
    backend.set_threads(5)
    assert backend.threads() == 5
    backend.set_threads(None)
    assert backend.threads() == 3
    with pytest.raises(ValueError):
        backend.set_threads(0)


def test_blocks_run_on_several_threads_and_nested_loops_do_not(restore_threads):
    backend.set_threads(4)
    barrier = threading.Barrier(4, timeout=30)
    seen, nested = set(), []

    def inner(_):
        nested.append(threading.get_ident())

    def outer(block):
        barrier.wait()  # passes only if four blocks are running at once
        seen.add(threading.get_ident())
        backend.for_each_block(np, inner, range(3))

    backend.for_each_block(np, outer, range(4))
    assert len(seen) == 4
    assert len(nested) == 12 and set(nested) <= seen  # the nested loops ran on the threads of their blocks


def test_an_exception_in_a_block_is_raised(restore_threads):
    backend.set_threads(3)

    def fail(block):
        if block == 2:
            raise RuntimeError("block 2")

    with pytest.raises(RuntimeError, match="block 2"):
        backend.for_each_block(np, fail, range(6))


@pytest.mark.parametrize("interp", ["linear", "cubic", "lanczos4"])
def test_transform_does_not_depend_on_the_thread_count(rng, monkeypatch, restore_threads, interp):
    monkeypatch.setattr(transform_module, "_BLOCK_ELEMENTS", 1 << 10)
    x = rng.normal(size=(2, 24, 40, 36)).astype(np.float32)
    matrix = np.linalg.inv(nx.euler2matrix(np.radians([20.0, 35.0, -50.0]), axes="zyz"))
    affine = np.eye(4, dtype=np.float32)
    affine[:3, :3] = matrix
    affine[:3, 3] = [1.5, -2.0, 3.25]
    backend.set_threads(1)
    one = nx.transform_3d(x, affine, interp=interp)
    backend.set_threads(5)
    several = nx.transform_3d(x, affine, interp=interp)
    np.testing.assert_array_equal(several, one)


@pytest.mark.parametrize("per_batch", [False, True])
def test_interpolate_does_not_depend_on_the_thread_count(rng, monkeypatch, restore_threads, per_batch):
    monkeypatch.setattr(interpolation, "_BLOCK_ELEMENTS", 1 << 9)
    x = rng.normal(size=(3, 30, 32)).astype(np.complex64)
    shape = (3, 50, 47, 2) if per_batch else (50, 47, 2)
    coordinates = rng.uniform(-5, 36, size=shape).astype(np.float32)
    backend.set_threads(1)
    one = nx.interpolate(x, coordinates, interp="cubic", border="mirror", per_batch=per_batch)
    backend.set_threads(6)
    several = nx.interpolate(x, coordinates, interp="cubic", border="mirror", per_batch=per_batch)
    np.testing.assert_array_equal(several, one)


def test_a_small_request_is_cut_into_one_block_per_thread(restore_threads):
    backend.set_threads(1)
    assert backend.block_elements(np, 1 << 21, 1 << 20) == 1 << 20
    backend.set_threads(12)
    assert backend.block_elements(np, 1 << 21, 1 << 20) == -(-(1 << 21) // 12)  # 12 blocks, not 2
    assert backend.block_elements(np, 1 << 30, 1 << 20) == 1 << 20  # never more than the bound
    assert backend.block_elements(np, 1 << 16, 1 << 20) == 1 << 14  # nor finer than 2**14
    assert backend.block_elements(np, 1 << 16, 1 << 10) == 1 << 10  # a smaller bound wins
    seen = []
    backend.for_each_block(np, lambda _: seen.append(backend.block_elements(np, 1 << 21, 1 << 20)), range(2))
    assert seen == [1 << 20, 1 << 20]  # inside a block: no finer cut


def test_a_transform_of_two_blocks_uses_every_thread(rng, monkeypatch, restore_threads):
    calls = []
    original = backend.for_each_block

    def counting(xp, function, blocks):
        blocks = list(blocks)
        calls.append(len(blocks))
        return original(xp, function, blocks)

    monkeypatch.setattr(transform_module, "for_each_block", counting)
    x = rng.normal(size=(128, 128, 128)).astype(np.float32)  # 2 blocks of 2**20 elements
    backend.set_threads(1)
    one = nx.transform_3d(x, np.eye(4, dtype=np.float32), interp="linear")
    backend.set_threads(8)
    several = nx.transform_3d(x, np.eye(4, dtype=np.float32), interp="linear")
    assert calls == [1, 7]  # the first block is computed before the pool starts
    np.testing.assert_array_equal(several, one)
