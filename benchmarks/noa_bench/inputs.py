# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Seeded benchmark inputs, written as MRC so that the C++ oracle reads exactly what Python times.

Kinds: ``real`` (uniform noise), ``rfft`` (the r2c of ``real``, non-centred half spectrum) and
``full_centred`` (the full spectrum of ``real``, centred). All float32 / complex64. Arrays are BDHW
(4-D); an MRC cannot always hold that shape, so the file holds the flat data and the shape is
stated by the case, as the oracle expects.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import mrcfile
import numpy as np
import scipy.fft

from .cases import Item


def _real(item: Item) -> np.ndarray:
    seed = int(hashlib.sha256(item.key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=item.shape).astype(np.float32)


def make(item: Item) -> np.ndarray:
    real = _real(item)
    kind = item.args.get("input", "real")
    axes = tuple(range(4 - item.rank, 4))
    if kind == "real":
        return real
    if kind == "rfft":
        return scipy.fft.rfftn(real, axes=axes).astype(np.complex64)
    if kind == "full_centred":
        return scipy.fft.fftshift(scipy.fft.fftn(real, axes=axes), axes=axes).astype(np.complex64)
    raise ValueError(f"unknown input kind {kind!r}")


def write(path: Path, array: np.ndarray) -> None:
    flat = np.ascontiguousarray(array).reshape(1, 1, -1)   # the oracle reads flat data
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(flat)


def read(path: Path, shape, dtype) -> np.ndarray:
    with mrcfile.open(path, permissive=True) as mrc:
        return np.asarray(mrc.data, dtype=dtype).reshape(shape)
