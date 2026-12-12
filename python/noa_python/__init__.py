# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""noa-python: a NumPy/CuPy port of the noa cryo-EM compute library (T. Frosio).

Functions take NumPy or CuPy arrays and return the same kind. Arrays are C-ordered with the
axes named as in noa, ``(B.., D, H, W)``: the last axis is the width. Single precision is the
default and is preserved.
"""
from . import backend, cuda, fft, io, signal, xform  # noqa: F401
from .runtime import (  # noqa: F401
    Norm,
    extract_subregions,
    median,
    normalize,
    normalize_per_batch,
    resize,
    shape2borders,
    stddev,
    variance,
)

__version__ = "0.0.1.dev0"

#: The upstream noa commit this port follows.
NOA_UPSTREAM_COMMIT = "8128a373275d1945f0fc70a94393afea9234d968"
