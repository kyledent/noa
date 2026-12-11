# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Time noa_python on NumPy (CPU) or CuPy (GPU) for one benchmark item.

Timing protocol, mirrored by the oracle's timing mode: the first call (which also produces the output used for the
accuracy check) is timed separately as ``first_call_s``; then ``warmup`` untimed calls; then ``repeat`` timed calls.
Each timed region ends with a device synchronise, so GPU work is included, and contains no I/O.
"""
from __future__ import annotations

import contextlib
import math
import time

import numpy as np

import noa_python.fft as nf
import noa_python.signal as ns
import noa_python.xform as nx

from .cases import Item


def _matrices(item: Item, xp):
    """Inverse affine matrices (output -> input) rotating about the centre and shifting, float32."""
    angle = math.radians(item.args.get("rotate_deg", 0.0))
    shift = item.args.get("shift", [0.0, 0.0, 0.0])
    c, s = math.cos(angle), math.sin(angle)
    if item.rank == 2:
        _, _, h, w = item.shape
        centre = np.array([h // 2, w // 2], dtype=np.float64)
        rot = np.array([[c, -s], [s, c]])
        fwd = np.eye(3)
        fwd[:2, :2] = rot
        fwd[:2, 2] = centre + np.asarray(shift[-2:]) - rot @ centre
    else:
        _, d, h, w = item.shape
        centre = np.array([d // 2, h // 2, w // 2], dtype=np.float64)
        rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])   # about z (rows: z, y, x)
        fwd = np.eye(4)
        fwd[:3, :3] = rot
        fwd[:3, 3] = centre + np.asarray(shift) - rot @ centre
    return xp.asarray(np.linalg.inv(fwd).astype(np.float32))


def spectrum_inverse_rotation(item: Item) -> np.ndarray:
    """Inverse rotation for transform_spectrum (2x2, or 3x3 about z), float32, row-major (z, y, x)."""
    angle = math.radians(item.args.get("rotate_deg", 0.0))
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]]) if item.rank == 2 else np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return rot.T.astype(np.float32)   # a rotation's inverse is its transpose


def polar_shape(item: Item) -> list[int]:
    """Polar grid for cartesian2polar: as many angles as rows, half as many radii as columns."""
    b, _, h, w = item.shape
    return [b, 1, h, w // 2]


def polar_centre(item: Item) -> list[float]:
    _, _, h, w = item.shape
    return [float(h // 2), float(w // 2)]


def callable_for(item: Item, x, xp):
    """Return a zero-argument function performing the item's operation on x."""
    a = item.args
    rank = item.rank
    shape = item.shape
    op = item.op
    if op == "fft.r2c":
        return lambda: nf.r2c(x, rank=rank)
    if op == "fft.c2r":
        return lambda: nf.c2r(x, shape, rank=rank)
    if op == "fft.remap":
        return lambda: nf.remap(a["layout"], x, shape, rank=rank)
    if op == "fft.resize":
        out = list(shape)
        for i in range(4 - rank, 4):
            out[i] = max(2, int(round(shape[i] * a["scale"] / 2)) * 2)
        cn = bool(a.get("correct_nyquist", False))
        return lambda: nf.resize(a["layout"], x, shape, tuple(out), rank=rank, correct_nyquist=cn)
    if op == "signal.lowpass":
        return lambda: ns.lowpass(a["layout"], x, shape, tuple(a["pass"]), rank=rank)
    if op == "signal.bandpass":
        return lambda: ns.bandpass(a["layout"], x, shape, tuple(a["pass"]), rank=rank)
    if op == "signal.phase_shift":
        shifts = a["shifts"][-rank:]
        fn = ns.phase_shift_2d if rank == 2 else ns.phase_shift_3d
        return lambda: fn(a["layout"], x, shape, shifts)
    if op == "signal.standardize_ifft":
        return lambda: ns.standardize_ifft(a["layout"], x, shape, rank=rank)
    if op == "xform.transform":
        m = _matrices(item, xp)
        interp = a["interp"]
        transform = nx.transform_2d if rank == 2 else nx.transform_3d
        if a.get("prefilter"):
            def run():
                return transform(nx.cubic_bspline_prefilter(x, rank=rank), m, interp=interp)
            return run
        return lambda: transform(x, m, interp=interp)
    if op == "xform.cubic_bspline_prefilter":
        return lambda: nx.cubic_bspline_prefilter(x, rank=rank)
    if op == "xform.transform_spectrum":
        inverse = xp.asarray(spectrum_inverse_rotation(item))
        return lambda: nx.transform_spectrum.transform_spectrum(
            "hc2h", x, shape, inverse, None, rank=rank, interp=a["interp"], fftfreq_cutoff=a["fftfreq_cutoff"])
    if op == "xform.cartesian2polar":
        polar = polar_shape(item)
        centre = polar_centre(item)
        return lambda: nx.cartesian2polar(x, polar[2:], centre, interp=a["interp"])
    raise NotImplementedError(op)


def _set_port_threads(threads: int):
    """Set noa-python's own CPU thread pool (ports from b9fc5a8e on); its default caps at 8, so set it always.

    Returns the count set, or None when the port has no thread pool (older ports: single-threaded)."""
    try:
        from noa_python import backend as port_backend
    except ImportError:
        return None
    setter = getattr(port_backend, "set_threads", None)
    if setter is None:
        return None
    setter(threads)
    return threads


def run(item: Item, backend: str, threads: int):
    """Time one item. Returns (result dict, output as a NumPy array)."""
    import scipy.fft

    if backend == "cupy":
        import cupy as xp

        def sync():
            xp.cuda.Device().synchronize()
    else:
        xp = np

        def sync():
            pass

    from . import inputs

    x = xp.asarray(inputs.make(item))
    fn = callable_for(item, x, xp)
    workers = contextlib.nullcontext() if backend == "cupy" else scipy.fft.set_workers(threads)
    port_threads = _set_port_threads(threads) if backend == "numpy" else None
    with workers:
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        first = time.perf_counter() - t0
        for _ in range(item.warmup):
            fn()
        sync()
        times = []
        for _ in range(item.repeat):
            t0 = time.perf_counter()
            fn()
            sync()
            times.append(time.perf_counter() - t0)
    out_np = out.get() if backend == "cupy" else np.asarray(out)
    result = {
        "key": item.key, "case": item.case_id, "op": item.op, "rank": item.rank, "shape": list(item.shape),
        "n_elements": item.n_elements, "side": "python", "backend": backend, "threads": threads,
        "port_threads": port_threads,
        "warmup": item.warmup, "repeat": item.repeat, "first_call_s": first, "times_s": times,
    }
    return result, out_np
