# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Where the kernel of the peak search stops being faster than the array expressions (CuPy).

    python benchmarks/peak_search_crossover.py [--maps 40] [--size 1024] [--repeats 20]

For a stack of square maps and a range of maximum lags, times ``cross_correlation_peaks_2d`` with
the search forced through the kernel and forced through the array expressions (registration radius
0 and 1), and prints the best time of each. The limit ``_SEARCH_KERNEL_POSITIONS`` is set from this.
"""
from __future__ import annotations

import argparse
import importlib
import time

import cupy as cp
import numpy as np

from noa_python import signal

module = importlib.import_module("noa_python.signal.correlate")


def best_time(function, repeats: int) -> float:
    function()
    cp.cuda.get_current_stream().synchronize()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        cp.cuda.get_current_stream().synchronize()
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--maps", type=int, default=40)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    maps = cp.asarray(rng.standard_normal((args.maps, args.size, args.size), dtype=np.float32))
    print(f"{args.maps} maps of {args.size}^2, float32, layout fc; best of {args.repeats}, in ms")
    print(f"{'lag':>5s} {'positions':>10s} | {'r=0 kernel':>10s} {'r=0 arrays':>10s} | {'r=1 kernel':>10s} {'r=1 arrays':>10s}")
    for lag in (8, 16, 32, 64, 96, 128, 181, 256, 362, 511):
        if 2 * lag + 1 > args.size:
            continue
        row = []
        for radius in (0, 1):
            for limit in (1 << 62, 0):
                module._SEARCH_KERNEL_POSITIONS = limit
                row.append(1e3 * best_time(
                    lambda: signal.cross_correlation_peaks_2d(
                        "fc", maps, registration_radius=radius, maximum_lag=(float(lag), float(lag))),
                    args.repeats))
        print(f"{lag:5d} {(2 * lag + 1) ** 2:10d} | {row[0]:10.3f} {row[1]:10.3f} | {row[2]:10.3f} {row[3]:10.3f}")


if __name__ == "__main__":
    main()
