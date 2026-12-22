# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""How many blocks per map the kernels of the peak search should use (CuPy).

    python benchmarks/peak_search_crossover.py [--repeats 200]

Times ``cross_correlation_peak`` (registration radius 1), with and without a maximum lag, for one
block per map (one launch) and for several (two launches) of different sizes, and prints the median
time of each, to the synchronisation. The constants of ``signal/_correlate_gpu.py`` are set from this.
"""
from __future__ import annotations

import argparse
import importlib
import math
import time

import cupy as cp
import numpy as np

from noa_python import signal

kernels = importlib.import_module("noa_python.signal._correlate_gpu")
#: (most positions for one block, positions per block, most blocks)
SETTINGS = [(1 << 62, 1, 1)] + [(0, per_block, most) for per_block in (1 << 10, 1 << 12, 1 << 14)
                                for most in (1 << 10, 1 << 12)]
CASES = [((256, 256), -1.0), ((1024, 1024), 8.0), ((1024, 1024), 20.0), ((1024, 1024), 64.0), ((1024, 1024), 128.0),
         ((1024, 1024), 256.0), ((1024, 1024), -1.0), ((4096, 4096), -1.0), ((32, 32, 32), -1.0),
         ((128, 128, 128), 10.0), ((128, 128, 128), 20.0), ((128, 128, 128), -1.0), ((256, 256, 256), -1.0)]


def median_time(function, repeats: int) -> float:
    stream = cp.cuda.get_current_stream()
    times = []
    for i in range(repeats + 10):
        start = time.perf_counter()
        function()
        stream.synchronize()
        if i >= 10:
            times.append(time.perf_counter() - start)
    return 1e6 * float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    print("median, in us; columns: one block, then positions per block / most blocks")
    header = ["one"] + [f"{per >> 10}k/{most}" for _, per, most in SETTINGS[1:]]
    print(f"{'map':>12s} {'lag':>5s} {'positions':>10s} | " + " ".join(f"{h:>9s}" for h in header))
    for shape, lag in CASES:
        x = cp.asarray(rng.standard_normal(shape, dtype=np.float32))
        n = math.prod(min(2 * int(lag) + 1, s) if lag >= 0 else s for s in shape)
        row = []
        for one, per_block, most in SETTINGS:
            kernels._ONE_BLOCK_POSITIONS, kernels._POSITIONS_PER_BLOCK, kernels._MOST_BLOCKS = one, per_block, most
            row.append(median_time(lambda: signal.cross_correlation_peak("fc", x, maximum_lag=lag), args.repeats))
        name = "x".join(map(str, shape))
        print(f"{name:>12s} {lag:5.0f} {n:10d} | " + " ".join(f"{t:9.1f}" for t in row), flush=True)


if __name__ == "__main__":
    main()
