# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Time the calls a subvolume reconstruction makes, at the shapes of one subvolume.

    python benchmarks/reconstruction_calls.py [--backend cupy] [--repeats 20] [--size 256] [--tilts 41]

One subvolume of a Fourier reconstruction transforms a stack of patches, shifts them, shifts the
volume spectrum, transforms it back and corrects the result for the interpolation kernel. Each of
those calls is timed alone (best of ``--repeats``, after one warm-up call, the device synchronised
before the clock is read), so that a caller can see which one costs most when repeated per subvolume.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from noa_python import fft, signal, xform


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="cupy")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--tilts", type=int, default=41)
    args = parser.parse_args()

    if args.backend == "cupy":
        import cupy as xp

        def synchronise() -> None:
            xp.cuda.get_current_stream().synchronize()
    else:
        xp = np

        def synchronise() -> None:
            pass

    n, tilts = args.size, args.tilts
    half = n // 2 + 1
    rng = np.random.default_rng(1)
    patches = xp.asarray(rng.standard_normal((tilts, n, n), dtype=np.float32))
    patch_spectra = fft.rfft2(patches)
    shifts_2d = xp.asarray(rng.uniform(-8, 8, (tilts, 2)).astype(np.float32))
    volume = xp.asarray(rng.standard_normal((n, n, n), dtype=np.float32))
    volume_spectrum = fft.rfft3(volume)
    shift_3d = [float(n // 2)] * 3
    small = xp.asarray(rng.standard_normal((15, 64, 64), dtype=np.float32))
    centre = [15 // 2, 32, 32]

    cases = [
        (f"rfft2 ({tilts}, {n}, {n}) f32", lambda: fft.rfft2(patches)),
        (f"phase_shift_2d h ({tilts}, {n}, {half}) c64, one shift per patch",
         lambda: signal.phase_shift_2d("h", patch_spectra, (tilts, n, n), shifts_2d)),
        (f"phase_shift_3d h ({n}, {n}, {half}) c64, one shift",
         lambda: signal.phase_shift_3d("h", volume_spectrum, (n, n, n), [3.25, -7.5, 11.125])),
        (f"phase_shift_3d h ({n}, {n}, {half}) c64, a shift of half the size",
         lambda: signal.phase_shift_3d("h", volume_spectrum, (n, n, n), shift_3d)),
        (f"irfft3 ({n}, {n}, {half}) c64",
         lambda: fft.irfft3(volume_spectrum, (n, n, n))),
        (f"rfft3 ({n}, {n}, {n}) f32", lambda: fft.rfft3(volume)),
        (f"fourier_interpolation_correction_3d (15, 64, 64) f32, shape {n}^3, linear",
         lambda: xform.fourier_interpolation_correction_3d(
             small, interp="linear", center=centre, shape=(n, n, n))),
        (f"fourier_interpolation_correction_3d ({n}, {n}, {n}) f32, linear",
         lambda: xform.fourier_interpolation_correction_3d(
             volume, interp="linear", center=[n // 2] * 3)),
    ]

    print(f"backend {args.backend}; best of {args.repeats}, in ms")
    for label, call in cases:
        try:
            call()
            synchronise()
            times = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                call()
                synchronise()
                times.append(time.perf_counter() - start)
            print(f"{1e3 * min(times):10.3f}  {label}")
        except Exception as error:  # a case that does not apply should not hide the others
            print(f"{'failed':>10s}  {label}: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
