# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Time the operators of noa_python on one backend, to find which ones need a dedicated kernel.

    python benchmarks/profile_operators.py --backend cupy --json out.json
    python benchmarks/profile_operators.py --backend numpy --only insert --scale 0.5

Every case builds its inputs on the backend, calls the operator once to warm up (kernel
compilation, FFT plans, memory pool), then reports the best and the median of ``--repeats`` calls.
On CuPy the device is synchronised before each clock reading. ``Mpx/s`` is the number of output
elements (times the number of input slices or images where the cost is their product) per second.
A case that raises is reported with its error and does not stop the run.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback

import numpy as np


def _rotations(n, ct=np.float32, seed=1):
    """n rotation matrices (z, y, x) from random unit quaternions."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    m = np.empty((n, 3, 3))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z)
    m[:, 0, 1] = 2 * (x * y - z * w)
    m[:, 0, 2] = 2 * (x * z + y * w)
    m[:, 1, 0] = 2 * (x * y + z * w)
    m[:, 1, 1] = 1 - 2 * (x * x + z * z)
    m[:, 1, 2] = 2 * (y * z - x * w)
    m[:, 2, 0] = 2 * (x * z - y * w)
    m[:, 2, 1] = 2 * (y * z + x * w)
    m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m.astype(ct)


def _affine_about_centre(rotation, shape):
    """4x4 (or 3x3) homogeneous matrices rotating about the centre of ``shape``."""
    rank = len(shape)
    centre = np.array([s // 2 for s in shape], dtype=np.float64)
    out = np.zeros(rotation.shape[:-2] + (rank + 1, rank + 1))
    out[..., :rank, :rank] = rotation
    out[..., :rank, rank] = centre - rotation.astype(np.float64) @ centre
    out[..., rank, rank] = 1
    return out.astype(np.float32)


def _rotation_2d(angles):
    c, s = np.cos(angles), np.sin(angles)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(np.float32)


def build_cases(xp, scale: float):
    """Yield (name, work, setup) where ``setup()`` returns the callable to time."""
    import noa_python as noa
    from noa_python import fft, signal
    from noa_python import xform as nx
    from noa_python.xform import fourier_project as fp

    def size(n, multiple=8):
        return max(multiple, int(round(n * scale / multiple)) * multiple)

    rng = np.random.default_rng(20261212)

    def real(shape):
        return xp.asarray(rng.standard_normal(shape, dtype=np.float32))

    def half(shape):
        """A half spectrum of the logical shape (the last three axes are transformed)."""
        physical = tuple(shape[:-1]) + (shape[-1] // 2 + 1,)
        data = rng.standard_normal(physical, dtype=np.float32) + 1j * rng.standard_normal(physical, dtype=np.float32)
        return xp.asarray(data.astype(np.complex64))

    n2, n3 = size(2048), size(256)
    cases = []

    def case(name, work):
        def register(setup):
            cases.append((name, work, setup))
            return setup
        return register

    # -- fft: the reference point --------------------------------------------------------------
    @case("fft.r2c 3d", n3 ** 3)
    def _():
        x = real((n3, n3, n3))
        return lambda: fft.r2c(x, rank=3)

    @case("fft.r2c 2d x8", 8 * n2 * n2)
    def _():
        x = real((8, n2, n2))
        return lambda: fft.r2c(x, rank=2)

    @case("fft.remap h2hc 3d", n3 ** 3 // 2)
    def _():
        x = half((n3, n3, n3))
        return lambda: fft.remap("h2hc", x, (n3, n3, n3), rank=3)

    # -- real-space interpolation ----------------------------------------------------------------
    for interp in ("linear", "cubic", "lanczos8"):
        @case(f"xform.transform_2d {interp} x8", 8 * n2 * n2)
        def _(interp=interp):
            x = real((8, n2, n2))
            m = xp.asarray(_affine_about_centre(_rotation_2d(np.linspace(0.1, 1.0, 8)), (n2, n2)))
            return lambda: nx.transform_2d(x, m, interp=interp)

    for interp in ("linear", "cubic"):
        @case(f"xform.transform_3d {interp}", n3 ** 3)
        def _(interp=interp):
            x = real((n3, n3, n3))
            m = _affine_about_centre(_rotations(1)[0], (n3, n3, n3))
            return lambda: nx.transform_3d(x, m, interp=interp)

    for interp in ("linear", "linear_fast", "cubic_bspline", "cubic_bspline_fast"):
        @case(f"xform.transform_3d Texture {interp}", n3 ** 3)
        def _(interp=interp):
            x = real((n3, n3, n3))
            texture = nx.Texture(x, interp, rank=3)
            m = _affine_about_centre(_rotations(1)[0], (n3, n3, n3))
            return lambda: nx.transform_3d(texture, m)

        @case(f"xform.transform_2d Texture {interp} x8", 8 * n2 * n2)
        def _(interp=interp):
            x = real((8, n2, n2))
            texture = nx.Texture(x, interp, rank=2)
            m = xp.asarray(_affine_about_centre(_rotation_2d(np.linspace(0.1, 1.0, 8)), (n2, n2)))
            return lambda: nx.transform_2d(texture, m)

    @case("xform.cubic_bspline_prefilter 3d", n3 ** 3)
    def _():
        x = real((n3, n3, n3))
        return lambda: nx.cubic_bspline_prefilter(x, rank=3)

    @case("xform.cartesian2polar linear x8", 8 * (n2 // 2) * n2)
    def _():
        x = real((8, n2, n2))
        return lambda: nx.cartesian2polar(x, (n2 // 2, n2), (n2 / 2, n2 / 2))

    @case("xform.polar2cartesian linear x8", 8 * n2 * n2)
    def _():
        x = real((8, n2 // 2, n2))
        return lambda: nx.polar2cartesian(x, (n2, n2), (n2 / 2, n2 / 2))

    @case("xform.symmetrize_3d C4 linear", 3 * n3 ** 3)
    def _():
        x = real((n3, n3, n3))
        symmetry = nx.Symmetry("C4", 3, xp=xp)
        return lambda: nx.symmetrize_3d(x, symmetry)

    @case("xform.symmetrize_2d C6 linear x8", 5 * 8 * n2 * n2)
    def _():
        x = real((8, n2, n2))
        symmetry = nx.Symmetry("C6", 2, xp=xp)
        return lambda: nx.symmetrize_2d(x, symmetry)

    # -- real-space projection -------------------------------------------------------------------
    n_tilt, np_ = 41, size(512)
    depth = max(8, np_ // 4)

    @case(f"xform.backward_project_3d {n_tilt} images", n_tilt * depth * np_ * np_)
    def _():
        images = real((n_tilt, np_, np_))
        angles = np.deg2rad(np.linspace(-60, 60, n_tilt))
        rotation = np.zeros((n_tilt, 3, 3))
        rotation[:, 1, 1] = 1  # about y
        rotation[:, 0, 0] = np.cos(angles)
        rotation[:, 0, 2] = -np.sin(angles)
        rotation[:, 2, 0] = np.sin(angles)
        rotation[:, 2, 2] = np.cos(angles)
        m = xp.asarray(_affine_about_centre(rotation, (depth, np_, np_)))
        return lambda: nx.backward_project_3d(images, m, (depth, np_, np_))

    @case(f"xform.forward_project_3d {n_tilt} images", n_tilt * depth * np_ * np_)
    def _():
        volume = real((depth, np_, np_))
        angles = np.deg2rad(np.linspace(-60, 60, n_tilt))
        rotation = np.zeros((n_tilt, 3, 3))
        rotation[:, 1, 1] = 1
        rotation[:, 0, 0] = np.cos(angles)
        rotation[:, 0, 2] = np.sin(angles)
        rotation[:, 2, 0] = -np.sin(angles)
        rotation[:, 2, 2] = np.cos(angles)
        m_host = _affine_about_centre(rotation, (depth, np_, np_))
        window = max(nx.forward_projection_window_size((depth, np_, np_), m_host[i]) for i in (0, n_tilt // 2))
        m = xp.asarray(m_host)
        return lambda: nx.forward_project_3d(volume, m, window)

    for interp in ("linear", "linear_fast"):
        @case(f"xform.forward_project_3d Texture {interp}", n_tilt * depth * np_ * np_)
        def _(interp=interp):
            texture = nx.Texture(real((depth, np_, np_)), interp, rank=3)
            angles = np.deg2rad(np.linspace(-60, 60, n_tilt))
            rotation = np.zeros((n_tilt, 3, 3))
            rotation[:, 1, 1] = 1
            rotation[:, 0, 0] = np.cos(angles)
            rotation[:, 0, 2] = np.sin(angles)
            rotation[:, 2, 0] = -np.sin(angles)
            rotation[:, 2, 2] = np.cos(angles)
            m_host = _affine_about_centre(rotation, (depth, np_, np_))
            window = max(nx.forward_projection_window_size((depth, np_, np_), m_host[i]) for i in (0, n_tilt // 2))
            m = xp.asarray(m_host)
            return lambda: nx.forward_project_3d(texture, m, window)

        @case(f"xform.cartesian2polar Texture {interp} x8", 8 * (n2 // 2) * n2)
        def _(interp=interp):
            texture = nx.Texture(real((8, n2, n2)), interp, rank=2)
            return lambda: nx.cartesian2polar(texture, (n2 // 2, n2), (n2 / 2, n2 / 2))

        @case(f"xform.transform_spectrum_2d Texture {interp} x8", 8 * n2 * (n2 // 2))
        def _(interp=interp):
            texture = nx.Texture(half((8, n2, n2)), interp, rank=2)
            m = xp.asarray(_rotation_2d(np.linspace(0.1, 1.0, 8)))
            return lambda: nx.transform_spectrum_2d("hc2hc", texture, (8, n2, n2), m)

    # -- spectra ---------------------------------------------------------------------------------
    @case("xform.transform_spectrum_2d hc2hc linear x8", 8 * n2 * (n2 // 2))
    def _():
        x = half((8, n2, n2))
        m = xp.asarray(_rotation_2d(np.linspace(0.1, 1.0, 8)))
        return lambda: nx.transform_spectrum_2d("hc2hc", x, (8, n2, n2), m)

    @case("xform.transform_spectrum_3d hc2hc linear", n3 ** 3 // 2)
    def _():
        x = half((n3, n3, n3))
        return lambda: nx.transform_spectrum_3d("hc2hc", x, (n3, n3, n3), _rotations(1)[0])

    @case("xform.spectrum2polar h2fc x8", 8 * (n2 // 2) * n2)
    def _():
        x = xp.abs(half((8, n2, n2)))
        return lambda: nx.spectrum2polar("h2fc", x, (8, n2, n2), (n2 // 2, n2))

    @case("xform.rotational_average_2d h2h x16", 16 * n2 * (n2 // 2))
    def _():
        x = half((16, n2, n2))
        return lambda: nx.rotational_average_2d("h2h", x, (16, n2, n2))

    @case("xform.rotational_average_3d h2h", n3 ** 3 // 2)
    def _():
        x = half((n3, n3, n3))
        return lambda: nx.rotational_average_3d("h2h", x, (n3, n3, n3))

    @case("xform.fourier_interpolation_correction_3d", n3 ** 3)
    def _():
        x = real((n3, n3, n3))
        return lambda: nx.fourier_interpolation_correction_3d(x, interp="linear")

    # -- central slices --------------------------------------------------------------------------
    ns = size(256)
    half_elements = ns * (ns // 2 + 1)
    for count in (32, 128):
        @case(f"fourier rasterize {count} slices", count * half_elements)
        def _(count=count):
            x = half((count, ns, ns))
            r = xp.asarray(_rotations(count))
            return lambda: fp.rasterize_central_slices_3d("hc2hc", x, None, (count, ns, ns), (ns, ns, ns), None, r)

        @case(f"fourier insert {count} slices linear", count * ns * half_elements)
        def _(count=count):
            x = half((count, ns, ns))
            r = xp.asarray(_rotations(count))
            return lambda: fp.insert_central_slices_3d("hc2hc", x, None, (count, ns, ns), (ns, ns, ns), None, r)

        @case(f"fourier extract {count} slices linear", count * half_elements)
        def _(count=count):
            x = half((ns, ns, ns))
            r = xp.asarray(_rotations(count))
            return lambda: fp.extract_central_slices_3d("hc2hc", x, None, (ns, ns, ns), (count, ns, ns), None, r)

    @case("fourier insert 32 slices linear + weights", 32 * ns * half_elements)
    def _():
        x = half((32, ns, ns))
        r = xp.asarray(_rotations(32))
        return lambda: fp.insert_central_slices_3d("hc2hc", x, None, (32, ns, ns), (ns, ns, ns), None, r,
                                                   return_weight=True)

    @case("fourier insert_and_extract 32 -> 16 slices", 32 * 16 * half_elements)
    def _():
        x = half((32, ns, ns))
        r_in = xp.asarray(_rotations(32))
        r_out = xp.asarray(_rotations(16, seed=2))
        return lambda: fp.insert_and_extract_central_slices_3d(
            "hc2hc", x, None, (32, ns, ns), (16, ns, ns), None, r_in, None, r_out)

    # -- signal ----------------------------------------------------------------------------------
    @case("signal.median_filter_2d window 5 x8", 8 * n2 * n2)
    def _():
        x = real((8, n2, n2))
        return lambda: signal.median_filter_2d(x, 5)

    @case("signal.median_filter_3d window 3", n3 ** 3)
    def _():
        x = real((n3, n3, n3))
        return lambda: signal.median_filter_3d(x, 3)

    @case("signal.convolve_2d 9x9 x8", 8 * n2 * n2)
    def _():
        x = real((8, n2, n2))
        k = real((9, 9))
        return lambda: signal.convolve_2d(x, k)

    @case("signal.convolve_separable_3d 9", n3 ** 3)
    def _():
        x = real((n3, n3, n3))
        k = real((9,))
        return lambda: signal.convolve_separable_3d(x, k, k, k)

    @case("signal.fsc_isotropic 3d", n3 ** 3 // 2)
    def _():
        a, b = half((n3, n3, n3)), half((n3, n3, n3))
        return lambda: signal.fsc_isotropic("h2h", a, b, (n3, n3, n3), rank=3)

    @case("signal.lowpass_2d h2h x8", 8 * n2 * (n2 // 2))
    def _():
        x = half((8, n2, n2))
        return lambda: signal.lowpass_2d("h2h", x, (8, n2, n2), signal.Lowpass(0.3, 0.05))

    @case("signal.phase_shift_2d h2h x8", 8 * n2 * (n2 // 2))
    def _():
        x = half((8, n2, n2))
        shifts = xp.asarray(rng.uniform(-5, 5, (8, 2)).astype(np.float32))
        return lambda: signal.phase_shift_2d("h2h", x, (8, n2, n2), shifts)

    @case("signal.ctf_isotropic_2d h2h x8", 8 * n2 * (n2 // 2))
    def _():
        x = half((8, n2, n2))
        ctf = signal.CTFIsotropic(pixel_size=1.5, defocus=2.0, voltage=300, amplitude=0.07, cs=2.7,
                                  phase_shift=0, bfactor=0, scale=1)
        return lambda: signal.ctf_isotropic_2d("h2h", x, (8, n2, n2), ctf)

    @case("signal.cross_correlation_map_2d x8", 8 * n2 * n2)
    def _():
        a, b = half((8, n2, n2)), half((8, n2, n2))
        return lambda: signal.cross_correlation_map_2d("h2f", a, b, (8, n2, n2))

    @case("signal.cross_correlation_peaks_2d x8", 8 * n2 * n2)
    def _():
        x = real((8, n2, n2))
        return lambda: signal.cross_correlation_peaks_2d("f2f", x)

    @case("signal.cross_correlation_peaks_2d fc x40, lag 20, no fit", 40 * 41 * 41)
    def _():
        x = real((40, size(512), size(512)))
        return lambda: signal.cross_correlation_peaks_2d("fc", x, registration_radius=0, maximum_lag=(20.0, 20.0))

    # -- runtime ---------------------------------------------------------------------------------
    @case("normalize_per_batch x8", 8 * n2 * n2)
    def _():
        x = real((8, n2, n2))
        return lambda: noa.normalize_per_batch(x)

    @case("median", 8 * n2 * n2)
    def _():
        x = real((8, n2, n2))
        return lambda: noa.median(x)

    @case("resize x8", 8 * n2 * n2)
    def _():
        x = real((8, n2, n2))
        return lambda: noa.resize(x, (8, n2 + 64, n2 + 64))

    return cases


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="cupy")
    parser.add_argument("--only", action="append", default=[], help="substring of the case name; repeatable")
    parser.add_argument("--scale", type=float, default=1.0, help="multiplies the linear sizes")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--budget", type=float, default=60.0,
                        help="seconds: a case stops repeating once it has used this much")
    parser.add_argument("--json", default=None)
    parser.add_argument("--traceback", action="store_true")
    args = parser.parse_args(argv)

    if args.backend == "cupy":
        import cupy as xp

        def sync():
            xp.cuda.get_current_stream().synchronize()
    else:
        xp = np

        def sync():
            pass

    rows = []
    print(f"{'case':52s} {'first s':>9s} {'best s':>9s} {'median s':>9s} {'Mpx/s':>9s}", flush=True)
    for name, work, setup in build_cases(xp, args.scale):
        if args.only and not any(o in name for o in args.only):
            continue
        row = {"case": name, "work": int(work)}
        try:
            function = setup()
            sync()
            start = time.perf_counter()
            function()
            sync()
            row["first_s"] = time.perf_counter() - start
            times, used = [], 0.0
            for _ in range(args.repeats):
                start = time.perf_counter()
                function()
                sync()
                times.append(time.perf_counter() - start)
                used += times[-1]
                if used > args.budget:
                    break
            row.update(best_s=min(times), median_s=statistics.median(times), repeats=len(times))
            rate = work / row["best_s"] / 1e6
            print(f"{name:52s} {row['first_s']:9.4f} {row['best_s']:9.4f} {row['median_s']:9.4f} {rate:9.1f}",
                  flush=True)
        except Exception as error:  # noqa: BLE001 - a failing case is a result
            row["error"] = f"{type(error).__name__}: {error}"
            print(f"{name:52s} ERROR {row['error'][:160]}", flush=True)
            if args.traceback:
                traceback.print_exc()
        rows.append(row)
        function = None
        if args.backend == "cupy":
            xp.get_default_memory_pool().free_all_blocks()

    if args.json:
        import noa_python

        meta = {"backend": args.backend, "scale": args.scale, "numpy": np.__version__,
                "python": sys.version.split()[0], "noa_python": getattr(noa_python, "__version__", None)}
        if args.backend == "cupy":
            meta["cupy"] = xp.__version__
            meta["device"] = xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)["name"].decode()
        with open(args.json, "w") as handle:
            json.dump({"meta": meta, "rows": rows}, handle, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
