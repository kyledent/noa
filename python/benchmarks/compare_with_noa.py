# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Time noa_python on the GPU against the C++ library (noa_oracle built with CUDA), on the same inputs.

    python benchmarks/compare_with_noa.py --oracle <build>/noa_oracle --out OUT --rounds 3 [--only SUBSTR ...]

Protocol, the same on both sides: the first call apart, ``--warmup`` untimed calls, ``--repeat`` timed calls, each
ended by a device synchronisation, no file access in a timed region. Both sides run item by item, and the whole list is
repeated ``--rounds`` times. The library works on device memory and writes into an output allocated beforehand; the
port allocates its output in every call, as its interface does. The correlation peak has no preallocated form: both
sides return it to the host. By default the memory pool of the library gives its free memory back at every
synchronisation, thus after every timed call here, while CuPy's pool keeps it. So the library is timed twice: as it is
("cpp") and with a pool that keeps its memory ("cpp_keep"). The insertions start from a volume that each side sets to zero in the timed call.

OUT/results.jsonl has one line per side, item and round, with every time; the C++ lines also give the largest
difference between the two outputs. OUT/summary.md is made from it (``--summary-only`` remakes it).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

CUTOFF = 0.45  # between grid frequencies at every size used: rounding cannot move an element across it


def rotations(n, seed):
    """n random rotation matrices, float32."""
    from noa_python.xform.quaternion import quaternion2matrix

    q = np.random.default_rng(seed).normal(size=(n, 4))
    return np.asarray(quaternion2matrix(q / np.linalg.norm(q, axis=1, keepdims=True))).astype(np.float32)


def tilts(n, shape, inverse=False):
    """4x4 matrices of n tilts (-60 to 60 degrees) about y through the centre of a (D, H, W) volume, float32."""
    centre = np.array([s // 2 for s in shape], dtype=np.float64)
    out = np.zeros((n, 4, 4))
    for i, angle in enumerate(np.deg2rad(np.linspace(-60, 60, n))):
        c, s = math.cos(angle), math.sin(angle) * (-1 if inverse else 1)
        rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        out[i, :3, :3], out[i, :3, 3], out[i, 3, 3] = rotation, centre - rotation @ centre, 1
    return out.astype(np.float32)


def flat(matrices):
    return [float(v) for v in np.asarray(matrices).ravel()]


class Item:
    """One operation at one size. ``shape``: logical BDHW input; ``make`` gives (inputs, port, spec, output shape)."""

    def __init__(self, case, rank, shape, work, make, preallocate=True):
        self.case, self.rank, self.shape, self.work, self.make = case, rank, tuple(shape), int(work), make
        self.preallocate = preallocate
        self.key = f"{case}.r{rank}." + "x".join(str(s) for s in shape)


def build_items(xp):
    from noa_python import signal as ns
    from noa_python import xform as nx
    from noa_python.xform import fourier_project as fp

    def rng(shape):
        return np.random.default_rng([20261222, *shape])

    def real(shape):
        return rng(shape).standard_normal(shape, dtype=np.float32)

    def half(shape, dtype=np.complex64):
        physical = tuple(shape[:-1]) + (shape[-1] // 2 + 1,)
        r = rng(shape)
        x = r.standard_normal(physical, dtype=np.float32)
        return x if dtype == np.float32 else (x + 1j * r.standard_normal(physical, dtype=np.float32)).astype(np.complex64)

    def rfft(shape):
        return tuple(shape[:-1]) + (shape[-1] // 2 + 1,)

    n_out = 16
    items = []
    sizes = {2: [(1, 1, 256, 256), (1, 1, 1024, 1024), (1, 1, 4096, 4096)],
             3: [(1, 64, 64, 64), (1, 128, 128, 128), (1, 256, 256, 256)]}

    for rank in (2, 3):
        for shape in sizes[rank]:
            n = math.prod(shape)

            def convolve(shape=shape, rank=rank):
                kernel = (1, 1, 9, 9) if rank == 2 else (1, 5, 5, 5)
                x, k = real(shape), real(kernel)
                gx, gk = xp.asarray(x), xp.asarray(k.reshape(kernel[4 - rank:]))
                return [x, k], lambda: ns.convolve(gx, gk, rank=rank), dict(filter_shape=kernel, border="zero"), shape
            items.append(Item("signal.convolve", rank, shape, n, convolve))

            def standardize(shape=shape, rank=rank):
                x = half(shape)
                gx = xp.asarray(x)
                return [x], lambda: ns.standardize_ifft("h2h", gx, shape, rank=rank), {}, rfft(shape)
            items.append(Item("signal.standardize_ifft", rank, shape, n, standardize))

            def median(shape=shape, rank=rank):
                window = 5 if rank == 2 else 3
                x = real(shape)
                gx = xp.asarray(x)
                return ([x], lambda: ns.median_filter(gx, window, rank=rank),
                        dict(window_size=window, border="reflect"), shape)
            items.append(Item("signal.median_filter", rank, shape, n, median))

            def ccmap(shape=shape, rank=rank):
                a, b = half(shape), half(shape)[..., ::-1, :].copy()
                ga, gb = xp.asarray(a), xp.asarray(b)
                return ([a, b], lambda: ns.cross_correlation_map("h2fc", ga, gb, shape, rank=rank),
                        dict(mode="conventional"), shape)
            items.append(Item("signal.cross_correlation_map", rank, shape, n, ccmap))

            for lag in (None, 20):
                def peak(shape=shape, rank=rank, lag=lag):
                    x = real(shape)
                    gx = xp.asarray(x.reshape(shape[4 - rank:]))
                    options = {} if lag is None else {"maximum_lag": (float(lag),) * rank}
                    function = ns.cross_correlation_peak_2d if rank == 2 else ns.cross_correlation_peak_3d

                    def port():
                        coordinate, value = function("fc2fc", gx, **options)
                        return np.concatenate([np.asarray(_host(coordinate)).ravel(), [float(_host(value))]])
                    return [x], port, {k: list(v) for k, v in options.items()}, (rank + 1,)
                name = "signal.cross_correlation_peak" + ("" if lag is None else f".lag{lag}")
                items.append(Item(name, rank, shape, n, peak, preallocate=False))

            def average(shape=shape, rank=rank):
                x = half(shape, np.float32)
                gx = xp.asarray(x)
                n_shells = min(shape[4 - rank:]) // 2 + 1
                return ([x], lambda: nx.rotational_average("h2h", gx, shape, rank=rank, n_shells=n_shells)[0],
                        dict(n_shells=n_shells), (n_shells,))
            items.append(Item("xform.rotational_average", rank, shape, n, average))

    for size, count in ((128, 32), (128, 128), (256, 32), (256, 128)):
        slices, volume = (count, size, size), (size, size, size)
        slices4, volume4 = (count, 1, size, size), (1, size, size, size)
        for kind in ("insert", "rasterize", "extract"):
            def central(kind=kind, count=count, slices=slices, volume=volume, slices4=slices4, volume4=volume4):
                source, target = (volume, slices) if kind == "extract" else (slices, volume)
                source4, target4 = (volume4, slices4) if kind == "extract" else (slices4, volume4)
                x, m = half(source), rotations(count, 1)
                if kind == "rasterize":  # noa has -value for conj(value): the same for imaginary values only
                    x = (1j * x.imag).astype(np.complex64)
                gx, gm = xp.asarray(x), xp.asarray(m)
                function = getattr(fp, f"{kind}_central_slices_3d")
                return ([x.reshape(rfft(source4))],
                        lambda: function("hc2hc", gx, None, source, target, None, gm, fftfreq_cutoff=CUTOFF),
                        dict(output_shape=target4, rotations=flat(m), fftfreq_cutoff=CUTOFF), rfft(target))
            # The slice count is in the name: the input of the extraction does not show it.
            items.append(Item(f"xform.{kind}_central_slices_3d.n{count}", 3,
                              volume4 if kind == "extract" else slices4, count * size * size, central))

        def fused(count=count, size=size, slices=slices, slices4=slices4):
            x, r_in, r_out = half(slices), rotations(count, 1), rotations(n_out, 2)
            gx, gi, go = xp.asarray(x), xp.asarray(r_in), xp.asarray(r_out)
            return ([x.reshape(rfft(slices4))],
                    lambda: fp.insert_and_extract_central_slices_3d(
                        "hc2hc", gx, None, slices, (n_out, size, size), None, gi, None, go, fftfreq_cutoff=CUTOFF),
                    dict(output_shape=(n_out, 1, size, size), input_rotation=flat(r_in), output_rotations=flat(r_out),
                         fftfreq_cutoff=CUTOFF), rfft((n_out, size, size)))
        items.append(Item(f"xform.insert_and_extract_central_slices_3d.n{count}", 3, slices4,
                          n_out * size * size, fused))

    n_tilts = 41
    for size in (128, 256, 512):
        volume = (size // 4, size, size)
        images4, volume4 = (n_tilts, 1, size, size), (1,) + volume

        def backward(volume=volume, images4=images4, volume4=volume4, size=size):
            x, m = real((n_tilts, size, size)), tilts(n_tilts, volume)
            gx, gm = xp.asarray(x), xp.asarray(m)
            return ([x.reshape(images4)], lambda: nx.backward_project_3d(gx, gm, volume),
                    dict(output_shape=volume4, matrices=flat(m), interp="linear"), volume)
        items.append(Item("xform.backward_project_3d", 3, images4, n_tilts * math.prod(volume), backward))

        def forward(volume=volume, images4=images4, volume4=volume4, size=size):
            x, m = real(volume), tilts(n_tilts, volume, inverse=True)
            window = max(nx.forward_projection_window_size(volume, one) for one in m)
            gx, gm = xp.asarray(x), xp.asarray(m)
            return ([x.reshape(volume4)], lambda: nx.forward_project_3d(gx, gm, window),
                    dict(output_shape=images4, matrices=flat(m), window=window, interp="linear"),
                    (n_tilts, size, size))
        items.append(Item("xform.forward_project_3d", 3, volume4, n_tilts * math.prod(volume), forward))
    return items


def _host(x):
    return x.get() if hasattr(x, "get") else x


def time_port(port, sync, warmup, repeat):
    sync()
    t0 = time.perf_counter()
    out = port()
    sync()
    first = time.perf_counter() - t0
    for _ in range(warmup):
        port()
    sync()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        port()
        sync()
        times.append(time.perf_counter() - t0)
    return first, times, np.asarray(_host(out))


def time_library(item, oracle, work, inputs, spec, output_shape, warmup, repeat, keep):
    from oracle import read_mrc, write_mrc

    paths = [str(work / f"in{i}.mrc") for i in range(len(inputs))]
    if not keep:  # the second call reads the same files
        for path, array in zip(paths, inputs):
            write_mrc(path, array)
    out = work / "out.mrc"
    op = item.case.split(".lag")[0].split(".n")[0]
    spec = {"op": op, "device": "gpu", "allocator": "device", "shape": list(item.shape), "rank": item.rank,
            "output": "preallocate" if item.preallocate else "allocate", "inputs": paths, "outputs": [str(out)],
            "warmup": warmup, "repeat": repeat, **spec}
    if keep:
        spec["cache_threshold"] = 8 << 30
    if inputs[0].dtype == np.complex64:
        spec["dtype"] = "c32"
    (work / "spec.json").write_text(json.dumps(spec))
    done = subprocess.run([oracle, str(work / "spec.json")], capture_output=True, text=True, timeout=1800, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"noa_oracle failed ({done.returncode}): {done.stderr[-1000:]}")
    timing = json.loads(Path(f"{out}.timing.json").read_text())
    return timing["first_call_s"], timing["times_s"], read_mrc(out, output_shape)


def summary(out: Path) -> str:
    times, case = collections.defaultdict(dict), {}
    error = collections.defaultdict(float)
    for r in map(json.loads, (out / "results.jsonl").read_text().splitlines()):
        if "times_s" in r:
            times[r["key"]].setdefault(r["side"], {})[r["round"]] = r["times_s"]
            case[r["key"]] = r["case"]
            error[r["key"]] = max(error[r["key"]], r.get("accuracy_vs_python", {}).get("max_abs_over_peak", 0.0))
    lines = [
        "# noa_python against noa on the GPU", "",
        "Made by `benchmarks/compare_with_noa.py`. Times: median of the timed calls of all rounds, in ms, and their",
        "coefficient of variation. Ratio = port / C++ (above 1: C++ faster). \"Kept\": the C++ library with a memory pool",
        "that keeps its memory between calls, as CuPy's does; rounds: the kept ratio in each round.", "",
        "| item | port | C++ | C++ kept | ratio | ratio, kept | rounds | largest difference / peak |",
        "|---|---|---|---|---|---|---|---|"]
    ratios = collections.defaultdict(list)
    for key, sides in times.items():
        if set(sides) != {"python", "cpp", "cpp_keep"}:
            lines.append(f"| `{key}` | incomplete: {', '.join(sorted(sides))} | | | | | | |")
            continue
        pooled = {s: [t for one in v.values() for t in one] for s, v in sides.items()}
        med = {s: statistics.median(v) for s, v in pooled.items()}
        cell = {s: f"{med[s] * 1e3:.3g} ({statistics.pstdev(v) / statistics.fmean(v):.0%})" for s, v in pooled.items()}
        ratios[case[key]].append((med["python"] / med["cpp"], med["python"] / med["cpp_keep"]))
        rounds = ", ".join(f"{statistics.median(sides['python'][r]) / statistics.median(sides['cpp_keep'][r]):.2f}"
                           for r in sorted(sides["cpp_keep"]) if r in sides["python"])
        lines.append(f"| `{key}` | {cell['python']} | {cell['cpp']} | {cell['cpp_keep']} | {ratios[case[key]][-1][0]:.2f} "
                     f"| {ratios[case[key]][-1][1]:.2f} | {rounds} | {error[key]:.1e} |")
    lines += ["", "Median over the sizes (smallest to largest ratio):", "",
              "| operation | ratio | ratio, kept |", "|---|---|---|"]
    for name, pairs in ratios.items():
        cells = [f"{statistics.median(v):.2f} ({min(v):.2f} to {max(v):.2f})" for v in zip(*pairs)]
        lines.append(f"| `{name}` | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--oracle", default=os.environ.get("NOA_ORACLE"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--work", type=Path, default=None, help="where the MRC files go (default: OUT)")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--only", nargs="*", default=None, help="substrings of the item keys")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    if args.summary_only:
        (args.out / "summary.md").write_text(summary(args.out))
        return 0
    if not args.oracle:
        parser.error("--oracle (or NOA_ORACLE) is needed")

    import cupy as xp

    def sync():
        xp.cuda.Device().synchronize()

    args.out.mkdir(parents=True, exist_ok=True)
    work = args.work or args.out
    work.mkdir(parents=True, exist_ok=True)
    items = [i for i in build_items(xp) if not args.only or any(o in i.key for o in args.only)]
    failed = 0
    with (args.out / "results.jsonl").open("a") as log:
        for rnd in range(args.rounds):
            for item in items:
                base = {"key": item.key, "case": item.case, "rank": item.rank, "shape": list(item.shape),
                        "n_elements": item.work, "backend": "gpu", "config": "gpu", "round": rnd,
                        "warmup": args.warmup, "repeat": args.repeat}
                try:
                    inputs, port, spec, output_shape = item.make()
                    first, times, got = time_port(port, sync, args.warmup, args.repeat)
                    records = [{**base, "side": "python", "first_call_s": first, "times_s": times}]
                    del port
                    xp.get_default_memory_pool().free_all_blocks()
                    for side in ("cpp", "cpp_keep"):
                        first, times, expected = time_library(item, args.oracle, work, inputs, spec, output_shape,
                                                              args.warmup, args.repeat, side == "cpp_keep")
                        peak = float(np.abs(expected).max()) or 1.0
                        difference = float(np.abs(got.reshape(expected.shape) - expected).max()) / peak
                        records.append({**base, "side": side, "first_call_s": first, "times_s": times,
                                        "accuracy_vs_python": {"max_abs_over_peak": difference}})
                    ms = [statistics.median(r["times_s"]) * 1e3 for r in records]
                    print(f"round {rnd} {item.key}: port {ms[0]:.4g} ms, C++ {ms[1]:.4g} ms, kept {ms[2]:.4g} ms, "
                          f"difference {difference:.1e}", flush=True)
                except Exception as exc:  # noqa: BLE001 - recorded per item, the run goes on
                    failed += 1
                    records = [{**base, "error": repr(exc)[:800]}]
                    print(f"round {rnd} {item.key}: FAILED {exc!r}"[:800], flush=True)
                log.writelines(json.dumps(r) + "\n" for r in records)
                log.flush()
    (args.out / "summary.md").write_text(summary(args.out))
    print(f"{len(items)} items, {args.rounds} rounds, {failed} failures")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
