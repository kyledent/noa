# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""noa vs noa-python benchmarks.

    python -m noa_bench run --cases cases.yaml --out RESULTS_DIR --configs cpu1,cpuN,gpu \
        [--oracle PATH] [--select SUBSTR ...] [--rounds 3]

For every item and configuration it times the Python side (NumPy for cpu*, CuPy for gpu) and, when --oracle is
given, the C++ side (noa_oracle timing mode) on the same MRC input, then compares the two outputs. Configurations
are interleaved item by item (A/B/A/B) and the whole matrix is repeated --rounds times. One JSON line per
measurement goes to RESULTS_DIR/results.jsonl; RESULTS_DIR/env.json records the environment.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import cases as cases_mod


def _env(args) -> dict:
    env = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version.split()[0],
           "numpy": np.__version__, "platform": platform.platform(), "nproc": os.cpu_count(),
           "configs": args.configs, "rounds": args.rounds}
    try:
        env["hostname"] = Path("/proc/sys/kernel/hostname").read_text().strip()
        env["cpu_model"] = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                if line.startswith("model name"))
        env["loadavg_start"] = Path("/proc/loadavg").read_text().split()[:3]
    except (OSError, StopIteration):
        pass
    for mod in ("scipy", "cupy", "noa_python"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception as exc:  # noqa: BLE001 - recorded, not raised
            env[mod] = f"unavailable: {type(exc).__name__}"
    try:
        env["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        env["gpu"] = "none"
    return env


def _accuracy(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.complex128 if np.iscomplexobj(a) or np.iscomplexobj(b) else np.float64)
    b = np.asarray(b, dtype=a.dtype).reshape(a.shape)
    peak = float(np.abs(a).max()) or 1.0
    diff = np.abs(a - b)
    return {"max_abs_over_peak": float(diff.max() / peak),
            "rel_rms": float(np.sqrt(np.mean(diff ** 2)) / (np.sqrt(np.mean(np.abs(a) ** 2)) or 1.0))}


def cmd_run(args) -> int:
    from . import cpp_side, inputs, python_side   # here, so that `report` runs without noa_python

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)
    (out / "env.json").write_text(json.dumps(_env(args), indent=1))
    items = cases_mod.select(cases_mod.load(args.cases), args.select)
    configs = args.configs.split(",")
    nproc = os.cpu_count() or 1
    threads_n = args.threads or nproc
    log = (out / "results.jsonl").open("a")

    def emit(rec):
        rec["round"] = rnd
        log.write(json.dumps(rec) + "\n")
        log.flush()

    for rnd in range(args.rounds):
        for item in items:
            input_path = work / f"{item.key}.in.mrc"
            if args.oracle and not input_path.exists():
                inputs.write(input_path, inputs.make(item))
            outputs = {}
            for cfg in configs:
                threads = 1 if cfg == "cpu1" else threads_n
                if cfg == "cpu1" and item.n_elements > item.cpu1_max_elements:
                    emit({"key": item.key, "config": cfg, "skipped": "cpu1_max_elements"})
                    continue
                backend = "cupy" if cfg == "gpu" else "numpy"
                try:
                    rec, py_out = python_side.run(item, backend, 1 if cfg == "cpu1" else threads)
                    rec |= {"config": cfg, "python_threads_note":
                            "scipy.fft workers and noa-python threads set by the runner"}
                    emit(rec)
                    outputs["python", cfg] = py_out
                except Exception as exc:  # noqa: BLE001 - recorded per item, the sweep goes on
                    emit({"key": item.key, "config": cfg, "side": "python", "error": repr(exc)[:500]})
                if args.oracle:
                    try:
                        device = "gpu" if cfg == "gpu" else "cpu"
                        rec, path = cpp_side.run(item, Path(args.oracle), work, device, threads, input_path)
                        rec["config"] = cfg
                        if ("python", cfg) in outputs:
                            py = outputs["python", cfg]
                            rec["accuracy_vs_python"] = _accuracy(inputs.read(path, py.shape, py.dtype), py)
                        emit(rec)
                    except NotImplementedError:
                        emit({"key": item.key, "config": cfg, "side": "cpp", "skipped": "op not in oracle"})
                    except Exception as exc:  # noqa: BLE001
                        emit({"key": item.key, "config": cfg, "side": "cpp", "error": repr(exc)[:500]})
            print(f"round {rnd} {item.key} done", flush=True)
    log.close()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="noa_bench")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cases", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--configs", default="cpu1,cpuN,gpu")
    r.add_argument("--oracle", default=None)
    r.add_argument("--select", nargs="*", default=None)
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--threads", type=int, default=0, help="threads for cpuN (default: all CPUs the job sees)")
    r.set_defaults(func=cmd_run)
    c = sub.add_parser("crosscheck", help="noa CPU vs noa CUDA (and alternative builds) vs the NumPy port")
    c.add_argument("--cases", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--oracle", required=True)
    c.add_argument("--oracle-alt", nargs="*", default=None, help="NAME=PATH of other oracle builds, run on the GPU")
    c.add_argument("--select", nargs="*", default=None)
    c.set_defaults(func=lambda a: __import__("noa_bench.crosscheck", fromlist=["cmd_crosscheck"]).cmd_crosscheck(a))
    d = sub.add_parser("decomp-report", help="tables for benchmarks/cpp/fft_decomp output")
    d.add_argument("jsonl")
    d.add_argument("--out", required=True)
    d.set_defaults(func=lambda a: (__import__("noa_bench.decomp_report", fromlist=["build"]).build(a.jsonl, a.out), 0)[1])
    tr = sub.add_parser("threads-report", help="tables for benchmarks/cpp/fft_threads output")
    tr.add_argument("jsonl")
    tr.add_argument("--out", required=True)
    tr.set_defaults(func=lambda a: (__import__("noa_bench.threads_report", fromlist=["build"]).build(a.jsonl, a.out), 0)[1])
    cr = sub.add_parser("compare-runs", help="before/after table for two runs of the same items")
    cr.add_argument("before")
    cr.add_argument("after")
    cr.add_argument("--out", required=True)
    cr.add_argument("--label-before", default="before")
    cr.add_argument("--label-after", default="after")
    cr.set_defaults(func=lambda a: (__import__("noa_bench.compare_runs", fromlist=["build"]).build(
        a.before, a.after, a.out, a.label_before, a.label_after), 0)[1])
    rep = sub.add_parser("report")
    rep.add_argument("results", nargs="+")
    rep.add_argument("--out", required=True)
    rep.set_defaults(func=lambda a: (__import__("noa_bench.report", fromlist=["build"]).build(a.results, a.out), 0)[1])
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
