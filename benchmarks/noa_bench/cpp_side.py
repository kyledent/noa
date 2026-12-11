# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Drive noa_oracle (python/oracle) in its timing mode for one benchmark item.

The oracle reads a JSON spec and MRC inputs, calls one noa function, writes the outputs, then (with
"repeat" > 0) times warmup + repeat further calls and writes "<first output>.timing.json".
Spec keys per op follow python/oracle/README.md; ops the oracle does not support yet raise NotImplementedError,
and the runner records the item as skipped.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .cases import Item

# Ops the oracle implements (noa-python, 2026-12-09: fft at aa676d33, signal/xform at 7d2dfa14).
SUPPORTED = {"fft.r2c", "fft.c2r", "fft.remap", "fft.resize", "signal.lowpass", "signal.bandpass",
             "signal.phase_shift", "signal.standardize_ifft", "xform.cubic_bspline_prefilter", "xform.transform",
             "xform.transform_spectrum", "xform.cartesian2polar"}


def _resize_shape(item: Item) -> list[int]:
    out = list(item.shape)
    for i in range(4 - item.rank, 4):
        out[i] = max(2, int(round(item.shape[i] * item.args["scale"] / 2)) * 2)
    return out


# Operations that have no form writing into a preallocated output; the oracle refuses "preallocate" for them.
NO_PREALLOCATED_FORM = {"signal.cross_correlation_peak", "xform.rotational_average", "fft.next_fast_size"}


def output_mode(op: str) -> str:
    mode = os.environ.get("NOA_BENCH_OUTPUT", "allocate")
    return "allocate" if op in NO_PREALLOCATED_FORM else mode


def spec_for(item: Item, device: str, threads: int, input_path: Path, output_path: Path) -> dict:
    if item.op not in SUPPORTED:
        raise NotImplementedError(item.op)
    spec = {"op": item.op, "device": device, "threads": threads,
            "inputs": [str(input_path)], "outputs": [str(output_path)],
            "warmup": item.warmup, "repeat": item.repeat, "rank": item.rank,
            # Where the oracle allocates its arrays: "managed" (its default) or "device". Set per run.
            "allocator": os.environ.get("NOA_BENCH_ALLOCATOR", "managed"),
            # Whether the oracle writes into an array made before the timed calls ("preallocate") or lets the
            # operation allocate its result ("allocate", the default). Set per run with NOA_BENCH_OUTPUT.
            "output": output_mode(item.op)}
    a = item.args
    if item.op == "fft.r2c":
        spec |= {"shape": list(item.shape)}
    elif item.op == "fft.c2r":
        spec |= {"shape": list(item.shape)}
    elif item.op == "fft.remap":
        spec |= {"layout": a["layout"], "shape": list(item.shape), "dtype": "c32"}
    elif item.op == "fft.resize":
        spec |= {"layout": a["layout"], "input_shape": list(item.shape), "output_shape": _resize_shape(item),
                 "correct_nyquist": bool(a.get("correct_nyquist", False)), "dtype": "c32"}
    # Spectrum ops: the oracle fixes the layout to "h" (cases use h2h) and applies to the complex64 input.
    elif item.op == "signal.lowpass":
        cutoff, width = a["pass"]
        spec |= {"shape": list(item.shape), "cutoff": [cutoff], "width": [width], "dtype": "c32"}
    elif item.op == "signal.bandpass":
        hp_cutoff, hp_width, lp_cutoff, lp_width = a["pass"]
        spec |= {"shape": list(item.shape), "cutoff": [hp_cutoff, lp_cutoff], "width": [hp_width, lp_width],
                 "dtype": "c32"}
    elif item.op == "signal.phase_shift":
        spec |= {"shape": list(item.shape), "shift": list(a["shifts"][-item.rank:]), "fftfreq_cutoff": 1.0,
                 "dtype": "c32"}
    elif item.op == "signal.standardize_ifft":
        spec |= {"shape": list(item.shape), "norm": "forward", "dtype": "c32"}
    elif item.op == "xform.cubic_bspline_prefilter":
        spec |= {"shape": list(item.shape)}
    elif item.op == "xform.transform":
        from .python_side import _matrices
        m = np.asarray(_matrices(item, np))   # the same inverse matrix the Python side uses
        rows = 2 if item.rank == 2 else 3
        spec |= {"shape": list(item.shape), "matrix": [float(v) for v in m[:rows].ravel()],
                 "interp": a["interp"], "border": "zero", "cvalue": 0.0}
    elif item.op == "xform.transform_spectrum":
        from .python_side import spectrum_inverse_rotation
        spec |= {"shape": list(item.shape), "matrix": [float(v) for v in spectrum_inverse_rotation(item).ravel()],
                 "interp": a["interp"], "fftfreq_cutoff": a["fftfreq_cutoff"], "dtype": "c32"}
    elif item.op == "xform.cartesian2polar":
        from .python_side import polar_centre, polar_shape
        spec |= {"shape": list(item.shape), "polar_shape": polar_shape(item), "center": polar_centre(item),
                 "interp": a["interp"]}
    return spec


def run(item: Item, oracle: Path, workdir: Path, device: str, threads: int, input_path: Path):
    """Run the oracle for this item. Returns (result dict, path of the output MRC).

    A transform case with "prefilter" runs two oracle calls, the prefilter and then the transform of its output,
    as noa's own tests do; their per-repeat times are summed so the C++ side times the same work as the Python one.
    """
    if item.op == "xform.transform" and item.args.get("prefilter"):
        pre_item = dataclasses.replace(item, op="xform.cubic_bspline_prefilter")
        pre, pre_path = _run_one(pre_item, oracle, workdir, device, threads, input_path, suffix=".prefilter")
        res, path = _run_one(item, oracle, workdir, device, threads, pre_path)
        res["times_s"] = [a + b for a, b in zip(pre["times_s"], res["times_s"], strict=True)]
        res["first_call_s"] += pre["first_call_s"]
        res["note"] = "prefilter + transform, two oracle calls, times summed per repeat"
        return res, path
    return _run_one(item, oracle, workdir, device, threads, input_path)


def _run_one(item: Item, oracle: Path, workdir: Path, device: str, threads: int, input_path: Path, suffix=""):
    workdir.mkdir(parents=True, exist_ok=True)
    tag = f"{item.key}.cpp.{device}.t{threads}{suffix}"
    output_path = workdir / f"{tag}.mrc"
    spec_path = workdir / f"{tag}.json"
    spec_path.write_text(json.dumps(spec_for(item, device, threads, input_path, output_path), indent=1))
    proc = subprocess.run([str(oracle), str(spec_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"noa_oracle failed ({proc.returncode}): {proc.stderr[-2000:]}")
    timing = json.loads(Path(f"{output_path}.timing.json").read_text())
    result = {
        "key": item.key, "case": item.case_id, "op": item.op, "rank": item.rank, "shape": list(item.shape),
        "n_elements": item.n_elements, "side": "cpp", "backend": device, "threads": threads,
        "allocator": os.environ.get("NOA_BENCH_ALLOCATOR", "managed"), "output": output_mode(item.op),
        "warmup": timing["warmup"], "repeat": timing["repeat"],
        "first_call_s": timing["first_call_s"], "times_s": timing["times_s"],
    }
    return result, output_path
