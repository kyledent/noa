# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Accuracy cross-check: noa CPU against noa CUDA (and the NumPy port) on the same benchmark inputs.

    python -m noa_bench crosscheck --cases cases.yaml --out DIR --oracle PATH [--oracle-alt NAME=PATH ...]
        [--select SUBSTR ...]

Each selected item is run once (no timing) through the oracle on the CPU (1 thread) and on the GPU, through every
alternative oracle build given with --oracle-alt on the GPU (e.g. one compiled with nvcc --fmad=false), and through
the NumPy port. Every GPU output and the port's output are compared with noa's CPU output. For each comparison it
records the error measures of the benchmark plus where the mismatches sit: the frequency radius for spectra (the
benchmark's spectra are non-centred half spectra, layout "h") and the distance to the nearest edge for images.
Writes DIR/crosscheck.jsonl and DIR/crosscheck.md.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from . import cases as cases_mod

THRESHOLDS = (1e-6, 1e-4, 1e-2)   # mismatch counts above these fractions of the peak


def _logical_shape(item) -> list[int]:
    if item.op == "fft.resize":
        from .cpp_side import _resize_shape
        return _resize_shape(item)
    return list(item.shape)


def _locate(item, ref: np.ndarray, diff: np.ndarray, peak: float) -> dict:
    """Where the elements with diff > 1e-4 * peak are."""
    mask = diff > 1e-4 * peak
    n = int(mask.sum())
    out = {"n_located": n}
    if n == 0:
        return out
    shape = ref.shape
    rank = item.rank
    if np.iscomplexobj(ref):
        logical = _logical_shape(item)
        grids = []
        for ax in range(4 - rank, 4):
            if ax == 3:
                f = np.fft.rfftfreq(logical[3])
            else:
                f = np.fft.fftfreq(logical[ax])
            grids.append(f[:shape[ax]])
        mesh = np.meshgrid(*grids, indexing="ij")
        radius = np.sqrt(sum(m ** 2 for m in mesh))
        radius = np.broadcast_to(radius, shape)[mask]
        out |= {"freq_radius_min": float(radius.min()), "freq_radius_max": float(radius.max()),
                "freq_radius_median": float(np.median(radius))}
        last = np.broadcast_to(mesh[-1], shape)[mask]
        out["at_last_axis_nyquist"] = int(np.sum(np.isclose(np.abs(last), 0.5)))
    else:
        idx = np.nonzero(mask)
        edge = None
        for ax in range(4 - rank, 4):
            d = np.minimum(idx[ax], shape[ax] - 1 - idx[ax])
            edge = d if edge is None else np.minimum(edge, d)
        out |= {"edge_dist_min": int(edge.min()), "edge_dist_median": float(np.median(edge)),
                "edge_dist_max": int(edge.max())}
    worst = np.unravel_index(int(np.argmax(diff)), shape)
    out["worst_index"] = [int(i) for i in worst]
    return out


def _compare(item, ref: np.ndarray, other: np.ndarray) -> dict:
    ref = np.asarray(ref)
    other = np.asarray(other).reshape(ref.shape)
    wide = np.complex128 if np.iscomplexobj(ref) else np.float64
    a, b = ref.astype(wide), other.astype(wide)
    peak = float(np.abs(a).max()) or 1.0
    diff = np.abs(a - b)
    rec = {"max_abs_over_peak": float(diff.max() / peak),
           "rel_rms": float(np.sqrt(np.mean(diff ** 2)) / (np.sqrt(np.mean(np.abs(a) ** 2)) or 1.0)),
           "n_elements": int(diff.size), "n_exact": int(np.sum(diff == 0))}
    for t in THRESHOLDS:
        rec[f"n_above_{t:g}"] = int(np.sum(diff > t * peak))
    rec |= _locate(item, a, diff, peak)
    return rec


def cmd_crosscheck(args) -> int:
    from . import cpp_side, inputs, python_side

    out = Path(args.out)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    alts = dict(a.split("=", 1) for a in (args.oracle_alt or []))
    items = cases_mod.select(cases_mod.load(args.cases), args.select)
    log = (out / "crosscheck.jsonl").open("a")
    for item in items:
        once = dataclasses.replace(item, warmup=0, repeat=1)
        input_path = work / f"{item.key}.in.mrc"
        if not input_path.exists():
            inputs.write(input_path, inputs.make(item))
        try:
            _, py = python_side.run(once, "numpy", 1)
            outputs = {}
            _, p = cpp_side.run(once, Path(args.oracle), work / "default", "cpu", 1, input_path)
            outputs["noa_cpu"] = inputs.read(p, py.shape, py.dtype)
            _, p = cpp_side.run(once, Path(args.oracle), work / "default", "gpu", 1, input_path)
            outputs["noa_gpu"] = inputs.read(p, py.shape, py.dtype)
            for name, path in alts.items():
                _, p = cpp_side.run(once, Path(path), work / name, "gpu", 1, input_path)
                outputs[f"noa_gpu_{name}"] = inputs.read(p, py.shape, py.dtype)
            outputs["port_numpy"] = py
            ref = outputs.pop("noa_cpu")
            for name, arr in outputs.items():
                rec = {"key": item.key, "op": item.op, "rank": item.rank, "reference": "noa_cpu", "other": name}
                rec |= _compare(item, ref, arr)
                log.write(json.dumps(rec) + "\n")
                log.flush()
        except Exception as exc:  # noqa: BLE001 - recorded per item
            log.write(json.dumps({"key": item.key, "error": repr(exc)[:800]}) + "\n")
            log.flush()
        print(f"crosscheck {item.key} done", flush=True)
    log.close()
    _markdown(out)
    return 0


def _markdown(out: Path) -> None:
    rows = [json.loads(line) for line in (out / "crosscheck.jsonl").read_text().splitlines() if line.strip()]
    lines = ["# noa CPU against noa CUDA and the NumPy port", "",
             "Generated by `python -m noa_bench crosscheck`. Reference: noa on the CPU, one thread. Counts are elements",
             "whose |diff| exceeds the fraction of the reference's peak; location columns describe the elements above",
             "1e-4 of the peak (frequency radius in cycles/sample for spectra, distance to the nearest edge in pixels",
             "for images).", "",
             "| item | compared with | max/peak | rel RMS | exact | >1e-6 | >1e-4 | >1e-2 | where (>1e-4) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| `{r['key']}` | ERROR | {r['error'][:120]} | | | | | | |")
            continue
        if "freq_radius_min" in r:
            where = (f"radius {r['freq_radius_min']:.4f}–{r['freq_radius_max']:.4f} (median "
                     f"{r['freq_radius_median']:.4f}); {r['at_last_axis_nyquist']} at last-axis Nyquist")
        elif "edge_dist_min" in r:
            where = f"edge distance {r['edge_dist_min']}–{r['edge_dist_max']} px (median {r['edge_dist_median']:.0f})"
        else:
            where = "—"
        lines.append(f"| `{r['key']}` | {r['other']} | {r['max_abs_over_peak']:.1e} | {r['rel_rms']:.1e} | "
                     f"{r['n_exact']}/{r['n_elements']} | {r['n_above_1e-06']} | {r['n_above_0.0001']} | "
                     f"{r['n_above_0.01']} | {where} |")
    (out / "crosscheck.md").write_text("\n".join(lines) + "\n")
