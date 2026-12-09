# benchmarks — noa vs noa-python

Times the same operations in C++ noa (CPU with OpenMP, CUDA) and in noa-python (NumPy, CuPy), on the same
inputs, with an accuracy check beside every timing.

```bash
# C++ side only when noa_oracle is built (python/oracle)
PYTHONPATH=../python:. python -m noa_bench run --cases cases.yaml --out OUT --configs cpu1,cpuN,gpu \
    --rounds 3 [--oracle path/to/noa_oracle] [--select SUBSTR ...]
python -m noa_bench report OUT [OUT ...] --out REPORT_DIR        # tables.md + fig_*.png
```

- `cases.yaml` — the registry (op, arguments, 2-D/3-D size sweeps). `cases.json` is a generated copy for sandboxes
  without PyYAML (`python -c "import json,yaml; json.dump(yaml.safe_load(open('cases.yaml')), open('cases.json','w'), indent=1)"`).
- `noa_bench/inputs.py` — seeded inputs (real noise, its r2c, its centred full spectrum), written as MRC for the oracle.
- `noa_bench/python_side.py` — the noa_python call per op and the timing loop.
- `noa_bench/cpp_side.py` — the oracle spec per op (`SUPPORTED` lists what the oracle implements) and its sidecar.
- `noa_bench/report.py` — tables and figures.

**Timing protocol (both sides):** first call timed separately (`first_call_s`, includes plan creation); `warmup`
untimed calls; `repeat` timed calls, each ending in a device synchronise; no I/O in a timed region. Configurations
run interleaved per item; the matrix repeats `--rounds` times. CV > 10 % is flagged.

**Configurations:** `cpu1` (one thread everywhere), `cpuN` (C++ OpenMP threads = all CPUs; Python with
`scipy.fft.set_workers(N)` set **by the runner** — the package itself is single-threaded), `gpu` (CUDA vs CuPy).

**Measure on a quiet machine:** record host load and GPU use beside each timing run (env.json keeps the start
values), and repeat timings that overlapped other work. Check which GPU a run got and what else is on it.
