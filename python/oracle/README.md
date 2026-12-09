# noa_oracle

A small C++ program that calls **one noa function** on arrays read from MRC files and writes the
result to MRC files. The Python tests marked `oracle` drive it, so a ported function is compared
with the C++ library itself and not with a second derivation of what it should do.

**Status: written, not yet built.** No machine available to this work has yet compiled it; the
first build will need fixing. Until then the `oracle` tests are skipped.

## Build

noa needs CMake >= 3.30 and gcc >= 13 or clang >= 19, and fetches its dependencies at configure
time (see `../../docs/001_build.md`).

```bash
cmake -S python/oracle -B build-oracle -G Ninja -DCMAKE_BUILD_TYPE=Release -DNOA_ENABLE_CUDA=OFF
cmake --build build-oracle --target noa_oracle
export NOA_ORACLE=$PWD/build-oracle/noa_oracle
cd python && python -m pytest -m oracle
```

With `-DNOA_ENABLE_CUDA=ON` the same binary also accepts `"device": "gpu"`; set
`NOA_ORACLE_DEVICE=gpu` to make the tests ask for it.

## Use

```bash
noa_oracle spec.json
```

`spec.json` holds `op`, `device` (`"cpu"` by default), `threads` (1 by default), `inputs` and
`outputs` (lists of MRC paths) and the arguments of the operation. Arrays are 4-D `BDHW`, float32
(MRC mode 2) or complex64 (mode 4); `dtype` is `"f32"` (default) or `"c32"`. Every shape is a
list of four integers. An MRC header cannot always carry a 4-D shape, so the spec states the
shapes and the files are read as flat data.

| `op` | Arguments | noa call |
|---|---|---|
| `fft.remap` | `layout`, `shape` (logical), `rank`, `dtype` | `noa::fft::remap` |
| `fft.resize` | `layout` (`h`, `hc`, `f`, `fc`), `input_shape`, `output_shape`, `rank`, `correct_nyquist`, `dtype` | `noa::fft::resize` |
| `fft.r2c` | `shape`, `rank`, `norm` | `noa::fft::r2c` |
| `fft.c2r` | `shape` (logical), `rank`, `norm` | `noa::fft::c2r` |
| `fft.c2c` | `shape`, `rank`, `norm`, `sign` (-1 forward, 1 backward) | `noa::fft::c2c` |
| `fft.next_fast_size` | `sizes` | `noa::fft::next_fast_size`, one result per line on stdout |

### Timing mode

With `"repeat": N` (N > 0) in the spec, the operation is called once as usual and its output is
written; it is then called `"warmup"` more times (default 0), untimed, and `N` more times, timed.
Each timed region is the noa call followed by a synchronisation of the result's stream, so GPU
work is finished inside it; reading and writing files, and the fresh copy of the input that
`fft.c2r` needs for every call, are outside it. The times go to `<first output>.timing.json`:

```json
{"op": "fft.r2c", "device": "cpu", "threads": 1, "warmup": 3, "repeat": 20,
 "first_call_s": 0.0123, "times_s": [0.0011, 0.0011]}
```

`first_call_s` is the call whose output was written: it includes whatever the library sets up on
first use (FFT plans, GPU kernels). `fft.next_fast_size` has no output and is not timed. Without
`repeat` nothing changes.

Adding an operation: one function in `noa_oracle.cpp` that ends in `execute_on` (or `execute`), one line in `run()`, one row here, and a
test in `../tests/` that uses `oracle.run_oracle`.
