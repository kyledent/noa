# noa_oracle

A small C++ program that calls **one noa function** on arrays read from MRC files and writes the
result to MRC files. The Python tests marked `oracle` drive it, so a ported function is compared
with the C++ library itself and not with a second derivation of what it should do.

**Status: in use.** It builds with gcc 14, for the CPU alone and with CUDA 12.8, and the `oracle` tests
pass against both builds. They are skipped when `NOA_ORACLE` does not name a built binary.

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

`spec.json` holds `op`, `device` (`"cpu"` by default), `allocator` (`"managed"` by default: unified
memory; `"device"`: the default allocator of the device, i.e. device memory on a GPU; the tests
ask for it with `NOA_ORACLE_ALLOCATOR=device`), `output` (`"allocate"` by default: every call
allocates its output; `"preallocate"`: the output is allocated once and every call writes into it
through the function's out-parameter form, refused for the operations that have none; the tests
ask for it with `NOA_ORACLE_OUTPUT=preallocate`), `cache_threshold` (bytes that the memory pool of
a GPU keeps at a synchronisation; the library's default is 0, so that a temporary buffer is
allocated anew in every timed call), `threads` (1 by default), `inputs` and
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

The spectrum operations below are fixed to the `h` layout (the half transform, as `fft.r2c`
writes it), because the layout is a template argument in noa; the other layouts are remaps of it.
With an input they apply the CTF or filter to it (complex64); with `"inputs": []` they write the
CTF or filter itself (float32).

| `op` | Arguments | noa call |
|---|---|---|
| `signal.ctf_isotropic` | `shape`, `rank`, `pixel_size` (A), `defocus` (um), `voltage` (kV), `amplitude`, `cs` (mm), `phase_shift` (rad), `bfactor` (A^2), `scale` | `noa::signal::ctf_isotropic` with a double-precision CTF |
| `signal.ctf_anisotropic` | as above with `pixel_size` `[h, w]` and `defocus` `[value, astigmatism, angle (rad)]`; rank 2 | `noa::signal::ctf_anisotropic` |
| `signal.lowpass`, `signal.highpass` | `shape`, `cutoff` `[c]`, `width` `[w]` | `noa::signal::lowpass_3d`, `highpass_3d` |
| `signal.bandpass` | `shape`, `cutoff` `[highpass, lowpass]`, `width` `[highpass, lowpass]` | `noa::signal::bandpass_3d` |
| `signal.phase_shift` | `shape`, `shift` (`[y, x]` or `[z, y, x]`, read as float32), `fftfreq_cutoff` | `noa::signal::phase_shift_2d`, `phase_shift_3d` |
| `signal.standardize_ifft` | `shape`, `rank`, `norm` | `noa::signal::standardize_ifft` |
| `xform.cubic_bspline_prefilter` | `shape`, `rank` | `noa::xform::cubic_bspline_prefilter` |
| `xform.transform` | `shape`, `matrix` (inverse, truncated, row by row in `(z, y, x)` order: 6 values for 2-D, 12 for 3-D), `interp` (`nearest`, `linear`, `cubic`, `cubic_bspline`, `lanczos4/6/8`, and `nearest_fast`, `linear_fast`, `cubic_bspline_fast`), optional `texture` (true: the input is wrapped in a `noa::xform::Texture`, not prefiltered, made once before the first call), `border` (`zero`, `value`, `clamp`, `periodic`, `mirror`, `reflect`), `cvalue` | `noa::xform::transform_2d`, `transform_3d`; no prefilter is applied |
| `signal.convolve` | `shape`, `filter_shape`, `rank`, `border` (`zero`, `reflect`); two inputs | `noa::signal::convolve` |
| `signal.cross_correlation_map` | `shape`, `rank`, `mode` (`conventional`, `phase`, `double_phase`, `mutual`), `norm`; two `h` spectra | `noa::signal::cross_correlation_map<"h2fc">` |
| `signal.cross_correlation_peak` | `shape`, `rank` (2, 3), `registration_radius`, `maximum_lag` (per axis) | `noa::signal::cross_correlation_peak_2d/3d<"fc2fc">`; writes `rank` coordinates then the value |
| `xform.cartesian2polar`, `xform.polar2cartesian` | `shape`, `polar_shape`, `center`, `interp`, optional `rho_range`, `phi_range` (`[start, stop, endpoint]`) | `noa::xform::cartesian2polar`, `polar2cartesian` |
| `xform.transform_spectrum` | `shape`, `matrix` (inverse rotation: 4 or 9 values), optional `shift`, `interp`, `fftfreq_cutoff` | `noa::xform::transform_spectrum_2d/3d<"hc2h">` |
| `xform.insert_and_extract_central_slices_3d` | `shape` (B, 1, H, W) and `output_shape` (Bo, 1, Ho, Wo) of the slices, `dtype`, `input_rotation` (one inverse rotation, or B, 9 values each in `(z, y, x)` order), `output_rotations` (Bo forward rotations, 9 values each), `windowed_sinc`, `fftfreq_cutoff` | `noa::xform::insert_and_extract_central_slices_3d<"hc2hc">`, without weights or scaling; input and output are centred half transforms |
| `xform.insert_central_slices_3d` | `shape` (N, 1, H, W) of the slices, `output_shape` (1, D, H, W) of the volume, `rotations` (N inverse rotations, 9 values each), `windowed_sinc`, `fftfreq_cutoff` | `noa::xform::insert_central_slices_3d<"hc2hc">` in a volume set to zero first; complex64 centred half transforms, without weights or scaling |
| `xform.rasterize_central_slices_3d` | the same with N forward rotations, without `windowed_sinc` | `noa::xform::rasterize_central_slices_3d<"hc2hc">` in a volume set to zero first |
| `xform.extract_central_slices_3d` | `shape` (1, D, H, W) of the volume, `output_shape` (N, 1, H, W) of the slices, `rotations` (N forward rotations), `fftfreq_cutoff` | `noa::xform::extract_central_slices_3d<"hc2hc">` |
| `xform.backward_project_3d` | `shape` (N, 1, H, W) of the images, `output_shape` (1, D, H, W) of the volume, `matrices` (N 4x4 matrices, volume to image, 16 values each), `interp` | `noa::xform::backward_project_3d` |
| `xform.forward_project_3d` | `shape` (1, D, H, W) of the volume, `output_shape` (N, 1, H, W) of the images, `matrices` (N 4x4 matrices, image to volume), `window`, `interp` | `noa::xform::forward_project_3d` |
| `signal.median_filter` | `shape`, `rank`, `window_size`, `border` (`reflect`, `zero`) | `noa::signal::median_filter_1d/2d/3d` |
| `runtime.median` | `shape` | `noa::median` of a float32 array; the value is printed, with no output file |
| `runtime.normalize` | `shape`, `mode` (`min_max`, `mean_std`, `l2`, `mean_l2`), optional `ddof`, optional `axes` (four 0/1 flags, 1 = reduced) | `noa::normalize`, whole array or with `ReduceAxes<4>` |
| `runtime.extract_subregions` | `shape`, `subregion_shape` (four sizes), `origins` (four integers per subregion), `border`, `cvalue` | `noa::extract_subregions`; the output stacks the subregions along the first axis |
| `runtime.variance` | `shape`, optional `quantity` (`variance`, `stddev`), optional `ddof`, optional `axes` (four 0/1 flags, 1 = reduced) | `noa::variance` or `noa::stddev`; without `axes` the double-precision value is printed, with no output file; with `axes` the output has size 1 on the reduced axes |
| `runtime.resize` | `shape`, `border`, `cvalue`, and either `border_left` and `border_right` (four integers each) or `output_shape` | `noa::resize` in real space, with explicit borders or centred |
| `xform.spectrum2polar` | `shape`, `polar_shape`, `interp`, optional `rho_range`, `phi_range` | `noa::xform::spectrum2polar<"h2fc">` |
| `xform.rotational_average` | `shape`, `rank`, `n_shells`, `average`, optional `input_fftfreq`, `output_fftfreq`, `quantity` (`average`, `weights`) | `noa::xform::rotational_average<"h2h">`; the weights buffer is zeroed first (the library also zeroes it since its rotational-average fix) |

For these operations the timed region includes allocating the output array.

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
