# noa-python

A Python port of [noa](https://github.com/thomasfrosio/noa), Thomas Frosio's C++ compute library
for cryo-EM, on NumPy (CPU) and CuPy (GPU). The aim is the same operators with the same
semantics as the C++ library, checked against it.

**Status: early.** `noa_python.fft` and parts of `noa_python.signal` and `noa_python.xform` are
ported. The rest is listed under [Coverage](#coverage).

**Licence: GPL-3.0-only**, the licence of noa, of which this is a derivative work. See `NOTICE`
and `../LICENSE`. Code that links or imports noa-python is bound by the GPL.

## Install

```bash
pip install ./python            # NumPy + SciPy
pip install "./python[gpu]"     # adds CuPy (CUDA 12)
```

## Conventions

These follow noa. Where NumPy's habits differ, noa's win.

| Topic | Rule |
|---|---|
| Arrays | NumPy or CuPy in, the same kind out. The two are never mixed in one call, and nothing is copied between host and device behind your back. Results are new arrays. |
| Axes | C order, named as in noa: `(B.., D, H, W)`. The last axis is the width `W`; vectors such as shifts and frequencies are in `(z, y, x)` order, matching the axes. |
| Rank | The number of trailing axes an operation works on: 1 (`W`), 2 (`HW`) or 3 (`DHW`). Leading axes are batch axes. Pass `rank=` or use the `_1d/_2d/_3d` names. It is deduced only for 1-D arrays and, by the `BDHW` rule, for arrays with four or more axes. |
| Logical shape | Functions that read a half transform take the shape of the real-space array (`shape=`), batch axes included, because the half shape does not determine the width. |
| Precision | float32 and complex64 are the default and are preserved; float64 and complex128 are too. Nothing is computed in double precision on behalf of single-precision input unless a function says so. |
| Centre | The centre of an axis of size `n` is index `n // 2`, for odd and even `n`. |
| Transforms | Matrices and vectors are in `(z, y, x)` order. `transform_2d/3d` take the **inverse** matrix, which maps output coordinates to input coordinates. The dtype of the matrix sets the precision of the coordinates: cast it to float32 to get noa's usual single-precision coordinates. Cubic B-spline interpolation expects data that went through `cubic_bspline_prefilter`. |
| FFT layouts | A spectrum is `h` (half), `hc` (half, centred), `f` (full) or `fc` (full, centred). Every function that reads or writes a spectrum takes the layout by name, e.g. `"h2hc"`. See `noa_python/fft/layout.py` and `../docs/040_fft_layouts.md`. |
| FFT scaling | The default is `Norm.FORWARD`: the forward transform is divided by the number of elements, so the zero-frequency term is the mean. NumPy's default is the opposite. |
| Frequencies | Normalised frequencies are in cycles per pixel: Nyquist is 0.5. |

## Differences from the C++ library

| # | Where | Difference | Why |
|---|---|---|---|
| D1 | `fft.next_fast_size` | Beyond the end of the size table (16,800), an odd size is rounded up to the next even one, for both tables. | noa's CUDA build does this; its CPU build returns an odd size there, against its own comment. |
| D2 | `fft.next_fast_size` | The table is chosen with `library=` (default `"cufft"`). | noa chooses at build time: the cuFFT table if built with CUDA, the FFTW table otherwise. |
| D3 | `fft.resize(..., correct_nyquist=True)` with the `fc` layout and a width cropped to an even size | Raises `NotImplementedError`. | noa corrects the column at index `W // 2`, which in this layout is the zero frequency, not Nyquist. |
| D4 | Every function that writes a spectrum (`fft.remap`, `fft.resize`, `signal.*`) | No output argument: the result is a new array with the dtype of the input, and there is no "complex in, real out writes the power spectrum" form. Functions that can generate (a CTF, a filter, phase factors) take `None` as the input, with `dtype=` and `xp=` choosing the precision and backend. | Take `abs(x) ** 2` yourself. |
| D5 | In-place operation, FFT plan caching, streams, devices | Not ported. | NumPy and CuPy own these. |
| D6 | `signal.CTFIsotropic`, `CTFAnisotropic` | The precision is a `dtype=` argument (default float64) and `as<U>()` is `astype()`. Getters are properties; setters exist as property assignment and as noa's chainable `set_*()`. The converting constructors are the classmethods `from_anisotropic_ctf` and `from_isotropic_ctf`. One CTF per batch is a (nested) sequence of CTF objects. | Python has no templates or overloads; CuPy has no object arrays. |
| D7 | `signal.CTF*.set_cs` | Raises `NotImplementedError`. | noa's does not compile, and would leave the cached Cs term stale. |
| D8 | `signal.ctf_*`, `signal.filter_spectrum`, bandpass | The frequency range is a `(start, stop, endpoint)` tuple or `signal.Linspace`. | noa's `Linspace` type is not ported. |
| D9 | `signal.filter_spectrum` | The filter is called once, with one broadcastable frequency array per axis in `(z, y, x)` order, and optionally the batch indices; not once per element. | Array expressions. |
| D10 | `signal.phase_shift` | The frequency arithmetic is done in the dtype of `shifts`; Python numbers count as double. | noa takes it from the value type of the shift vector. |
| D11 | `signal.window_*` | The single-sample overloads are named `window_*_sample`. A window of 0 elements is an empty array, and its half-window is refused. | No overloads; noa returns one uninitialised element for that half-window. |
| D12 | `signal.standardize_ifft`, half layouts | Works for widths 1 to 4 with rank 1. | noa appears to reject or mishandle them. |
| D13 | `xform.transform_2d/3d`, `xform.cubic_bspline_prefilter` | No output argument; `output_shape=` gives the output window (default: the input's). Batch axes of the input and of the matrices broadcast. A single matrix may be a NumPy array with a CuPy input: it is a parameter, like noa's `Mat` passed by value. | Functions return new arrays. |
| D14 | `xform.interpolate` | One function over arrays of coordinates `(.., N)` in `(z, y, x)` order, in place of noa's per-element `Interpolator`. | Array expressions. |
| D15 | `xform.Interp.*_FAST` | Same as the plain methods. GPU texture hardware (8-bit weights) is not used or emulated. | It is what noa does for arrays; noa uses textures only for `Texture` inputs. Against noa-CUDA with textures expect differences of 0.01 to 0.03 on data of order 1. |
| D16 | `xform.interpolation_weights(NEAREST)`; `Border.REFLECT` on an axis of size 1 | Raise `NotImplementedError`. | In noa the first writes out of bounds and the second divides by zero. |
| D17 | `xform.rotate` | One function for noa's two overloads: `rotate(angle)` in 2-D and `rotate(axis, angle)` in 3-D. | No overloads. |

`fft.resize(..., correct_nyquist=True)` reproduces one noa behaviour that looks unintended: in
the half layouts, when the width is even and *not* cropped while another axis is cropped to an
even size, the elements at (that axis' Nyquist, width Nyquist) are left uncorrected.

## Tests

```bash
cd python && python -m pytest          # NumPy; CuPy too when a device is usable
NOA_PYTHON_REQUIRE_GPU=1 python -m pytest   # fail, not skip, without a device
```

Every test that takes the `xp` fixture runs once per backend. Three kinds of reference are used:

1. **Definitions.** Loop-based references written in the test from the definition of the
   operation, sharing no code with the library (the remap and resize tests).
2. **Double-precision NumPy/SciPy**, with a stated tolerance.
3. **The C++ library**, through the oracle in `oracle/` (see its README). These tests carry the
   `oracle` marker and are skipped unless `NOA_ORACLE` points at the built binary.
4. **The reference files of noa's own test-suite** ([noa-data](https://github.com/thomasfrosio/noa-data)).
   Several of them are output of the C++ library that noa froze as regression references (resize,
   CTFs, bandpass filters); others were made with NumPy. These tests carry the `assets` marker
   and are skipped unless `NOA_DATA_PATH` points at a generated noa-data checkout. noa-data has
   no licence, so none of it is in this repository.

## Coverage

| noa module | State |
|---|---|
| `fft`: layouts, index/frequency helpers, `remap`, `resize`, `r2c`/`c2r`/`c2c`, `next_fast_size` | ported; references 1, 2 and 4 |
| `signal`: `CTFIsotropic`, `CTFAnisotropic`, `ctf_isotropic`, `ctf_anisotropic`, `relativistic_electron_wavelength`; `phase_shift`; `lowpass`, `highpass`, `bandpass`; `filter_spectrum`; `standardize_ifft`; `window_gaussian`, `window_blackman`, `window_sinc` | ported; references 1, 2 and 4 |
| `signal`: convolution, cross-correlation and peaks, FSC, median filter, least squares | not yet |
| `xform`: matrices (`scale`, `rotate`, `rotate_x/y/z`, `translate`, `affine`, `linear`), `Interp`, `Border`, real-space interpolation (nearest, linear, cubic, cubic B-spline, Lanczos 4/6/8), `cubic_bspline_prefilter`, `transform_2d/3d` | ported; references 1, 2 and 4 (2-D) |
| `xform`: Euler angles, quaternions, spectrum interpolation and `transform_spectrum`, polar transforms, rotational averages, symmetry, shapes, Fourier insertion/extraction, projection, textures | not yet |
| `io` | not yet (planned: `mrcfile`, `tifffile`) |

## Porting rules

- One file per noa header where practical, with the header named at the top of the file.
- Write array expressions first. A `cupy.ElementwiseKernel` or `RawKernel` is added only where a
  measured profile asks for it.
- Use `backend.array_namespace(x)` to pick the module; never `cupy.asnumpy` or `numpy.asarray`
  on an input inside the library.
- Scalars that multiply float32 arrays are made float32 explicitly. NumPy 1.x and 2.x promote
  Python and NumPy scalars differently.
- A deliberate difference from noa gets a row in the table above. An apparent defect in noa is
  reported upstream of this port, not silently fixed here.
