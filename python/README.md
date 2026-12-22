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
pip install "./python[io]"      # adds mrcfile and tifffile for noa_python.io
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
| Threads and devices | On the CPU, interpolation, transforms and the B-spline prefilter work in blocks on several threads: `backend.set_threads(n)` or `NOA_PYTHON_THREADS` (default: the CPUs available, at most 8). The result does not depend on the count; memory grows with it. On a GPU the interpolator, the B-spline prefilter and the real-space projections are single kernels that give the NumPy result exactly, except Lanczos interpolation, which agrees to rounding. The extraction of central slices is a single kernel that gives the NumPy result exactly, except with Lanczos interpolation. The insertion of central slices, insert-and-extract, the rasterisation and the rotational averages are single kernels too; they agree with NumPy to rounding (the windowed sinc is evaluated on the device, and the rasterisation and the averages add in no defined order). `benchmarks/profile_operators.py` times every operator on one backend. `noa_python.cuda` gives the device functions of these kernels (the interpolators in real space and of spectra, the windowed sinc, the frequency helpers) and the compile options to packages that write their own kernels. |

## Differences from the C++ library

The port follows the C++ in this repository: upstream noa at the commit named in `NOTICE`, plus
the fixes carried on this fork. Rows that were dropped keep their number retired.

| # | Where | Difference | Why |
|---|---|---|---|
| D2 | `fft.next_fast_size` | The table is chosen with `library=` (default `"cufft"`). | noa chooses at build time: the cuFFT table if built with CUDA, the FFTW table otherwise. |
| D4 | Every function that writes a spectrum (`fft.remap`, `fft.resize`, `signal.*`) | No output argument: the result is a new array with the dtype of the input, and there is no "complex in, real out writes the power spectrum" form. Functions that can generate (a CTF, a filter, phase factors) take `None` as the input, with `dtype=` and `xp=` choosing the precision and backend. | Take `abs(x) ** 2` yourself. |
| D5 | In-place operation, FFT plan caching, streams, devices | Not ported. | NumPy and CuPy own these. |
| D6 | `signal.CTFIsotropic`, `CTFAnisotropic` | The precision is a `dtype=` argument (default float64) and `as<U>()` is `astype()`. Getters are properties; setters exist as property assignment and as noa's chainable `set_*()`. The converting constructors are the classmethods `from_anisotropic_ctf` and `from_isotropic_ctf`. One CTF per batch is a (nested) sequence of CTF objects. | Python has no templates or overloads; CuPy has no object arrays. |
| D8 | `signal.ctf_*`, `signal.filter_spectrum`, bandpass | The frequency range is a `(start, stop, endpoint)` tuple or `signal.Linspace`. | noa's `Linspace` type is not ported. |
| D9 | `signal.filter_spectrum` | The filter is called once, with one broadcastable frequency array per axis in `(z, y, x)` order, and optionally the batch indices; not once per element. | Array expressions. |
| D10 | `signal.phase_shift` | The frequency arithmetic is done in the dtype of `shifts`; Python numbers count as double. | noa takes it from the value type of the shift vector. |
| D11 | `signal.window_*` | The single-sample overloads are named `window_*_sample`. A window of 0 elements is an empty array, and its half-window is refused. | No overloads; noa returns one uninitialised element for that half-window. |
| D12 | `signal.standardize_ifft`, half layouts | Works for widths 1 to 4 with rank 1. | noa appears to reject or mishandle them. |
| D18 | `signal.convolve*` | Borders other than ZERO and REFLECT raise `NotImplementedError` (noa raises its own exception). A separable convolution with no filter to apply, and a rank-1 convolution with batched one-element filters, raise `NotImplementedError`. Batched separable filters `(B.., K)` work. | In noa the two latter cases leave the output unwritten, and batched separable filters cannot be called. |
| D19 | `signal.cross_correlation_peak(s)` | Always return `(coordinates, values)`, the coordinates as float64 `(B.., R)` in `(z, y, x)` order, centred convention. | No output arguments. |
| D20 | `xform.rotational_average`, `equiphase_average`, `equiphase_rescale_and_average_1d` | Return `(output, weights)`; `n_shells=`, `dtype=` and `reduce_batch_axes=` stand for what noa reads from its output array. The shell sums are accumulated in double precision and cast once. A frequency that is not finite contributes nothing. | No output arguments. noa adds in the output precision in thread order, which is not reproducible; it converts a non-finite coordinate to an integer. |
| D21 | `xform.interpolate_spectrum`, `transform_spectrum_2d/3d`, `spectrum2polar` | Arrays of frequencies in place of the per-element interpolator; `shape=`/`polar_shape=` in place of an output array. Every sample of the interpolation window is checked against the spectrum's bounds. | Array expressions; noa's default bound check can accept a window that leaves the spectrum next to Nyquist. |
| D22 | `xform.cartesian2polar`, `polar2cartesian` | `polar_shape=`/`cartesian_shape=` give the output; ranges are `(start, stop, endpoint)` tuples (a 2-tuple is refused). The coordinate overloads of the same names are `xform.polar.*_coordinates`. | No output arguments or overloads. |
| D23 | `xform.quaternion` | Functions over `(.., 4)` arrays in `(z, y, x, w)` order, not a class. | Array expressions. |
| D24 | `signal.median_filter*` | No window limit on the GPU (noa-CUDA is compiled for windows up to 21, 11 and 5 at rank 1, 2 and 3); NaN ordering is the backend's `partition`. | One gather-and-partition implementation for both backends; the same element is selected. |
| D25 | `xform.Symmetry`, `symmetrize*` | Rank and dtype are constructor arguments; `cx_symmetry_matrices(order, rank)` returns the matrices; `output_shape=` replaces the output argument. Only cyclic groups exist, as in noa. An output larger than the input without pre/post matrices raises (noa reads out of bounds). | Functions return new arrays. |
| D26 | `xform.fourier_interpolation_correction*` | `center=`, `shape=` and `output_shape=` in place of the options struct and an output array. | Functions return new arrays. |
| D27 | `xform.*_central_slices_3d` | No output arguments: `volume_shape=`/`slice_shape=` give the output; arrays noa adds to are passed as `volume=`/`volume_weight=` (or `output_slice=`/`output_weight=` with `add_to_output=True`) and are not modified; weights come back with `return_weight=True`. Arrays, textures (see D15) and matrices only (no single values or quaternions). Batch axes of size 1 broadcast; other mismatches are refused. | Functions return new arrays; noa does not check batch sizes. |
| D28 | `xform.rasterize_central_slices_3d` | `(N, H, W)` slices and one volume only. | Not needed so far. |
| D29 | `xform.*_central_slices_3d` | An Ewald radius with exactly one zero component raises. | noa turns the zero into an infinite curvature. |
| D30 | `signal.fsc_isotropic`, `signal.fsc_anisotropic` | Not a reproduction of `FSC.hpp`. Computes the FSC over the full spectrum from half spectra: shells from the logical shape (`min(spatial) // 2 + 1`), ranks 1 to 3, stored elements weighted by their Friedel multiplicity, cones keep the elements inside them and compare normalised directions with signed frequency vectors (zero frequency in every cone), relative denominator guard (zero-power shell = 0, scale-invariant), float64 sums and frequencies. | `FSC.hpp` is excluded from noa's build, does not compile and has no test; as written it writes out of bounds, collapses images into shell 0, inverts the cone test, builds directions from array indices, has an absolute 1e-6 floor and no Friedel weighting. |
| D31 | `io` | The formats are read and written by `mrcfile` and `tifffile`; the MRC header bytes are noa's. An MRC file must carry the `MAP` identifier. `u4`, `ci16` and `c16` data raise; slice-wise access, `BinaryFile` and `TextFile` are not ported. "Not set" statistics are `None`. | noa checks only the machine stamp and file size; it uses sentinel values. |
| D32 | `io`, TIFF | A resolution with unit "none" is spacing 0; complex data is written with the bit depth noa's reader expects. | noa reads the resolution before testing the unit, and writes complex TIFFs its own reader mistypes. |
| D33 | `xform.backward_project_3d`, `forward_project_3d`, `backward_and_forward_project_3d` | No output argument: `volume_shape=`/`image_shape=` give the output; with `add_to_output=True` the array to add to is `output_volume=`/`output_images=` and is not modified. Arrays and matrices only. A projection axis of zero raises; an array of backward matrices with input batch axes broadcast to a larger output raises. | Functions return new arrays. noa divides by the zero axis, and indexes the backward matrices with the output batch index without broadcasting them. |
| D34 | `xform.draw_2d/3d`, shapes | No output argument: `shape=`, `dtype=`, `xp=` describe the drawing when `input` is `None`. One operator per batch is a (nested) sequence. Quaternions need `quaternions=True`. `binary_op` is called once on whole arrays. | Functions return new arrays; a `(B, 4)` array is otherwise ambiguous between quaternions and a matrix. |
| D13 | `xform.transform_2d/3d`, `xform.cubic_bspline_prefilter` | No output argument; `output_shape=` gives the output window (default: the input's). Batch axes of the input and of the matrices broadcast. A single matrix may be a NumPy array with a CuPy input: it is a parameter, like noa's `Mat` passed by value. | Functions return new arrays. |
| D14 | `xform.interpolate` | One function over arrays of coordinates `(.., N)` in `(z, y, x)` order, in place of noa's per-element `Interpolator`. | Array expressions. |
| D15 | `xform.Interp.*_FAST`, `xform.Texture` | With a plain array the `_FAST` methods are the plain methods. With a `Texture` on a GPU, `NEAREST_FAST`, `LINEAR_FAST` and `CUBIC_BSPLINE_FAST` read through the texture hardware (8-bit lerp fractions) for the borders ZERO, CLAMP, PERIODIC and MIRROR; every other texture gives the plain result. A texture prefilters a copy, not the array it is given. Textures are taken where noa takes them: `transform_2d/3d`, the polar transforms, `symmetrize_2d/3d`, the real-space projections, `transform_spectrum_2d/3d`, `spectrum2polar`, the volume of `extract_central_slices_3d`, and `interpolate`/`interpolate_spectrum`; all but `transform` need the border ZERO, and the method is the texture's. The slices of `insert_central_slices_3d` and `insert_and_extract_central_slices_3d` may be a texture only when the hardware does not read it. A hardware texture of a spectrum is read as in noa's source: nothing is checked against the frequency bounds, a non-centred layout does not wrap around, and `CUBIC_BSPLINE_FAST` on a centred half spectrum differs from the plain method for 0 < x < 1 (it takes the first column of the coefficients to be Hermitian). | The first two sentences are what noa does. noa prefilters in place, and takes hardware textures for the slices too. |
| D16 | `xform.interpolation_weights(NEAREST)` | Raises `NotImplementedError`. | noa's writes out of bounds; it is unused by the interpolators. |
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
| `signal`: `CTFIsotropic`, `CTFAnisotropic`, `ctf_isotropic`, `ctf_anisotropic`, `relativistic_electron_wavelength`; `phase_shift`; `lowpass`, `highpass`, `bandpass`; `filter_spectrum`; `standardize_ifft`; `window_gaussian`, `window_blackman`, `window_sinc`; `convolve`, `convolve_separable`; `cross_correlation_map`, `cross_correlation_peak(s)`, `cross_correlation_score(s)` | ported; references 1, 2 and 4 (none for cross-correlation) |
| `signal`: median filter | ported |
| `xform`: symmetry (cyclic), Fourier interpolation correction | ported |
| `xform`: Fourier slice rasterisation, insertion, extraction, insert-and-extract | ported; agree with noa-data's reference volumes to float32 round-off, except the stale extraction file noa itself skips. In one rotation case 19 elements of the stored file are 7.4e-4 to 7.8e-4 from the library as it is now (within the relative tolerance of noa's own test); on those inputs the port gives the library's output exactly, on NumPy and CuPy (reference 2). |
| `xform`: real-space projection (backward, forward, fused), shapes and `draw_2d/3d` | ported; agree with all of noa-data's shape and projection files within noa's tolerances. |
| `signal`: FSC | written afresh, not a reproduction (see D30); verified against a brute-force full-spectrum computation. |
| `xform`: matrices (`scale`, `rotate`, `rotate_x/y/z`, `translate`, `affine`, `linear`), Euler angles (`euler2matrix`, `matrix2euler`), `Interp`, `Border`, real-space interpolation (nearest, linear, cubic, cubic B-spline, Lanczos 4/6/8), `cubic_bspline_prefilter`, `transform_2d/3d`; quaternions; `cartesian2polar`, `polar2cartesian`; spectrum interpolation, `transform_spectrum_2d/3d`, `spectrum2polar`; `rotational_average`, `equiphase_average`, `equiphase_rescale_1d`, `equiphase_rescale_and_average_1d` | ported; references 1, 2 and 4 (none for quaternions and the averages) |
| `noa_python.median`, `normalize`, `normalize_per_batch`, `extract_subregions`, `Norm`, `variance`, `stddev`, `resize`, `shape2borders` (noa's runtime), `fft.alias_to_real` | ported; reference 1 (definitions read from the C++). Compared with the library through the oracle on float32 data (all but `alias_to_real` and `shape2borders`). `variance` and `stddev` take floating-point and complex arrays, not integers. Along axes, noa reduces one axis or every axis but the first and refuses other sets; the port takes any set of axes. The rest of noa's runtime (reductions, element-wise operators, `insert_subregions`) is not ported: the array library does it. |
| `xform.Texture` and the `_FAST` interpolation modes, in `transform_2d/3d` | ported; reference 2 on a GPU (noa's own textures) |
| `xform`: textures in the polar, symmetry, projection and spectrum functions and in the extraction of central slices | ported. A texture the hardware does not read gives the plain method exactly. Hardware reads in real space use the device function that `transform_2d/3d` uses (same samples at the same coordinates, tested) and are within the texture's 8-bit fractions of the plain method. Hardware reads of spectra follow noa's source; `transform_spectrum_2d/3d` of a texture is compared with noa's own textures on a GPU, the other spectrum functions with the plain method only. |
| `noa_python.cuda`: device functions `sample_linear_at`, `sample_spectrum_linear_at` and their written-out 2-D cases `sample_linear_2d_at`, `sample_spectrum_linear_2d_at` (the LINEAR case of the two general readers, with 32-bit indices) | added; not in noa. Same bits as the general readers (tested). The library's 2-D LINEAR kernels (interpolation, back-projection, insertion of central slices) use the 2-D ones. |
| `noa_python.cuda`: `texture_source`, `layered_texture` (texture reads as device functions for kernels written outside this package; a stack of images as one layered texture, refreshed in place with `Texture.update`) | added; not in noa's public interface. A kernel written on them reads what the library's texture functions read (tested); not bit-identical to the array reads. Spectra must be held centred for interpolated reads. |
| `xform`: hardware textures for the slices of the insertions | not ported (pass the array, or a texture with a plain method) |
| `io`: `read_image`, `write_image`, `ImageFile` (read-only), encodings | ported on `mrcfile`/`tifffile`. MRC is tested against struct-packed headers and the tests' own reader/writer.  |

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
