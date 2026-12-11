# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""median, normalize, extract_subregions and fft.alias_to_real against their definitions in the C++."""
import math

import numpy as np
import pytest
from conftest import to_np

import noa_python as noa
from noa_python import fft as nf
from noa_python.xform.interpolation import index_at


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.uint8, np.int8])
@pytest.mark.parametrize("shape", [(1,), (2,), (7,), (10,), (3, 5), (4, 3, 2)])
def test_median_is_the_middle_or_the_mean_of_the_two_middles(xp, rng, shape, dtype):
    if np.dtype(dtype).kind == "f":
        x = rng.normal(size=shape).astype(dtype)
    else:
        info = np.iinfo(dtype)
        x = rng.integers(info.min, info.max, size=shape, endpoint=True).astype(dtype)
    before = x.copy()
    device = xp.asarray(x)
    got = noa.median(device)
    np.testing.assert_array_equal(to_np(device), before)  # the array is left as it is
    assert isinstance(got, np.generic) and got.dtype == np.dtype(dtype)
    ordered = np.sort(x.ravel())
    n = ordered.size
    if n % 2:
        expected = ordered[n // 2]
    elif np.dtype(dtype).kind == "f":
        expected = np.dtype(dtype).type(ordered[n // 2 - 1] + ordered[n // 2]) / np.dtype(dtype).type(2)
    else:  # the sum is cast back to the type, then divided as integers
        total = np.array(int(ordered[n // 2 - 1]) + int(ordered[n // 2])).astype(dtype).item()
        expected = int(math.trunc(total / 2))
    assert got == expected


def test_median_integer_examples(xp):
    assert noa.median(xp.asarray(np.array([1, 2], dtype=np.int32))) == 1  # 3 / 2 truncates
    assert noa.median(xp.asarray(np.array([-1, -2], dtype=np.int32))) == -1  # towards zero
    assert noa.median(xp.asarray(np.array([100, 100], dtype=np.int8))) == -28  # 200 wraps to -56
    with pytest.raises(ValueError):
        noa.median(xp.zeros((0,), dtype=np.float32))
    with pytest.raises(TypeError):
        noa.median(xp.zeros((3,), dtype=np.complex64))


def reference_normalize(x, mode, axes, ddof):
    """The C++, element by element in Python: sums in double precision, then the operator."""
    whole = axes is None
    axes = tuple(range(x.ndim)) if whole else axes
    kept = [a for a in range(x.ndim) if a not in axes]
    out = np.empty_like(x)
    is_complex = x.dtype.kind == "c"
    wide = np.complex128 if is_complex else np.float64
    real = x.real.dtype.type
    for kept_index in np.ndindex(*[x.shape[a] for a in kept]):
        index = [slice(None)] * x.ndim
        for a, i in zip(kept, kept_index):
            index[a] = i
        index = tuple(index)
        values = x[index].ravel()
        n = float(values.size)
        if mode == "min_max":
            low, high = values.min(), values.max()
            out[index] = ((values - low) / (high - low)).reshape(x[index].shape)
            continue
        if mode == "l2":
            norm = math.sqrt(sum(float(abs(v) ** 2 if not is_complex else real(v.real * v.real + v.imag * v.imag))
                                 for v in (values if is_complex else values * values)) if is_complex
                             else float(np.sum((values * values).astype(np.float64))))
            if whole:
                result = (values.astype(wide) / norm).astype(x.dtype)
            else:
                result = (values / real(norm)).astype(x.dtype)
            out[index] = result.reshape(x[index].shape)
            continue
        total = values.astype(wide).sum()
        total_squared = float(np.sum(np.abs(values.astype(wide)) ** 2))
        mean = total / n
        centred = total_squared - abs(total) ** 2 / n
        scale = math.sqrt(centred / (n - ddof)) if mode == "mean_std" else math.sqrt(centred)
        if whole:
            result = ((values.astype(wide) - mean) / scale).astype(x.dtype)
        else:
            result = ((values - x.dtype.type(mean)) / real(scale)).astype(x.dtype)
        out[index] = result.reshape(x[index].shape)
    return out


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("mode", ["min_max", "mean_std", "l2", "mean_l2"])
@pytest.mark.parametrize("shape,axes", [((40,), None), ((6, 9), None), ((3, 4, 5, 6), None), ((3, 4, 5, 6), (3,)),
                                        ((3, 4, 5), (1, 2)), ((4, 7), (0,))])
def test_normalize_follows_the_source(xp, rng, shape, axes, mode, dtype):
    is_complex = np.dtype(dtype).kind == "c"
    x = rng.normal(loc=3.0, scale=2.0, size=shape)
    if is_complex:
        x = x + 1j * rng.normal(loc=-1.0, size=shape)
    x = x.astype(dtype)
    if mode == "min_max" and is_complex:
        with pytest.raises(TypeError):
            noa.normalize(xp.asarray(x), mode=mode, axis=axes)
        return
    got = noa.normalize(xp.asarray(x), mode=mode, axis=axes)
    assert got.dtype == x.dtype and got.shape == x.shape
    expected = reference_normalize(x, mode, axes, 0)
    eps = np.finfo(x.real.dtype).eps
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=64 * eps * max(1.0, float(abs(expected).max())))


@pytest.mark.parametrize("axes", [None, (1,)])
def test_normalize_gives_what_the_mode_says(xp, rng, axes):
    x = rng.normal(loc=5.0, scale=3.0, size=(6, 500)).astype(np.float32)
    reduced = None if axes is None else 1
    got = to_np(noa.normalize(xp.asarray(x), mode="mean_std", axis=axes)).astype(np.float64)
    np.testing.assert_allclose(got.mean(axis=reduced), 0, atol=2e-6)
    np.testing.assert_allclose(got.std(axis=reduced), 1, atol=2e-6)
    sample = to_np(noa.normalize(xp.asarray(x), mode="mean_std", axis=axes, ddof=1)).astype(np.float64)
    np.testing.assert_allclose(sample.std(axis=reduced, ddof=1), 1, atol=2e-6)
    got = to_np(noa.normalize(xp.asarray(x), mode="min_max", axis=axes))
    np.testing.assert_array_equal(got.min(axis=reduced), 0)
    np.testing.assert_array_equal(got.max(axis=reduced), 1)
    got = to_np(noa.normalize(xp.asarray(x), mode="l2", axis=axes)).astype(np.float64)
    np.testing.assert_allclose((got ** 2).sum(axis=reduced), 1, atol=2e-6)
    got = to_np(noa.normalize(xp.asarray(x), mode="mean_l2", axis=axes)).astype(np.float64)
    np.testing.assert_allclose(got.mean(axis=reduced), 0, atol=2e-6)
    np.testing.assert_allclose((got ** 2).sum(axis=reduced), 1, atol=2e-5)


def test_normalize_per_batch_and_views(xp, rng):
    x = rng.normal(size=(3, 4, 5, 6)).astype(np.float32)
    np.testing.assert_array_equal(
        to_np(noa.normalize_per_batch(xp.asarray(x), mode="mean_l2")),
        to_np(noa.normalize(xp.asarray(x), mode="mean_l2", axis=(1, 2, 3))),
    )
    permuted = xp.asarray(x).transpose(0, 2, 3, 1)  # not contiguous
    np.testing.assert_array_equal(
        to_np(noa.normalize(permuted, mode="mean_l2", axis=(3,))),
        to_np(noa.normalize(xp.ascontiguousarray(permuted), mode="mean_l2", axis=(3,))),
    )
    np.testing.assert_array_equal(to_np(xp.asarray(x)), x)
    with pytest.raises(ValueError):
        noa.normalize(xp.asarray(x), ddof=2)
    with pytest.raises(TypeError):
        noa.normalize(xp.asarray(x.astype(np.int32)))
    with pytest.raises(ValueError):
        noa.normalize_per_batch(xp.asarray(x[0, 0, 0]))
    with np.errstate(invalid="ignore"):  # a constant input is 0 / 0, as in noa
        assert not np.isfinite(to_np(noa.normalize(xp.ones((4, 4), dtype=np.float32), mode="min_max"))).any()


@pytest.mark.parametrize("border", ["zero", "value", "clamp", "periodic", "mirror", "reflect"])
@pytest.mark.parametrize("shape,sub", [((9,), (4,)), ((7, 10), (5, 4)), ((4, 5, 6), (3, 7, 2))])
def test_extract_subregions_reads_every_element_through_the_border(xp, rng, shape, sub, border):
    x = rng.normal(size=shape).astype(np.float32)
    n = len(shape)
    origins = np.stack([rng.integers(-2 * s, 2 * s, size=6) for s in shape], axis=1)
    origins[0] = 0  # one fully inside
    got = to_np(noa.extract_subregions(xp.asarray(x), origins, sub, border=border, border_value=-7.5))
    assert got.shape == (6,) + sub and got.dtype == x.dtype
    for b in range(6):
        for local in np.ndindex(*sub):
            source = [int(origins[b, a]) + local[a] for a in range(n)]
            inside = all(0 <= source[a] < shape[a] for a in range(n))
            if border in ("zero", "value"):
                expected = x[tuple(source)] if inside else np.float32(0.0 if border == "zero" else -7.5)
            else:
                expected = x[tuple(int(index_at(border, shape[a], source[a])) for a in range(n))]
            assert got[(b,) + local] == expected


def test_extract_subregions_refusals_and_origins_on_the_device(xp, rng):
    x = xp.asarray(rng.normal(size=(8, 9)).astype(np.complex64))
    origins = np.array([[1, 2], [-3, 5]])
    host = noa.extract_subregions(x, origins, (4, 4))
    np.testing.assert_array_equal(to_np(noa.extract_subregions(x, xp.asarray(origins), (4, 4))), to_np(host))
    np.testing.assert_array_equal(to_np(host)[0], to_np(x)[1:5, 2:6])
    for bad in ([[1, 2, 3]], [1, 2], [[1.0, 2.0]]):
        with pytest.raises(ValueError):
            noa.extract_subregions(x, np.array(bad), (4, 4))
    with pytest.raises(ValueError):
        noa.extract_subregions(x, origins, (4, 4), border="nothing")
    with pytest.raises(ValueError):
        noa.extract_subregions(x, origins, (4,))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(8,), (7,), (5, 8), (3, 6, 9), (2, 3, 4, 10)])
def test_alias_to_real_is_a_view_of_the_padded_buffer(xp, rng, shape, dtype):
    half = shape[:-1] + (shape[-1] // 2 + 1,)
    spectrum = xp.asarray((rng.normal(size=half) + 1j * rng.normal(size=half)).astype(dtype))
    real = nf.alias_to_real(spectrum, shape)
    assert real.shape == shape and real.dtype == spectrum.real.dtype
    interleaved = to_np(spectrum).view(to_np(spectrum).real.dtype)
    np.testing.assert_array_equal(to_np(real), interleaved[..., : shape[-1]])
    real[...] = 1.5  # writing to the alias writes to the transform
    assert (to_np(spectrum).view(interleaved.dtype)[..., : shape[-1]] == 1.5).all()
    spectrum[...] = 2 - 3j
    assert to_np(real)[..., 0].tolist() == np.full(shape[:-1], 2.0).tolist()
    with pytest.raises(ValueError):
        nf.alias_to_real(spectrum, shape[:-1] + (shape[-1] + 2,))
    with pytest.raises(TypeError):
        nf.alias_to_real(real, shape)


def test_norm_names():
    assert [m.name for m in noa.Norm] == ["MIN_MAX", "MEAN_STD", "L2", "MEAN_L2"]
    assert noa.Norm.parse("mean_l2") is noa.Norm.MEAN_L2


def reference_variance(x, ddof):
    """The C++ on one set, element by element: sums in double precision, then the operator."""
    total = 0j if x.dtype.kind == "c" else 0.0
    total_squared = 0.0
    for value in x.ravel().tolist():
        total += value
        total_squared += abs(value) ** 2
    return (total_squared - abs(total) ** 2 / x.size) / (x.size - ddof)


@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_variance_of_the_whole_array_is_a_double(xp, rng, dtype, ddof):
    x = rng.normal(loc=2.0, size=(3, 6, 7)).astype(dtype)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=x.shape).astype(x.real.dtype)
    got = noa.variance(xp.asarray(x), ddof=ddof)
    assert isinstance(got, np.float64)
    expected = reference_variance(x, ddof)
    assert got == pytest.approx(expected, rel=1e-13)
    assert got == pytest.approx(np.var(x.astype(np.complex128 if x.dtype.kind == "c" else np.float64), ddof=ddof), rel=1e-10)
    root = noa.stddev(xp.asarray(x), ddof=ddof)
    assert isinstance(root, np.float64) and root == pytest.approx(math.sqrt(expected), rel=1e-13)


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("axis", [0, -1, (1, 2), (0, 2), (0, 1, 2)])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.complex64, np.complex128])
def test_variance_along_axes_is_in_the_precision_of_the_array(xp, rng, dtype, axis, keepdims):
    x = rng.normal(loc=1.0, size=(4, 5, 6)).astype(dtype)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=x.shape).astype(x.real.dtype)
    axes = tuple(a % 3 for a in ((axis,) if isinstance(axis, int) else axis))
    kept = [a for a in range(3) if a not in axes]
    for ddof in (0, 1):
        got = to_np(noa.variance(xp.asarray(x), axis=axis, ddof=ddof, keepdims=keepdims))
        root = to_np(noa.stddev(xp.asarray(x), axis=axis, ddof=ddof, keepdims=keepdims))
        assert got.dtype == x.real.dtype and root.dtype == x.real.dtype
        expected_shape = tuple(1 if a in axes else x.shape[a] for a in range(3)) if keepdims else tuple(
            x.shape[a] for a in kept)
        assert got.shape == expected_shape and root.shape == expected_shape
        got, root = got.reshape([x.shape[a] for a in kept]), root.reshape([x.shape[a] for a in kept])
        moved = np.moveaxis(x, kept, range(len(kept)))
        eps = float(np.finfo(x.real.dtype).eps)  # pytest.approx refuses a NumPy float16 tolerance
        for index in np.ndindex(*got.shape):
            expected = reference_variance(moved[index], ddof)
            assert got[index] == pytest.approx(expected, rel=2 * eps)
            assert root[index] == pytest.approx(math.sqrt(expected), rel=2 * eps)


def test_variance_refuses(xp):
    with pytest.raises(ValueError):
        noa.variance(xp.zeros((0,), dtype=np.float32))
    with pytest.raises(TypeError):
        noa.variance(xp.zeros((3,), dtype=np.int32))
    with pytest.raises(ValueError):
        noa.variance(xp.zeros((3,), dtype=np.float32), ddof=2)
    with pytest.raises(ValueError):
        noa.variance(xp.zeros((3, 2), dtype=np.float32), axis=())


def test_shape2borders_keeps_the_centres_aligned():
    assert noa.shape2borders((4,), (8,)) == ((2,), (2,))
    assert noa.shape2borders((5,), (8,)) == ((2,), (1,))
    assert noa.shape2borders((4,), (7,)) == ((1,), (2,))
    assert noa.shape2borders((8, 7), (4, 4)) == ((-2, -1), (-2, -2))
    for size_in in range(1, 9):
        for size_out in range(1, 9):
            (left,), (right,) = noa.shape2borders((size_in,), (size_out,))
            assert size_in + left + right == size_out
            assert size_in // 2 + left == size_out // 2  # the centre element lands on the centre
    with pytest.raises(ValueError):
        noa.shape2borders((4, 4), (8,))


def reference_resize(x, left, right, border, value):
    """noa's Resize operator, element by element."""
    shape = tuple(s + lo + hi for s, lo, hi in zip(x.shape, left, right))
    out = np.empty(shape, dtype=x.dtype)
    constant = border in ("zero", "value")
    for index in np.ndindex(*shape):
        source = tuple(i - max(lo, 0) + max(-lo, 0) for i, lo in zip(index, left))
        if constant:
            inside = all(i >= max(lo, 0) and i < s - max(hi, 0) for i, s, lo, hi in zip(index, shape, left, right))
            out[index] = x[source] if inside else (value if border == "value" else 0)
        else:
            out[index] = x[tuple(int(index_at(border, s, i)) for s, i in zip(x.shape, source))]
    return out


RESIZE_BORDERS = ["zero", "value", "clamp", "periodic", "mirror", "reflect"]


@pytest.mark.parametrize("border", RESIZE_BORDERS)
@pytest.mark.parametrize("left,right", [
    ((0, 0, 0), (0, 0, 0)), ((2, 3, 1), (1, 0, 4)), ((-1, -2, 0), (0, -1, -3)), ((3, -2, 0), (-1, 4, 2)),
    ((0, 0, 9), (0, 0, 11)), ((0, 13, 0), (0, 0, 0)),
])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.int16])
def test_resize_is_the_operator_of_the_library(xp, rng, dtype, left, right, border):
    x = (10 * rng.normal(size=(3, 5, 6))).astype(dtype)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=x.shape).astype(np.float32)
    before = x.copy()
    device = xp.asarray(x)
    got = noa.resize(device, border_left=left, border_right=right, border=border, border_value=-3)
    assert got.dtype == x.dtype and got.flags.c_contiguous and got is not device
    np.testing.assert_array_equal(to_np(device), before)
    np.testing.assert_array_equal(to_np(got), reference_resize(x, left, right, border, -3))


@pytest.mark.parametrize("border,mode", [
    ("zero", "constant"), ("clamp", "edge"), ("periodic", "wrap"), ("mirror", "symmetric"), ("reflect", "reflect"),
])
def test_resize_padding_is_numpy_pad(xp, rng, border, mode):
    x = rng.normal(size=(7, 9)).astype(np.float32)
    got = to_np(noa.resize(xp.asarray(x), border_left=(3, 0), border_right=(5, 8), border=border))
    np.testing.assert_array_equal(got, np.pad(x, ((3, 5), (0, 8)), mode=mode))
    wide = to_np(noa.resize(xp.asarray(x), border_left=(20, 31), border=border))  # several periods
    np.testing.assert_array_equal(wide, np.pad(x, ((20, 0), (31, 0)), mode=mode))


@pytest.mark.parametrize("border", RESIZE_BORDERS)
@pytest.mark.parametrize("output_shape", [(2, 12, 13), (2, 4, 5), (2, 12, 4), (2, 7, 8), (5, 8, 9)])
def test_resize_to_a_shape_keeps_the_centre(xp, rng, output_shape, border):
    x = rng.normal(size=(2, 8, 9)).astype(np.float32)
    got = to_np(noa.resize(xp.asarray(x), output_shape, border=border, border_value=2.5))
    left, right = noa.shape2borders(x.shape, output_shape)
    assert got.shape == output_shape
    np.testing.assert_array_equal(got, reference_resize(x, left, right, border, 2.5))
    if output_shape[0] == 2:
        assert got[0, output_shape[1] // 2, output_shape[2] // 2] == x[0, 4, 4]


def test_resize_one_border_given_and_refusals(xp, rng):
    x = xp.asarray(rng.normal(size=(4, 6)).astype(np.float32))
    np.testing.assert_array_equal(to_np(noa.resize(x, border_right=(0, 3))), np.pad(to_np(x), ((0, 0), (0, 3))))
    np.testing.assert_array_equal(to_np(noa.resize(x, border_left=(-1, 0))), to_np(x)[1:])
    with pytest.raises(ValueError):
        noa.resize(x)
    with pytest.raises(ValueError):
        noa.resize(x, (4, 6), border_left=(0, 0))
    with pytest.raises(ValueError):
        noa.resize(x, border_left=(1,))
    with pytest.raises(ValueError):
        noa.resize(x, border_left=(-2, 0), border_right=(-2, 0))  # nothing left
    with pytest.raises(ValueError):
        noa.resize(x, (8, 8), border="nothing")
    with pytest.raises(ValueError):
        noa.resize(xp.zeros((0, 3), dtype=np.float32), (2, 3))
