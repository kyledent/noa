# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/FourierProject.hpp and the tests
# tests/noa/xform/TestXformFourier{InsertRasterize,InsertInterpolate,Extract,InsertInterpolateExtract}.cpp
# (the parts that need no asset file).
"""Central-slice rasterisation, insertion, extraction and insert-and-extract.

Three kinds of reference:

1. **Loop references** (`ref_*`), written from the operators of FourierProject.hpp one element at
   a time, in Python floats (double precision), sharing no code with the library. They follow
   the order of the arithmetic of the header, so that the yes/no decisions (cutoff, window,
   floor) are taken on the same numbers. The spectrum is read by `ref_read`, a loop version of
   noa's linear interpolation of a half spectrum (coordinate negated once where `x < 0`, value
   conjugated, samples out of the frequency bounds counted as zero).
2. **Known answers**: the untilted slice of a volume spectrum is its central plane; the Fourier
   slice theorem against a real-space projection; a slice inserted and extracted again; weights
   of a rasterisation that count the contributions.
3. **noa's own assertions** that need no file (the "remap" and "weights" cases).
"""
import itertools
import math

import numpy as np
import pytest
from conftest import to_np

from noa_python.fft.remap import remap_2d, remap_3d
from noa_python.xform import fourier_project as fp

LAYOUTS = ["h2h", "h2hc", "hc2h", "hc2hc"]
TIGHT = dict(rtol=1e-10, atol=1e-10)  # double precision against double precision, same order of operations


# -- helpers, plain Python ------------------------------------------------------------------------
def centred(layout):
    source, destination = layout.split("2")
    return source.endswith("c"), destination.endswith("c")


def i2f(index, size, is_centred):
    if is_centred:
        return index - size // 2
    return index if index < (size + 1) // 2 else index - size


def f2i(frequency, size, is_centred):
    if is_centred:
        return frequency + size // 2
    return frequency + size if frequency < 0 else frequency


def rotations(rng, count):
    """Random orthonormal 3x3 matrices (the port only needs matrices)."""
    return np.stack([np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(count)])


def small_tilts(rng, count, amplitude=0.35):
    """Rotations close to the identity: tilts about y and x of up to ``amplitude`` radians,
    as (z, y, x) matrices written out here."""
    out = []
    for _ in range(count):
        a, b = rng.uniform(-amplitude, amplitude, size=2)
        ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
        rx = np.array([[math.cos(b), math.sin(b), 0], [-math.sin(b), math.cos(b), 0], [0, 0, 1]])
        out.append(ry @ rx)
    return np.stack(out)


def scalings(rng, count):
    return np.stack([np.eye(2) + rng.uniform(-0.15, 0.15, size=(2, 2)) for _ in range(count)])


def spectrum(rng, shape, dtype=np.complex128):
    """Noise of the half shape of a logical ``shape``."""
    physical = tuple(shape[:-1]) + (shape[-1] // 2 + 1,)
    data = rng.normal(size=physical)
    if np.dtype(dtype).kind == "c":
        data = data + 1j * rng.normal(size=physical)
    return data.astype(dtype)


def ews_of(radius):
    return None if radius is None else (1.0 / (2.0 * radius[0]), 1.0 / (2.0 * radius[1]))


def ref_slice2grid(v, u, scaling, rotation, ews):
    """fourier_slice2grid: scale, curve, rotate. Left folds."""
    if scaling is not None:
        v, u = scaling[0][0] * v + scaling[0][1] * u, scaling[1][0] * v + scaling[1][1] * u
    z = 0.0 if ews is None else (ews[0] * v) * v + (ews[1] * u) * u
    return [rotation[r][0] * z + rotation[r][1] * v + rotation[r][2] * u for r in range(3)]


def ref_grid2slice(f, scaling, rotation, ews):
    """fourier_grid2slice: rotate, remove the curvature, scale."""
    r = [rotation[i][0] * f[0] + rotation[i][1] * f[1] + rotation[i][2] * f[2] for i in range(3)]
    z, v, u = r
    if ews is not None:
        z = z - ((ews[0] * v) * v + (ews[1] * u) * u)
    if scaling is not None:
        v, u = scaling[0][0] * v + scaling[0][1] * u, scaling[1][0] * v + scaling[1][1] * u
    return z, v, u


def ref_windowed_sinc(fftfreq, fftfreq_sinc, fftfreq_blackman):
    x = fftfreq * math.pi
    a = x / fftfreq_sinc
    sinc = 1.0 if a == 0 else math.sin(a) / a
    b = x / fftfreq_blackman
    return sinc * (0.42 + 0.5 * math.cos(b) + 0.08 * math.cos(2 * b))


def ref_blackman_window_size(fftfreq_blackman, size):
    samples = size * fftfreq_blackman
    samples = 1 if abs(samples - 1.0) <= 1e-6 else math.ceil(samples)
    return 2 * max(1, int(samples)) + 1 - 2


def ref_read(half, shape, is_centred, frequency):
    """Linear interpolation of a half spectrum at a frequency in samples, as noa does it."""
    frequency = [float(k) for k in frequency]
    rank = len(frequency)
    conjugate = frequency[-1] < 0
    if conjugate:
        frequency = [-k for k in frequency]
    base = [math.floor(k) for k in frequency]
    fraction = [k - b for k, b in zip(frequency, base)]
    total = 0.0
    for offsets in itertools.product((0, 1), repeat=rank):
        weight, index, inbound = 1.0, [], True
        for axis in range(rank):
            k = base[axis] + offsets[axis]
            weight *= fraction[axis] if offsets[axis] else 1.0 - fraction[axis]
            if axis == rank - 1:
                lowest, highest, position = 0, shape[axis] // 2, k
            else:
                lowest, highest = -(shape[axis] // 2), (shape[axis] - 1) // 2
                position = f2i(k, shape[axis], is_centred)
            inbound = inbound and lowest <= k <= highest
            index.append(position)
        if inbound:
            total = total + weight * half[tuple(index)]
    return np.conj(total) if conjugate else total


def ref_rasterize(layout, slices, weights, slice_shape, volume_shape, scaling, rotation, cutoff=0.5,
                  target=None, ews=None):
    """FourierInsertRasterize. Returns the volume, its weights, and the summed kernel weight noa
    would write beyond the last stored column (its test is against the logical width)."""
    slices_centred, volume_centred = centred(layout)
    count, height, width = slice_shape
    depth, height_v, width_v = volume_shape
    stored = width_v // 2 + 1
    target = volume_shape if target is None else target
    volume = np.zeros((depth, height_v, stored), dtype=np.result_type(slices.dtype, np.float64))
    volume_weight = np.zeros((depth, height_v, stored))
    beyond = 0.0
    for n, y, x in itertools.product(range(count), range(height), range(width // 2 + 1)):
        f = ref_slice2grid(i2f(y, height, slices_centred) / height, x / width,
                           None if scaling is None else scaling[n], rotation[n], ews)
        if f[0] * f[0] + f[1] * f[1] + f[2] * f[2] > cutoff * cutoff:
            continue
        value = slices[n, y, x]
        if f[2] < 0:
            f = [-c for c in f]
            value = np.conj(value)
        frequency = [c * t for c, t in zip(f, target)]
        base = [math.floor(c) for c in frequency]
        upper = [c - b for c, b in zip(frequency, base)]
        fraction = ([1.0 - c for c in upper], upper)
        weight = 1.0 if weights is None else weights[n, y, x]
        for w, v, u in itertools.product((0, 1), repeat=3):
            kernel = fraction[w][0] * fraction[v][1] * fraction[u][2]
            iw = f2i(base[0] + w, depth, volume_centred)
            iv = f2i(base[1] + v, height_v, volume_centred)
            iu = base[2] + u
            if 0 <= iw < depth and 0 <= iv < height_v and 0 <= iu < width_v:  # noa: the logical width
                if iu >= stored:
                    beyond += abs(kernel)  # the port discards it
                    continue
                volume[iw, iv, iu] += value * kernel
                volume_weight[iw, iv, iu] += weight * kernel
        if base[2] == 0:
            for w, v in itertools.product((0, 1), repeat=2):
                kernel = fraction[w][0] * fraction[v][1] * fraction[0][2]
                iw = f2i(-(base[0] + w), depth, volume_centred)
                iv = f2i(-(base[1] + v), height_v, volume_centred)
                if 0 <= iw < depth and 0 <= iv < height_v:
                    volume[iw, iv, 0] += np.conj(value) * kernel
                    volume_weight[iw, iv, 0] += weight * kernel
    return volume, volume_weight, beyond


def ref_insert(layout, slices, weights, slice_shape, volume_shape, scaling, rotation, sinc=-1.0, blackman=-1.0,
               cutoff=0.5, target=None, ews=None):
    """FourierInsertInterpolate, for one volume."""
    slices_centred, volume_centred = centred(layout)
    count, height, width = slice_shape
    depth, height_v, width_v = volume_shape
    target = volume_shape if target is None else target
    fftfreq_sinc = max(sinc, 1 / min(target))
    fftfreq_blackman = max(blackman, 1 / min(target))
    volume = np.zeros((depth, height_v, width_v // 2 + 1), dtype=np.result_type(slices.dtype, np.float64))
    volume_weight = np.zeros(volume.shape)
    for d, h, w in itertools.product(range(depth), range(height_v), range(width_v // 2 + 1)):
        f = [i2f(d, depth, volume_centred) / target[0], i2f(h, height_v, volume_centred) / target[1], w / target[2]]
        if f[0] * f[0] + f[1] * f[1] + f[2] * f[2] > cutoff * cutoff:
            continue
        for i in range(count):
            z, v, u = ref_grid2slice(f, None if scaling is None else scaling[i], rotation[i], ews)
            if abs(z) <= fftfreq_blackman:
                window = ref_windowed_sinc(z, fftfreq_sinc, fftfreq_blackman)
                frequency = (v * height, u * width)
                volume[d, h, w] += ref_read(slices[i], (height, width), slices_centred, frequency) * window
                one = 1.0 if weights is None else ref_read(weights[i], (height, width), slices_centred, frequency)
                volume_weight[d, h, w] += one * window
    return volume, volume_weight


def ref_extract(layout, volume, weights, volume_shape, slice_shape, scaling, rotation, sinc=-1.0, blackman=-1.0,
                cutoff=0.5, target=None, ews=None):
    """FourierExtract, for one volume."""
    volume_centred, slices_centred = centred(layout)
    count, height, width = slice_shape
    target = volume_shape if target is None else target
    fftfreq_sinc = max(sinc, 1 / target[0])
    fftfreq_blackman = max(blackman, 1 / target[0])
    size = ref_blackman_window_size(fftfreq_blackman, target[0])
    out = np.zeros((count, height, width // 2 + 1), dtype=np.result_type(volume.dtype, np.float64))
    out_weight = np.zeros(out.shape)

    def read(f):
        frequency = [c * t for c, t in zip(f, target)]
        value = ref_read(volume, volume_shape, volume_centred, frequency)
        return value, 1.0 if weights is None else ref_read(weights, volume_shape, volume_centred, frequency)

    for n, y, x in itertools.product(range(count), range(height), range(width // 2 + 1)):
        f = ref_slice2grid(i2f(y, height, slices_centred) / height, x / width,
                           None if scaling is None else scaling[n], rotation[n], ews)
        if size <= 1:
            if f[0] * f[0] + f[1] * f[1] + f[2] * f[2] <= cutoff * cutoff:
                out[n, y, x], out_weight[n, y, x] = read(f)
            continue
        for s in range(size):
            offset = (s - size // 2) / target[0]
            g = [f[0] + offset, f[1], f[2]]
            if g[0] * g[0] + g[1] * g[1] + g[2] * g[2] > cutoff * cutoff:
                continue
            convolution = ref_windowed_sinc(offset, fftfreq_sinc, fftfreq_blackman)
            value, weight = read(g)
            out[n, y, x] += value * convolution
            out_weight[n, y, x] += weight * convolution
    return out, out_weight


def ref_insert_extract(layout, slices, weights, input_shape, output_shape, input_scaling, input_rotation,
                       output_scaling, output_rotation, input_sinc=(-1.0, -1.0), w_sinc=(-1.0, -1.0), cutoff=0.5,
                       ews=None, add_to=None, correct_weights=False):
    """FourierInsertExtract, for one batch element. ``add_to``: (output, weights) to add to."""
    input_centred, output_centred = centred(layout)
    input_count, input_height, input_width = input_shape
    count, height, width = output_shape
    volume_z = min(height, width)
    insert_sinc, insert_blackman = (max(c, 1 / volume_z) for c in input_sinc)
    extract_sinc, extract_blackman = (max(c, 1 / volume_z) for c in w_sinc)
    size = ref_blackman_window_size(extract_blackman, volume_z)
    shape = (count, height, width // 2 + 1)
    out = np.zeros(shape, dtype=np.result_type(slices.dtype, np.float64))
    out_weight = np.zeros(shape)
    if add_to is not None:
        out += add_to[0]
        out_weight += add_to[1]

    def sample(f, correct):
        value, weight = 0.0, 0.0
        for i in range(input_count):
            z, v, u = ref_grid2slice(f, None if input_scaling is None else input_scaling[i], input_rotation[i], ews)
            if abs(z) < insert_blackman:
                window = ref_windowed_sinc(z, insert_sinc, insert_blackman)
                frequency = (v * input_height, u * input_width)
                value = value + ref_read(slices[i], (input_height, input_width), input_centred, frequency) * window
                one = 1.0 if weights is None else ref_read(
                    weights[i], (input_height, input_width), input_centred, frequency)
                weight = weight + one * window
        if correct:
            value = value / max(1.0, abs(weight))
        return value, weight

    for n, y, x in itertools.product(range(count), range(height), range(width // 2 + 1)):
        f = ref_slice2grid(i2f(y, height, output_centred) / height, x / width,
                           None if output_scaling is None else output_scaling[n], output_rotation[n], ews)
        if size <= 1:
            if f[0] * f[0] + f[1] * f[1] + f[2] * f[2] > cutoff * cutoff:
                continue  # zero, or left as it is when adding
            value, weight = sample(f, correct_weights)
            out[n, y, x] += value
            out_weight[n, y, x] += weight
            continue
        for s in range(size):
            offset = (s - size // 2) / volume_z
            g = [f[0] + offset, f[1], f[2]]
            if g[0] * g[0] + g[1] * g[1] + g[2] * g[2] > cutoff * cutoff:
                continue
            value, weight = sample(g, False)
            convolution = ref_windowed_sinc(offset, extract_sinc, extract_blackman)
            out[n, y, x] += value * convolution
            out_weight[n, y, x] += weight * convolution
    return out, out_weight


def linspace_half(xp, shape, start, stop, dtype):
    """noa::linspace over the half shape of ``shape``, in storage order."""
    physical = tuple(shape[:-1]) + (shape[-1] // 2 + 1,)
    count = int(np.prod(physical))
    return xp.asarray(np.linspace(start, stop, count).reshape(physical).astype(dtype))


def rotate_y(angle):
    """noa ``rotate_y`` in (z, y, x) order, written out: a positive angle turns z towards x."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


VARIANTS = {
    "plain": dict(scaled=False, radius=None),
    "scaled": dict(scaled=True, radius=None),
    "ews": dict(scaled=False, radius=(3.0, -4.0)),
    "scaled+ews": dict(scaled=True, radius=(-2.5, 3.5)),
}


# -- the pieces ---------------------------------------------------------------------------------
def test_windowed_sinc_and_window_size(xp):
    f = np.linspace(-0.2, 0.2, 41)
    got = to_np(fp._windowed_sinc(xp, xp.asarray(f), np.float64(0.07), np.float64(0.2)))
    np.testing.assert_allclose(got, [ref_windowed_sinc(v, 0.07, 0.2) for v in f], rtol=1e-12, atol=1e-15)
    assert abs(got[20] - 1) < 1e-15 and abs(got[0]) < 1e-15 and abs(got[-1]) < 1e-15  # 1 at 0, 0 at the cutoff
    # Size 10, cutoff 0.23: 2.3 -> 3 samples -> 7 - 2 = 5, at offsets -0.2 .. 0.2 in steps of 1 / 10.
    # (The comment of the header works the example with steps of 0.05 and gets 9; the code gives 5.)
    assert fp._blackman_window_size(0.23, 10) == 5
    assert fp._blackman_window_size(0.1, 10) == 1  # one pixel
    assert fp._blackman_window_size(np.float32(1) / np.float32(10), np.float32(10)) == 1
    assert fp._blackman_window_size(-1.0, 10) == 1
    assert fp._blackman_window_size(0.2, 10) == 3


def test_refused_arguments(xp, rng):
    slices = xp.asarray(spectrum(rng, (2, 6, 6)))
    eye = np.eye(3)
    with pytest.raises(ValueError, match="layout"):
        fp.rasterize_central_slices_3d("f2f", slices, None, (2, 6, 6), (6, 6, 6), None, eye)
    with pytest.raises(ValueError, match="layout"):
        fp.extract_central_slices_3d("hc2fc", slices, None, (2, 6, 6), (1, 6, 6), None, eye)
    with pytest.raises(ValueError, match="rasterisation takes"):
        fp.rasterize_central_slices_3d("h", slices[None], None, (1, 2, 6, 6), (1, 6, 6, 6), None, eye)
    with pytest.raises(ValueError, match="half shape"):
        fp.insert_central_slices_3d("h", slices, None, (2, 6, 9), (6, 6, 6), None, eye)
    with pytest.raises(NotImplementedError, match="zero component"):
        fp.insert_central_slices_3d("h", slices, None, (2, 6, 6), (6, 6, 6), None, eye, ews_radius=(0.0, 5.0))
    with pytest.raises(ValueError, match="broadcast"):
        fp.insert_central_slices_3d("h", slices, None, (2, 6, 6), (6, 6, 6), None, xp.asarray(np.stack([eye] * 3)))
    with pytest.raises(TypeError, match="single values"):
        fp.insert_central_slices_3d("h", 1.0, None, (2, 6, 6), (6, 6, 6), None, eye)
    with pytest.raises(ValueError, match="correct_weights"):
        fp.insert_and_extract_central_slices_3d(
            "h", slices, None, (2, 6, 6), (1, 6, 6), None, eye, None, eye, correct_weights=True, add_to_output=True)
    with pytest.raises(ValueError, match="correct_weights"):
        fp.insert_and_extract_central_slices_3d(
            "h", slices, None, (2, 6, 6), (1, 6, 6), None, eye, None, eye, correct_weights=True,
            w_windowed_sinc=(0.2, 0.4))
    with pytest.raises(ValueError, match="add_to_output"):
        fp.insert_and_extract_central_slices_3d(
            "h", slices, None, (2, 6, 6), (1, 6, 6), None, eye, None, eye, output_slice=slices[:1])
    with pytest.raises(ValueError, match="broadcast"):  # noa reads the first batches (or out of bounds)
        fp.insert_and_extract_central_slices_3d(
            "h", slices[:, None], None, (2, 1, 6, 6), (3, 1, 6, 6), None, eye, None, eye)


# -- rasterisation ------------------------------------------------------------------------------
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("shapes", [((3, 6, 6), (8, 8, 8)), ((2, 7, 5), (6, 9, 7)), ((2, 6, 8), (5, 6, 8))])
def test_rasterize_against_loop_reference(xp, rng, layout, variant, shapes):
    slice_shape, volume_shape = shapes
    options = VARIANTS[variant]
    count = slice_shape[0]
    slices = spectrum(rng, slice_shape)
    weights = rng.uniform(0.5, 2.0, size=slices.shape)
    rotation = rotations(rng, count)
    scaling = scalings(rng, count) if options["scaled"] else None
    want, want_weight, _ = ref_rasterize(layout, slices, weights, slice_shape, volume_shape, scaling, rotation,
                                         ews=ews_of(options["radius"]))
    got, got_weight = fp.rasterize_central_slices_3d(
        layout, xp.asarray(slices), xp.asarray(weights), slice_shape, volume_shape,
        None if scaling is None else xp.asarray(scaling), xp.asarray(rotation),
        return_weight=True, ews_radius=options["radius"])
    assert got.dtype == np.complex128 and got_weight.dtype == np.float64
    np.testing.assert_allclose(to_np(got), want, **TIGHT)
    np.testing.assert_allclose(to_np(got_weight), want_weight, **TIGHT)
    assert np.abs(want).max() > 0.1


def test_rasterize_target_shape_cutoff_and_default_weights(xp, rng):
    slice_shape, volume_shape, target = (3, 6, 6), (4, 10, 10), (10, 10, 10)
    slices = spectrum(rng, slice_shape, np.float64)  # a real spectrum: no conjugation
    rotation = small_tilts(rng, 3)
    want, want_weight, _ = ref_rasterize("hc2hc", slices, None, slice_shape, volume_shape, None, rotation,
                                         cutoff=0.37, target=target)
    got, got_weight = fp.rasterize_central_slices_3d(
        "hc2hc", xp.asarray(slices), None, slice_shape, volume_shape, None, xp.asarray(rotation),
        return_weight=True, fftfreq_cutoff=0.37, target_shape=target)
    assert got.dtype == np.float64
    np.testing.assert_allclose(to_np(got), want, **TIGHT)
    np.testing.assert_allclose(to_np(got_weight), want_weight, **TIGHT)
    # Without return_weight, only the volume; a zero in target_shape means the volume's shape.
    alone = fp.rasterize_central_slices_3d(
        "hc2hc", xp.asarray(slices), None, slice_shape, volume_shape, None, xp.asarray(rotation),
        fftfreq_cutoff=0.37, target_shape=(0, 10, 10))
    fallback, _, _ = ref_rasterize("hc2hc", slices, None, slice_shape, volume_shape, None, rotation, cutoff=0.37)
    np.testing.assert_allclose(to_np(alone), fallback, **TIGHT)
    assert not np.allclose(fallback, want)  # control: the target shape matters


def test_rasterize_control_direction_of_the_rotation(xp, rng):
    """The check can fail: the transposed (inverse) rotations give another volume."""
    slice_shape, volume_shape = (3, 6, 6), (8, 8, 8)
    slices = spectrum(rng, slice_shape)
    rotation = small_tilts(rng, 3)
    want, _, _ = ref_rasterize("hc2hc", slices, None, slice_shape, volume_shape, None, rotation)
    wrong = fp.rasterize_central_slices_3d(
        "hc2hc", xp.asarray(slices), None, slice_shape, volume_shape, None,
        xp.asarray(np.ascontiguousarray(rotation.transpose(0, 2, 1))))
    assert np.abs(to_np(wrong) - want).max() > 0.1


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("size", [8, 9])
def test_rasterize_weights_count_the_contributions(xp, rng, layout, size):
    """Untilted slices of the size of the volume fall exactly on voxels: the weight of a voxel is
    the number of slice elements written to it. That is one per slice, plus one per slice on the
    column x = 0, where noa also writes the conjugate of each element at the mirrored row."""
    count = 3
    slices_centred, volume_centred = centred(layout)
    shape = (count, size, size)
    slices = spectrum(rng, shape)
    got, got_weight = fp.rasterize_central_slices_3d(
        layout, xp.asarray(slices), None, shape, (size, size, size), None, np.eye(3), return_weight=True)
    got, got_weight = to_np(got), to_np(got_weight)
    expected = np.zeros((size, size, size // 2 + 1))
    expected_value = np.zeros(expected.shape, dtype=complex)
    plane = f2i(0, size, volume_centred)
    for n, y, x in itertools.product(range(count), range(size), range(size // 2 + 1)):
        v = i2f(y, size, slices_centred)
        if (v / size) ** 2 + (x / size) ** 2 > 0.25:
            continue
        expected[plane, f2i(v, size, volume_centred), x] += 1
        expected_value[plane, f2i(v, size, volume_centred), x] += slices[n, y, x]
        if x == 0:
            row = f2i(-v, size, volume_centred)
            if 0 <= row < size:  # centred and even: +n/2, the mirror of -n/2, is outside
                expected[plane, row, 0] += 1
                expected_value[plane, row, 0] += np.conj(slices[n, y, x])
    # 1e-12: for the odd size (v / 9) * 9 is an integer to rounding only.
    np.testing.assert_allclose(got_weight, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got, expected_value, rtol=1e-12, atol=1e-12)
    assert abs(got_weight.max() - 2 * count) < 1e-12
    assert abs(got_weight[plane, f2i(1, size, volume_centred), 1] - count) < 1e-12


def test_rasterize_edges_differ_between_volume_layouts(xp, rng):
    """Pinned noa behaviour: at the edges of z and y a non-centred volume keeps (wraps) what a
    centred volume drops, so "h2h" is not "h2hc" remapped there; inside, they agree."""
    slice_shape, volume_shape = (2, 7, 7), (7, 7, 7)
    slices = spectrum(rng, slice_shape)
    rotation = small_tilts(rng, 2)
    scaling = np.stack([np.diag([1.15, 1.0])] * 2)  # stretches y beyond the last row: 3 * 1.15 = 3.45 cycles
    volumes = {}
    for layout in ("h2h", "h2hc"):
        volumes[layout] = to_np(fp.rasterize_central_slices_3d(
            layout, xp.asarray(slices), None, slice_shape, volume_shape, xp.asarray(scaling),
            xp.asarray(rotation)))
        want, _, _ = ref_rasterize(layout, slices, None, slice_shape, volume_shape, scaling, rotation)
        np.testing.assert_allclose(volumes[layout], want, **TIGHT)
    recentred = np.fft.fftshift(volumes["h2h"], axes=(0, 1))
    difference = np.abs(recentred - volumes["h2hc"])
    assert difference[1:-1, 1:-1].max() < 1e-12
    assert difference.max() > 1e-3  # the first and last rows: -3 and +3 cycles


def test_rasterize_last_column_noa_writes_beyond_it(xp, rng):
    """Pinned difference: noa tests the column against the logical width. With an odd width and
    tilted slices, weight goes one column past the stored ones (in noa: into the next row). The
    port drops it. With an even width and the default cutoff the weight is zero."""
    rotation = small_tilts(rng, 3)
    scaling = np.stack([np.diag([1.0, 1.15])] * 3)  # stretches x: 3 * 1.15 = 3.45 cycles for a width of 7
    for width, expect_beyond in ((7, True), (8, False)):
        slice_shape, volume_shape = (3, width, width), (width, width, width)
        slices = spectrum(rng, slice_shape)
        want, _, beyond = ref_rasterize("hc2hc", slices, None, slice_shape, volume_shape, scaling, rotation)
        assert (beyond > 1e-3) == expect_beyond, (width, beyond)
        got = fp.rasterize_central_slices_3d(
            "hc2hc", xp.asarray(slices), None, slice_shape, volume_shape, xp.asarray(scaling),
            xp.asarray(rotation))
        np.testing.assert_allclose(to_np(got), want, **TIGHT)


def test_rasterize_adds_to_a_volume_in_blocks_and_keeps_single_precision(xp, rng, monkeypatch):
    slice_shape, volume_shape = (5, 6, 6), (8, 8, 8)
    slices = spectrum(rng, slice_shape, np.complex64)
    weights = rng.uniform(0.5, 2.0, size=slices.shape).astype(np.float32)
    rotation = small_tilts(rng, 5).astype(np.float32)
    args = ("h2hc", xp.asarray(slices), xp.asarray(weights), slice_shape, volume_shape, None, xp.asarray(rotation))
    # A cutoff of 0.45: no slice element sits on it, where single and double precision could
    # decide differently (at 0.5 the elements (+-3, 0) / 6 do).
    cut = dict(fftfreq_cutoff=0.45)
    whole, whole_weight = fp.rasterize_central_slices_3d(*args, return_weight=True, **cut)
    assert whole.dtype == np.complex64 and whole_weight.dtype == np.float32
    want, want_weight, _ = ref_rasterize("h2hc", slices.astype(complex), weights.astype(float), slice_shape,
                                         volume_shape, None, rotation.astype(float), cutoff=0.45)
    # Single precision against double: 8 slice elements of order 1 per voxel at most.
    np.testing.assert_allclose(to_np(whole), want, atol=2e-5)
    np.testing.assert_allclose(to_np(whole_weight), want_weight, atol=2e-5)

    # One slice per block gives the same sums (in another order).
    monkeypatch.setattr(fp, "_BLOCK_ELEMENTS", 1)
    blocked, blocked_weight = fp.rasterize_central_slices_3d(*args, return_weight=True, **cut)
    np.testing.assert_allclose(to_np(blocked), to_np(whole), atol=1e-5)
    np.testing.assert_allclose(to_np(blocked_weight), to_np(whole_weight), atol=1e-5)

    # Adding to a volume: the given arrays are not modified.
    first = ("h2hc", xp.asarray(slices[:2]), xp.asarray(weights[:2]), (2, 6, 6), volume_shape, None,
             xp.asarray(rotation[:2]))
    rest = ("h2hc", xp.asarray(slices[2:]), xp.asarray(weights[2:]), (3, 6, 6), volume_shape, None,
            xp.asarray(rotation[2:]))
    a, a_weight = fp.rasterize_central_slices_3d(*first, return_weight=True, **cut)
    a_copy = to_np(a).copy()
    b, b_weight = fp.rasterize_central_slices_3d(*rest, volume=a, volume_weight=a_weight, **cut)
    np.testing.assert_array_equal(to_np(a), a_copy)
    np.testing.assert_allclose(to_np(b), to_np(whole), atol=1e-5)
    np.testing.assert_allclose(to_np(b_weight), to_np(whole_weight), atol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_rasterize_cpp_remap(xp, dtype):
    """TestXformFourierInsertRasterize.cpp, "remap": the centring of the volume only moves the
    voxels (cutoff 0.45, so nothing reaches the edges)."""
    slice_shape, grid_shape = (20, 64, 64), (128, 128, 128)
    rotation = xp.asarray(np.stack([rotate_y(math.radians(2 * i)) for i in range(20)]).astype(np.float32))
    slices = linspace_half(xp, slice_shape, 1, 10, dtype)
    for centred_layout, plain_layout in (("hc2hc", "hc2h"), ("h2hc", "h2h")):
        a = fp.rasterize_central_slices_3d(centred_layout, slices, None, slice_shape, grid_shape, None, rotation,
                                           fftfreq_cutoff=0.45)
        b = fp.rasterize_central_slices_3d(plain_layout, slices, None, slice_shape, grid_shape, None, rotation,
                                           fftfreq_cutoff=0.45)
        assert a.dtype == dtype
        assert float(abs(a).max()) > 1
        np.testing.assert_allclose(to_np(remap_3d("h2hc", b, grid_shape)), to_np(a), atol=5e-5)  # noa: 5e-5


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rasterize_cpp_weights(xp, rng, dtype):
    """TestXformFourierInsertRasterize.cpp, "weights": weights equal to the values give a weight
    volume equal to the volume."""
    slice_shape, grid_shape = (20, 64, 64), (64, 64, 64)
    rotation = xp.asarray(np.stack([rotate_y(math.radians(2 * i)) for i in range(20)]))
    slices = xp.asarray(rng.uniform(-10, 10, size=(20, 64, 33)).astype(dtype))
    volume, weight = fp.rasterize_central_slices_3d(
        "hc2hc", slices, slices.copy(), slice_shape, grid_shape, None, rotation, return_weight=True,
        fftfreq_cutoff=0.45)
    assert volume.dtype == dtype and weight.dtype == dtype
    np.testing.assert_allclose(to_np(weight), to_np(volume), atol=5e-5)  # noa: 5e-5
    assert float(abs(volume).max()) > 1


# -- insertion by interpolation -------------------------------------------------------------------
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("shapes", [((3, 6, 6), (8, 8, 8)), ((2, 7, 5), (6, 9, 7))])
def test_insert_against_loop_reference(xp, rng, layout, variant, shapes):
    slice_shape, volume_shape = shapes
    options = VARIANTS[variant]
    count = slice_shape[0]
    slices = spectrum(rng, slice_shape)
    weights = rng.uniform(0.5, 2.0, size=slices.shape)
    rotation = rotations(rng, count)
    scaling = scalings(rng, count) if options["scaled"] else None
    want, want_weight = ref_insert(layout, slices, weights, slice_shape, volume_shape, scaling, rotation,
                                   sinc=0.1, blackman=0.3, ews=ews_of(options["radius"]))
    got, got_weight = fp.insert_central_slices_3d(
        layout, xp.asarray(slices), xp.asarray(weights), slice_shape, volume_shape,
        None if scaling is None else xp.asarray(scaling), xp.asarray(rotation),
        return_weight=True, windowed_sinc=(0.1, 0.3), ews_radius=options["radius"])
    assert got.dtype == np.complex128 and got_weight.dtype == np.float64
    np.testing.assert_allclose(to_np(got), want, **TIGHT)
    np.testing.assert_allclose(to_np(got_weight), want_weight, **TIGHT)
    assert np.abs(want).max() > 0.1


@pytest.mark.parametrize("windowed_sinc", [None, (0.05,), (-1.0, 0.4), fp.WindowedSinc(0.2, 0.2)])
def test_insert_window_target_shape_cutoff(xp, rng, windowed_sinc, monkeypatch):
    slice_shape, volume_shape, target = (3, 6, 6), (5, 8, 8), (12, 12, 12)
    slices = spectrum(rng, slice_shape, np.float64)
    rotation = small_tilts(rng, 3)
    sinc, blackman = fp._windowed_sinc_option(windowed_sinc)
    want, want_weight = ref_insert("hc2hc", slices, None, slice_shape, volume_shape, None, rotation,
                                   sinc=sinc, blackman=blackman, cutoff=0.3, target=target)
    monkeypatch.setattr(fp, "_BLOCK_ELEMENTS", 100)  # several slabs of the volume
    got, got_weight = fp.insert_central_slices_3d(
        "hc2hc", xp.asarray(slices), None, slice_shape, volume_shape, None, xp.asarray(rotation),
        return_weight=True, windowed_sinc=windowed_sinc, fftfreq_cutoff=0.3, target_shape=target)
    assert got.dtype == np.float64
    np.testing.assert_allclose(to_np(got), want, **TIGHT)
    np.testing.assert_allclose(to_np(got_weight), want_weight, **TIGHT)
    assert np.abs(want).max() > 0.1


def test_insert_batches_and_adding_to_a_volume(xp, rng):
    """Batch axes: one set of slices per volume, or one set broadcast; one matrix per (b, n)."""
    slice_shape, volume_shape = (2, 3, 6, 6), (2, 6, 6, 6)
    slices = spectrum(rng, slice_shape, np.complex64)
    rotation = small_tilts(rng, 6).reshape(2, 3, 3, 3).astype(np.float32)
    # A cutoff of 0.45: no voxel sits on it, where single and double precision could decide differently.
    options = dict(windowed_sinc=(0.1, 0.25), fftfreq_cutoff=0.45)
    reference = dict(sinc=0.1, blackman=0.25, cutoff=0.45)
    got, got_weight = fp.insert_central_slices_3d(
        "hc2h", xp.asarray(slices), None, slice_shape, volume_shape, None, xp.asarray(rotation),
        return_weight=True, **options)
    assert got.shape == (2, 6, 6, 4) and got.dtype == np.complex64 and got_weight.dtype == np.float32
    for b in range(2):
        want, want_weight = ref_insert("hc2h", slices[b].astype(complex), None, slice_shape[1:], volume_shape[1:],
                                       None, rotation[b].astype(float), **reference)
        # Single precision against double, sums of 3 slices of order 1.
        np.testing.assert_allclose(to_np(got)[b], want, atol=3e-5)
        np.testing.assert_allclose(to_np(got_weight)[b], want_weight, atol=3e-5)

    # One set of slices broadcast to two volumes, with different rotations.
    shared = fp.insert_central_slices_3d(
        "hc2h", xp.asarray(slices[:1]), None, (1, 3, 6, 6), volume_shape, None, xp.asarray(rotation), **options)
    want, _ = ref_insert("hc2h", slices[0].astype(complex), None, slice_shape[1:], volume_shape[1:],
                         None, rotation[1].astype(float), **reference)
    np.testing.assert_allclose(to_np(shared)[1], want, atol=3e-5)
    np.testing.assert_allclose(to_np(shared)[0], to_np(got)[0], atol=1e-6)

    # Adding the slices in two calls.
    first = fp.insert_central_slices_3d(
        "hc2h", xp.asarray(slices[:, :1]), None, (2, 1, 6, 6), volume_shape, None, xp.asarray(rotation[:, :1]),
        return_weight=True, **options)
    both, both_weight = fp.insert_central_slices_3d(
        "hc2h", xp.asarray(slices[:, 1:]), None, (2, 2, 6, 6), volume_shape, None, xp.asarray(rotation[:, 1:]),
        volume=first[0], volume_weight=first[1], **options)
    np.testing.assert_allclose(to_np(both), to_np(got), atol=1e-5)
    np.testing.assert_allclose(to_np(both_weight), to_np(got_weight), atol=1e-5)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("size", [8, 9])
def test_insert_untilted_slice_is_the_central_plane_and_comes_back(xp, rng, layout, size):
    """Known answer: with the default window (one pixel thick) an untilted slice of the size of
    the volume is its central plane, with weight 1, and nothing else; extracting the untilted
    slice of that volume returns the slice. Up to the cutoff."""
    slices_centred, volume_centred = centred(layout)
    shape = (1, size, size)
    slices = spectrum(rng, shape)
    volume, weight = fp.insert_central_slices_3d(
        layout, xp.asarray(slices), None, shape, (size, size, size), None, np.eye(3), return_weight=True)
    volume_np, weight_np = to_np(volume), to_np(weight)
    plane = f2i(0, size, volume_centred)
    expected = np.zeros_like(volume_np)
    inside = np.zeros((size, size // 2 + 1), dtype=bool)
    for y, x in itertools.product(range(size), range(size // 2 + 1)):
        v = i2f(y, size, slices_centred)
        if (v / size) ** 2 + (x / size) ** 2 <= 0.25:
            expected[plane, f2i(v, size, volume_centred), x] = slices[0, y, x]
            inside[y, x] = True
    np.testing.assert_allclose(volume_np, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(weight_np, (expected != 0).astype(float), rtol=1e-12, atol=1e-12)

    back_layout = "2".join(reversed(layout.split("2")))  # the volume is now the input
    back = fp.extract_central_slices_3d(back_layout, volume, None, (size, size, size), shape, None, np.eye(3))
    np.testing.assert_allclose(to_np(back)[0], np.where(inside, slices[0], 0), rtol=1e-12, atol=1e-12)


def test_insert_and_extract_back_at_a_quarter_turn(xp, rng):
    """Known answer: a quarter turn about y maps the grid of a cube onto itself. The slice
    frequency (0, v, u) goes to (-u, v, 0): the slice fills the plane x = 0 of the volume (one
    stored column), and extracting at the same orientation returns it, up to the cutoff."""
    size = 9
    slices = np.fft.rfft2(rng.normal(size=(size, size)))[None]  # "h" layout
    turn = np.array([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]])  # rotate_y(90 degrees): z towards x
    shape, cube = (1, size, size), (size, size, size)
    volume = fp.insert_central_slices_3d(
        "h2h", xp.asarray(slices), None, shape, cube, None, np.ascontiguousarray(turn.T))
    back = fp.extract_central_slices_3d("h2h", volume, None, cube, shape, None, turn)
    inside = np.add.outer(np.fft.fftfreq(size) ** 2, np.fft.rfftfreq(size) ** 2) <= 0.25
    np.testing.assert_allclose(to_np(back)[0], np.where(inside, slices[0], 0), rtol=1e-12, atol=1e-10)
    assert np.abs(to_np(volume)[:, :, 1:]).max() < 1e-12 and np.abs(to_np(volume)[:, :, 0]).max() > 1
    # Control: extracted without the rotation, only the line u = 0 (the tilt axis) is common.
    flat = to_np(fp.extract_central_slices_3d("h2h", volume, None, cube, shape, None, np.eye(3)))[0]
    np.testing.assert_allclose(flat[:, 0], slices[0][:, 0], rtol=1e-12, atol=1e-10)
    assert np.abs(flat[:, 1:]).max() < 1e-12 and np.abs(to_np(back)[0][:, 1:]).max() > 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_insert_cpp_weights(xp, rng, dtype):
    """TestXformFourierInsertInterpolate.cpp, "weights": two volumes, 20 slices each."""
    slice_shape, grid_shape = (2, 20, 64, 64), (2, 64, 64, 64)
    rotation = np.stack([rotate_y(math.radians(2 * i)) for i in range(40)]).reshape(2, 20, 3, 3).astype(np.float32)
    slices = xp.asarray(rng.uniform(-10, 10, size=(2, 20, 64, 33)).astype(dtype))
    volume, weight = fp.insert_central_slices_3d(
        "hc2hc", slices, slices.copy(), slice_shape, grid_shape, None, xp.asarray(rotation), return_weight=True,
        windowed_sinc=(0.02, 0.06), fftfreq_cutoff=0.45)
    assert volume.dtype == dtype and weight.dtype == dtype and volume.shape == (2, 64, 64, 33)
    np.testing.assert_allclose(to_np(weight), to_np(volume), atol=5e-5)  # noa: 5e-5
    assert float(abs(volume).max()) > 1


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_insert_cpp_remap(xp, dtype):
    """TestXformFourierInsertInterpolate.cpp, "texture/remap", the remap part (no textures here)."""
    slice_shape, grid_shape = (15, 64, 64), (128, 128, 128)
    rotation = xp.asarray(np.stack([rotate_y(math.radians(-2.0 * i)) for i in range(15)]).astype(np.float32))
    slices = linspace_half(xp, slice_shape, 1, 10, dtype)
    a = fp.insert_central_slices_3d("hc2hc", slices, None, slice_shape, grid_shape, None, rotation,
                                    windowed_sinc=(0.02, 0.06), fftfreq_cutoff=0.5)
    b = fp.insert_central_slices_3d("hc2h", slices, None, slice_shape, grid_shape, None, rotation,
                                    windowed_sinc=(0.02, 0.06), fftfreq_cutoff=0.5)
    assert a.dtype == dtype and float(abs(a).max()) > 1
    np.testing.assert_allclose(to_np(remap_3d("h2hc", b, grid_shape)), to_np(a), atol=5e-5)  # noa: 5e-5


# -- extraction ---------------------------------------------------------------------------------
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("shapes", [((8, 8, 8), (3, 6, 6)), ((6, 9, 7), (2, 7, 5))])
def test_extract_against_loop_reference(xp, rng, layout, variant, shapes):
    volume_shape, slice_shape = shapes
    options = VARIANTS[variant]
    count = slice_shape[0]
    volume = spectrum(rng, volume_shape)
    weights = rng.uniform(0.5, 2.0, size=volume.shape)
    rotation = rotations(rng, count)
    scaling = scalings(rng, count) if options["scaled"] else None
    want, want_weight = ref_extract(layout, volume, weights, volume_shape, slice_shape, scaling, rotation,
                                    ews=ews_of(options["radius"]))
    got, got_weight = fp.extract_central_slices_3d(
        layout, xp.asarray(volume), xp.asarray(weights), volume_shape, slice_shape,
        None if scaling is None else xp.asarray(scaling), xp.asarray(rotation),
        return_weight=True, ews_radius=options["radius"])
    assert got.dtype == np.complex128 and got_weight.dtype == np.float64
    np.testing.assert_allclose(to_np(got), want, **TIGHT)
    np.testing.assert_allclose(to_np(got_weight), want_weight, **TIGHT)
    assert np.abs(want).max() > 0.1


@pytest.mark.parametrize("w_windowed_sinc", [(0.2, 0.4), (-1.0, 0.25), (0.05, 0.3)])
@pytest.mark.parametrize("with_weights", [False, True])
def test_extract_windowed_against_loop_reference(xp, rng, w_windowed_sinc, with_weights, monkeypatch):
    volume_shape, slice_shape, target = (8, 8, 8), (3, 6, 6), (10, 8, 8)
    volume = spectrum(rng, volume_shape)
    weights = rng.uniform(0.5, 2.0, size=volume.shape) if with_weights else None
    rotation = small_tilts(rng, 3)
    want, want_weight = ref_extract("hc2h", volume, weights, volume_shape, slice_shape, None, rotation,
                                    sinc=w_windowed_sinc[0], blackman=w_windowed_sinc[1], cutoff=0.4, target=target)
    assert ref_blackman_window_size(max(w_windowed_sinc[1], 0.1), 10) > 1  # the windowed form
    monkeypatch.setattr(fp, "_BLOCK_ELEMENTS", 30)  # one slice per block
    got, got_weight = fp.extract_central_slices_3d(
        "hc2h", xp.asarray(volume), None if weights is None else xp.asarray(weights), volume_shape, slice_shape,
        None, xp.asarray(rotation), return_weight=True, w_windowed_sinc=w_windowed_sinc, fftfreq_cutoff=0.4,
        target_shape=target)
    np.testing.assert_allclose(to_np(got), want, **TIGHT)
    np.testing.assert_allclose(to_np(got_weight), want_weight, **TIGHT)
    # The window is not normalised: without volume weights, the slice weight is the sum of the
    # window over the offsets that stay within the cutoff (here, at the zero frequency, all).
    if not with_weights:
        fftfreq_sinc, fftfreq_blackman = (max(c, 0.1) for c in w_windowed_sinc)
        size = ref_blackman_window_size(fftfreq_blackman, 10)
        total = sum(ref_windowed_sinc((s - size // 2) / 10, fftfreq_sinc, fftfreq_blackman) for s in range(size))
        np.testing.assert_allclose(to_np(got_weight)[:, 0, 0], total, rtol=1e-12)
        if w_windowed_sinc == (0.2, 0.4):
            assert total > 1.9  # 1 + 2 * 0.4925 - 2 * 0.0141: far from a normalised window


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", [(8, 8, 8), (7, 9, 5), (5, 6, 8)])
def test_extract_untilted_slice_is_the_central_plane(xp, rng, layout, shape):
    """Known answer, with a cutoff large enough to keep the corners."""
    volume_centred, slices_centred = centred(layout)
    volume = spectrum(rng, shape)
    got = to_np(fp.extract_central_slices_3d(
        layout, xp.asarray(volume), None, shape, (1,) + shape[1:], None, np.eye(3), fftfreq_cutoff=1.0))[0]
    plane = volume[f2i(0, shape[0], volume_centred)]
    if volume_centred != slices_centred:
        plane = np.fft.ifftshift(plane, axes=0) if volume_centred else np.fft.fftshift(plane, axes=0)
    # 1e-12: (v / n) * n is an integer to rounding only, so a neighbour can enter with a weight of 1e-16.
    np.testing.assert_allclose(got, plane, rtol=1e-12, atol=1e-12)
    # With the default cutoff the corners are zero and the rest is unchanged.
    cut = to_np(fp.extract_central_slices_3d(
        layout, xp.asarray(volume), None, shape, (1,) + shape[1:], None, np.eye(3)))[0]
    fy = np.array([i2f(y, shape[1], slices_centred) / shape[1] for y in range(shape[1])])
    fx = np.arange(shape[2] // 2 + 1) / shape[2]
    inside = np.add.outer(fy * fy, fx * fx) <= 0.25
    np.testing.assert_allclose(cut, np.where(inside, plane, 0), rtol=1e-12, atol=1e-12)
    assert not inside.all() and inside.sum() > inside.size // 2


@pytest.mark.parametrize("interp", ["NEAREST", "LINEAR", "CUBIC", "LANCZOS4"])
def test_interpolation_methods_on_the_grid(xp, rng, interp):
    """Methods that interpolate (weight 1 on a sample, 0 on the others, at integer positions)
    return the samples for untilted slices of a power-of-two size, where the positions are
    exact: in extraction, in insertion and in insert-and-extract. Also: a zero Ewald radius
    means flat slices."""
    size = 8
    shape, cube = (1, size, size), (size, size, size)
    volume = spectrum(rng, cube)
    plane = volume[size // 2]
    got = fp.extract_central_slices_3d("hc2hc", xp.asarray(volume), None, cube, shape, None, np.eye(3),
                                       interp=interp, fftfreq_cutoff=1.0, ews_radius=0.0)
    np.testing.assert_allclose(to_np(got)[0], plane, rtol=1e-12, atol=1e-12)
    slices = plane[None]
    inserted = fp.insert_central_slices_3d("hc2hc", xp.asarray(slices), None, shape, cube, None, np.eye(3),
                                           interp=interp, fftfreq_cutoff=1.0, ews_radius=(0.0, 0.0))
    np.testing.assert_allclose(to_np(inserted)[size // 2], plane, rtol=1e-12, atol=1e-12)
    assert np.abs(np.delete(to_np(inserted), size // 2, axis=0)).max() < 1e-12
    direct = fp.insert_and_extract_central_slices_3d(
        "hc2hc", xp.asarray(slices), None, shape, shape, None, np.eye(3), None, np.eye(3), interp=interp,
        fftfreq_cutoff=1.0)
    np.testing.assert_allclose(to_np(direct)[0], plane, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(8, 8, 8), (6, 7, 9)])
def test_extract_fourier_slice_theorem(xp, rng, shape):
    """Known answer: the untilted central slice of the spectrum of a volume is the spectrum of
    its projection along z (unnormalised transforms)."""
    volume = rng.normal(size=shape)
    spectrum_3d = np.fft.rfftn(volume)
    projection = np.fft.rfft2(volume.sum(axis=0))
    got = to_np(fp.extract_central_slices_3d(
        "h2h", xp.asarray(spectrum_3d), None, shape, (1,) + shape[1:], None, np.eye(3), fftfreq_cutoff=1.0))[0]
    np.testing.assert_allclose(got, projection, rtol=1e-12, atol=1e-10)
    # A quarter turn about y of a cube: the projection along x (the slice (0, v, u) is read at (-u, v, 0)).
    if shape[0] == shape[2]:
        turn = np.array([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]])
        got = to_np(fp.extract_central_slices_3d(
            "h2h", xp.asarray(spectrum_3d), None, shape, (1,) + shape[1:], None, turn, fftfreq_cutoff=1.0))[0]
        # F(-u, v, 0) over (z, y), with u along the output x: the spectrum of sum_x volume[z, y]
        # with z reversed (the frequency along z is -u), transposed to (y, z).
        along_x = volume.sum(axis=2)  # (z, y)
        want = np.fft.fft2(along_x)  # (kz, ky)
        size = shape[0]
        want = np.array([[want[(-u) % size, v] for u in range(size // 2 + 1)] for v in range(shape[1])])
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-10)
    # Control: read as a centred volume, the slice is another plane.
    wrong = to_np(fp.extract_central_slices_3d(
        "hc2h", xp.asarray(spectrum_3d), None, shape, (1,) + shape[1:], None, np.eye(3), fftfreq_cutoff=1.0))[0]
    assert np.abs(wrong - projection).max() > 1


def test_extract_batches_and_single_precision(xp, rng):
    volume_shape, slice_shape = (1, 1, 6, 6, 6), (2, 3, 2, 6, 6)
    volume = spectrum(rng, volume_shape, np.complex64)
    rotation = small_tilts(rng, 12).reshape(2, 3, 2, 3, 3).astype(np.float32)
    got, got_weight = fp.extract_central_slices_3d(
        "hc2hc", xp.asarray(volume), None, volume_shape, slice_shape, None, xp.asarray(rotation),
        return_weight=True, fftfreq_cutoff=0.45)
    assert got.shape == (2, 3, 2, 6, 4) and got.dtype == np.complex64 and got_weight.dtype == np.float32
    for a, b in itertools.product(range(2), range(3)):
        want, want_weight = ref_extract("hc2hc", volume[0, 0].astype(complex), None, (6, 6, 6), (2, 6, 6), None,
                                        rotation[a, b].astype(float), cutoff=0.45)
        np.testing.assert_allclose(to_np(got)[a, b], want, atol=2e-5)  # single precision, values of order 1
        np.testing.assert_array_equal(to_np(got_weight)[a, b], want_weight)
    # Two volumes, one per leading batch element.
    volumes = spectrum(rng, (2, 1, 6, 6, 6), np.complex64)
    pair = to_np(fp.extract_central_slices_3d(
        "hc2hc", xp.asarray(volumes), None, (2, 1, 6, 6, 6), slice_shape, None, xp.asarray(rotation),
        fftfreq_cutoff=0.45))
    want, _ = ref_extract("hc2hc", volumes[1, 0].astype(complex), None, (6, 6, 6), (2, 6, 6), None,
                          rotation[1, 2].astype(float), cutoff=0.45)
    np.testing.assert_allclose(pair[1, 2], want, atol=2e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_extract_cpp_remap(xp, dtype):
    """TestXformFourierExtract.cpp, "using texture API and remap", the remap part: 5 x 3 x 10
    slices of one volume."""
    slice_shape, grid_shape = (5, 3, 10, 64, 64), (1, 1, 64, 64, 64)  # noa: 128; 64 keeps the run short
    rotation = np.stack([rotate_y(math.radians(2.0 * i)) for i in range(150)]).reshape(5, 3, 10, 3, 3)
    rotation = xp.asarray(rotation.astype(np.float32))
    grid = linspace_half(xp, grid_shape, -50, 50, dtype)
    a = fp.extract_central_slices_3d("hc2hc", grid, None, grid_shape, slice_shape, None, rotation,
                                     fftfreq_cutoff=0.45)
    b = fp.extract_central_slices_3d("hc2h", grid, None, grid_shape, slice_shape, None, rotation,
                                     fftfreq_cutoff=0.45)
    assert a.dtype == dtype and a.shape == (5, 3, 10, 64, 33) and float(abs(a).max()) > 1
    np.testing.assert_allclose(to_np(remap_2d("h2hc", b, slice_shape)), to_np(a), atol=5e-5)  # noa: 5e-5


# -- insertion and extraction ---------------------------------------------------------------------
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("shapes", [((3, 6, 6), (2, 8, 8)), ((2, 7, 5), (2, 6, 9))])
def test_insert_and_extract_against_loop_reference(xp, rng, layout, variant, shapes):
    input_shape, output_shape = shapes
    options = VARIANTS[variant]
    slices = spectrum(rng, input_shape)
    weights = rng.uniform(0.5, 2.0, size=slices.shape)
    input_rotation = small_tilts(rng, input_shape[0])
    output_rotation = small_tilts(rng, output_shape[0])
    input_scaling = scalings(rng, input_shape[0]) if options["scaled"] else None
    output_scaling = scalings(rng, output_shape[0]) if options["scaled"] else None
    want, want_weight = ref_insert_extract(
        layout, slices, weights, input_shape, output_shape, input_scaling, input_rotation, output_scaling,
        output_rotation, input_sinc=(0.1, 0.3), ews=ews_of(options["radius"]))
    asarray = lambda a: None if a is None else xp.asarray(a)  # noqa: E731
    got, got_weight = fp.insert_and_extract_central_slices_3d(
        layout, xp.asarray(slices), xp.asarray(weights), input_shape, output_shape,
        asarray(input_scaling), xp.asarray(input_rotation), asarray(output_scaling), xp.asarray(output_rotation),
        return_weight=True, input_windowed_sinc=(0.1, 0.3), ews_radius=options["radius"])
    assert got.dtype == np.complex128 and got_weight.dtype == np.float64
    np.testing.assert_allclose(to_np(got), want, **TIGHT)
    np.testing.assert_allclose(to_np(got_weight), want_weight, **TIGHT)
    assert np.abs(want).max() > 0.1


@pytest.mark.parametrize("case", ["correct_weights", "add_to_output", "w_window", "w_window+add", "cutoff"])
def test_insert_and_extract_options_against_loop_reference(xp, rng, case, monkeypatch):
    input_shape, output_shape = (4, 6, 6), (3, 8, 8)
    slices = spectrum(rng, input_shape)
    input_rotation = small_tilts(rng, 4, 0.2)
    output_rotation = small_tilts(rng, 3, 0.2)
    existing = spectrum(rng, output_shape)
    existing_weight = rng.uniform(0.5, 2.0, size=existing.shape)
    reference, options = {}, {}
    if case == "correct_weights":
        reference, options = dict(correct_weights=True), dict(correct_weights=True)
    if "add" in case:
        reference["add_to"] = (existing, existing_weight)
        options.update(add_to_output=True, output_slice=xp.asarray(existing),
                       output_weight=xp.asarray(existing_weight))
    if "w_window" in case:
        reference["w_sinc"] = (0.2, 0.45)
        options["w_windowed_sinc"] = (0.2, 0.45)
    if case == "cutoff":
        reference["cutoff"], options["fftfreq_cutoff"] = 0.3, 0.3
    want, want_weight = ref_insert_extract(
        "hc2hc", slices, None, input_shape, output_shape, None, input_rotation, None, output_rotation,
        input_sinc=(0.15, 0.4), **reference)
    monkeypatch.setattr(fp, "_BLOCK_ELEMENTS", 50)  # one output slice per block
    got, got_weight = fp.insert_and_extract_central_slices_3d(
        "hc2hc", xp.asarray(slices), None, input_shape, output_shape, None, xp.asarray(input_rotation),
        None, xp.asarray(output_rotation), return_weight=True, input_windowed_sinc=(0.15, 0.4), **options)
    np.testing.assert_allclose(to_np(got), want, **TIGHT)
    np.testing.assert_allclose(to_np(got_weight), want_weight, **TIGHT)
    if "add" in case:  # the arrays to add to are not modified
        np.testing.assert_array_equal(to_np(options["output_slice"]), existing)
    if case == "correct_weights":  # control: the weights overlap here, so the correction acts
        plain, _ = ref_insert_extract(
            "hc2hc", slices, None, input_shape, output_shape, None, input_rotation, None, output_rotation,
            input_sinc=(0.15, 0.4))
        assert np.abs(plain - want).max() > 0.1 and want_weight.max() > 1.5


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("size", [8, 9])
def test_insert_and_extract_untilted_returns_the_input(xp, rng, layout, size):
    """Known answer: one untilted input slice, one untilted output slice of the same size: the
    output is the input up to the cutoff, with weight 1; two copies of the input give twice the
    slice with weight 2, and the slice again with correct_weights."""
    input_centred, output_centred = centred(layout)
    shape = (1, size, size)
    slices = spectrum(rng, shape)
    got, got_weight = fp.insert_and_extract_central_slices_3d(
        layout, xp.asarray(slices), None, shape, shape, None, np.eye(3), None, np.eye(3), return_weight=True)
    fy = np.array([i2f(y, size, output_centred) / size for y in range(size)])
    inside = np.add.outer(fy * fy, (np.arange(size // 2 + 1) / size) ** 2) <= 0.25
    plane = slices[0]
    if input_centred != output_centred:
        plane = np.fft.ifftshift(plane, axes=0) if input_centred else np.fft.fftshift(plane, axes=0)
    np.testing.assert_allclose(to_np(got)[0], np.where(inside, plane, 0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_np(got_weight)[0], inside.astype(float), rtol=1e-12, atol=1e-12)

    twice = np.concatenate([slices, slices])
    summed, summed_weight = fp.insert_and_extract_central_slices_3d(
        layout, xp.asarray(twice), None, (2, size, size), shape, None, np.eye(3), None, np.eye(3),
        return_weight=True)
    np.testing.assert_allclose(to_np(summed)[0], 2 * np.where(inside, plane, 0), rtol=1e-12, atol=1e-12)
    corrected, corrected_weight = fp.insert_and_extract_central_slices_3d(
        layout, xp.asarray(twice), None, (2, size, size), shape, None, np.eye(3), None, np.eye(3),
        return_weight=True, correct_weights=True)
    np.testing.assert_allclose(to_np(corrected)[0], np.where(inside, plane, 0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_np(corrected_weight)[0], 2 * inside.astype(float), rtol=1e-12, atol=1e-12)


def test_insert_and_extract_agrees_with_insert_then_extract_on_the_grid(xp, rng):
    """With untilted input and output slices and a thin input window, the virtual volume is
    sampled on the planes of a real volume of the same depth: inserting in a volume and
    extracting from it gives the same slice."""
    size = 9
    shape, cube = (1, size, size), (size, size, size)
    slices = spectrum(rng, shape)
    direct = fp.insert_and_extract_central_slices_3d(
        "hc2hc", xp.asarray(slices), None, shape, shape, None, np.eye(3), None, np.eye(3))
    volume = fp.insert_central_slices_3d("hc2hc", xp.asarray(slices), None, shape, cube, None, np.eye(3))
    two_steps = fp.extract_central_slices_3d("hc2hc", volume, None, cube, shape, None, np.eye(3))
    np.testing.assert_allclose(to_np(direct), to_np(two_steps), rtol=1e-12, atol=1e-12)
    assert np.abs(to_np(direct)).max() > 0.5


def test_insert_and_extract_batches_and_single_precision(xp, rng):
    input_shape, output_shape = (2, 3, 6, 6), (2, 2, 8, 8)
    slices = spectrum(rng, input_shape, np.complex64)
    weights = rng.uniform(0.5, 2.0, size=slices.shape).astype(np.float32)
    input_rotation = small_tilts(rng, 6, 0.2).reshape(2, 3, 3, 3).astype(np.float32)
    output_rotation = small_tilts(rng, 4, 0.2).reshape(2, 2, 3, 3).astype(np.float32)
    # A cutoff of 0.45: no output element sits on it, where single and double precision could decide differently.
    got, got_weight = fp.insert_and_extract_central_slices_3d(
        "h2hc", xp.asarray(slices), xp.asarray(weights), input_shape, output_shape, None,
        xp.asarray(input_rotation), None, xp.asarray(output_rotation), return_weight=True,
        input_windowed_sinc=(0.15, 0.4), fftfreq_cutoff=0.45)
    assert got.shape == (2, 2, 8, 5) and got.dtype == np.complex64 and got_weight.dtype == np.float32
    for b in range(2):
        want, want_weight = ref_insert_extract(
            "h2hc", slices[b].astype(complex), weights[b].astype(float), input_shape[1:], output_shape[1:], None,
            input_rotation[b].astype(float), None, output_rotation[b].astype(float), input_sinc=(0.15, 0.4),
            cutoff=0.45)
        # Single precision against double: sums of 3 slices of order 1, weights of order 1.
        np.testing.assert_allclose(to_np(got)[b], want, atol=5e-5)
        np.testing.assert_allclose(to_np(got_weight)[b], want_weight, atol=5e-5)
    # One set of input slices broadcast to the two output batches.
    shared = fp.insert_and_extract_central_slices_3d(
        "h2hc", xp.asarray(slices[1:]), None, (1, 3, 6, 6), output_shape, None,
        xp.asarray(input_rotation[1]), None, xp.asarray(output_rotation), input_windowed_sinc=(0.15, 0.4),
        fftfreq_cutoff=0.45)
    want, _ = ref_insert_extract(
        "h2hc", slices[1].astype(complex), None, input_shape[1:], output_shape[1:], None,
        input_rotation[1].astype(float), None, output_rotation[0].astype(float), input_sinc=(0.15, 0.4),
        cutoff=0.45)
    np.testing.assert_allclose(to_np(shared)[0], want, atol=5e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_insert_and_extract_cpp_remap(xp, dtype):
    """TestXformFourierInsertInterpolateExtract.cpp, "texture/remap", the remap part.

    noa's shapes are (10, 2, 256, 256) in and (3, 2, 256, 256) out: 10 batches of 2 input slices
    for 3 batches of 2 output slices. Its operator reads the input batch of the same index, so
    only the first 3 input batches (and their matrices) are used; they are what is passed here.
    """
    input_shape, output_shape = (3, 2, 256, 256), (3, 2, 256, 256)
    all_inputs = linspace_half(xp, (10, 2, 256, 256), -50, 50, dtype)
    input_rotation = np.stack([rotate_y(math.radians(-2.0 * i)) for i in range(20)]).reshape(10, 2, 3, 3)
    output_rotation = np.stack([rotate_y(math.radians(2.0 * i + 1)) for i in range(6)]).reshape(3, 2, 3, 3)
    input_rotation = xp.asarray(input_rotation[:3].astype(np.float32))
    output_rotation = xp.asarray(output_rotation.astype(np.float32))
    options = dict(input_windowed_sinc=(0.01,), fftfreq_cutoff=0.8)
    a = fp.insert_and_extract_central_slices_3d(
        "hc2hc", all_inputs[:3], None, input_shape, output_shape, None, input_rotation, None, output_rotation,
        **options)
    b = fp.insert_and_extract_central_slices_3d(
        "hc2h", all_inputs[:3], None, input_shape, output_shape, None, input_rotation, None, output_rotation,
        **options)
    assert a.dtype == dtype and float(abs(a).max()) > 1
    np.testing.assert_allclose(to_np(remap_2d("h2hc", b, output_shape)), to_np(a), atol=5e-5)  # noa: 5e-5


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_insert_and_extract_cpp_weights(xp, rng, dtype):
    """TestXformFourierInsertInterpolateExtract.cpp, "weights"."""
    input_shape, output_shape = (20, 256, 256), (5, 256, 256)
    input_rotation = xp.asarray(
        np.stack([rotate_y(math.radians(-2.0 * i)) for i in range(20)]).astype(np.float32))
    output_rotation = xp.asarray(
        np.stack([rotate_y(math.radians(2.0 * i + 1)) for i in range(5)]).astype(np.float32))
    slices = xp.asarray(rng.uniform(-10, 10, size=(20, 256, 129)).astype(dtype))
    out, weight = fp.insert_and_extract_central_slices_3d(
        "hc2hc", slices, slices.copy(), input_shape, output_shape, None, input_rotation, None, output_rotation,
        return_weight=True, input_windowed_sinc=(0.01,), fftfreq_cutoff=0.8)
    assert out.dtype == dtype and weight.dtype == dtype
    np.testing.assert_allclose(to_np(weight), to_np(out), atol=5e-5)  # noa: 5e-5
    assert float(abs(out).max()) > 1
