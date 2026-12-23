# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/FourierProject.hpp.
"""Central slices of 3-D spectra: rasterisation, insertion, extraction, and insert-and-extract.

All four functions work on **half** spectra (rFFT). The layout names the centring of the input
and of the output, e.g. ``"hc2h"``; only ``h2h``, ``h2hc``, ``hc2h`` and ``hc2hc`` are accepted,
as in noa. Slices are ``(B.., N, H, W // 2 + 1)``, volumes ``(B.., D, H, W // 2 + 1)``, and the
``*_shape`` arguments are the logical shapes (the shapes of the real-space arrays), batch axes
included.

Geometry, in normalised frequencies (cycles per pixel, ``(z, y, x)`` order). A slice frequency
``(v, u)`` and the frequency ``f`` of the volume it belongs to are related by

    slice to volume:  f = fwd_rotation @ (ews(s), s),      s = inv_scaling @ (v, u)
    volume to slice:  r = inv_rotation @ f,  (v, u) = fwd_scaling @ (r_y, r_x),
                      distance of f from the slice along its normal: r_z - ews((r_y, r_x))

with ``ews(s) = s_y**2 / (2 * radius_y) + s_x**2 / (2 * radius_x)`` the curvature of the Ewald
sphere in the small-angle approximation (0 without ``ews_radius``). ``rasterize_central_slices_3d``
and ``extract_central_slices_3d`` use the first form (inverse scaling, forward rotation);
``insert_central_slices_3d`` uses the second (forward scaling, inverse rotation);
``insert_and_extract_central_slices_3d`` uses the second for its input slices and the first for
its output slices. Because frequencies are normalised, slices and volumes of different sizes are
mapped onto each other without any other parameter; ``target_shape`` replaces the shape of the
volume in that mapping.

Precision, as in noa: the dtype of the rotation matrices (float32, or else float64) is the
precision of the frequency arithmetic and of the windows; values and weights are accumulated in
the precision of the data.

What differs from the C++ (see also the README of the package):

- No output arguments. Functions return new arrays; the arrays noa adds to are passed with
  ``volume=``/``volume_weight=`` (or ``output_slice=``/``output_weight=``) and are not modified.
  Weights are computed and returned when ``return_weight=True`` or when an array of weights to
  add to is given.
- The output has the dtype of the input (no "complex in, real out" power-spectrum form).
- Inputs are arrays or textures (:class:`~noa_python.xform.Texture`, ``Border.ZERO``; its method
  is used). The volume of the extraction may be a texture that the GPU hardware reads; the slices
  of the insertions may be a texture only when the hardware does not read it, and the
  rasterisation takes arrays. Single values are not ported. Rotations are matrices: quaternions
  are not ported.
- Batch axes of size 1 of the inputs are broadcast to those of the output, and the matrices are
  broadcast to ``(B.., N)``; anything else is refused (noa does not check and reads out of bounds).
- An Ewald-sphere radius with exactly one zero component raises ``NotImplementedError`` (in noa
  it makes the curvature infinite).
"""
from __future__ import annotations

import builtins
import math
from typing import NamedTuple, Sequence

import numpy as np

from ..backend import array_namespace, is_cupy, real_dtype
from ..fft.frequency import frequency2index, index2frequency, rfft_shape
from ..fft.layout import Layout
from .interpolation import Interp
from .interpolation_spectrum import interpolate_spectrum

# Number of elements (slice pixels, voxels or output pixels) processed at once.
_BLOCK_ELEMENTS = 1 << 20

_slice = builtins.slice  # `slice` is a parameter name of two functions, as in noa


class WindowedSinc(NamedTuple):
    """noa ``WindowedSinc``: a sinc with its first zero at ``fftfreq_sinc``, under a Blackman
    window that reaches zero at ``fftfreq_blackman`` (cycles per pixel). Both are clamped from
    below to one pixel of the volume, so the default (-1, -1) is a slice one pixel thick."""

    fftfreq_sinc: float = -1.0
    fftfreq_blackman: float = -1.0


# -- arguments ----------------------------------------------------------------------------------
def _is_array(a) -> bool:
    return hasattr(a, "dtype") and hasattr(a, "shape")


def _unwrap(name: str, data, interp, *, hardware: bool):
    """``(data, interp)`` of an array or a texture. A texture brings its own method and must have
    ``Border.ZERO``; its array is returned unless the hardware reads it, which only the functions
    that say so (``hardware=True``) accept."""
    if not getattr(data, "_is_texture", False):
        return data, Interp.parse(interp)
    data.require_zero_border()
    if not data.is_hardware:
        return data.array, data.interp
    if not hardware:
        raise NotImplementedError(
            f"{name}: a texture read by the hardware is not supported here; pass the array, or a texture "
            "with a method that is not a _FAST one"
        )
    return data, data.interp


def _half_layout(layout) -> Layout:
    layout = Layout.parse(layout)
    if not layout.is_hx2hx:
        raise ValueError(f"the layout should be h2h, h2hc, hc2h or hc2hc, but got {layout}")
    return layout


def _windowed_sinc_option(value) -> WindowedSinc:
    if value is None:
        return WindowedSinc()
    if isinstance(value, WindowedSinc):
        return value
    if np.isscalar(value):
        return WindowedSinc(float(value))
    values = [float(v) for v in value]
    if not 1 <= len(values) <= 2:
        raise ValueError("a windowed-sinc is (fftfreq_sinc[, fftfreq_blackman])")
    return WindowedSinc(*values)


def _shapes(first: Sequence[int], second: Sequence[int], what: str):
    first = tuple(int(s) for s in first)
    second = tuple(int(s) for s in second)
    if len(first) != len(second) or len(first) < 3:
        raise ValueError(f"{what} should have the same number of entries, 3 or more, but got {first} and {second}")
    if any(s <= 0 for s in first + second):
        raise ValueError(f"shapes should be positive, but got {first} and {second}")
    return first, second


def _check_spectrum(name: str, array, logical: tuple[int, ...]):
    if not _is_array(array):
        raise TypeError(f"{name} should be a NumPy or CuPy array (single values are not ported)")
    if array.dtype.kind not in "fc":
        raise TypeError(f"{name} should be float32/64 or complex64/128, but got {array.dtype}")
    real_dtype(array.dtype)
    if tuple(int(s) for s in array.shape) != rfft_shape(logical):
        raise ValueError(
            f"the shape of {name}, {tuple(array.shape)}, is not the half shape {rfft_shape(logical)} "
            f"of the logical shape {logical}"
        )


def _check_weight(name: str, weight, reference, reference_name: str, xp):
    if weight is None:
        return
    if not _is_array(weight) or array_namespace(weight) is not xp:
        raise TypeError(f"{name} should be an array of the same kind as {reference_name} (NumPy or CuPy)")
    if weight.dtype.kind != "f":
        raise TypeError(f"{name} should be float32 or float64, but got {weight.dtype}")
    if tuple(weight.shape) != tuple(reference.shape):
        raise ValueError(f"{name} should have the shape of {reference_name}, {tuple(reference.shape)}, "
                         f"but got {tuple(weight.shape)}")


def _check_broadcast(what: str, source: tuple[int, ...], destination: tuple[int, ...]):
    if any(s != 1 and s != d for s, d in zip(source, destination)):
        raise ValueError(f"the batch axes of {what}, {source}, do not broadcast to {destination}")


def _source_index(index: tuple[int, ...], source: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(0 if n == 1 else i for i, n in zip(index, source))


def _coordinate_type(*rotations):
    """float32 if every rotation is given in float32, else float64."""
    single = all(_is_array(r) and r.dtype == np.float32 for r in rotations)
    return np.float32 if single else np.float64


def _matrices(xp, matrices, n: int, lead: tuple[int, ...], name: str, ct):
    """The matrices as an array ``lead + (n, n)`` of the coordinate type, where the work runs."""
    if matrices is None:
        return None
    if is_cupy(matrices):
        if xp is np:
            raise TypeError("NumPy and CuPy arrays cannot be mixed in one call")
        m = matrices
    else:
        m = np.asarray(matrices)
        if xp is not np:
            # A single matrix is a parameter, like noa's Mat, and may live on the host.
            if m.ndim != 2:
                raise TypeError(f"an array of matrices ({name}) should be a CuPy array, like the input")
            m = xp.asarray(m)
    if m.ndim < 2 or tuple(m.shape[-2:]) != (n, n):
        raise ValueError(f"{name} should be {n}x{n} matrices, but got shape {tuple(m.shape)}")
    m = m.astype(ct, copy=False)
    try:
        return xp.broadcast_to(m, lead + (n, n))
    except ValueError:
        raise ValueError(f"{name}, of shape {tuple(m.shape)}, does not broadcast to {lead + (n, n)}") from None


def _ews_inverse_diameter(ews_radius, ct):
    """``1 / (2 * radius)`` for (y, x), or None when there is no curvature."""
    if ews_radius is None:
        return None
    radius = np.asarray(ews_radius, dtype=np.float64).reshape(-1)
    if radius.size == 1:
        radius = np.repeat(radius, 2)
    if radius.size != 2:
        raise ValueError("ews_radius should be one value or the two (y, x) values")
    if not np.any(radius != 0):
        return None  # noa: {0, 0}, the slices are projections
    # An axis with a radius of zero has no curvature.
    return tuple(ct(1) / (ct(2) * r) if r != 0 else ct(0) for r in radius.astype(ct))


def _target_shape(target_shape, grid: tuple[int, int, int]) -> tuple[int, int, int]:
    if target_shape is None:
        return grid
    target = tuple(int(s) for s in target_shape)
    if len(target) != 3:
        raise ValueError(f"target_shape should have three entries (D, H, W), but got {target}")
    return grid if any(s == 0 for s in target) else target  # noa: the shape of the volume as backup


def _cutoff_squared(fftfreq_cutoff, ct):
    cutoff = max(ct(fftfreq_cutoff), ct(0))  # not clamped to 0.5, as in noa
    return cutoff * cutoff


def _output_arrays(xp, existing, existing_weight, shape, dtype, return_weight, names):
    """New output arrays: zeros, or copies of the arrays to add to."""
    with_weight = bool(return_weight) or existing_weight is not None
    if existing is None:
        out = xp.zeros(shape, dtype=dtype)
    else:
        if not _is_array(existing) or array_namespace(existing) is not xp:
            raise TypeError(f"{names[0]} should be an array of the same kind as the input (NumPy or CuPy)")
        if tuple(existing.shape) != tuple(shape):
            raise ValueError(f"{names[0]} should have shape {tuple(shape)}, but got {tuple(existing.shape)}")
        if existing.dtype != dtype:
            raise TypeError(f"{names[0]} should have the dtype of the input, {dtype}, but got {existing.dtype}")
        out = existing.copy()
    weight = None
    if with_weight:
        if existing_weight is None:
            weight = xp.zeros(shape, dtype=real_dtype(dtype))
        else:
            _check_weight(names[1], existing_weight, out, names[0], xp)
            weight = existing_weight.copy()
    return out, weight


def _flat_batch_index(xp, source: tuple[int, ...], destination: tuple[int, ...]):
    """For every element of the batch ``destination``, the flat index of the element of ``source`` it reads."""
    index = np.arange(int(np.prod(source, dtype=np.int64)), dtype=np.int64).reshape(source)
    return xp.asarray(np.broadcast_to(index, destination).copy())


# -- geometry -----------------------------------------------------------------------------------
def _element(matrices, r: int, c: int, trailing: int):
    """Element (r, c) of ``(L.., n, n)`` matrices as ``(L.., 1 * trailing)``."""
    e = matrices[..., r, c]
    return e.reshape(tuple(e.shape) + (1,) * trailing)


def _slice2grid(fy, fx, scaling, rotation, ews, trailing: int):
    """noa ``fourier_slice2grid``: slice frequency (fy, fx) to volume frequency (z, y, x).

    The scaling is applied first, then the curvature, then the rotation. Dot products are left
    folds, as noa's.
    """
    if scaling is not None:
        fy, fx = (
            _element(scaling, 0, 0, trailing) * fy + _element(scaling, 0, 1, trailing) * fx,
            _element(scaling, 1, 0, trailing) * fy + _element(scaling, 1, 1, trailing) * fx,
        )
    out = []
    if ews is None:
        for r in range(3):  # the z component of the slice frequency is 0
            out.append(_element(rotation, r, 1, trailing) * fy + _element(rotation, r, 2, trailing) * fx)
    else:
        fz = (ews[0] * fy) * fy + (ews[1] * fx) * fx
        for r in range(3):
            out.append(
                _element(rotation, r, 0, trailing) * fz
                + _element(rotation, r, 1, trailing) * fy
                + _element(rotation, r, 2, trailing) * fx
            )
    return out


def _rotated_component(rotation, r: int, fz, fy, fx):
    """Row ``r`` of one 3x3 matrix times (fz, fy, fx)."""
    return rotation[r, 0] * fz + rotation[r, 1] * fy + rotation[r, 2] * fx


def _windowed_sinc(xp, fftfreq, fftfreq_sinc, fftfreq_blackman):
    """noa ``windowed_sinc``, for ``|fftfreq| <= fftfreq_blackman``."""
    ct = fftfreq.dtype.type
    x = fftfreq * ct(np.pi)
    a = x / fftfreq_sinc
    is_zero = a == 0
    safe = xp.where(is_zero, xp.ones_like(a), a)
    sinc = xp.where(is_zero, xp.ones_like(a), xp.sin(safe) / safe)
    b = x / fftfreq_blackman
    blackman = ct(0.42) + ct(0.5) * xp.cos(b) + ct(0.08) * xp.cos(ct(2) * b)
    return sinc * blackman


def _windowed_sinc_scalar(offset, fftfreq_sinc, fftfreq_blackman):
    return _windowed_sinc(np, np.asarray(offset), fftfreq_sinc, fftfreq_blackman)[()]


def _blackman_window_size(fftfreq_blackman, spectrum_size) -> int:
    """noa ``blackman_window_size``: the odd number of samples, along the depth of the volume,
    of a Blackman window that reaches zero at ``fftfreq_blackman`` (the two zero ends excluded)."""
    samples = float(spectrum_size) * float(fftfreq_blackman)  # in double precision, as in noa
    difference = abs(samples - 1.0)
    if math.isfinite(difference) and difference <= 1e-6:  # noa::allclose(samples, 1.)
        samples = 1.0
    else:
        samples = math.ceil(samples)
    count = max(1, int(samples))
    return 2 * count + 1 - 2


def _scatter_add(xp, flat, index, values):
    """``flat[index] += values`` with repeated indices accumulated."""
    if xp is np:
        np.add.at(flat, index, values)
        return
    if flat.dtype.kind == "c":  # as two real scatters, on a real view of the complex array
        real = real_dtype(flat.dtype)
        view = flat.view(real)
        xp.add.at(view, 2 * index, values.real)
        xp.add.at(view, 2 * index + 1, values.imag)
    else:
        xp.add.at(flat, index, values)


# -- rasterisation ------------------------------------------------------------------------------
def rasterize_central_slices_3d(
    layout: Layout | str,
    slice,
    slice_weight,
    slice_shape: Sequence[int],
    volume_shape: Sequence[int],
    inv_scaling,
    fwd_rotation,
    *,
    volume=None,
    volume_weight=None,
    return_weight: bool = False,
    fftfreq_cutoff: float = 0.5,
    target_shape: Sequence[int] | None = None,
    ews_radius=None,
):
    """Insert central slices in a volume by trilinear rasterisation (noa ``rasterize_central_slices_3d``).

    Every stored element of every slice is spread over the 2x2x2 voxels around its position in
    the volume, with trilinear weights that sum to 1. It is fast and not very accurate; it is
    meant for many slices, where the errors average out.

    Parameters
    ----------
    layout:
        Centring of the slices (input) and of the volume (output): ``h2h``, ``h2hc``, ``hc2h``
        or ``hc2hc``.
    slice:
        ``(N, H, W // 2 + 1)`` half spectra of the slices, float32/64 or complex64/128.
    slice_weight:
        ``(N, H, W // 2 + 1)`` real weights of the slice elements, or None for ones. Only read
        when weights are returned.
    slice_shape:
        Logical shape ``(N, H, W)`` of the slices.
    volume_shape:
        Logical shape ``(D, H, W)`` of the volume. noa's rasterisation takes no batch axes.
    inv_scaling:
        2x2 ``(y, x)`` inverse scaling matrix applied to the slice frequencies before the
        rotation: one matrix, ``(N, 2, 2)``, or None.
    fwd_rotation:
        3x3 ``(z, y, x)`` forward rotation matrices, one or ``(N, 3, 3)``: the slice frequency
        ``(0, v, u)`` goes to ``fwd_rotation @ (0, v, u)`` in the volume. Their dtype (float32,
        or else float64) is the precision of the coordinates.
    volume, volume_weight:
        Arrays ``(D, H, W // 2 + 1)`` to add to (they are not modified); None for zeros.
    return_weight:
        Return ``(volume, volume_weight)``. Implied when ``volume_weight`` is given.
    fftfreq_cutoff:
        Slice elements whose frequency in the volume is beyond this (cycles per pixel) are not
        inserted. Not clamped to 0.5.
    target_shape:
        ``(D, H, W)`` used in place of ``volume_shape`` to turn normalised frequencies into
        voxels (None, or any zero entry: the volume's).
    ews_radius:
        Radius of the Ewald sphere in 1/pixels (pixel size / wavelength), one value or (y, x);
        None or zeros for flat slices, and a zero along one axis for no curvature along that axis.
        A negative radius gives the other side of the sphere.

    Returns
    -------
    The volume, of the dtype of ``slice``; with weights, ``(volume, volume_weight)``.

    Notes
    -----
    - A frequency with ``x < 0`` is inserted as its Hermitian mate (negated, conjugated). An
      element whose window starts on the column ``x = 0`` is also added, conjugated, at the
      mirrored ``(-z, -y)`` positions of that column, so the plane stays Hermitian.
    - **Edges, as in noa.** Along ``z`` and ``y`` a voxel frequency ``k`` is turned into an index
      and kept if the index is inside the axis. With a centred volume the index is ``k + n // 2``,
      so frequencies beyond the axis are dropped. With a non-centred volume it is ``k`` or
      ``k + n`` for a negative ``k``, so ``+n / 2`` (even ``n``) is stored at Nyquist, and
      what spills over an edge wraps onto the other end of the axis (for an odd ``n``,
      ``(n + 1) / 2`` lands on ``-(n - 1) / 2``). The two layouts therefore differ at the edges.
    - **Last column.** What falls beyond the ``W // 2 + 1`` stored columns is discarded, as in noa.
    - Values are accumulated in the precision of the data, one element at a time on NumPy.
    """
    layout = _half_layout(layout)
    slice_shape, volume_shape = _shapes(slice_shape, volume_shape, "slice_shape and volume_shape")
    if len(slice_shape) != 3:
        raise ValueError(f"rasterisation takes (N, H, W) slices and one (D, H, W) volume, but got {slice_shape}")
    if getattr(slice, "_is_texture", False):
        raise TypeError("rasterisation reads the slices element by element: pass the array, not a texture")
    _check_spectrum("slice", slice, slice_shape)
    xp = array_namespace(slice)
    _check_weight("slice_weight", slice_weight, slice, "slice", xp)
    count, height, width = slice_shape
    grid = volume_shape
    physical = rfft_shape(grid)
    depth_v, height_v, width_v = physical
    real = real_dtype(slice.dtype)
    is_complex = slice.dtype.kind == "c"

    ct = _coordinate_type(fwd_rotation)
    rotation = _matrices(xp, fwd_rotation, 3, (count,), "fwd_rotation", ct)
    scaling = _matrices(xp, inv_scaling, 2, (count,), "inv_scaling", ct)
    ews = _ews_inverse_diameter(ews_radius, ct)
    target = [ct(n) for n in _target_shape(target_shape, grid)]
    cutoff_sqd = _cutoff_squared(fftfreq_cutoff, ct)

    out, weight_out = _output_arrays(xp, volume, volume_weight, physical, slice.dtype, return_weight,
                                     ("volume", "volume_weight"))
    flat = out.reshape(-1)
    weight_flat = None if weight_out is None else weight_out.reshape(-1)
    weight_real = None if weight_out is None else weight_out.dtype

    slice_physical_width = width // 2 + 1
    v = index2frequency(xp.arange(height, dtype=xp.int64), height, centered=layout.is_xc2xx)
    fy = (v.astype(ct) / ct(height)).reshape(1, height, 1)
    fx = (xp.arange(slice_physical_width, dtype=xp.int64).astype(ct) / ct(width)).reshape(1, 1, slice_physical_width)
    is_volume_centered = layout.is_xx2xc
    sizes = (grid[0], grid[1])

    if xp is not np:  # one kernel launch; the additions to a voxel are atomic, in no defined order
        from ._fourier_project_gpu import rasterize_gpu

        rasterize_gpu(xp, layout, slice, slice_weight, rotation, scaling, ews, fy, fx, grid, target, cutoff_sqd,
                      out, weight_out)
        return (out, weight_out) if weight_out is not None else out

    block = max(1, _BLOCK_ELEMENTS // (height * slice_physical_width))
    for n0 in range(0, count, block):
        n1 = min(count, n0 + block)
        block_shape = (n1 - n0, height, slice_physical_width)
        f = _slice2grid(fy, fx, None if scaling is None else scaling[n0:n1], rotation[n0:n1], ews, 2)
        f = [xp.broadcast_to(c, block_shape).reshape(-1) for c in f]
        keep = ~((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) > cutoff_sqd)
        selected = xp.nonzero(keep)[0]
        if int(selected.size) == 0:
            continue
        f = [c[selected] for c in f]
        value = slice[n0:n1].reshape(-1)[selected]
        weight = None
        if weight_out is not None and slice_weight is not None:
            weight = slice_weight[n0:n1].reshape(-1)[selected].astype(weight_real, copy=False)

        # The non-redundancy along x: insert the Hermitian mate.
        flip = f[2] < 0
        f = [xp.where(flip, -c, c) for c in f]
        if is_complex:
            value = xp.where(flip, xp.conj(value), value)

        frequency = [c * t for c, t in zip(f, target)]  # in samples of the target volume
        floored = [xp.floor(c) for c in frequency]
        base = [c.astype(xp.int64) for c in floored]
        upper = [c - c0 for c, c0 in zip(frequency, floored)]
        fraction = ([ct(1) - c for c in upper], upper)  # fraction[0]: the weight of the lower voxel

        for w in range(2):
            index_w = frequency2index(base[0] + w, sizes[0], centered=is_volume_centered)
            valid_w = (index_w >= 0) & (index_w < depth_v)
            for v_ in range(2):
                index_v = frequency2index(base[1] + v_, sizes[1], centered=is_volume_centered)
                valid_wv = valid_w & (index_v >= 0) & (index_v < height_v)
                for u in range(2):
                    index_u = base[2] + u
                    valid = valid_wv & (index_u >= 0) & (index_u < width_v)
                    which = xp.nonzero(valid)[0]
                    if int(which.size) == 0:
                        continue
                    kernel = (fraction[w][0] * fraction[v_][1] * fraction[u][2])[which]
                    linear = ((index_w * height_v + index_v) * width_v + index_u)[which]
                    _scatter_add(xp, flat, linear, value[which] * kernel.astype(real))
                    if weight_flat is not None:
                        k = kernel.astype(weight_real)
                        _scatter_add(xp, weight_flat, linear, k if weight is None else weight[which] * k)

        # Rasterisation does not preserve the Hermitian symmetry of the plane x = 0: where the
        # window starts on that plane, add the conjugate at (x = 0, -y, -z) with the same weights.
        on_plane = base[2] == 0
        mirrored = xp.conj(value) if is_complex else value
        for w in range(2):
            index_w = frequency2index(-(base[0] + w), sizes[0], centered=is_volume_centered)
            valid_w = on_plane & (index_w >= 0) & (index_w < depth_v)
            for v_ in range(2):
                index_v = frequency2index(-(base[1] + v_), sizes[1], centered=is_volume_centered)
                valid = valid_w & (index_v >= 0) & (index_v < height_v)
                which = xp.nonzero(valid)[0]
                if int(which.size) == 0:
                    continue
                kernel = (fraction[w][0] * fraction[v_][1] * fraction[0][2])[which]
                linear = ((index_w * height_v + index_v) * width_v)[which]
                _scatter_add(xp, flat, linear, mirrored[which] * kernel.astype(real))
                if weight_flat is not None:
                    k = kernel.astype(weight_real)
                    _scatter_add(xp, weight_flat, linear, k if weight is None else weight[which] * k)

    return (out, weight_out) if weight_out is not None else out


# -- insertion by interpolation -------------------------------------------------------------------
def _add_slices_at(
    xp, layout, interp, slices, weights, slice_hw, rotation, scaling, ews,
    fz, fy, fx, fftfreq_sinc, fftfreq_blackman, inclusive, value, weight,
):
    """Add to ``value`` and ``weight`` (1-D, one element per point) the contribution of every
    slice to the points of normalised frequency (fz, fy, fx): for each slice, the frequency is
    brought into the frame of the slice (noa ``fourier_grid2slice``); points within the Blackman
    window along the normal of the slice read the slice by 2-D interpolation, times the
    windowed sinc of their distance to it.

    ``slices`` is ``(N, H, W // 2 + 1)``, ``rotation`` ``(N, 3, 3)`` (inverse), ``scaling``
    ``(N, 2, 2)`` (forward) or None. ``inclusive``: whether a point exactly at the Blackman
    cutoff counts (noa's insertion: yes; its insert-and-extract: no; the window is 0 there).
    """
    ct = fz.dtype.type
    real = real_dtype(slices.dtype)
    height, width = slice_hw
    f_height, f_width = ct(height), ct(width)
    for i in range(int(slices.shape[0])):
        r = rotation[i]
        rz = _rotated_component(r, 0, fz, fy, fx)
        if ews is None:
            near = xp.abs(rz) <= fftfreq_blackman if inclusive else xp.abs(rz) < fftfreq_blackman
            which = xp.nonzero(near)[0]
            if int(which.size) == 0:
                continue
            pz, py, px = fz[which], fy[which], fx[which]
            rz = rz[which]
            ry = _rotated_component(r, 1, pz, py, px)
            rx = _rotated_component(r, 2, pz, py, px)
        else:
            # The distance to the slice depends on the in-plane frequency: compute it everywhere.
            ry = _rotated_component(r, 1, fz, fy, fx)
            rx = _rotated_component(r, 2, fz, fy, fx)
            rz = rz - ((ews[0] * ry) * ry + (ews[1] * rx) * rx)
            near = xp.abs(rz) <= fftfreq_blackman if inclusive else xp.abs(rz) < fftfreq_blackman
            which = xp.nonzero(near)[0]
            if int(which.size) == 0:
                continue
            rz, ry, rx = rz[which], ry[which], rx[which]
        if scaling is not None:
            s = scaling[i]
            ry, rx = s[0, 0] * ry + s[0, 1] * rx, s[1, 0] * ry + s[1, 1] * rx
        window = _windowed_sinc(xp, rz, fftfreq_sinc, fftfreq_blackman)
        frequency = xp.stack([ry * f_height, rx * f_width], axis=-1)
        sampled = interpolate_spectrum(layout, slices[i], frequency, slice_hw, interp)
        value[which] += sampled * window.astype(real)
        if weight is not None:
            w = window.astype(weight.dtype)
            if weights is not None:
                w = interpolate_spectrum(layout, weights[i], frequency, slice_hw, interp).astype(weight.dtype) * w
            weight[which] += w


def insert_central_slices_3d(
    layout: Layout | str,
    slice,
    slice_weight,
    slice_shape: Sequence[int],
    volume_shape: Sequence[int],
    fwd_scaling,
    inv_rotation,
    *,
    volume=None,
    volume_weight=None,
    return_weight: bool = False,
    interp: Interp | str = Interp.LINEAR,
    windowed_sinc=None,
    fftfreq_cutoff: float = 0.5,
    target_shape: Sequence[int] | None = None,
    ews_radius=None,
):
    """Insert central slices in a volume by interpolation (noa ``insert_central_slices_3d``).

    Every voxel of the volume collects the contribution of every slice: its frequency is
    brought into the frame of the slice, the slice is read there by 2-D interpolation, and the
    value is weighted by a windowed sinc of the distance of the voxel from the plane of the
    slice. The windowed sinc is the Fourier transform of a (smooth) rectangular mask along the
    normal of the slice in real space. More accurate than rasterisation; the cost is
    (voxels) x (slices).

    Parameters
    ----------
    layout:
        Centring of the slices (input) and of the volume (output): ``h2h``, ``h2hc``, ``hc2h``
        or ``hc2hc``.
    slice:
        ``(B.., N, H, W // 2 + 1)`` half spectra, float32/64 or complex64/128. Batch axes of
        size 1 are broadcast to those of the volume.
    slice_weight:
        Real weights of the slice elements, of the shape of ``slice``, or None for ones. Only
        read when weights are returned.
    slice_shape, volume_shape:
        Logical shapes ``(B.., N, H, W)`` and ``(B.., D, H, W)``, with the same number of entries.
    fwd_scaling:
        2x2 ``(y, x)`` forward scaling matrices, applied in the frame of the slice after the
        rotation: one, an array broadcastable to ``(B.., N, 2, 2)``, or None.
    inv_rotation:
        3x3 ``(z, y, x)`` inverse rotation matrices, one or broadcastable to ``(B.., N, 3, 3)``:
        a volume frequency ``f`` is at ``inv_rotation @ f`` in the frame of the slice (whose
        normal is the first axis). Their dtype sets the precision of the coordinates.
    volume, volume_weight:
        Arrays ``(B.., D, H, W // 2 + 1)`` to add to (they are not modified); None for zeros.
    return_weight:
        Return ``(volume, volume_weight)``. Implied when ``volume_weight`` is given.
    interp:
        Interpolation of the slices (default LINEAR).
    windowed_sinc:
        :class:`WindowedSinc`, ``(fftfreq_sinc, fftfreq_blackman)``, or None for the default,
        a slice one pixel thick. Both frequencies are clamped from below to
        ``1 / min(target shape)``.
    fftfreq_cutoff:
        Voxels beyond this frequency (cycles per pixel) are left as they are.
    target_shape:
        ``(D, H, W)`` used in place of ``volume_shape`` to turn voxel indices into normalised
        frequencies (None, or any zero entry: the volume's).
    ews_radius:
        Radius of the Ewald sphere in 1/pixels, one value or (y, x); None or zeros: flat slices.
        A zero along one axis only: no curvature along that axis.

    Returns
    -------
    The volume(s), of the dtype of ``slice``; with weights, ``(volume, volume_weight)``. Without
    slice weights the volume weights are the sums of the windowed sincs.
    """
    layout = _half_layout(layout)
    slice, interp = _unwrap("slice", slice, interp, hardware=False)
    slice_shape, volume_shape = _shapes(slice_shape, volume_shape, "slice_shape and volume_shape")
    _check_spectrum("slice", slice, slice_shape)
    xp = array_namespace(slice)
    _check_weight("slice_weight", slice_weight, slice, "slice", xp)
    batch = volume_shape[:-3]
    slice_batch = slice_shape[:-3]
    _check_broadcast("the slices", slice_batch, batch)
    count = slice_shape[-3]
    slice_hw = slice_shape[-2:]
    grid = volume_shape[-3:]
    depth, height, width = rfft_shape(grid)

    ct = _coordinate_type(inv_rotation)
    rotation = _matrices(xp, inv_rotation, 3, batch + (count,), "inv_rotation", ct)
    scaling = _matrices(xp, fwd_scaling, 2, batch + (count,), "fwd_scaling", ct)
    ews = _ews_inverse_diameter(ews_radius, ct)
    target = _target_shape(target_shape, grid)
    cutoff_sqd = _cutoff_squared(fftfreq_cutoff, ct)
    sinc_option = _windowed_sinc_option(windowed_sinc)
    one_pixel = ct(1) / ct(min(target))  # at least one pixel thick
    fftfreq_sinc = max(ct(sinc_option.fftfreq_sinc), one_pixel)
    fftfreq_blackman = max(ct(sinc_option.fftfreq_blackman), one_pixel)

    out, weight_out = _output_arrays(xp, volume, volume_weight, batch + (depth, height, width), slice.dtype,
                                     return_weight, ("volume", "volume_weight"))

    is_centered = layout.is_xx2xc
    kz = index2frequency(xp.arange(depth, dtype=xp.int64), grid[0], centered=is_centered).astype(ct) / ct(target[0])
    ky = index2frequency(xp.arange(height, dtype=xp.int64), grid[1], centered=is_centered).astype(ct) / ct(target[1])
    kx = xp.arange(width, dtype=xp.int64).astype(ct) / ct(target[2])
    ky = ky.reshape(1, height, 1)
    kx = kx.reshape(1, 1, width)

    if xp is not np:  # one kernel launch, the same operations in the same order
        from ._fourier_project_gpu import insert_gpu

        out, weight_out = insert_gpu(
            xp, layout, interp, slice, slice_weight, slice_hw, rotation, scaling, ews,
            _flat_batch_index(xp, slice_batch, batch), kz, ky, kx, fftfreq_sinc, fftfreq_blackman, cutoff_sqd,
            out, weight_out,
        )
        return (out, weight_out) if weight_out is not None else out

    block = max(1, _BLOCK_ELEMENTS // (height * width))
    for index in np.ndindex(*batch):
        source = _source_index(index, slice_batch)
        slices = slice[source]
        weights = None if slice_weight is None or weight_out is None else slice_weight[source]
        rotation_b = rotation[index]
        scaling_b = None if scaling is None else scaling[index]
        for z0 in range(0, depth, block):
            z1 = min(depth, z0 + block)
            chunk = (z1 - z0, height, width)
            fz = kz[z0:z1].reshape(z1 - z0, 1, 1)
            inside = xp.nonzero((xp.broadcast_to(fz * fz + ky * ky + kx * kx, chunk) <= cutoff_sqd).reshape(-1))[0]
            if int(inside.size) == 0:
                continue
            points = [xp.broadcast_to(c, chunk).reshape(-1)[inside] for c in (fz, ky, kx)]
            value = xp.zeros(int(inside.size), dtype=slice.dtype)
            weight = None if weight_out is None else xp.zeros(int(inside.size), dtype=weight_out.dtype)
            _add_slices_at(
                xp, layout, interp, slices, weights, slice_hw, rotation_b, scaling_b, ews,
                points[0], points[1], points[2], fftfreq_sinc, fftfreq_blackman, True, value, weight,
            )
            destination = index + (_slice(z0, z1),)
            target_chunk = out[destination].reshape(-1)
            target_chunk[inside] += value
            out[destination] = target_chunk.reshape(chunk)
            if weight_out is not None:
                target_chunk = weight_out[destination].reshape(-1)
                target_chunk[inside] += weight
                weight_out[destination] = target_chunk.reshape(chunk)

    return (out, weight_out) if weight_out is not None else out




# -- extraction ---------------------------------------------------------------------------------
def extract_central_slices_3d(
    layout: Layout | str,
    volume,
    volume_weight,
    volume_shape: Sequence[int],
    slice_shape: Sequence[int],
    inv_scaling,
    fwd_rotation,
    *,
    return_weight: bool = False,
    interp: Interp | str = Interp.LINEAR,
    w_windowed_sinc=None,
    fftfreq_cutoff: float = 0.5,
    target_shape: Sequence[int] | None = None,
    ews_radius=None,
):
    """Extract central slices from a volume (noa ``extract_central_slices_3d``).

    Every element of every slice is read from the volume by 3-D interpolation at
    ``fwd_rotation @ (ews, inv_scaling @ (v, u))``. With a ``w_windowed_sinc`` wider than one
    voxel, the read is repeated at offsets along the depth (the first axis) of the *volume* and
    summed with the weights of the windowed sinc: a convolution along ``w``, which is a smooth
    rectangular mask along the ``z`` of the reconstruction before the projection. The sum is
    **not** divided by the sum of the window, in noa or here.

    Parameters
    ----------
    layout:
        Centring of the volume (input) and of the slices (output): ``h2h``, ``h2hc``, ``hc2h``
        or ``hc2hc``.
    volume:
        ``(B.., D, H, W // 2 + 1)`` half spectra, float32/64 or complex64/128. Batch axes of
        size 1 are broadcast to those of the slices.
    volume_weight:
        Real weights of the voxels, of the shape of ``volume``, or None for ones. Only read when
        weights are returned.
    volume_shape, slice_shape:
        Logical shapes ``(B.., D, H, W)`` and ``(B.., N, H, W)``, with the same number of entries.
    inv_scaling:
        2x2 ``(y, x)`` inverse scaling matrices applied to the slice frequencies before the
        rotation: one, an array broadcastable to ``(B.., N, 2, 2)``, or None.
    fwd_rotation:
        3x3 ``(z, y, x)`` forward rotation matrices, one or broadcastable to ``(B.., N, 3, 3)``.
        Their dtype sets the precision of the coordinates.
    return_weight:
        Return ``(slice, slice_weight)``. Without volume weights the slice weights are 1 within
        the cutoff (times the window, summed, in the windowed form) and 0 beyond.
    interp:
        Interpolation of the volume (default LINEAR).
    w_windowed_sinc:
        :class:`WindowedSinc`, ``(fftfreq_sinc, fftfreq_blackman)``, or None: a plain extraction.
        Both frequencies are clamped from below to ``1 / target depth``.
    fftfreq_cutoff:
        Slice elements whose frequency in the volume is beyond this are zero.
    target_shape:
        ``(D, H, W)`` used in place of ``volume_shape`` to turn normalised frequencies into
        voxels (None, or any zero entry: the volume's).
    ews_radius:
        Radius of the Ewald sphere in 1/pixels, one value or (y, x); None or zeros: flat slices.
        A zero along one axis only: no curvature along that axis.

    Returns
    -------
    The slices ``(B.., N, H, W // 2 + 1)``, of the dtype of ``volume``; with weights,
    ``(slice, slice_weight)``.
    """
    layout = _half_layout(layout)
    volume, interp = _unwrap("volume", volume, interp, hardware=True)
    volume_shape, slice_shape = _shapes(volume_shape, slice_shape, "volume_shape and slice_shape")
    _check_spectrum("volume", volume, volume_shape)
    xp = array_namespace(volume)
    _check_weight("volume_weight", volume_weight, volume, "volume", xp)
    batch = slice_shape[:-3]
    volume_batch = volume_shape[:-3]
    _check_broadcast("the volume", volume_batch, batch)
    count, height, logical_width = slice_shape[-3:]
    width = logical_width // 2 + 1
    grid = volume_shape[-3:]
    real = real_dtype(volume.dtype)
    weight_real = real if volume_weight is None else volume_weight.dtype

    ct = _coordinate_type(fwd_rotation)
    rotation = _matrices(xp, fwd_rotation, 3, batch + (count,), "fwd_rotation", ct)
    scaling = _matrices(xp, inv_scaling, 2, batch + (count,), "inv_scaling", ct)
    ews = _ews_inverse_diameter(ews_radius, ct)
    target = [ct(n) for n in _target_shape(target_shape, grid)]
    cutoff_sqd = _cutoff_squared(fftfreq_cutoff, ct)
    sinc_option = _windowed_sinc_option(w_windowed_sinc)
    one_voxel = ct(1) / target[0]  # along the depth of the volume
    fftfreq_sinc = max(ct(sinc_option.fftfreq_sinc), one_voxel)
    fftfreq_blackman = max(ct(sinc_option.fftfreq_blackman), one_voxel)
    window_size = _blackman_window_size(fftfreq_blackman, target[0])

    if xp is not np and not getattr(volume, "_is_texture", False):
        # One kernel launch, the same operations in the same order. A hardware texture takes the array path below.
        from ._fourier_project_gpu import extract_gpu

        offsets = values = None
        if window_size > 1:
            offsets = [ct(s - window_size // 2) / target[0] for s in range(window_size)]
            values = [_windowed_sinc_scalar(offset, fftfreq_sinc, fftfreq_blackman) for offset in offsets]
        volume_index = np.arange(int(np.prod(volume_batch, dtype=np.int64)), dtype=np.int64).reshape(volume_batch)
        out, weight_out = extract_gpu(
            xp, layout, interp.erase_fast(), volume, volume_weight, np.broadcast_to(volume_index, batch).reshape(-1),
            grid, slice_shape, rotation, scaling, ews, target, offsets, values, cutoff_sqd,
            weight_real if return_weight else None,
        )
        return (out, weight_out) if return_weight else out

    out = xp.zeros(batch + (count, height, width), dtype=volume.dtype)
    weight_out = xp.zeros(batch + (count, height, width), dtype=weight_real) if return_weight else None
    zero = volume.dtype.type(0)

    v = index2frequency(xp.arange(height, dtype=xp.int64), height, centered=layout.is_xx2xc)
    fy = (v.astype(ct) / ct(height)).reshape(1, height, 1)
    fx = (xp.arange(width, dtype=xp.int64).astype(ct) / ct(logical_width)).reshape(1, 1, width)

    block = max(1, _BLOCK_ELEMENTS // (height * width))
    for index in np.ndindex(*batch):
        source = _source_index(index, volume_batch)
        # A hardware texture is 3-D and holds one volume: its batch axes all have size 1.
        volume_b = volume.with_batch(()) if getattr(volume, "_is_texture", False) else volume[source]
        weight_b = None if volume_weight is None or weight_out is None else volume_weight[source]
        for n0 in range(0, count, block):
            n1 = min(count, n0 + block)
            block_shape = (n1 - n0, height, width)
            selection = index + (_slice(n0, n1),)
            f = _slice2grid(fy, fx, None if scaling is None else scaling[selection], rotation[selection], ews, 2)
            f = [xp.broadcast_to(c, block_shape) for c in f]

            def read(fz):
                inside = (fz * fz + f[1] * f[1] + f[2] * f[2]) <= cutoff_sqd
                frequency = xp.stack([fz * target[0], f[1] * target[1], f[2] * target[2]], axis=-1)
                value = interpolate_spectrum(layout, volume_b, frequency, grid, interp)
                weight = None
                if weight_out is not None:
                    if weight_b is None:
                        weight = xp.ones(block_shape, dtype=weight_real)
                    else:
                        weight = interpolate_spectrum(layout, weight_b, frequency, grid, interp)
                return inside, value, weight

            if window_size <= 1:
                inside, value, weight = read(f[0])
                out[selection] = xp.where(inside, value, zero)
                if weight_out is not None:
                    weight_out[selection] = xp.where(inside, weight, weight_real.type(0))
                continue

            for s in range(window_size):
                offset = ct(s - window_size // 2) / target[0]
                convolution = _windowed_sinc_scalar(offset, fftfreq_sinc, fftfreq_blackman)
                inside, value, weight = read(f[0] + offset)
                out[selection] += xp.where(inside, value * real.type(convolution), zero)
                if weight_out is not None:
                    weight_out[selection] += xp.where(
                        inside, weight * weight_real.type(convolution), weight_real.type(0)
                    )

    return (out, weight_out) if weight_out is not None else out


# -- insertion and extraction ---------------------------------------------------------------------
def insert_and_extract_central_slices_3d(
    layout: Layout | str,
    input_slice,
    input_weight,
    input_slice_shape: Sequence[int],
    output_slice_shape: Sequence[int],
    input_fwd_scaling,
    input_inv_rotation,
    output_inv_scaling,
    output_fwd_rotation,
    *,
    output_slice=None,
    output_weight=None,
    return_weight: bool = False,
    interp: Interp | str = Interp.LINEAR,
    input_windowed_sinc=None,
    w_windowed_sinc=None,
    add_to_output: bool = False,
    correct_weights: bool = False,
    fftfreq_cutoff: float = 0.5,
    ews_radius=None,
):
    """Extract central slices from the virtual volume made of other central slices
    (noa ``insert_and_extract_central_slices_3d``).

    The volume is never built: every element of the output slices is taken to its frequency in
    the volume (as in :func:`extract_central_slices_3d`), and the input slices are read there
    (as in :func:`insert_central_slices_3d`).

    Parameters
    ----------
    layout:
        Centring of the input slices and of the output slices: ``h2h``, ``h2hc``, ``hc2h`` or
        ``hc2hc``.
    input_slice:
        ``(B.., Ni, Hi, Wi // 2 + 1)`` half spectra, float32/64 or complex64/128. Batch axes of
        size 1 are broadcast to those of the output.
    input_weight:
        Real weights of the input elements, of the shape of ``input_slice``, or None for ones.
    input_slice_shape, output_slice_shape:
        Logical shapes ``(B.., Ni, Hi, Wi)`` and ``(B.., No, Ho, Wo)``, with the same number of
        entries.
    input_fwd_scaling, input_inv_rotation:
        Forward 2x2 scaling and inverse 3x3 rotation matrices of the input slices, one or
        broadcastable to ``(B.., Ni, ., .)`` (scaling: or None), as in
        :func:`insert_central_slices_3d`.
    output_inv_scaling, output_fwd_rotation:
        Inverse 2x2 scaling and forward 3x3 rotation matrices of the output slices, one or
        broadcastable to ``(B.., No, ., .)`` (scaling: or None), as in
        :func:`extract_central_slices_3d`. The coordinates are in float32 if both sets of
        rotations are float32, else in float64.
    output_slice, output_weight:
        With ``add_to_output``: the arrays ``(B.., No, Ho, Wo // 2 + 1)`` to add to (not
        modified; None for zeros). Refused otherwise.
    return_weight:
        Return ``(output_slice, output_weight)``. Implied when ``output_weight`` is given.
    interp:
        Interpolation of the input slices (default LINEAR).
    input_windowed_sinc:
        Windowed sinc along the normal of the input slices (see :func:`insert_central_slices_3d`).
    w_windowed_sinc:
        Windowed sinc along the depth of the virtual volume (see :func:`extract_central_slices_3d`).
        The four frequencies are clamped from below to ``1 / min(Ho, Wo)``: there is no depth.
    add_to_output:
        Add to ``output_slice``/``output_weight`` instead of starting from zero; elements beyond
        the cutoff are then left as they are.
    correct_weights:
        Divide every output value by ``max(1, |weight|)``, its summed weight. Not compatible with
        ``add_to_output`` or with a ``w_windowed_sinc`` wider than one pixel. The returned
        weights are the uncorrected sums.
    fftfreq_cutoff:
        Output elements whose frequency in the virtual volume is beyond this are zero (or left
        as they are with ``add_to_output``).
    ews_radius:
        Radius of the Ewald sphere in 1/pixels, one value or (y, x); None or zeros: flat slices.
        A zero along one axis only: no curvature along that axis.

    Returns
    -------
    The output slices, of the dtype of ``input_slice``; with weights, ``(output_slice, output_weight)``.
    """
    layout = _half_layout(layout)
    input_slice, interp = _unwrap("input_slice", input_slice, interp, hardware=False)
    input_shape, output_shape = _shapes(input_slice_shape, output_slice_shape,
                                        "input_slice_shape and output_slice_shape")
    _check_spectrum("input_slice", input_slice, input_shape)
    xp = array_namespace(input_slice)
    _check_weight("input_weight", input_weight, input_slice, "input_slice", xp)
    batch = output_shape[:-3]
    input_batch = input_shape[:-3]
    _check_broadcast("the input slices", input_batch, batch)
    input_count = input_shape[-3]
    input_hw = input_shape[-2:]
    count, height, logical_width = output_shape[-3:]
    width = logical_width // 2 + 1
    real = real_dtype(input_slice.dtype)

    ct = _coordinate_type(input_inv_rotation, output_fwd_rotation)
    input_rotation = _matrices(xp, input_inv_rotation, 3, batch + (input_count,), "input_inv_rotation", ct)
    input_scaling = _matrices(xp, input_fwd_scaling, 2, batch + (input_count,), "input_fwd_scaling", ct)
    output_rotation = _matrices(xp, output_fwd_rotation, 3, batch + (count,), "output_fwd_rotation", ct)
    output_scaling = _matrices(xp, output_inv_scaling, 2, batch + (count,), "output_inv_scaling", ct)
    ews = _ews_inverse_diameter(ews_radius, ct)
    cutoff_sqd = _cutoff_squared(fftfreq_cutoff, ct)

    input_sinc = _windowed_sinc_option(input_windowed_sinc)
    w_sinc = _windowed_sinc_option(w_windowed_sinc)
    volume_z = ct(min(height, logical_width))  # there is no depth: the smallest axis stands for it
    if correct_weights:
        # noa tests the size of the window of the frequency as given, before it is clamped.
        if add_to_output or _blackman_window_size(ct(w_sinc.fftfreq_blackman), volume_z) != 1:
            raise ValueError(
                "correct_weights=True is not compatible with add_to_output=True or with a "
                "w_windowed_sinc wider than one pixel"
            )
    one_pixel = ct(1) / volume_z
    insert_sinc = max(ct(input_sinc.fftfreq_sinc), one_pixel)
    insert_blackman = max(ct(input_sinc.fftfreq_blackman), one_pixel)
    extract_sinc = max(ct(w_sinc.fftfreq_sinc), one_pixel)
    extract_blackman = max(ct(w_sinc.fftfreq_blackman), one_pixel)
    window_size = _blackman_window_size(extract_blackman, volume_z)
    if window_size > 1 and correct_weights:
        raise ValueError("correct_weights=True is not compatible with a w_windowed_sinc wider than one pixel")

    if not add_to_output and (output_slice is not None or output_weight is not None):
        raise ValueError("output_slice and output_weight are the arrays to add to: pass add_to_output=True")
    out, weight_out = _output_arrays(xp, output_slice, output_weight, batch + (count, height, width),
                                     input_slice.dtype, return_weight, ("output_slice", "output_weight"))
    need_weight = weight_out is not None or correct_weights
    weight_real = weight_out.dtype if weight_out is not None else real

    v = index2frequency(xp.arange(height, dtype=xp.int64), height, centered=layout.is_xx2xc)
    fy = (v.astype(ct) / ct(height)).reshape(1, height, 1)
    fx = (xp.arange(width, dtype=xp.int64).astype(ct) / ct(logical_width)).reshape(1, 1, width)

    if xp is not np:  # one kernel launch, the same operations in the same order
        from ._fourier_project_gpu import insert_and_extract_gpu

        w_offsets = w_values = None
        if window_size > 1:
            w_offsets = [ct(s - window_size // 2) / volume_z for s in range(window_size)]
            w_values = [_windowed_sinc_scalar(offset, extract_sinc, extract_blackman) for offset in w_offsets]
        out, weight_out = insert_and_extract_gpu(
            xp, layout, interp, input_slice, input_weight, input_hw, input_rotation, input_scaling,
            output_rotation, output_scaling, ews, _flat_batch_index(xp, input_batch, batch), fy, fx,
            insert_sinc, insert_blackman, cutoff_sqd, w_offsets, w_values, correct_weights, need_weight,
            out, weight_out,
        )
        return (out, weight_out) if weight_out is not None else out

    block = max(1, _BLOCK_ELEMENTS // (height * width))
    for index in np.ndindex(*batch):
        source = _source_index(index, input_batch)
        slices = input_slice[source]
        weights = None if input_weight is None else input_weight[source]
        input_rotation_b = input_rotation[index]
        input_scaling_b = None if input_scaling is None else input_scaling[index]
        for n0 in range(0, count, block):
            n1 = min(count, n0 + block)
            block_shape = (n1 - n0, height, width)
            selection = index + (_slice(n0, n1),)
            f = _slice2grid(
                fy, fx, None if output_scaling is None else output_scaling[selection],
                output_rotation[selection], ews, 2,
            )
            f = [xp.broadcast_to(c, block_shape).reshape(-1) for c in f]
            out_block = out[selection].reshape(-1)
            weight_block = None if weight_out is None else weight_out[selection].reshape(-1)

            for s in range(window_size):
                if window_size > 1:
                    offset = ct(s - window_size // 2) / volume_z
                    fz = f[0] + offset
                    convolution = _windowed_sinc_scalar(offset, extract_sinc, extract_blackman)
                else:
                    fz, convolution = f[0], None
                inside = xp.nonzero((fz * fz + f[1] * f[1] + f[2] * f[2]) <= cutoff_sqd)[0]
                if int(inside.size) == 0:
                    continue
                value = xp.zeros(int(inside.size), dtype=input_slice.dtype)
                weight = xp.zeros(int(inside.size), dtype=weight_real) if need_weight else None
                _add_slices_at(
                    xp, layout, interp, slices, weights, input_hw, input_rotation_b, input_scaling_b, ews,
                    fz[inside], f[1][inside], f[2][inside], insert_sinc, insert_blackman, False, value, weight,
                )
                if correct_weights:  # the multiplicity, assuming this is all the signal at that frequency
                    value = value / xp.maximum(xp.abs(weight), weight_real.type(1)).astype(real)
                if convolution is not None:
                    value = value * real.type(convolution)
                    if weight is not None:
                        weight = weight * weight_real.type(convolution)
                out_block[inside] += value
                if weight_block is not None:
                    weight_block[inside] += weight

            out[selection] = out_block.reshape(block_shape)
            if weight_out is not None:
                weight_out[selection] = weight_block.reshape(block_shape)

    return (out, weight_out) if weight_out is not None else out
