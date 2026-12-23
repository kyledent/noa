# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/Project.hpp.
"""Real-space projections: backprojection of images into a volume, forward projection of a
volume onto images, and the two fused (images to images through a volume that is never stored).

Coordinates and matrices are in ``(z, y, x)`` order; the sample at index ``i`` sits at coordinate
``i``; out-of-bounds samples read zero (``Border.ZERO``).

Direction of the matrices, as in noa:

- **backward** matrices map *volume* coordinates to *image* coordinates. They are 4x4 affine
  matrices, of which only the y and x rows are read, or 2x4 matrices holding those two rows:
  ``(y_image, x_image) = M[y and x rows] @ (z, y, x, 1)``. A voxel receives the sum, over the
  images, of each image interpolated there.
- **forward** matrices map *image* coordinates to *volume* coordinates. They are 4x4 or 3x4
  matrices. Their first column is the projection axis (the direction in the volume along which
  the image integrates); the other columns place the image pixel ``(y, x)`` in the volume.
  Typically ``forward = inverse(backward as a 4x4)``.

Forward projection integrates along the projection axis over a *projection window* of
``projection_window_size`` unit steps (see :func:`forward_projection_window_size`), centred where
the ray crosses a plane through the centre of the volume, ``volume_shape // 2``. The sum is not
scaled by the step.

Supported interpolation methods, as in noa: nearest, linear, cubic and cubic B-spline (with an
array the ``_FAST`` names are the plain methods; the Lanczos methods are refused). The images or
the volume may be a :class:`~noa_python.xform.Texture` with ``Border.ZERO``: its method is used,
and on a GPU the ``_FAST`` methods are read by the texture hardware. Cubic B-spline reads
the data as B-spline coefficients: prefilter first.

The work is done in blocks, so the memory used on top of the output is bounded by the block
size and does not grow with the number of images or of projections.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..backend import array_namespace, is_cupy, real_dtype
from .interpolation import Border, Interp, interpolate, is_interpolation_window_outbound

#: Number of interpolated points handled at once. The transient memory is a few hundred bytes
#: per point (coordinates, window indices and weights), whatever the number of images.
_BLOCK_POINTS = 1 << 18

_SUPPORTED = (Interp.NEAREST, Interp.LINEAR, Interp.CUBIC, Interp.CUBIC_BSPLINE)


def _sample(input, coordinates, interp, per_batch=False):
    """``interpolate`` with zeros out of bounds."""
    return interpolate(input, coordinates, interp, Border.ZERO, per_batch=per_batch)


def _parse_interp(interp) -> Interp:
    interp = Interp.parse(interp)
    if not interp.is_almost_any(*_SUPPORTED):
        raise ValueError(f"The interp mode {interp.name} is not supported")
    return interp.erase_fast()


def _unwrap(input, interp, rank: int, name: str):
    """``(data, interp)`` of an array or a texture. A texture brings its own method; ``data`` is the
    texture itself when the hardware reads it, and the array it holds otherwise."""
    if not getattr(input, "_is_texture", False):
        return input, _parse_interp(interp)
    if input.rank != rank:
        raise ValueError(f"{name} should be a {rank}-D texture, but its rank is {input.rank}")
    input.require_zero_border()  # out-of-bounds samples are zeros, as in noa
    return (input if input.is_hardware else input.array), _parse_interp(input.interp)


def _shape_nd(shape, n: int, name: str) -> tuple[int, ...]:
    shape = tuple(int(s) for s in shape)
    if len(shape) != n or any(s <= 0 for s in shape):
        raise ValueError(f"{name} should be {n} positive sizes, but got {shape}")
    return shape


def _check_data(array, name: str) -> None:
    if array.ndim < 3:
        raise ValueError(f"{name} should have 3 or more axes, but got shape {tuple(array.shape)}")
    if array.size == 0:
        raise ValueError("Empty array detected")
    real_dtype(array.dtype)  # float32/64 or complex64/128, or TypeError


def _matrices(xp, matrices, allowed, name: str):
    """The matrices as an array of ``xp``, float32 if they are float32, float64 otherwise."""
    if is_cupy(matrices):
        if xp is np:
            raise TypeError("NumPy and CuPy arrays cannot be mixed in one call")
        m = matrices
    else:
        m = np.asarray(matrices)
        if xp is not np:
            # A single matrix is a parameter, like noa's Mat, and may live on the host. An array
            # of matrices is data and has to be on the device of the input, as in noa.
            if m.ndim != 2:
                raise TypeError(f"an array of {name} should be a CuPy array, like the input")
            m = xp.asarray(m)
    if m.ndim < 2 or tuple(m.shape[-2:]) not in allowed:
        expected = " or ".join(f"{r}x{c}" for r, c in allowed)
        raise ValueError(f"{name} should be {expected} matrices, but got shape {tuple(m.shape)}")
    if m.size == 0:
        raise ValueError(f"the array of {name} should not be empty, but got shape {tuple(m.shape)}")
    if m.dtype != np.float32:
        m = m.astype(np.float64)
    return m


def _to_host(m) -> np.ndarray:
    """A host copy of a (small) array of matrices: they are parameters, read element by element."""
    return np.asarray(m.tolist(), dtype=m.dtype) if is_cupy(m) else m


def _check_output(xp, output, dtype, expected_tail, name: str):
    if output is None:
        raise ValueError(f"add_to_output=True needs {name}, the array to add to")
    if array_namespace(output) is not xp:
        raise TypeError("NumPy and CuPy arrays cannot be mixed in one call")
    if output.dtype != dtype:
        raise TypeError(f"{name} should have the dtype of the input, {dtype}, but got {output.dtype}")
    tail = tuple(int(s) for s in output.shape[-len(expected_tail):])
    if output.ndim < len(expected_tail) or tail != tuple(expected_tail):
        raise ValueError(f"{name} should end with shape {tuple(expected_tail)}, but got {tuple(output.shape)}")
    return output


def _check_broadcast(in_batch, out_batch) -> None:
    if len(in_batch) != len(out_batch) or any(a not in (1, b) for a, b in zip(in_batch, out_batch)):
        raise ValueError(
            f"The batch axes are not compatible, input:batches={tuple(in_batch)}, output:batches={tuple(out_batch)}"
        )


def _flat_batch_index(in_batch, out_batch) -> np.ndarray:
    """For every element of ``out_batch``, the flat index of the element of ``in_batch`` it reads
    (axes of size 1 broadcast)."""
    index = np.arange(int(np.prod(in_batch, dtype=np.int64)), dtype=np.int64).reshape(in_batch)
    return np.broadcast_to(index, out_batch).copy()  # a copy keeps a 0-d shape; ascontiguousarray does not


def _backward_rows(m, rows, single: bool, n_images: int):
    """The y and x rows of the backward matrices as ``(Bm, N, 2, 4)`` (``Bm`` is 1 for one matrix)."""
    xp = array_namespace(m)
    selected = m[..., list(rows), :]
    if single:
        return xp.ascontiguousarray(xp.broadcast_to(selected, (1, n_images, 2, 4)))
    return xp.ascontiguousarray(selected).reshape(-1, n_images, 2, 4)


def forward_projection_window_size(volume_shape: Sequence[int], projection_matrix) -> int:
    """Size of the projection window of the forward projections (noa ``forward_projection_window_size``).

    The forward projections integrate the volume along the projection axis, the first column of
    the matrix. Only a segment of the axis is computed: the one inside the volume that goes
    through its centre. This is the smallest window that integrates the whole volume for this
    matrix. With several matrices, take the largest of their sizes.

    The centre is ``volume_shape // 2``. For each axis ``j`` the ray is not parallel to, the
    distance to the plane ``j = 0`` is ``|centre[j] / axis[j]|``; the radius is the ceiling of the
    smallest of these, and the size is ``(radius + 1) * 2 + 1``. Computed in double precision.

    ``projection_matrix`` is one 3x4 or 4x4 forward matrix (image to volume). A projection axis
    of zero raises ``ValueError``: noa converts the largest double to an integer there.
    """
    shape = _shape_nd(volume_shape, 3, "volume_shape")
    m = projection_matrix
    m = np.asarray(m.tolist() if is_cupy(m) else m, dtype=np.float64)
    if tuple(m.shape) not in ((3, 4), (4, 4)):
        raise ValueError(f"projection_matrix should be one 3x4 or 4x4 matrix, but got shape {tuple(m.shape)}")
    distances = []
    for j in range(3):
        axis = float(m[j, 0])
        if abs(axis) > 0:  # not parallel to the jth-plane
            with np.errstate(all="ignore"):
                distances.append(abs(np.float64(shape[j] // 2) / np.float64(axis)))
        else:
            distances.append(float("inf"))
    smallest = min(distances)
    if not np.isfinite(smallest):
        raise ValueError("the projection axis (first column of the matrix) is zero, or too small")
    radius = int(np.ceil(smallest))
    return (radius + 1) * 2 + 1


def backward_project_3d(
    input_images,
    projection_matrices,
    volume_shape: Sequence[int],
    *,
    interp: Interp | str = Interp.LINEAR,
    add_to_output: bool = False,
    output_volume=None,
):
    """Backproject 2-D images into a 3-D volume, in real space (noa ``backward_project_3d``).

    Parameters
    ----------
    input_images:
        ``(B.., N, Hi, Wi)`` images; float32, float64, complex64 or complex128.
    projection_matrices:
        ``(B.., N, 4, 4)`` or ``(B.., N, 2, 4)`` matrices mapping volume coordinates to image
        coordinates (see the module docstring), one per image: the leading shape must be that of
        ``input_images`` without its last two axes. Or a single 4x4 or 2x4 matrix, used for every
        image. Their dtype (float32, or else float64) is the precision of the coordinates.
        A single matrix may be a NumPy array whatever the input is.
    volume_shape:
        ``(D, Ho, Wo)`` of the output volume. It need not match the size of the images: a small
        region can be rendered.
    interp:
        Interpolation of the images (default LINEAR).
    add_to_output, output_volume:
        With ``add_to_output=True`` the backprojection is added to ``output_volume``
        ``(Bo.., D, Ho, Wo)``, which is not modified; batch axes of size 1 of the input are
        broadcast to its batch axes.

    Returns
    -------
    A new array ``(B.., D, Ho, Wo)`` (``(Bo.., D, Ho, Wo)`` when adding) of the dtype of the input.

    The images are summed in order, with no normalisation and no weighting.
    """
    xp = array_namespace(input_images)
    input_images, interp = _unwrap(input_images, interp, 2, "input_images")
    _check_data(input_images, "input_images")
    volume_shape = _shape_nd(volume_shape, 3, "volume_shape")
    in_batch = tuple(int(s) for s in input_images.shape[:-3])
    n_images = int(input_images.shape[-3])

    m = _matrices(xp, projection_matrices, ((4, 4), (2, 4)), "backward projection matrices")
    single = m.ndim == 2
    if not single and tuple(m.shape[:-2]) != tuple(input_images.shape[:-2]):
        raise ValueError(
            f"backward_projection_matrices should have shape={tuple(input_images.shape[:-2])} (+ the matrix), "
            f"but got shape={tuple(m.shape)}"
        )
    rows = (1, 2) if m.shape[-2] == 4 else (0, 1)

    out_batch = in_batch
    if add_to_output:
        _check_output(xp, output_volume, input_images.dtype, volume_shape, "output_volume")
        out_batch = tuple(int(s) for s in output_volume.shape[:-3])
        _check_broadcast(in_batch, out_batch)
    elif output_volume is not None:
        raise ValueError("output_volume is only read with add_to_output=True")
    if not single and out_batch != in_batch:
        # noa indexes the array of matrices with the output batch index, without broadcasting it
        # (Project.hpp, BackwardProject::operator()): it would read beyond the array.
        raise NotImplementedError(
            "an array of backward matrices with input batch axes broadcast to the output is not supported"
        )

    if xp is not np:  # one kernel launch, the same operations in the same order
        from ._project_gpu import backward_project_gpu

        image_batch = _flat_batch_index(in_batch, out_batch)
        matrix_index = np.zeros(out_batch, dtype=np.int64) if single else image_batch
        return backward_project_gpu(
            xp, input_images, _backward_rows(m, rows, single, n_images), xp.asarray(image_batch),
            xp.asarray(matrix_index), volume_shape, interp, output_volume if add_to_output else None,
        )

    coord = m.dtype
    depth, height, width = volume_shape
    matrix_batch = () if single else in_batch
    ys = xp.arange(height, dtype=coord).reshape(1, height, 1)
    xs = xp.arange(width, dtype=coord).reshape(1, 1, width)
    per_plane = height * width * max(1, int(np.prod(matrix_batch, dtype=np.int64)))
    step = max(1, _BLOCK_POINTS // per_plane)

    output = xp.empty(out_batch + volume_shape, dtype=input_images.dtype)
    for z0 in range(0, depth, step):
        z1 = min(depth, z0 + step)
        zs = xp.arange(z0, z1, dtype=coord).reshape(z1 - z0, 1, 1)
        block_shape = matrix_batch + (z1 - z0, height, width)
        value = None
        for i in range(n_images):
            mi = m if single else m[..., i, :, :]

            def element(r, c):
                return mi[..., r, c].reshape(matrix_batch + (1, 1, 1))

            components = []
            for r in rows:
                # dot(row, (z, y, x, 1)): a left fold, as noa's dot.
                acc = element(r, 0) * zs
                acc = acc + element(r, 1) * ys
                acc = acc + element(r, 2) * xs
                acc = acc + element(r, 3)
                components.append(xp.broadcast_to(acc, block_shape))
            coordinates = xp.stack(components, axis=-1)  # (B.., nz, Ho, Wo, 2)
            sampled = _sample(input_images[..., i, :, :], coordinates, interp, per_batch=not single)
            value = sampled if value is None else value + sampled
        if add_to_output:
            output[..., z0:z1, :, :] = output_volume[..., z0:z1, :, :] + value
        else:
            output[..., z0:z1, :, :] = value
    return output


class _Rays:
    """Volume coordinates of the samples of one forward projection (noa
    ``forward_projection_transform_vector``), for every pixel of the image and a range of steps
    along the projection axis."""

    def __init__(self, xp, matrix: np.ndarray, volume_shape, image_shape):
        # ``matrix`` is a host array (3 or 4, 4): its elements are scalars of the coordinate type.
        self.xp = xp
        self.dtype = matrix.dtype
        t = matrix.dtype.type
        self.axis = [matrix[r, 0] for r in range(3)]  # projection axis: the first column
        center = [t(s // 2) for s in volume_shape]

        # Retrieve the base plane (z, y, or x) that was used to compute the projection window.
        plane_index, distance = 0, np.finfo(matrix.dtype).max
        with np.errstate(all="ignore"):
            for j in range(3):
                if abs(self.axis[j]) > 0:
                    tmp = abs(center[j] / self.axis[j])
                    if tmp < distance:
                        plane_index, distance = j, tmp
        if not any(abs(a) > 0 for a in self.axis):
            # noa divides by zero here and converts the non-finite coordinates to integers.
            raise ValueError("the projection axis (first column of a forward matrix) is zero")

        height, width = image_shape
        ys = xp.arange(height, dtype=self.dtype).reshape(1, height, 1)
        xs = xp.arange(width, dtype=self.dtype).reshape(1, 1, width)
        # The image pixel in the volume, without its z: matrix[:, 1:] @ (y, x, 1).
        self.plane = [(matrix[r, 1] * ys + matrix[r, 2] * xs) + matrix[r, 3] for r in range(3)]
        # Distance along the projection axis from there to the selected plane through the centre
        # of the window (line-plane intersection).
        self.distance = (center[plane_index] - self.plane[plane_index]) / self.axis[plane_index]

    def coordinates(self, z0: int, z1: int, radius: int):
        """Components ``(nz, Ho, Wo)`` of the volume coordinates for window steps ``z0 .. z1 - 1``."""
        xp = self.xp
        zc = xp.arange(z0 - radius, z1 - radius, dtype=self.dtype).reshape(z1 - z0, 1, 1)
        return [
            (self.plane[r] + self.axis[r] * zc) + self.axis[r] * self.distance
            for r in range(3)
        ]


def _forward_layout(xp, matrices, in_batch, add_to_output, output_images, image_shape, dtype):
    """Host matrices ``(Bo.., N, r, 4)`` and the leading shape ``(Bo.., N)`` of the output images."""
    m = _matrices(xp, matrices, ((4, 4), (3, 4)), "forward projection matrices")
    single = m.ndim == 2
    if add_to_output:
        _check_output(xp, output_images, dtype, image_shape, "output_images")
        lead = tuple(int(s) for s in output_images.shape[:-2])
        if not single and tuple(m.shape[:-2]) != lead:
            raise ValueError(
                f"forward_projection_matrices should have shape={lead} (+ the matrix), but got shape={tuple(m.shape)}"
            )
    else:
        if output_images is not None:
            raise ValueError("output_images is only read with add_to_output=True")
        lead = in_batch + (1,) if single else tuple(int(s) for s in m.shape[:-2])
    if len(lead) != len(in_batch) + 1:
        raise ValueError(
            f"The batch axes are not compatible, input:batches={in_batch}, output:batches={lead[:-1]}"
        )
    _check_broadcast(in_batch, lead[:-1])
    host = _to_host(m)
    if single:
        host = np.broadcast_to(host, lead + tuple(host.shape))
    return host, lead


def _input_index(in_batch, out_index):
    """Index, in the input batch, of the element an output batch element reads (size 1 broadcasts)."""
    return tuple(0 if n == 1 else i for n, i in zip(in_batch, out_index))


def forward_project_3d(
    input_volume,
    projection_matrices,
    projection_window_size: int,
    *,
    image_shape: Sequence[int] | None = None,
    interp: Interp | str = Interp.LINEAR,
    add_to_output: bool = False,
    output_images=None,
):
    """Forward project a 3-D volume onto 2-D images, in real space (noa ``forward_project_3d``).

    Parameters
    ----------
    input_volume:
        ``(B.., D, Hi, Wi)`` volume; float32, float64, complex64 or complex128.
    projection_matrices:
        ``(Bo.., N, 4, 4)`` or ``(Bo.., N, 3, 4)`` matrices mapping image coordinates to volume
        coordinates (see the module docstring), one per output image; batch axes of size 1 of
        the volume are broadcast to ``Bo..``. Or a single 4x4 or 3x4 matrix: one image per
        volume (or, with ``add_to_output``, every image of ``output_images``).
    projection_window_size:
        Number of steps along the projection axis, see :func:`forward_projection_window_size`.
    image_shape:
        ``(Ho, Wo)`` of the images; default ``(Hi, Wi)``.
    interp:
        3-D interpolation of the volume (default LINEAR).
    add_to_output, output_images:
        With ``add_to_output=True`` the projections are added to ``output_images``
        ``(Bo.., N, Ho, Wo)``, which is not modified.

    Returns
    -------
    A new array ``(Bo.., N, Ho, Wo)`` of the dtype of the input.

    For each pixel ``(y, x)`` of image ``n`` and each step ``k`` of the window, the volume is
    read at ``M @ (k - size // 2, y, x, 1)`` moved along the projection axis so that step
    ``size // 2`` lies on a plane through ``volume_shape // 2``; the samples are summed.
    """
    xp = array_namespace(input_volume)
    input_volume, interp = _unwrap(input_volume, interp, 3, "input_volume")
    _check_data(input_volume, "input_volume")
    volume_shape = tuple(int(s) for s in input_volume.shape[-3:])
    in_batch = tuple(int(s) for s in input_volume.shape[:-3])
    image_shape = _shape_nd(volume_shape[1:] if image_shape is None else image_shape, 2, "image_shape")
    size = int(projection_window_size)
    if size < 1:
        raise ValueError(f"projection_window_size should be positive, but got {size}")
    radius = size // 2

    host, lead = _forward_layout(
        xp, projection_matrices, in_batch, add_to_output, output_images, image_shape, input_volume.dtype
    )
    step = max(1, _BLOCK_POINTS // (image_shape[0] * image_shape[1]))
    if xp is not np:  # one kernel launch, the same operations in the same order
        from ._project_gpu import forward_project_gpu, ray_parameters

        rays = np.stack([ray_parameters(host[index], volume_shape) for index in np.ndindex(*lead)])
        existing = output_images if add_to_output else xp.zeros(lead + image_shape, dtype=input_volume.dtype)
        volume_batch = _flat_batch_index(in_batch + (1,), lead)
        return forward_project_gpu(
            xp, input_volume, rays, xp.asarray(volume_batch), image_shape, interp, size, radius, step, existing,
        )
    output = output_images.copy() if add_to_output else xp.zeros(lead + image_shape, dtype=input_volume.dtype)
    for index in np.ndindex(*lead):
        rays = _Rays(xp, host[index], volume_shape, image_shape)
        volume = input_volume[_input_index(in_batch, index[:-1])]
        image = xp.zeros(image_shape, dtype=input_volume.dtype)
        for z0 in range(0, size, step):
            z1 = min(size, z0 + step)
            coordinates = xp.stack(rays.coordinates(z0, z1, radius), axis=-1)  # (nz, Ho, Wo, 3)
            # A window that is fully out of bounds reads zeros: skip it, as noa does.
            keep = ~is_interpolation_window_outbound(interp, volume_shape, coordinates)
            points = coordinates[keep]
            if int(points.shape[0]) == 0:
                continue
            samples = xp.zeros(keep.shape, dtype=input_volume.dtype)
            samples[keep] = _sample(volume, points, interp)
            image = image + samples.sum(axis=0)  # sum along the projection axis
        output[index] = output[index] + image
    return output


def backward_and_forward_project_3d(
    input_images,
    volume_shape: Sequence[int],
    backward_projection_matrices,
    forward_projection_matrices,
    projection_window_size: int,
    *,
    image_shape: Sequence[int] | None = None,
    interp: Interp | str = Interp.LINEAR,
    add_to_output: bool = False,
    output_images=None,
):
    """Backproject images into a virtual volume and forward project it at once
    (noa ``backward_and_forward_project_3d``).

    Parameters
    ----------
    input_images:
        ``(B.., Ni, Hi, Wi)`` images to backproject.
    volume_shape:
        ``(D, H, W)`` of the virtual volume.
    backward_projection_matrices:
        ``(B.., Ni, 4, 4)`` or ``(B.., Ni, 2, 4)`` matrices, volume to image coordinates, one per
        input image, or a single matrix. As in :func:`backward_project_3d`.
    forward_projection_matrices:
        ``(Bo.., No, 4, 4)`` or ``(Bo.., No, 3, 4)`` matrices, image to volume coordinates, one
        per output image, or a single matrix. As in :func:`forward_project_3d`.
    projection_window_size:
        See :func:`forward_projection_window_size`.
    image_shape:
        ``(Ho, Wo)`` of the output images; default ``(Hi, Wi)``.
    interp:
        2-D interpolation of the input images (default LINEAR).
    add_to_output, output_images:
        As in :func:`forward_project_3d`.

    Returns
    -------
    A new array ``(Bo.., No, Ho, Wo)`` of the dtype of the input.

    The virtual volume has no stored samples, so its edges are handled differently from
    :func:`forward_project_3d`: a sample is taken where every coordinate is within
    ``[-1, size]`` of its axis, and it is weighted linearly from 1 at the first and last voxel
    (coordinates ``0`` and ``size - 1``) to 0 one voxel outside. Inside the volume the two
    functions sample the same values, up to the interpolation of the stored volume.

    noa's documentation of this function describes the two sets of matrices the other way
    round; the code, and this port, use them as stated here.
    """
    xp = array_namespace(input_images)
    input_images, interp = _unwrap(input_images, interp, 2, "input_images")
    _check_data(input_images, "input_images")
    volume_shape = _shape_nd(volume_shape, 3, "volume_shape")
    in_batch = tuple(int(s) for s in input_images.shape[:-3])
    n_inputs = int(input_images.shape[-3])
    image_shape = _shape_nd(input_images.shape[-2:] if image_shape is None else image_shape, 2, "image_shape")
    size = int(projection_window_size)
    if size < 1:
        raise ValueError(f"projection_window_size should be positive, but got {size}")
    radius = size // 2

    backward = _matrices(xp, backward_projection_matrices, ((4, 4), (2, 4)), "backward projection matrices")
    backward_single = backward.ndim == 2
    if not backward_single and tuple(backward.shape[:-2]) != tuple(input_images.shape[:-2]):
        raise ValueError(
            f"backward_projection_matrices should have shape={tuple(input_images.shape[:-2])} (+ the matrix), "
            f"but got shape={tuple(backward.shape)}"
        )
    rows = (1, 2) if backward.shape[-2] == 4 else (0, 1)
    forward, lead = _forward_layout(
        xp, forward_projection_matrices, in_batch, add_to_output, output_images, image_shape, input_images.dtype
    )
    if forward.dtype != backward.dtype:
        raise TypeError("the backward and forward matrices should have the same precision")
    if not backward_single and lead[:-1] != in_batch:
        # As in backward_project_3d: noa would index the matrices beyond their batch axes.
        raise NotImplementedError(
            "an array of backward matrices with input batch axes broadcast to the output is not supported"
        )
    backward = _to_host(backward)

    coord = forward.dtype
    t = coord.type
    real = real_dtype(input_images.dtype)
    sizes = [t(s) for s in volume_shape]
    one = t(1)
    step = max(1, _BLOCK_POINTS // (image_shape[0] * image_shape[1]))
    if xp is not np:  # one kernel launch, the same operations in the same order
        from ._project_gpu import backward_and_forward_project_gpu, ray_parameters

        rays = np.stack([ray_parameters(forward[index], volume_shape) for index in np.ndindex(*lead)])
        existing = output_images if add_to_output else xp.zeros(lead + image_shape, dtype=input_images.dtype)
        image_batch = _flat_batch_index(in_batch + (1,), lead)
        matrix_index = np.zeros(lead, dtype=np.int64) if backward_single else image_batch
        return backward_and_forward_project_gpu(
            xp, input_images, _backward_rows(backward, rows, backward_single, n_inputs), rays,
            xp.asarray(image_batch), xp.asarray(matrix_index), volume_shape, image_shape, interp, size, radius,
            step, existing,
        )
    output = output_images.copy() if add_to_output else xp.zeros(lead + image_shape, dtype=input_images.dtype)
    for index in np.ndindex(*lead):
        rays = _Rays(xp, forward[index], volume_shape, image_shape)
        in_index = _input_index(in_batch, index[:-1])
        images = input_images[in_index]  # (Ni, Hi, Wi)
        matrices = backward if backward_single else backward[in_index]  # (r, 4) or (Ni, r, 4)
        image = xp.zeros(image_shape, dtype=input_images.dtype)
        for z0 in range(0, size, step):
            z1 = min(size, z0 + step)
            components = rays.coordinates(z0, z1, radius)
            # Stop the virtual volume one voxel beyond its edges (the samples there are
            # weighted down to zero below).
            reject = None
            for j in range(3):
                out = (components[j] < -one) | (components[j] > sizes[j])
                reject = out if reject is None else reject | out
            keep = ~reject
            points = [c[keep] for c in components]  # 3 x (P,)
            if int(points[0].shape[0]) == 0:
                continue

            # Sample the virtual volume (backprojection).
            value = None
            for i in range(n_inputs):
                mi = matrices if backward_single else matrices[i]
                image_coordinates = xp.stack(
                    [
                        ((mi[r, 0] * points[0] + mi[r, 1] * points[1]) + mi[r, 2] * points[2]) + mi[r, 3]
                        for r in rows
                    ],
                    axis=-1,
                )
                sampled = _sample(images[i], image_coordinates, interp)
                value = sampled if value is None else value + sampled

            # Smooth the volume edges using a linear weighting.
            for j in range(3):
                p = points[j]
                weight = xp.where(
                    p < 0, p + one, xp.where(p > sizes[j] - one, one - (p - sizes[j] + one), xp.ones_like(p))
                )
                value = value * weight.astype(real, copy=False)

            samples = xp.zeros(keep.shape, dtype=input_images.dtype)
            samples[keep] = value
            image = image + samples.sum(axis=0)
        output[index] = output[index] + image
    return output
