# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/Transform.hpp.
"""Real-space affine transforms of 2-D and 3-D arrays.

**The matrix is the inverse transform.** For every output index ``(z, y, x)`` the functions
compute ``inverse_matrix @ (z, y, x, 1)`` and interpolate the input there:

    output[z, y, x] = input(inverse_matrix @ (z, y, x, 1))

So the matrix maps *output* coordinates to *input* coordinates. To apply a forward transform
``A`` to the image (e.g. ``A = translate(c) @ affine(rotate(a)) @ translate(-c)`` to rotate by
``a`` about ``c``), pass its inverse: ``numpy.linalg.inv(A)``, or the product of the inverses in
reverse order, ``translate(c) @ affine(rotate(-a)) @ translate(-c)``. Examples, with the
conventions of ``noa_python.xform.geometry``:

- ``translate(-s)`` moves the content by ``+s``: with integer ``s`` and ``Border.PERIODIC`` it is
  ``numpy.roll(input, s)``.
- ``translate(c) @ affine(rotate(-pi / 2)) @ translate(-c)`` with ``c = (n // 2, n // 2)`` and an
  odd ``n`` turns the content of an ``n x n`` image by +90 degrees (``x`` towards ``y``), which
  is ``numpy.rot90(input, k=-1)``.

The centre of an axis of size ``n`` is ``n // 2``, as everywhere in noa.

Cubic B-spline: as in noa's array interface, the functions do **not** prefilter. With
``Interp.CUBIC_BSPLINE``, pass ``cubic_bspline_prefilter(input)`` to interpolate; raw data are
smoothed. (noa's ``Texture`` prefilters by default; textures are not ported.)
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..backend import array_namespace, block_elements, for_each_block, is_cupy
from .interpolation import Border, Interp, interpolate
from .texture import Texture, transform_texture

#: Output elements (batches included) transformed at a time. Bounds the temporaries of the interpolation.
_BLOCK_ELEMENTS = 1 << 20


def _matrix_elements(xp, matrices, rank: int):
    """The top ``rank`` rows of the matrices as ``element(r, c)``, with their batch shape and dtype."""
    host_single = False
    if is_cupy(matrices):
        if xp is np:
            raise TypeError("NumPy and CuPy arrays cannot be mixed in one call")
    elif xp is not np:
        # A single matrix is a parameter, like noa's Mat, and may live on the host. An array of
        # matrices is data and has to be on the device of the input, as in noa.
        matrices = np.asarray(matrices)
        if matrices.ndim != 2:
            raise TypeError("an array of matrices should be a CuPy array, like the input")
        host_single = True
    else:
        matrices = np.asarray(matrices)
    if matrices.ndim < 2 or tuple(matrices.shape[-2:]) not in ((rank, rank + 1), (rank + 1, rank + 1)):
        raise ValueError(
            f"a {rank}-D transform needs {rank}x{rank + 1} or {rank + 1}x{rank + 1} affine matrices, "
            f"but got shape {tuple(matrices.shape)}"
        )
    if matrices.size == 0:
        raise ValueError(f"the array of matrices should not be empty, but got shape {tuple(matrices.shape)}")
    # The precision of the matrices is the precision of the coordinates.
    if matrices.dtype != np.float32:
        matrices = matrices.astype(np.float64)
    batch = tuple(int(s) for s in matrices.shape[:-2])

    if host_single:
        def element(r, c):
            return matrices.dtype.type(matrices[r, c])
    else:
        def element(r, c):
            return matrices[..., r, c].reshape(batch + (1,) * rank)

    return element, batch, matrices.dtype


def _transform_gpu(xp, input, element, matrix_batch, coord_dtype, rank, interp, border, cvalue, output_shape):
    """:func:`transform` on a device. ``input`` already has the batch axes of the matrices, if any."""
    from ..backend import real_dtype
    from ._interpolate_gpu import interpolate_gpu
    from .interpolation import _batch_offsets

    interp = Interp.parse(interp).erase_fast()
    border = Border.parse(border)
    if border is Border.NOTHING:
        raise ValueError("Border.NOTHING is not supported by the interpolators")
    real = real_dtype(input.dtype)
    fill = input.dtype.type(cvalue) if border is Border.VALUE else input.dtype.type(0)
    first = input.ndim - rank
    in_batch = tuple(int(s) for s in input.shape[:first])
    padded = (1,) * (first - len(matrix_batch)) + tuple(matrix_batch) if matrix_batch else ()
    out_batch = np.broadcast_shapes(in_batch, padded) if matrix_batch else in_batch
    n_matrices = math.prod(matrix_batch) if matrix_batch else 1
    matrices = xp.empty((n_matrices, rank, rank + 1), dtype=coord_dtype)
    for r in range(rank):
        for c in range(rank + 1):
            matrices[:, r, c] = xp.asarray(element(r, c), dtype=coord_dtype).reshape(-1)
    which = xp.broadcast_to(xp.arange(n_matrices, dtype=xp.int64).reshape(padded), out_batch)
    n_spatial = math.prod(int(s) for s in input.shape[first:])
    return interpolate_gpu(
        xp, input, matrices, interp, border, fill, real, _batch_offsets(xp, in_batch, out_batch, n_spatial), which,
        tuple(output_shape), rank, affine=True,
    )


def _transform_texture(texture: Texture, inverse_matrices, rank: int, output_shape):
    """:func:`transform` of a texture: the method, the border and the constant are the texture's."""
    if texture.rank != rank:
        raise ValueError(f"a {rank}-D transform needs a {rank}-D texture, but its rank is {texture.rank}")
    if not texture.is_hardware:  # the result is that of the plain method on the array
        return transform(
            texture._array, inverse_matrices, rank=rank, interp=texture.interp.erase_fast(),
            border=texture.border, cvalue=texture.cvalue, output_shape=output_shape,
        )
    import cupy as xp

    first = len(texture.shape) - rank
    if output_shape is None:
        output_shape = texture.shape[first:]
    output_shape = tuple(int(s) for s in output_shape)
    if len(output_shape) != rank or any(s <= 0 for s in output_shape):
        raise ValueError(f"output_shape should be {rank} positive sizes, but got {output_shape}")
    element, matrix_batch, coord_dtype = _matrix_elements(xp, inverse_matrices, rank)
    n_batch = max(first, len(matrix_batch))
    in_batch = (1,) * (n_batch - first) + texture.shape[:first]
    padded = (1,) * (n_batch - len(matrix_batch)) + tuple(matrix_batch)
    out_batch = np.broadcast_shapes(in_batch, padded) if matrix_batch else in_batch
    n_matrices = math.prod(matrix_batch) if matrix_batch else 1
    matrices = xp.empty((n_matrices, rank, rank + 1), dtype=coord_dtype)
    for r in range(rank):
        for c in range(rank + 1):
            matrices[:, r, c] = xp.asarray(element(r, c), dtype=coord_dtype).reshape(-1)
    which = xp.arange(n_matrices, dtype=xp.int64).reshape(padded if matrix_batch else (1,) * n_batch)
    return transform_texture(xp, texture, matrices, which, in_batch, out_batch, output_shape)


def transform(
    input,
    inverse_matrices,
    *,
    rank: int,
    interp: Interp | str = Interp.LINEAR,
    border: Border | str = Border.ZERO,
    cvalue=0,
    output_shape: Sequence[int] | None = None,
):
    """Apply one or several 2-D or 3-D affine transforms (noa ``transform``).

    Parameters
    ----------
    input:
        ``(B.., H, W)`` for ``rank=2`` or ``(B.., D, H, W)`` for ``rank=3``; float32, float64,
        complex64 or complex128. Or a :class:`~noa_python.xform.Texture` of that rank: its
        method, border and constant are then used, and ``interp``, ``border`` and ``cvalue``
        are ignored, as in noa.
    inverse_matrices:
        The inverse affine matrices, mapping output to input coordinates, in ``(z, y, x)``
        order: ``(R, R + 1)`` (truncated) or ``(R + 1, R + 1)`` with ``R = rank``; the last row
        of a square matrix is not read. Either one matrix, or an array ``(Bm.., ., .)`` of
        them, one per batch element. Their dtype (float32, or else float64) is the precision
        in which the coordinates are computed. A linear ``(R, R)`` matrix is not accepted, as
        in noa: wrap it with ``geometry.affine``.
        A single matrix may be a NumPy array (or nested sequence) whatever the input is; an
        array of matrices must be of the same kind as the input.
    rank:
        2 or 3.
    interp, border, cvalue:
        Interpolation method (default LINEAR), border mode (default ZERO; NOTHING is not
        supported) and the constant of ``Border.VALUE``.
    output_shape:
        ``(Ho, Wo)`` or ``(Do, Ho, Wo)`` of the output; the input's by default. The output
        window starts at the same index as the input window: a translation in the matrix moves
        the window.

    Returns
    -------
    A new array ``(Bo.., [Do,] Ho, Wo)`` of the dtype of ``input``, where ``Bo..`` is the batch
    shape of the input broadcast against that of the matrices.

    See the module docstring for the direction of the transform and for cubic B-splines.
    """
    if rank not in (2, 3):
        raise ValueError(f"rank should be 2 or 3, but got {rank}")
    if isinstance(input, Texture):
        return _transform_texture(input, inverse_matrices, rank, output_shape)
    xp = array_namespace(input)
    if input.ndim < rank:
        raise ValueError(f"a {rank}-D transform needs an input with {rank} or more axes, got {input.ndim}")
    if input.size == 0:
        raise ValueError("empty array detected")
    first = input.ndim - rank
    if output_shape is None:
        output_shape = input.shape[first:]
    output_shape = tuple(int(s) for s in output_shape)
    if len(output_shape) != rank or any(s <= 0 for s in output_shape):
        raise ValueError(f"output_shape should be {rank} positive sizes, but got {output_shape}")

    element, matrix_batch, coord_dtype = _matrix_elements(xp, inverse_matrices, rank)

    # coordinates = inverse_matrix @ (z, y, x, 1), as a left fold over the columns (noa's dot).
    axes = []
    for axis, size in enumerate(output_shape):
        shape = [1] * rank
        shape[axis] = size
        axes.append(xp.arange(size, dtype=coord_dtype).reshape(shape))

    per_batch = bool(matrix_batch)
    if per_batch:  # one matrix per batch element: align the two sets of batch axes on the right
        n_batch = max(first, len(matrix_batch))
        input = input.reshape((1,) * (n_batch - first) + tuple(input.shape))

    if xp is not np:  # one kernel computes the coordinates and interpolates
        return _transform_gpu(xp, input, element, matrix_batch, coord_dtype, rank, interp, border, cvalue, output_shape)

    def slab(start: int, stop: int):
        """The output elements ``start:stop`` along the first transformed axis."""
        slab_axes = [axes[0][start:stop]] + axes[1:]
        slab_shape = (stop - start,) + output_shape[1:]
        components = []
        for r in range(rank):
            acc = element(r, 0) * slab_axes[0]
            for c in range(1, rank):
                acc = acc + element(r, c) * slab_axes[c]
            acc = acc + element(r, rank)
            components.append(xp.broadcast_to(acc, matrix_batch + slab_shape))
        coordinates = xp.stack(components, axis=-1)  # (Bm.., [Do,] Ho, Wo, R)
        if not per_batch:
            return interpolate(input, coordinates, interp, border, cvalue)
        coordinates = coordinates.reshape((1,) * (n_batch - len(matrix_batch)) + tuple(coordinates.shape))
        return interpolate(input, coordinates, interp, border, cvalue, per_batch=True)

    # The coordinates and the interpolation window of a whole volume take hundreds of bytes per element:
    # work on slabs of the output and keep the temporaries to those of one slab.
    n_batches = max(math.prod(input.shape[: input.ndim - rank]), math.prod(matrix_batch), 1)
    per_step = n_batches * math.prod(output_shape[1:])
    step = max(1, block_elements(xp, per_step * output_shape[0], _BLOCK_ELEMENTS) // per_step)
    if step >= output_shape[0]:
        return slab(0, output_shape[0])
    def write(start: int, part=None):
        stop = min(start + step, output_shape[0])
        output[(Ellipsis, slice(start, stop)) + (slice(None),) * (rank - 1)] = (
            slab(start, stop) if part is None else part
        )

    # The first slab gives the batch shape and dtype; the others fill the output, on several threads.
    first_part = slab(0, min(step, output_shape[0]))
    output = xp.empty(tuple(first_part.shape[: first_part.ndim - rank]) + output_shape, dtype=first_part.dtype)
    write(0, first_part)
    del first_part
    for_each_block(xp, write, range(step, output_shape[0], step))
    return output


def transform_2d(
    input,
    inverse_matrices,
    *,
    interp: Interp | str = Interp.LINEAR,
    border: Border | str = Border.ZERO,
    cvalue=0,
    output_shape: Sequence[int] | None = None,
):
    """Apply one or several 2-D affine transforms: :func:`transform` with ``rank=2``.

    ``inverse_matrices`` are 2x3 or 3x3 ``(y, x)`` matrices mapping output to input coordinates.
    """
    return transform(
        input, inverse_matrices, rank=2, interp=interp, border=border, cvalue=cvalue,
        output_shape=output_shape,
    )


def transform_3d(
    input,
    inverse_matrices,
    *,
    interp: Interp | str = Interp.LINEAR,
    border: Border | str = Border.ZERO,
    cvalue=0,
    output_shape: Sequence[int] | None = None,
):
    """Apply one or several 3-D affine transforms: :func:`transform` with ``rank=3``.

    ``inverse_matrices`` are 3x4 or 4x4 ``(z, y, x)`` matrices mapping output to input coordinates.
    """
    return transform(
        input, inverse_matrices, rank=3, interp=interp, border=border, cvalue=cvalue,
        output_shape=output_shape,
    )
