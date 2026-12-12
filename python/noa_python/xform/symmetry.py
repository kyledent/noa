# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/xform/Symmetry.hpp and src/noa/xform/core/Symmetry.hpp.
"""Point-group symmetry matrices and the symmetrisation of 2-D and 3-D arrays.

**Only the cyclic groups ``CX`` are supported, as in noa** (``Symmetry.hpp`` checks
``type == 'C' and order > 0``; dihedral, octahedral and icosahedral groups are a TODO there).

Conventions:

- Matrices and vectors are in ``(z, y, x)`` order. The axis of a 3-D ``CX`` symmetry is ``z``.
- A :class:`Symmetry` holds ``order - 1`` rotation matrices: **the identity is not stored**, the
  symmetrise functions add its term themselves. Matrix ``i`` (from 0) is the rotation by
  ``(i + 1) * 2 * pi / order``: ``geometry.rotate`` in 2-D and ``geometry.rotate_z`` in 3-D,
  computed in double precision and then cast.
- For every output index ``p`` the symmetrise functions compute

      q         = post_inverse_matrix @ p
      output[p] = scaling * ( input(pre @ q) + sum_k input(pre @ (S_k @ (q - c) + c)) )

  where ``S_k`` are the stored matrices, ``c`` the symmetry centre (``n // 2`` of each *input*
  axis by default), ``pre``/``post`` the optional inverse affine matrices (they map output to
  input coordinates, as in ``xform.transform``), and ``scaling = 1 / order`` with
  ``normalize=True`` (the default), 1 otherwise. Out-of-bound samples are zero
  (``Border.ZERO``); there is no other border mode.
- Coordinates are computed in the precision of the symmetry matrices (float32 by default), and
  ``pre``/``post`` matrices must have that precision, as in noa.

Three behaviours of the C++ are reproduced rather than changed (see the tests that pin them):

- Without ``pre`` and ``post`` matrices the identity term is the input sample itself, not an
  interpolated value. With ``Interp.CUBIC_BSPLINE`` on prefiltered data the identity term is
  then a B-spline *coefficient*, while the other terms are interpolated values.
- ``C1`` builds (zero matrices) but cannot be used to symmetrise: noa refuses an empty array of
  matrices, and so does :func:`symmetrize`.
- Without ``pre`` and ``post`` matrices noa reads ``input[p]`` unchecked, so an output larger
  than the input reads out of bounds. That case raises ``NotImplementedError`` here.

Cubic B-spline: as in ``xform.transform``, the functions do not prefilter.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Sequence

import numpy as np

from ..backend import array_namespace, is_cupy, real_dtype
from . import geometry
from .interpolation import Border, Interp, interpolate
from .transform import _matrix_elements

__all__ = [
    "SymmetryCode",
    "Symmetry",
    "cx_symmetry_matrices",
    "symmetrize",
    "symmetrize_2d",
    "symmetrize_3d",
]

_SPACES = " \t\n\v\f\r"  # std::isspace in the "C" locale
_INTEGER = re.compile(r"-?[0-9]+")


def _parse_i32(text: str):
    """noa ``parse<i32>``: skip leading blanks and one ``+``, then read a leading integer
    (``std::from_chars``: what follows the digits is ignored). None on failure or overflow."""
    text = text.lstrip(_SPACES)
    if len(text) > 1 and text[0] == "+":
        text = text[1:]
    match = _INTEGER.match(text)
    if match is None:
        return None
    value = int(match.group())
    if not -(2 ** 31) <= value < 2 ** 31:
        return None
    return value


@dataclasses.dataclass(frozen=True)
class SymmetryCode:
    """A symmetry code: a one-character ``type`` (upper case) and an ``order`` (0 when absent)."""

    order: int = 0
    type: str = ""

    @staticmethod
    def from_string(symmetry: str) -> "SymmetryCode | None":
        """Parse ``"C4"``, ``" c12 "``, ``"O"``... None when the string is empty or the order is
        not an integer. Any character is accepted as the type: support is decided by
        :class:`Symmetry`."""
        symmetry = symmetry.strip(_SPACES)
        if not symmetry:
            return None
        order = 0
        if len(symmetry) > 1:
            order = _parse_i32(symmetry[1:])
            if order is None:
                return None
        return SymmetryCode(order=order, type=symmetry[0].upper())

    def to_string(self) -> str:
        return f"{self.type}{self.order}" if self.order else self.type


def cx_symmetry_matrices(order: int, rank: int, dtype=np.float32, xp=np):
    """The ``order - 1`` rotation matrices of the ``CX`` symmetry, identity excluded
    (noa ``details::set_cx_symmetry_matrices``, which takes the output span instead).

    Returns ``(order - 1, rank, rank)`` matrices of ``dtype`` in ``(z, y, x)`` order; matrix
    ``i`` rotates by ``(i + 1) * 2 * pi / order``, about ``z`` for ``rank=3``.
    """
    if rank not in (2, 3):
        raise ValueError(f"rank should be 2 or 3, but got {rank}")
    order = int(order)
    if order < 1:
        raise ValueError(f"the order should be 1 or more, but got {order}")
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"symmetry matrices are float32 or float64, but got {dtype}")
    # In double precision, then cast, as in noa.
    angle = np.pi * 2 / np.float64(order)
    angles = np.arange(1, order, dtype=np.float64) * angle
    matrices = geometry.rotate(angles) if rank == 2 else geometry.rotate_z(angles)
    return xp.asarray(matrices.astype(dtype))


class Symmetry:
    """Symmetry rotation matrices (noa ``Symmetry<T, N>``).

    ``Symmetry("C4", 3)`` builds the three ``(z, y, x)`` matrices of a four-fold axis along z,
    in float32 on the host; pass ``dtype=`` and ``xp=cupy`` for the other choices. Only ``CX``
    with ``X >= 1`` is supported; anything else raises ``ValueError``.

    Attributes: ``code`` (:class:`SymmetryCode`), ``rank`` (2 or 3) and ``matrices``, the
    ``(order - 1, rank, rank)`` array, identity excluded.
    """

    def __init__(self, code: "SymmetryCode | str", rank: int, *, dtype=np.float32, xp=np):
        if isinstance(code, str):
            parsed = SymmetryCode.from_string(code)
            if parsed is None:
                raise ValueError(f'failed to parse "{code}" to a valid symmetry')
            code = parsed
        if rank not in (2, 3):
            raise ValueError(f"rank should be 2 or 3, but got {rank}")
        if not (code.type == "C" and code.order > 0):
            raise ValueError(f"{code.to_string()} symmetry is not supported")
        self._code = code
        self._matrices = cx_symmetry_matrices(code.order, rank, dtype, xp)

    @classmethod
    def from_matrices(cls, matrices, code: SymmetryCode) -> "Symmetry":
        """Import existing ``(n, N, N)`` matrices. Nothing but the shape and dtype is checked.
        The identity should not be included: the symmetrise functions apply it themselves."""
        array_namespace(matrices)
        if matrices.ndim != 3 or tuple(matrices.shape[1:]) not in ((2, 2), (3, 3)):
            raise ValueError(f"expected (n, 2, 2) or (n, 3, 3) matrices, but got shape {tuple(matrices.shape)}")
        if matrices.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(f"symmetry matrices are float32 or float64, but got {matrices.dtype}")
        out = cls.__new__(cls)
        out._code = code
        out._matrices = matrices
        return out

    @property
    def code(self) -> SymmetryCode:
        return self._code

    @property
    def matrices(self):
        return self._matrices

    @property
    def rank(self) -> int:
        return int(self._matrices.shape[-1])

    @property
    def dtype(self) -> np.dtype:
        return self._matrices.dtype

    def is_empty(self) -> bool:
        """Whether there is no matrix (``C1``)."""
        return int(self._matrices.shape[0]) == 0

    def to(self, xp) -> "Symmetry":
        """A copy with the matrices owned by ``xp`` (``numpy`` or ``cupy``)."""
        if xp is np:
            matrices = self._matrices.get() if is_cupy(self._matrices) else self._matrices.copy()
        else:
            matrices = xp.array(self._matrices)
        return Symmetry.from_matrices(matrices, self._code)

    def __len__(self) -> int:
        return int(self._matrices.shape[0])

    def __repr__(self) -> str:
        return f"Symmetry({self._code.to_string()!r}, rank={self.rank}, dtype={self.dtype})"


def _affine(element, components, rank: int):
    """``matrix @ (components, 1)`` as a left fold over the columns (noa's dot product)."""
    out = []
    for r in range(rank):
        acc = element(r, 0) * components[0]
        for c in range(1, rank):
            acc = acc + element(r, c) * components[c]
        out.append(acc + element(r, rank))
    return out


def _sample(xp, input, components, rank: int, interp):
    """Interpolate ``input`` at the coordinates given as ``rank`` broadcastable components."""
    full = np.broadcast_shapes(*(tuple(c.shape) for c in components))
    coordinates = xp.stack([xp.broadcast_to(c, full) for c in components], axis=-1)
    matrix_batch = full[: len(full) - rank]
    if not matrix_batch:
        return interpolate(input, coordinates, interp, Border.ZERO)
    first = input.ndim - rank
    n_batch = max(first, len(matrix_batch))
    if getattr(input, "_is_texture", False):
        input = input.with_batch((1,) * (n_batch - first) + tuple(input.shape[:first]))
    else:
        input = input.reshape((1,) * (n_batch - first) + tuple(input.shape))
    coordinates = coordinates.reshape((1,) * (n_batch - len(matrix_batch)) + tuple(coordinates.shape))
    return interpolate(input, coordinates, interp, Border.ZERO, per_batch=True)


def symmetrize(
    input,
    symmetry: Symmetry,
    pre_inverse_matrices=None,
    post_inverse_matrices=None,
    *,
    symmetry_center: Sequence[float] | None = None,
    interp: Interp | str = Interp.LINEAR,
    normalize: bool = True,
    output_shape: Sequence[int] | None = None,
):
    """Symmetrise 2-D or 3-D array(s) (noa ``symmetrize``); the rank is that of ``symmetry``.

    Parameters
    ----------
    input:
        ``(B.., H, W)`` or ``(B.., D, H, W)``; float32, float64, complex64 or complex128.
    symmetry:
        The symmetry, of the same kind (NumPy or CuPy) as ``input``.
    pre_inverse_matrices:
        Optional inverse affine matrices applied before the symmetry, to bring the input onto
        the symmetry axis and centre: ``(R, R + 1)`` or ``(R + 1, R + 1)``, one matrix or an
        array ``(B.., ., .)`` of them. They are applied once per symmetry operation.
    post_inverse_matrices:
        Optional inverse affine matrices applied after the symmetry, e.g. to move the
        symmetrised output back to where the input was. Same shapes.
        Both kinds must have the dtype of the symmetry matrices; a single matrix may be a NumPy
        array whatever the input is, an array of matrices must be of the kind of the input.
    symmetry_center:
        ``(y, x)`` or ``(z, y, x)`` centre of the symmetry; ``n // 2`` of each input axis by
        default.
    interp:
        Interpolation method (default LINEAR); every method is supported.
    normalize:
        Divide the sum by the order, so that the output has the value range of the input.
    output_shape:
        ``(Ho, Wo)`` or ``(Do, Ho, Wo)``; the input's by default. The output window starts at
        the same index as the input window.

    Returns
    -------
    A new array ``(Bo.., [Do,] Ho, Wo)`` of the dtype of ``input``; ``Bo..`` is the batch shape
    of the input broadcast against those of the matrices.

    See the module docstring for the formula and for the behaviours inherited from noa.
    """
    if not isinstance(symmetry, Symmetry):
        raise TypeError("symmetry should be a Symmetry")
    xp = array_namespace(input, symmetry.matrices)
    rank = symmetry.rank
    if input.ndim < rank:
        raise ValueError(f"a {rank}-D symmetry needs an input with {rank} or more axes, got {input.ndim}")
    if input.size == 0 or symmetry.is_empty():
        raise ValueError("empty array detected")
    real = real_dtype(input.dtype)
    interp = Interp.parse(interp)
    is_texture = getattr(input, "_is_texture", False)
    if is_texture:  # the method is the texture's; out-of-bounds samples are zeros, as in noa
        input.require_zero_border()
    first = input.ndim - rank
    input_shape = tuple(int(s) for s in input.shape[first:])
    if output_shape is None:
        output_shape = input_shape
    output_shape = tuple(int(s) for s in output_shape)
    if len(output_shape) != rank or any(s <= 0 for s in output_shape):
        raise ValueError(f"output_shape should be {rank} positive sizes, but got {output_shape}")

    coord_dtype = symmetry.dtype
    ctype = coord_dtype.type

    def elements(matrices, name):
        if matrices is None:
            return None
        element, _, dtype = _matrix_elements(xp, matrices, rank)
        if dtype != coord_dtype:
            raise TypeError(
                f"{name} should have the dtype of the symmetry matrices ({coord_dtype}), but got {dtype}"
            )
        return element

    pre = elements(pre_inverse_matrices, "pre_inverse_matrices")
    post = elements(post_inverse_matrices, "post_inverse_matrices")

    # The centre is a double in noa's options, and is cast to the precision of the coordinates.
    if symmetry_center is None:
        center = [np.float64(s // 2) for s in input_shape]
    else:
        center = [np.float64(c) for c in np.asarray(symmetry_center, dtype=np.float64).reshape(-1)]
        if len(center) != rank:
            raise ValueError(f"symmetry_center should have {rank} values, but got {len(center)}")
    center = [ctype(c) for c in center]

    coordinates = []
    for axis, size in enumerate(output_shape):
        shape = [1] * rank
        shape[axis] = size
        coordinates.append(xp.arange(size, dtype=coord_dtype).reshape(shape))

    if pre is None and post is None:
        # noa skips the interpolation: value = input[indices], with no bound check.
        if any(o > i for o, i in zip(output_shape, input_shape)):
            raise NotImplementedError(
                "without pre/post matrices noa reads input[output index] unchecked, so an output "
                "larger than the input is out of bounds; pass an identity matrix to interpolate"
            )
        window = (Ellipsis,) + tuple(slice(0, s) for s in output_shape)
        if is_texture and input.array is None:
            raise NotImplementedError(
                "without pre/post matrices the input is read by index, which a hardware texture "
                "cannot do; pass an identity matrix to interpolate"
            )
        value = (input.array if is_texture else input)[window]
    else:
        if post is not None:
            coordinates = _affine(post, coordinates, rank)
        first_term = coordinates if pre is None else _affine(pre, coordinates, rank)
        value = _sample(xp, input, first_term, rank, interp)

    coordinates = [c - center[r] for r, c in enumerate(coordinates)]
    matrices = symmetry.matrices
    for k in range(len(symmetry)):
        matrix = matrices[k]
        rotated = []
        for r in range(rank):
            acc = matrix[r, 0] * coordinates[0]
            for c in range(1, rank):
                acc = acc + matrix[r, c] * coordinates[c]
            rotated.append(acc + center[r])
        if pre is not None:
            rotated = _affine(pre, rotated, rank)
        value = value + _sample(xp, input, rotated, rank, interp)

    if normalize:
        # 1 / (count + 1) in the real type of the input, as in noa.
        value = value * (real.type(1) / real.type(len(symmetry) + 1))
    return xp.asarray(value).astype(input.dtype, copy=False)


def symmetrize_2d(
    input,
    symmetry: Symmetry,
    pre_inverse_matrices=None,
    post_inverse_matrices=None,
    *,
    symmetry_center: Sequence[float] | None = None,
    interp: Interp | str = Interp.LINEAR,
    normalize: bool = True,
    output_shape: Sequence[int] | None = None,
):
    """Symmetrise 2-D array(s): :func:`symmetrize` with a 2-D symmetry."""
    if isinstance(symmetry, Symmetry) and symmetry.rank != 2:
        raise ValueError("symmetrize_2d needs a 2-D Symmetry")
    return symmetrize(
        input, symmetry, pre_inverse_matrices, post_inverse_matrices,
        symmetry_center=symmetry_center, interp=interp, normalize=normalize, output_shape=output_shape,
    )


def symmetrize_3d(
    input,
    symmetry: Symmetry,
    pre_inverse_matrices=None,
    post_inverse_matrices=None,
    *,
    symmetry_center: Sequence[float] | None = None,
    interp: Interp | str = Interp.LINEAR,
    normalize: bool = True,
    output_shape: Sequence[int] | None = None,
):
    """Symmetrise 3-D array(s): :func:`symmetrize` with a 3-D symmetry."""
    if isinstance(symmetry, Symmetry) and symmetry.rank != 3:
        raise ValueError("symmetrize_3d needs a 3-D Symmetry")
    return symmetrize(
        input, symmetry, pre_inverse_matrices, post_inverse_matrices,
        symmetry_center=symmetry_center, interp=interp, normalize=normalize, output_shape=output_shape,
    )
