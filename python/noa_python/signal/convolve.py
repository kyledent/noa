# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/Convolve.hpp.
"""Real-space convolution with a general kernel, or with one 1-D kernel per axis.

What noa computes, and so what this module computes:

- **The kernel is not flipped.** With a kernel of ``k`` elements on an axis and ``halo = k // 2``,
  ``output[i] = sum_w input[i - halo + w] * filter[w]``. This is a cross-correlation; it equals a
  convolution only for a kernel that is symmetric about its centre.
- **Kernels have an odd number of elements on every convolved axis**, so the centre is the
  element ``k // 2``. An even size is refused, as in noa.
- **Borders.** ``Border.ZERO`` (the default): terms that fall outside the array are left out of
  the sum. ``Border.REFLECT``: the index is reflected about the edge element,
  ``(d c b | a b c d | c b a)``, by noa's ``index_at``; an axis of size 1 reads its only element.
  No other border is available.
- **Precision.** The input is cast to the dtype of the filter, the sum is accumulated in the
  dtype of the filter, starting from zero and in row-major order of the kernel, and the result
  is cast to the dtype of the output, which here is the dtype of the input. A float32 image with
  a float64 kernel is therefore summed in double precision and rounded once at the end; a
  float64 image with a float32 kernel is summed in single precision.
- **Batches.** Leading axes are batch axes. A filter is either unbatched (``rank`` axes, or one
  axis for a separable filter) or has the batch axes of the output in front. Batch axes of the
  input that are 1 are broadcast to the output.

noa has separate code for kernels of 3 and 5 elements per axis, for kernels with one convolved
axis (which use the separable kernels), and for the GPU. They all sum the same terms in the same
order, so one implementation stands for all of them here: a sum over the kernel elements of
shifted views of the input.

Not ported: the output and temporary-buffer arguments (results are new arrays), ``CompileOptions``,
and the ``ConvolveOptions`` struct, whose only member is the ``border=`` argument here.
"""
from __future__ import annotations

import numpy as np

from ..backend import array_namespace
from ..xform.interpolation import Border, index_at
from .filter_spectrum import checked_rank

__all__ = [
    "convolve",
    "convolve_1d",
    "convolve_2d",
    "convolve_3d",
    "convolve_separable",
    "convolve_separable_1d",
    "convolve_separable_2d",
    "convolve_separable_3d",
]


def _check_scalar_dtype(name: str, array) -> None:
    # noa: "integers or floating-points" (nt::scalar).
    if np.dtype(array.dtype).kind not in "iuf":
        raise TypeError(f"{name} should hold integers or floating-points, but got {name}:dtype={array.dtype}")


def _parse_border(border) -> Border:
    border = Border.parse(border)
    if border not in (Border.ZERO, Border.REFLECT):
        # noa panics here (an exception), with this message.
        raise NotImplementedError(
            f"The border mode should be {Border.ZERO!r} or {Border.REFLECT!r}, but got {border!r}"
        )
    return border


def _output_batch(input_batch: tuple, filter_batches: list) -> tuple:
    """Batch shape of the output: that of the batched filters, else that of the input.

    noa is given the output. A batched filter must have exactly its batch axes, and the input
    must have them too or 1.
    """
    output_batch = tuple(input_batch)
    if filter_batches:
        output_batch = tuple(filter_batches[0])
        for batch in filter_batches[1:]:
            if tuple(batch) != output_batch:
                raise ValueError(
                    f"The batch axes are not compatible, filter:batches={tuple(batch)}, output:batches={output_batch}"
                )
    broadcast = tuple(o if i == 1 else i for i, o in zip(input_batch, output_batch))
    if broadcast != output_batch:
        raise ValueError(
            f"The batch axes are not compatible, input:batches={tuple(input_batch)}, output:batches={output_batch}"
        )
    return output_batch


_GPU_SOURCE = r"""
__device__ inline long long reflect(long long index, long long size)
{
    if (size == 1)
        return 0;
    const long long period = 2 * size - 2;
    const long long i = (index < 0 ? -index : index) % period;
    return i >= size ? period - i : i;
}

// One thread per output element; the terms are added in row-major order of the filter, from zero.
// sizes and filter sizes: the three sizes of the convolved axes, right-aligned (1 for a missing axis).
extern "C" __global__ void convolve(
    const T* input, const T* filter, T* output, const long long* input_batch, const long long* filter_batch,
    long long total, int reflected, long long size0, long long size1, long long size2,
    long long filter0, long long filter1, long long filter2)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const long long sizes[3] = {size0, size1, size2};
    const long long taps[3] = {filter0, filter1, filter2};
    const long long elements = size0 * size1 * size2;
    const long long b = e / elements;
    const long long p = e % elements;
    const long long at[3] = {p / (size1 * size2), (p / size2) % size1, p % size2};
    const T* data = input + input_batch[b] * elements;
    const T* weights = filter + filter_batch[b] * filter0 * filter1 * filter2;
    T sum = (T)0;
    long long index[3];
    for (long long a = 0; a < filter0; ++a) {
        for (long long c = 0; c < filter1; ++c) {
            for (long long d = 0; d < filter2; ++d) {
                const long long w[3] = {a, c, d};
                bool inside = true;
                for (int j = 0; j < 3; ++j) {
                    index[j] = at[j] - taps[j] / 2 + w[j];
                    if (reflected)
                        index[j] = reflect(index[j], sizes[j]);
                    else
                        inside = inside && index[j] >= 0 && index[j] < sizes[j];
                }
                if (inside)  // with zeros beyond the border the term is skipped, not added as a zero
                    sum = sum + data[(index[0] * size1 + index[1]) * size2 + index[2]]
                              * weights[(a * filter1 + c) * filter2 + d];
            }
        }
    }
    output[e] = sum;
}
"""
_GPU_KERNELS: dict = {}


def _accumulate_gpu(xp, x, flt, rank: int, border: Border, output_batch: tuple):
    """:func:`_accumulate` as one kernel launch, for a float32 or float64 filter: the same terms in
    the same order, without fused multiply-add."""
    name = flt.dtype.name
    kernel = _GPU_KERNELS.get(name)
    if kernel is None:
        source = f"typedef {'float' if name == 'float32' else 'double'} T;\n" + _GPU_SOURCE
        kernel = _GPU_KERNELS[name] = xp.RawKernel(source, "convolve", options=("--fmad=false",))
    nb = x.ndim - rank
    ranked = tuple(int(n) for n in x.shape[nb:])
    sizes = (1,) * (3 - rank) + ranked
    taps = (1,) * (3 - rank) + tuple(int(k) for k in flt.shape[flt.ndim - rank:])

    def batch_index(batch):
        index = np.arange(int(np.prod(batch, dtype=np.int64)), dtype=np.int64).reshape(batch)
        return xp.asarray(np.broadcast_to(index, output_batch).copy().reshape(-1))

    output = xp.empty(tuple(output_batch) + ranked, dtype=flt.dtype)
    total = int(output.size)
    threads = 256
    kernel(((total + threads - 1) // threads,), (threads,),
           (xp.ascontiguousarray(x, dtype=flt.dtype), xp.ascontiguousarray(flt), output,
            batch_index(tuple(x.shape[:nb])), batch_index(tuple(flt.shape[: flt.ndim - rank])),
            np.int64(total), np.int32(border is Border.REFLECT),
            np.int64(sizes[0]), np.int64(sizes[1]), np.int64(sizes[2]),
            np.int64(taps[0]), np.int64(taps[1]), np.int64(taps[2])))
    return output


def _accumulate(xp, x, flt, rank: int, border: Border, output_batch: tuple):
    """``sum_w x[i - halo + w] * flt[w]`` over the last ``rank`` axes, in the dtype of ``flt``.

    ``flt`` has ``rank`` axes, or the output batch axes and then ``rank`` axes. The terms are
    added one kernel element at a time, in row-major order of the kernel, as noa's loops do.
    """
    if xp is not np and flt.dtype in (np.float32, np.float64) and x.size and flt.size:
        return _accumulate_gpu(xp, x, flt, rank, border, output_batch)
    nb = x.ndim - rank
    ranked = x.shape[nb:]
    sizes = flt.shape[flt.ndim - rank:]
    halos = tuple(k // 2 for k in sizes)
    batched = flt.ndim > rank
    x = x.astype(flt.dtype, copy=False)  # noa: static_cast<filter_value_type>(input)
    acc = xp.zeros(tuple(output_batch) + tuple(ranked), dtype=flt.dtype)
    lead = (slice(None),) * nb

    if border is Border.REFLECT:
        # Gather every index the kernel can reach, once per axis; taps are then plain views.
        for a in range(rank):
            if sizes[a] > 1:
                n = ranked[a]
                indices = index_at(Border.REFLECT, n, xp.arange(-halos[a], n + halos[a]))
                x = xp.take(x, indices, axis=nb + a)

    for w in np.ndindex(*sizes):
        tap = flt[(Ellipsis,) + w]
        if batched:
            tap = tap.reshape(tap.shape + (1,) * rank)
        if border is Border.REFLECT:
            src = lead + tuple(slice(w[a], w[a] + ranked[a]) for a in range(rank))
            acc += x[src] * tap
            continue
        # Border.ZERO: out-of-bounds terms are skipped, not added as zeros.
        dst, src = [], []
        for a in range(rank):
            offset = w[a] - halos[a]
            lo, hi = max(0, -offset), ranked[a] - max(0, offset)
            dst.append(slice(lo, hi))
            src.append(slice(lo + offset, hi + offset))
        if any(s.stop <= s.start for s in dst):
            continue
        acc[lead + tuple(dst)] += x[lead + tuple(src)] * tap
    return acc


def convolve(input, filter, *, rank: int | None = None, border: Border | str = Border.ZERO):
    """1-D, 2-D or 3-D convolution (noa ``convolve<RANK>``). The kernel is not flipped.

    Parameters
    ----------
    input:
        ``((B..,) W)``, ``((B..,) H, W)`` or ``((B..,) D, H, W)`` array of integers or
        floating-points.
    filter:
        ``(Wf)``, ``(Hf, Wf)`` or ``(Df, Hf, Wf)``, or the same with the batch axes of the output
        in front (as many as the input has). The ranked axes have an odd number of elements.
    rank:
        Number of trailing axes to convolve (a template argument in noa). Without it, it is 1
        for a 1-D array and is read from the shape by the ``B..DHW`` rule for arrays with four
        or more axes: ``(1, 1, H, W)`` has rank 2.
    border:
        ``Border.ZERO`` or ``Border.REFLECT``.

    Returns
    -------
    A new array with the dtype of the input and the shape ``(batch.., ranked..)``, where the
    batch axes are those of the filter if it is batched and those of the input otherwise.
    """
    xp = array_namespace(input, filter)
    rank = checked_rank(input.shape, rank)
    _check_scalar_dtype("input", input)
    _check_scalar_dtype("filter", filter)
    nb = input.ndim - rank
    if filter.ndim != rank and filter.ndim != input.ndim:
        raise ValueError(
            f"The filter should have {rank} axes, or the {nb} batch axes of the input and then {rank} axes, "
            f"but got filter:shape={tuple(filter.shape)}"
        )
    input_batch, ranked = tuple(input.shape[:nb]), tuple(input.shape[nb:])

    # noa tests this first: a filter of one element is a multiplication, in the common type of
    # the two, cast to the output. (The common type is NumPy's; it is C++'s for two floats.)
    if all(s == 1 for s in filter.shape):
        common = np.result_type(input.dtype, filter.dtype)
        product = input.astype(common, copy=False) * filter.reshape(()).astype(common, copy=False)
        return product.astype(input.dtype, copy=False)

    if input.size == 0 or filter.size == 0:
        raise ValueError("Empty array detected")
    batched = filter.ndim > rank
    output_batch = _output_batch(input_batch, [filter.shape[:nb]] if batched else [])
    sizes = tuple(filter.shape[filter.ndim - rank:])
    if any(k % 2 != 1 for k in sizes):
        raise ValueError(
            "The ranked axes of the filter should be contiguous and with an odd number of elements, "
            f"but got a filter:shape={tuple(filter.shape)}"
        )
    border = _parse_border(border)
    if rank == 1 and sizes[0] == 1:
        # Convolve.hpp, launch_convolve: with no axis to convolve and rank 1, neither branch is
        # taken and the output is not written. (Reached only with several batched 1-element filters.)
        raise NotImplementedError(
            "noa does not write its output for rank 1 with batched filters of one element"
        )
    acc = _accumulate(xp, input, filter, rank, border, output_batch)
    assert acc.shape == output_batch + ranked
    return acc.astype(input.dtype, copy=False)  # noa: static_cast<output_value_type>(conv)


def convolve_1d(input, filter, *, border: Border | str = Border.ZERO):
    """:func:`convolve` along the last axis."""
    return convolve(input, filter, rank=1, border=border)


def convolve_2d(input, filter, *, border: Border | str = Border.ZERO):
    """:func:`convolve` over the last two axes."""
    return convolve(input, filter, rank=2, border=border)


def convolve_3d(input, filter, *, border: Border | str = Border.ZERO):
    """:func:`convolve` over the last three axes."""
    return convolve(input, filter, rank=3, border=border)


def _is_absent(flt) -> bool:
    return flt is None or flt.size == 0


def convolve_separable(
    input,
    filter_depth=None,
    filter_height=None,
    filter_width=None,
    *,
    rank: int = 3,
    border: Border | str = Border.ZERO,
):
    """Separable convolution (noa ``convolve_separable<RANK>``). The kernels are not flipped.

    The input is convolved with ``filter_depth`` (rank 3), then ``filter_height``, then
    ``filter_width``. A filter that is ``None`` or empty is not applied. A depth filter is
    ignored below rank 3 and a height filter at rank 1, as in noa.

    Parameters
    ----------
    input:
        ``((B..,) W)``, ``((B..,) H, W)`` or ``((B..,) D, H, W)`` array of integers or
        floating-points.
    filter_depth, filter_height, filter_width:
        1-D filters with an odd number of elements, ``(K)``, or one per output batch,
        ``(B.., K)``. They may have different sizes and dtypes.
    rank:
        Number of trailing axes of the input that are not batch axes. The default is 3, as in
        noa, and is not deduced from the shape. At rank 2 the height and width filters are
        applied, which gives exactly what rank 3 gives with a depth axis of size 1.
    border:
        ``Border.ZERO`` or ``Border.REFLECT``.

    Returns
    -------
    A new array with the dtype of the input. Each pass casts its input to the dtype of its
    filter, sums in that dtype, and casts the result to the dtype of the input (noa stores every
    pass in the output type), so with a filter of higher precision than the input the rounding
    happens after each pass.
    """
    filters = (filter_depth, filter_height, filter_width)
    present = [f for f in filters if f is not None]
    xp = array_namespace(input, *present)
    rank = checked_rank(input.shape, rank)
    _check_scalar_dtype("input", input)
    nb = input.ndim - rank
    input_batch, ranked = tuple(input.shape[:nb]), tuple(input.shape[nb:])
    if input.size == 0:
        raise ValueError("Empty array detected")

    # noa checks every non-empty filter, including those it then ignores for the rank.
    filter_batches = []
    for flt in present:
        _check_scalar_dtype("filter", flt)
        if _is_absent(flt):
            continue
        if flt.ndim != 1 and flt.ndim != nb + 1:
            raise ValueError(
                f"A filter should have one axis, or the {nb} batch axes of the input and then one axis, "
                f"but got filter:shape={tuple(flt.shape)}"
            )
        if flt.shape[-1] % 2 != 1:
            raise ValueError(
                "The input filters should be contiguous vectors with an odd number of elements, "
                f"but got a filter:shape={tuple(flt.shape)}"
            )
        if flt.ndim > 1:
            filter_batches.append(tuple(flt.shape[:-1]))
    output_batch = _output_batch(input_batch, filter_batches)
    border = _parse_border(border)

    has_depth = not _is_absent(filter_depth) and rank > 2
    has_height = not _is_absent(filter_height) and rank > 1
    has_width = not _is_absent(filter_width)
    if not (has_depth or has_height or has_width):
        # noa launches nothing and leaves its output unwritten.
        raise NotImplementedError("no filter to apply: noa does not write its output in this case")

    out = input
    passes = ((has_depth, filter_depth, rank - 3), (has_height, filter_height, rank - 2), (has_width, filter_width, rank - 1))
    for wanted, flt, axis in passes:
        if not wanted:
            continue
        shape = [1] * rank
        shape[axis] = flt.shape[-1]
        kernel = flt.reshape(tuple(flt.shape[:-1]) + tuple(shape))
        out = _accumulate(xp, out, kernel, rank, border, output_batch).astype(input.dtype, copy=False)
    assert out.shape == output_batch + ranked
    return out


def convolve_separable_1d(input, filter_width, *, border: Border | str = Border.ZERO):
    """:func:`convolve_separable` along the last axis."""
    return convolve_separable(input, None, None, filter_width, rank=1, border=border)


def convolve_separable_2d(input, filter_height, filter_width, *, border: Border | str = Border.ZERO):
    """:func:`convolve_separable` over the last two axes: along the height, then along the width."""
    return convolve_separable(input, None, filter_height, filter_width, rank=2, border=border)


def convolve_separable_3d(input, filter_depth, filter_height, filter_width, *, border: Border | str = Border.ZERO):
    """:func:`convolve_separable` over the last three axes."""
    return convolve_separable(input, filter_depth, filter_height, filter_width, rank=3, border=border)
