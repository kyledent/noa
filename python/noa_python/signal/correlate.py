# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/signal/Correlate.hpp, src/noa/signal/core/Correlation.hpp
# and src/noa/signal/core/LeastSquare.hpp.
"""Cross-correlation scores, maps and peaks.

Conventions, as in noa:

- :func:`cross_correlation_map` takes the **non-centred half transforms** (``h`` layout) of two
  real arrays and returns a real map in the ``f`` layout (zero lag at index 0, layout ``h2f``)
  or in the ``fc`` layout (zero lag at index ``n // 2``, layout ``h2fc``).
- **The map is relative to** ``rhs``: a lag says by how much ``rhs`` should be translated to match
  ``lhs``. If ``rhs`` is ``lhs`` translated by ``+d``, the peak is at lag ``-d``.
- :func:`cross_correlation_peaks` returns coordinates in ``(z, y, x)`` order **in the centred
  convention whatever the layout of the map**: the zero lag is at ``n // 2``, so
  ``lag = coordinate - n // 2``.
"""
from __future__ import annotations

import enum
import math
from typing import Sequence

import numpy as np

from ..backend import array_namespace, real_dtype
from ..fft.frequency import fftshift, frequency2index, ifftshift, index2frequency, rank_checked, rfft_shape
from ..fft.layout import Layout
from ..fft.transform import NORM_DEFAULT, Norm, c2r
from .phase_shift import phase_shift

#: noa's ``REGISTRATION_RADIUS_LIMIT``.
REGISTRATION_RADIUS_LIMIT = 4


class Correlation(enum.Enum):
    """Correlation mode of :func:`cross_correlation_map`.

    With ``p = lhs * conj(rhs)`` at one frequency and ``eps = 1e-13``:

    - ``CONVENTIONAL``: ``p``. Smooth peaks.
    - ``PHASE``: ``p / (|p| + eps)``. Sharper, noisier peaks.
    - ``DOUBLE_PHASE``: ``p ** 2 / (|p| + eps)``. **The lags are doubled.**
    - ``MUTUAL``: ``p / (sqrt(|p|) + eps)``.
    """

    CONVENTIONAL = "conventional"
    PHASE = "phase"
    DOUBLE_PHASE = "double_phase"
    MUTUAL = "mutual"

    @classmethod
    def parse(cls, value: "Correlation | str") -> "Correlation":
        return value if isinstance(value, cls) else cls(str(value).lower())


# -- scores ---------------------------------------------------------------------------------------
def _abs_squared(z):
    if z.dtype.kind == "c":
        return z.real * z.real + z.imag * z.imag
    return z * z


def _conj(xp, z):
    return xp.conj(z) if z.dtype.kind == "c" else z


def _scores(lhs, rhs, rank: int, center: bool, normalize: bool):
    xp = array_namespace(lhs, rhs)
    if lhs.size == 0 or rhs.size == 0:
        raise ValueError("empty array detected")
    if tuple(lhs.shape) != tuple(rhs.shape):
        raise ValueError(
            f"inputs should have the same shape, but got lhs:shape={tuple(lhs.shape)}, rhs:shape={tuple(rhs.shape)}"
        )
    if lhs.dtype != rhs.dtype:
        raise TypeError(f"inputs should have the same dtype, but got {lhs.dtype} and {rhs.dtype}")
    real_dtype(lhs.dtype)  # float32/64 or complex64/128 only
    is_complex = lhs.dtype.kind == "c"
    sum_t = np.complex128 if is_complex else np.float64
    axes = tuple(range(lhs.ndim - rank, lhs.ndim))
    size = float(math.prod(lhs.shape[lhs.ndim - rank:]))

    # As in noa, each term is computed in the precision of the inputs and summed in double precision.
    def total(a, dtype):
        return xp.asarray(xp.sum(a, axis=axes, dtype=dtype))

    sum_xy = total(lhs * _conj(xp, rhs), sum_t)
    if normalize:
        sum_xx = total(_abs_squared(lhs), np.float64)
        sum_yy = total(_abs_squared(rhs), np.float64)
        if center:
            sum_x = total(lhs, sum_t)
            sum_y = total(rhs, sum_t)
            denom = (sum_xx - _abs_squared(sum_x) / size) * (sum_yy - _abs_squared(sum_y) / size)
            num = sum_xy - sum_x * _conj(xp, sum_y) / size
        else:
            denom = sum_xx * sum_yy
            num = sum_xy
        valid = denom > 0
        score = xp.where(valid, num / xp.sqrt(xp.where(valid, denom, xp.ones_like(denom))), xp.zeros_like(num))
    elif center:
        sum_x = total(lhs, sum_t)
        sum_y = total(rhs, sum_t)
        score = sum_xy - (sum_x * _conj(xp, sum_y)) / size
    else:
        score = sum_xy
    return xp.asarray(score).astype(lhs.dtype)


def cross_correlation_scores(lhs, rhs, *, rank: int, center: bool = False, normalize: bool = False):
    """(Zero-)(normalised-)cross-correlation scores of ``(B.., R..)`` arrays, one per batch.

    Parameters
    ----------
    lhs, rhs:
        Real or complex arrays of the same shape and dtype.
    rank:
        Number of trailing axes that are reduced; the leading ones are batch axes. Not limited
        to 3.
    center:
        Whether the inputs are zero-centred: ``sum(x conj(y)) - sum(x) conj(sum(y)) / n``.
    normalize:
        Whether the inputs are L2-normalised: the score is divided by
        ``sqrt(sum(|x|^2) sum(|y|^2))`` (of the centred inputs with ``center``). A denominator
        that is not positive gives a score of 0.

    Returns
    -------
    Scores of shape ``(B..)`` and of the dtype of the inputs (complex for complex inputs, where
    the second argument is conjugated). The sums are accumulated in double precision.
    """
    rank = int(rank)
    if not 1 <= rank < lhs.ndim:
        raise ValueError(f"rank should leave at least one batch axis: got rank={rank} for {lhs.ndim} axes")
    return _scores(lhs, rhs, rank, center, normalize)


def cross_correlation_score(lhs, rhs, *, center: bool = False, normalize: bool = False):
    """(Zero-)(normalised-)cross-correlation score of two whole arrays.

    See :func:`cross_correlation_scores`. Returns a 0-d array of the backend and dtype of the
    inputs (nothing is copied to the host).
    """
    return _scores(lhs, rhs, lhs.ndim, center, normalize)


# -- maps -----------------------------------------------------------------------------------------
def cross_correlation_map(
    layout: Layout | str,
    lhs,
    rhs,
    shape: Sequence[int],
    *,
    mode: Correlation | str = Correlation.CONVENTIONAL,
    rank: int | None = None,
    ifft_norm: Norm | str = NORM_DEFAULT,
):
    """Cross-correlation map(s) of two real arrays, from their half transforms.

    Parameters
    ----------
    layout:
        ``"h2f"``: the zero lag is at index 0 of every transformed axis. ``"h2fc"``: it is at
        ``n // 2``. Nothing else is accepted.
    lhs, rhs:
        Non-centred half transforms (``h`` layout) of shape ``(B.., R)``, of the same complex
        dtype. An array with the same number of axes that broadcasts to that shape is accepted.
        The same array twice gives the auto-correlation.
    shape:
        Logical shape of the map (the shape of the real-space arrays), batch axes included.
    mode:
        See :class:`Correlation`. ``DOUBLE_PHASE`` doubles the lags.
    rank:
        Number of trailing axes that are transformed. Required for 2-D and 3-D shapes.
    ifft_norm:
        Normalisation of the inverse transform; it should be the one the inputs were computed
        with. With ``BACKWARD`` or ``ORTHO`` inputs the zero-lag value of the conventional map
        is ``sum(lhs * rhs)``; with ``FORWARD`` (the default, as in noa) it is that divided by
        the number of elements.

    Returns
    -------
    A new real array of shape ``shape``. The map is relative to ``rhs``: if ``rhs`` is ``lhs``
    translated by ``+d``, the peak is at lag ``-d``, i.e. at index ``n // 2 - d`` of the centred
    map.

    Notes
    -----
    The transform is circular: zero-pad the inputs by the largest lag of interest to avoid it.
    As in noa, the centred map is obtained by phase-shifting the product by ``n // 2`` (in the
    precision of the spectra) before the inverse transform.
    """
    layout = Layout.parse(layout)
    if layout not in (Layout.H2F, Layout.H2FC):
        raise ValueError(f"the layout should be h2f or h2fc, but got {layout}")
    mode = Correlation.parse(mode)
    xp = array_namespace(lhs, rhs)
    shape = tuple(int(s) for s in shape)
    if lhs.size == 0 or rhs.size == 0:
        raise ValueError("empty array detected")
    if lhs.dtype.kind != "c" or rhs.dtype.kind != "c":
        raise TypeError("cross_correlation_map expects the complex half transforms of the arrays to correlate")
    if lhs.dtype != rhs.dtype:
        raise TypeError(f"lhs and rhs should have the same dtype, but got {lhs.dtype} and {rhs.dtype}")
    rdtype = real_dtype(lhs.dtype)
    rank = rank_checked(shape, rank)
    physical = rfft_shape(shape)
    for name, a in (("lhs", lhs), ("rhs", rhs)):
        if a.ndim != len(physical):
            raise ValueError(
                f"given a map of shape {shape}, {name} is expected to have a shape of {physical}, "
                f"but got {tuple(a.shape)}"
            )

    eps = rdtype.type(1e-13)
    product = lhs * xp.conj(rhs)
    if mode is Correlation.CONVENTIONAL:
        tmp = product
    elif mode is Correlation.PHASE:
        tmp = product / (xp.abs(product) + eps)
    elif mode is Correlation.DOUBLE_PHASE:
        re, im = product.real, product.imag
        re_sqd, im_sqd = re * re, im * im
        magnitude = xp.sqrt(re_sqd + im_sqd) + eps
        tmp = xp.empty_like(product)
        tmp.real = (re_sqd - im_sqd) / magnitude
        tmp.imag = (2 * re * im) / magnitude
    else:  # MUTUAL
        tmp = product / (xp.sqrt(xp.abs(product)) + eps)

    if tuple(tmp.shape) != physical:
        try:
            tmp = xp.broadcast_to(tmp, physical)
        except ValueError:
            raise ValueError(
                f"cannot broadcast lhs {tuple(lhs.shape)} and rhs {tuple(rhs.shape)} to the shape {physical} "
                f"expected for a map of shape {shape}"
            ) from None

    if layout is Layout.H2FC:
        half_shift = np.asarray([n // 2 for n in shape[len(shape) - rank:]], dtype=rdtype)
        tmp = phase_shift("h2h", tmp, shape, half_shift)
    return c2r(tmp, shape, rank=rank, norm=ifft_norm)


def cross_correlation_map_1d(layout, lhs, rhs, shape, **options):
    """:func:`cross_correlation_map` with ``rank=1``."""
    return cross_correlation_map(layout, lhs, rhs, shape, rank=1, **options)


def cross_correlation_map_2d(layout, lhs, rhs, shape, **options):
    """:func:`cross_correlation_map` with ``rank=2``."""
    return cross_correlation_map(layout, lhs, rhs, shape, rank=2, **options)


def cross_correlation_map_3d(layout, lhs, rhs, shape, **options):
    """:func:`cross_correlation_map` with ``rank=3``."""
    return cross_correlation_map(layout, lhs, rhs, shape, rank=3, **options)


# -- peaks ----------------------------------------------------------------------------------------
def _per_axis(value, rank: int, cast, what: str):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        out = [cast(v) for v in value]
        if len(out) != rank:
            raise ValueError(f"{what} should have {rank} value(s), in (z, y, x) order, but got {len(out)}")
        return out
    return [cast(value)] * rank


def _as_int(v) -> int:
    if int(v) != v:
        raise ValueError(f"the registration radius should be an integer, but got {v}")
    return int(v)


_SEARCH_SOURCE = r"""
// One block per map. Every thread scans a share of the search region and keeps its highest value
// (the lowest position among equal values, as argmax does); thread 0 then reduces over the threads.
// The region is `sizes` positions per axis from `offsets`, in the centred frame if sub_centered, in
// the order of the layout otherwise. With `ellipse`, a value outside the ellipse of the radii
// (centre n / 2, single precision) is multiplied by zero, not left out.
extern "C" __global__ void search_peaks(
    const T* maps, long long* indices, double* centered_indices, T* values, T* averaged,
    const long long* shape, const long long* offsets, const long long* sizes, const float* radii,
    int rank, int map_centered, int sub_centered, int ellipse)
{
    __shared__ T shared_value[256];
    __shared__ long long shared_position[256];
    const long long b = blockIdx.x;
    long long elements = 1, positions = 1;
    for (int a = 0; a < rank; ++a) {
        elements *= shape[a];
        positions *= sizes[a];
    }
    const T* map = maps + b * elements;

    T best = (T)0;
    long long best_position = -1;
    for (long long j = threadIdx.x; j < positions; j += blockDim.x) {
        long long rest = j, linear = 0, stride = 1;
        float rho = 0.0f;
        // Axes from the last to the first; rho is summed from the first, so its terms are kept.
        float terms[3];
        for (int a = rank - 1; a >= 0; --a) {
            const long long p = rest % sizes[a] + offsets[a];
            rest /= sizes[a];
            const long long n = shape[a];
            const long long stored = (sub_centered && !map_centered)
                ? (p < n / 2 ? p + (n + 1) / 2 : p - n / 2) : p;
            linear += stored * stride;
            stride *= n;
            const float c = ((float)p - (float)(n / 2)) / radii[a];
            terms[a] = c * c;
        }
        T value = map[linear];
        if (ellipse) {
            rho = terms[0];
            for (int a = 1; a < rank; ++a)
                rho = rho + terms[a];
            value = value * (rho <= 1.0f ? (T)1 : (T)0);
        }
        if (best_position < 0 || value > best) {
            best = value;
            best_position = j;
        }
    }
    shared_value[threadIdx.x] = best;
    shared_position[threadIdx.x] = best_position;
    __syncthreads();
    if (threadIdx.x != 0)
        return;
    for (int t = 1; t < (int)blockDim.x; ++t) {
        const long long position = shared_position[t];
        if (position < 0)
            continue;
        if (best_position < 0 || shared_value[t] > best || (shared_value[t] == best && position < best_position)) {
            best = shared_value[t];
            best_position = position;
        }
    }
    long long rest = best_position;
    double sum = 0.0;
    for (int a = rank - 1; a >= 0; --a) {
        const long long p = rest % sizes[a] + offsets[a];
        rest /= sizes[a];
        const long long n = shape[a];
        const long long stored = (sub_centered && !map_centered) ? (p < n / 2 ? p + (n + 1) / 2 : p - n / 2) : p;
        const long long centred = (sub_centered || map_centered) ? p : (p < (n + 1) / 2 ? p + n / 2 : p - (n + 1) / 2);
        indices[b * rank + a] = stored;
        centered_indices[b * rank + a] = (double)centred;
    }
    for (int a = 0; a < rank; ++a)
        sum = sum + (double)best;
    values[b] = best;
    averaged[b] = (T)(sum / (double)rank);
}
"""
_SEARCH_KERNELS: dict = {}
#: Largest search region, in positions per map, given to the kernel. It scans a map with one block of
#: 256 threads, which wins for the regions a maximum lag leaves and loses to the array expressions
#: (a device-wide argmax) for whole large maps. Measured with benchmarks/peak_search_crossover.py:
#: the two cross between 130,000 and 260,000 positions.
_SEARCH_KERNEL_POSITIONS = 1 << 17


def _use_search_kernel(xp, shape_r, maximum_lag) -> bool:
    if xp is np:
        return False
    apply_ellipse, _, _, sizes = _search_region(shape_r, maximum_lag)
    return math.prod(sizes if apply_ellipse else shape_r) <= _SEARCH_KERNEL_POSITIONS


def _search_region(shape_r, maximum_lag):
    """(apply_ellipse, lags, offsets, sizes) of the search: the sub-region of the centred map within
    the maximum lag, or the whole map when no lag is given."""
    apply_ellipse = False
    lags, offsets, sizes = [], [], []
    for n, lag in zip(shape_r, maximum_lag):
        allowed = n // 2
        if lag < 0:
            lags.append(allowed)
        else:
            lags.append(min(allowed, int(math.ceil(lag))))
            apply_ellipse = True
        offsets.append(allowed - lags[-1])
        sizes.append(min(lags[-1] * 2 + 1, n))
    return apply_ellipse, lags, offsets, sizes


def _search_gpu(xp, maps, shape_r, centered: bool, maximum_lag):
    """:func:`_search` as one kernel launch. Returns the memory indices ``(nb, rank)``, the same
    indices in the centred convention as float64, the values, and the values averaged over the axes
    as the registration of radius 0 averages them."""
    nb = int(maps.shape[0])
    rank = len(shape_r)
    apply_ellipse, lags, offsets, sizes = _search_region(shape_r, maximum_lag)
    if not apply_ellipse:  # the whole map, in the order of the layout
        offsets, sizes = [0] * rank, list(shape_r)
    kernel = _SEARCH_KERNELS.get(maps.dtype.name)
    if kernel is None:
        source = f"typedef {'float' if maps.dtype == np.float32 else 'double'} T;\n" + _SEARCH_SOURCE
        kernel = _SEARCH_KERNELS[maps.dtype.name] = xp.RawKernel(source, "search_peaks", options=("--fmad=false",))
    indices = xp.empty((nb, rank), dtype=xp.int64)
    centered_indices = xp.empty((nb, rank), dtype=xp.float64)
    values = xp.empty((nb,), dtype=maps.dtype)
    averaged = xp.empty((nb,), dtype=maps.dtype)
    radii = np.array([max(np.float32(lag), np.float32(1e-6)) for lag in lags], dtype=np.float32)
    kernel((nb,), (256,),
           (xp.ascontiguousarray(maps), indices, centered_indices, values, averaged,
            xp.asarray(np.array(shape_r, dtype=np.int64)), xp.asarray(np.array(offsets, dtype=np.int64)),
            xp.asarray(np.array(sizes, dtype=np.int64)), xp.asarray(radii),
            np.int32(rank), np.int32(centered), np.int32(apply_ellipse or centered), np.int32(apply_ellipse)))
    return indices, centered_indices, values, averaged


def _search(xp, maps, shape_r, centered: bool, maximum_lag):
    """Per batch, the memory indices of the highest value and that value (masked, as in noa)."""
    nb = maps.shape[0]
    rank = len(shape_r)
    index_t = xp.int64

    # A maximum lag of zero along every axis: the zero lag is the peak, no search.
    if all(v == 0 for v in maximum_lag):
        where = tuple(n // 2 if centered else 0 for n in shape_r)
        indices = [xp.full((nb,), w, dtype=index_t) for w in where]
        return indices, maps[(slice(None),) + where]

    if _use_search_kernel(xp, shape_r, maximum_lag):  # one launch: the same positions, in the same order
        indices, _, values, _ = _search_gpu(xp, maps, shape_r, centered, maximum_lag)
        return [indices[:, axis] for axis in range(rank)], values

    apply_ellipse, lags, offsets, sizes = _search_region(shape_r, maximum_lag)

    if not apply_ellipse:
        # The whole map is searched: the order of the layout is as good as the centred one.
        sub, offsets, sizes, sub_is_centered = maps, [0] * rank, list(shape_r), centered
    else:
        # The sub-region of the centred map within the maximum lag, times a binary ellipse.
        # Values outside the ellipse are multiplied by zero, not excluded (as in noa).
        sub, sub_is_centered = maps, True
        rho = None
        for axis, (n, lag, offset, size) in enumerate(zip(shape_r, lags, offsets, sizes)):
            centered_indices = xp.arange(offset, offset + size, dtype=index_t)
            if centered:
                sub = sub[(slice(None),) * (axis + 1) + (slice(offset, offset + size),)]
            else:
                sub = xp.take(sub, ifftshift(centered_indices, n), axis=axis + 1)
            # noa's DrawEllipse<R, f32, false>: centre n // 2, radius max(lag, 1e-6), rho <= 1.
            radius = max(np.float32(lag), np.float32(1e-6))
            c = (centered_indices.astype(np.float32) - np.float32(n // 2)) / radius
            term = (c * c).reshape((-1,) + (1,) * (rank - 1 - axis))
            rho = term if rho is None else rho + term
        sub = sub * (rho <= np.float32(1)).astype(maps.dtype)

    flat = sub.reshape(nb, -1)
    k = xp.argmax(flat, axis=1)
    values = xp.take_along_axis(flat, k[:, None], axis=1)[:, 0]
    k = k.astype(index_t)
    indices = [None] * rank
    for axis in range(rank - 1, -1, -1):
        indices[axis] = k % sizes[axis] + offsets[axis]
        k = k // sizes[axis]
    if sub_is_centered and not centered:
        indices = [ifftshift(i, n) for i, n in zip(indices, shape_r)]
    return indices, values


def _register(xp, maps, shape_r, centered: bool, radii, indices, values):
    """noa's ``subpixel_registration_using_1d_parabola``, for every batch at once."""
    nb = maps.shape[0]
    rank = len(shape_r)
    flat = maps.reshape(nb, -1)
    strides = [math.prod(shape_r[axis + 1:]) for axis in range(rank)]
    base = indices[0] * strides[0]
    for axis in range(1, rank):
        base = base + indices[axis] * strides[axis]

    peak_value = xp.zeros((nb,), dtype=np.float64)
    coordinates = xp.empty((nb, rank), dtype=np.float64)

    for axis, (n, radius) in enumerate(zip(shape_r, radii)):
        index = indices[axis]
        # The window is in lags, so in a non-centred map it may span two quadrants. It does not
        # wrap around the lowest and highest lags: where it would leave the map, nothing is
        # fitted along this axis and the integer peak is kept (per batch, per axis).
        frequency = index2frequency(index, n, centered=centered)
        outside = xp.zeros((nb,), dtype=bool)
        window = []
        for i in range(-radius, radius + 1):
            if i == 0:
                window.append(values)
                continue
            f = frequency + i
            inside = (f >= -(n // 2)) & (f <= (n - 1) // 2)
            outside |= ~inside
            neighbour = frequency2index(xp.where(inside, f, frequency), n, centered=centered)
            offset = base + (neighbour - index) * strides[axis]
            window.append(xp.take_along_axis(flat, offset[:, None], axis=1)[:, 0])

        centered_index = index if centered else fftshift(index, n)
        if radius == 1:
            # lstsq_fit_quadratic_vertex_3points, in the precision of the map.
            y0, y1, y2 = window
            a = 2 * y1 - y0 - y2
            b = y0 - y2
            is_flat = xp.abs(a) < maps.dtype.type(1e-6)
            safe_a = xp.where(is_flat, xp.ones_like(a), a)
            x = xp.where(is_flat, xp.zeros_like(a), -b / (2 * safe_a))
            y = xp.where(is_flat, y1, y1 + b * b / (8 * safe_a))
            coordinate = centered_index.astype(np.float64) + x.astype(np.float64)
            height = y.astype(np.float64)
        elif radius == 0:
            coordinate = centered_index.astype(np.float64)
            height = values.astype(np.float64)
        else:
            # lstsq_fit_quadratic over the 2 * radius + 1 samples, in double precision.
            sy = xp.zeros((nb,), dtype=np.float64)
            syx = xp.zeros((nb,), dtype=np.float64)
            syx2 = xp.zeros((nb,), dtype=np.float64)
            for i, e in enumerate(window):
                iy = e.astype(np.float64)
                ix = float(i)
                sy = sy + iy
                syx = syx + iy * ix
                syx2 = syx2 + iy * ix * ix
            m = float(len(window) - 1)
            sx0 = float(len(window))
            sx1 = m * (m + 1) / 2
            sx2 = m * (m + 1) * (2 * m + 1) / 6
            sx3 = m * m * (m + 1) * (m + 1) / 4
            sx4 = ((6 * m * m * m * m * m) + (15 * m * m * m * m) + (10 * m * m * m) - m) / 30
            tmp0 = sx2 * sx0 - sx1 * sx1
            tmp1 = sx3 * sx0 - sx1 * sx2
            tmp2 = sx3 * sx1 - sx2 * sx2
            det = sx4 * tmp0 - sx3 * tmp1 + sx2 * tmp2
            curve_a = (syx2 * tmp0 - syx * tmp1 + sy * tmp2) / det
            curve_b = (
                sx4 * (syx * sx0 - sy * sx1) - sx3 * (syx2 * sx0 - sy * sx2) + sx2 * (syx2 * sx1 - syx * sx2)
            ) / det
            curve_c = (
                sx4 * (sx2 * sy - sx1 * syx) - sx3 * (sx3 * sy - sx1 * syx2) + sx2 * (sx3 * syx - sx2 * syx2)
            ) / det
            # As in noa: the vertex is used when |a| >= 1e-6. The vertex of a (nearly) flat
            # parabola is meaningless, so the integer peak and its sample are kept there.
            use_vertex = xp.abs(curve_a) >= 1e-6
            safe_a = xp.where(use_vertex, curve_a, xp.ones_like(curve_a))
            x = -curve_b / (2 * safe_a)
            y = curve_a * x * x + curve_b * x + curve_c
            coordinate = xp.where(
                use_vertex,
                (centered_index - radius).astype(np.float64) + x,
                centered_index.astype(np.float64),
            )
            height = xp.where(use_vertex, y, window[radius].astype(np.float64))

        # Part of the window is outside the map: the integer peak and the value of the map there.
        # (The samples read above for such a window are placeholders and are discarded here.)
        coordinates[:, axis] = xp.where(outside, centered_index.astype(np.float64), coordinate)
        peak_value += xp.where(outside, values.astype(np.float64), height)

    peak_value /= float(rank)  # the average of the per-axis values
    return coordinates, peak_value.astype(maps.dtype)


def cross_correlation_peaks(
    layout: Layout | str,
    cross_correlation_maps,
    *,
    rank: int | None = None,
    registration_radius=1,
    maximum_lag=-1.0,
):
    """Find the highest peak of each cross-correlation map and refine it to sub-pixel accuracy.

    Parameters
    ----------
    layout:
        Layout of the maps: ``"f"`` (zero lag at index 0) or ``"fc"`` (zero lag at ``n // 2``).
    cross_correlation_maps:
        Real maps of shape ``(B.., R..)`` with at least one batch axis.
    rank:
        Number of trailing axes of one map (1, 2 or 3). Required for 2-D and 3-D arrays.
    registration_radius:
        Radius of the registration window, one integer or one per axis in ``(z, y, x)`` order,
        from 0 to 4. A 1-D parabola is fitted along each axis through the peak: with 1 (the
        default) through the three samples around it, in the precision of the map; with 0
        nothing is fitted. For 2 to 4, a least-squares parabola is fitted in double precision
        through the ``2 * radius + 1`` samples and its vertex is used, unless the fitted
        curvature is below 1e-6 in magnitude (a nearly flat window), where the integer peak is
        returned.
    maximum_lag:
        Largest lag allowed, one number or one per axis. Negative (the default): ignored along
        that axis. If any is not negative, the search is limited to the sub-region of the
        centred map within ``ceil(maximum_lag)`` (at most ``n // 2``; axes with a negative value
        get ``n // 2``), and the map is multiplied by a binary ellipse of these radii. Zero
        along every axis: the zero lag is taken as the peak without a search.

    Returns
    -------
    ``(coordinates, values)``: float64 coordinates of shape ``(B.., R)`` in ``(z, y, x)`` order
    and peak values of shape ``(B..)`` and of the dtype of the maps, both of the backend of the
    maps. **Coordinates are in the centred convention for both layouts**: the lag is
    ``coordinate - n // 2``. The value is the average over the axes of the fitted peak heights.

    Notes
    -----
    - Equal maxima: one of them is returned, with no guarantee about which (as in noa).
    - As in noa, values outside the ellipse are multiplied by zero, not excluded: if every value
      inside the ellipse is negative, a position outside it (within the bounding box of the
      ellipse) is returned.
    - The registration window does not wrap around the lowest and highest lags. Where it would
      leave the map along an axis, nothing is fitted along that axis, as in noa: the coordinate
      is the integer peak and the map value at the peak enters the average. The other axes of
      the same peak are still registered.
    """
    layout = Layout.parse(layout)
    if layout not in (Layout.F2F, Layout.FC2FC):
        raise ValueError(f"the layout should be f or fc, but got {layout}")
    maps = cross_correlation_maps
    xp = array_namespace(maps)
    if maps.size == 0:
        raise ValueError("empty array detected")
    if maps.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"the cross-correlation maps should be float32 or float64, but got {maps.dtype}")
    rank = rank_checked(maps.shape, rank)
    if maps.ndim <= rank:
        raise ValueError(
            f"{rank}-D maps with at least one batch axis are expected, but the shape is {tuple(maps.shape)}; "
            "see cross_correlation_peak for a single map"
        )
    radii = _per_axis(registration_radius, rank, _as_int, "registration_radius")
    if any(r < 0 or r > REGISTRATION_RADIUS_LIMIT for r in radii):
        raise ValueError(
            f"the registration radius should be a small positive value (less than or equal to "
            f"{REGISTRATION_RADIUS_LIMIT}), but got {radii}"
        )
    lags = _per_axis(maximum_lag, rank, float, "maximum_lag")

    shape_b = tuple(maps.shape[: maps.ndim - rank])
    shape_r = tuple(int(n) for n in maps.shape[maps.ndim - rank:])
    collapsed = maps.reshape((-1,) + shape_r)
    centered = layout.is_xc2xx
    if all(r == 0 for r in radii) and not all(v == 0 for v in lags) and _use_search_kernel(xp, shape_r, lags):
        # Nothing to fit: the kernel of the search returns the coordinates and the values at once.
        _, coordinates, _, values = _search_gpu(xp, collapsed, shape_r, centered, lags)
        return coordinates.reshape(shape_b + (rank,)), values.reshape(shape_b)
    indices, values = _search(xp, collapsed, shape_r, centered, lags)
    coordinates, values = _register(xp, collapsed, shape_r, centered, radii, indices, values)
    return coordinates.reshape(shape_b + (rank,)), values.reshape(shape_b)


def _peaks_nd(n: int, layout, maps, options):
    if maps.ndim <= n:
        raise ValueError(
            f"cross_correlation_peaks_{n}d expects (B.., {'DHW'[3 - n:]}) maps, but the shape is {tuple(maps.shape)}"
        )
    return cross_correlation_peaks(layout, maps, rank=n, **options)


def cross_correlation_peaks_1d(layout, cross_correlation_maps, **options):
    """:func:`cross_correlation_peaks` of ``(B.., W)`` maps."""
    return _peaks_nd(1, layout, cross_correlation_maps, options)


def cross_correlation_peaks_2d(layout, cross_correlation_maps, **options):
    """:func:`cross_correlation_peaks` of ``(B.., H, W)`` maps."""
    return _peaks_nd(2, layout, cross_correlation_maps, options)


def cross_correlation_peaks_3d(layout, cross_correlation_maps, **options):
    """:func:`cross_correlation_peaks` of ``(B.., D, H, W)`` maps."""
    return _peaks_nd(3, layout, cross_correlation_maps, options)


def cross_correlation_peak(layout: Layout | str, cross_correlation_map, *, registration_radius=1, maximum_lag=-1.0):
    """The peak of one cross-correlation map with 1, 2 or 3 axes, all of them map axes.

    Returns ``(coordinate, value)``: a float64 array of ``R`` values in ``(z, y, x)`` order, in
    the centred convention (lag = coordinate - ``n // 2``), and a 0-d array of the dtype of the
    map. See :func:`cross_correlation_peaks`.
    """
    xmap = cross_correlation_map
    if not 1 <= xmap.ndim <= 3:
        raise ValueError(f"one map with 1, 2 or 3 axes is expected, but the shape is {tuple(xmap.shape)}")
    coordinates, values = cross_correlation_peaks(
        layout, xmap[None], rank=xmap.ndim, registration_radius=registration_radius, maximum_lag=maximum_lag
    )
    return coordinates[0], values.reshape(())


def _peak_nd(n: int, layout, xmap, options):
    if xmap.ndim != n:
        raise ValueError(f"cross_correlation_peak_{n}d expects a map with {n} axes, but the shape is {tuple(xmap.shape)}")
    return cross_correlation_peak(layout, xmap, **options)


def cross_correlation_peak_1d(layout, cross_correlation_map, **options):
    """:func:`cross_correlation_peak` of a ``W`` map."""
    return _peak_nd(1, layout, cross_correlation_map, options)


def cross_correlation_peak_2d(layout, cross_correlation_map, **options):
    """:func:`cross_correlation_peak` of a ``HW`` map."""
    return _peak_nd(2, layout, cross_correlation_map, options)


def cross_correlation_peak_3d(layout, cross_correlation_map, **options):
    """:func:`cross_correlation_peak` of a ``DHW`` map."""
    return _peak_nd(3, layout, cross_correlation_map, options)
