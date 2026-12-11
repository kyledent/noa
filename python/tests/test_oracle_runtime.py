# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""median, normalize and extract_subregions against the library. Needs a built noa_oracle."""
import numpy as np
import pytest
from conftest import to_np
from oracle import requires_oracle, run_oracle

import noa_python as noa

pytestmark = [pytest.mark.oracle, requires_oracle]


@pytest.mark.parametrize("shape", [(1, 1, 1, 9), (1, 1, 1, 10), (2, 3, 5, 7), (1, 4, 6, 8)])
def test_median_matches_noa(xp, tmp_path, rng, shape):
    x = rng.normal(size=shape).astype(np.float32)
    _, text = run_oracle(tmp_path, "runtime.median", [x], [], shape=shape)
    assert noa.median(xp.asarray(x)) == np.float32(text.split()[0])


@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("axes", [None, (0, 0, 0, 1), (0, 1, 1, 1), (1, 0, 1, 0)])
@pytest.mark.parametrize("mode", ["min_max", "mean_std", "l2", "mean_l2"])
def test_normalize_matches_noa(xp, tmp_path, rng, mode, axes, ddof):
    if ddof and mode != "mean_std":
        pytest.skip("ddof is only read by mean_std")
    shape = (3, 4, 20, 22)
    x = rng.normal(loc=3.0, scale=2.0, size=shape).astype(np.float32)
    arguments = dict(shape=shape, mode=mode, ddof=ddof)
    if axes is not None:
        arguments["axes"] = list(axes)
    (expected,), _ = run_oracle(tmp_path, "runtime.normalize", [x], [shape], **arguments)
    axis = None if axes is None else tuple(i for i, flag in enumerate(axes) if flag)
    got = to_np(noa.normalize(xp.asarray(x), mode=mode, axis=axis, ddof=ddof))
    # The sums are accumulated in another order on each side: the statistics agree to double-precision
    # rounding, and the result to a few float32 rounding errors.
    np.testing.assert_allclose(got, expected, rtol=0, atol=8 * np.finfo(np.float32).eps * max(1.0, abs(expected).max()))


@pytest.mark.parametrize("border", ["zero", "value", "clamp", "periodic", "mirror", "reflect"])
@pytest.mark.parametrize("shape,sub", [((1, 1, 30, 34), (1, 1, 12, 9)), ((1, 10, 12, 14), (1, 5, 16, 6))])
def test_extract_subregions_matches_noa(xp, tmp_path, rng, shape, sub, border):
    x = rng.normal(size=shape).astype(np.float32)
    origins = np.stack([rng.integers(-s, s, size=7) for s in shape], axis=1)
    origins[:, 0] = 0  # one input, no batch
    origins[0] = 0
    (expected,), _ = run_oracle(
        tmp_path, "runtime.extract_subregions", [x], [(7,) + sub[1:]], shape=shape, subregion_shape=sub,
        origins=[int(v) for v in origins.ravel()], border=border, cvalue=-7.5,
    )
    got = to_np(noa.extract_subregions(xp.asarray(x), origins, sub, border=border, border_value=-7.5))
    np.testing.assert_array_equal(got.reshape(expected.shape), expected)
