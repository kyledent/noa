# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Convolutions against the files of noa's own test-suite (noa-data, assets/signal).

The inputs, Gaussian filters and expected outputs were written by noa-data's NumPy/SciPy
generator; noa's tests (TestSignalConvolve.cpp) compare at 1e-5 absolute, with the default
border (ZERO). As there, a filter with fewer axes than the rank is given leading axes of 1, and
the arrays are used with their four ``BDHW`` axes.

The filters are symmetric, so these files cannot tell a convolution from a correlation (the
generator computes a true convolution, zero-padded, in single precision; noa does not flip the
kernel); the asymmetry of each filter is printed with the largest difference. Each case also
prints the difference of the same sum made in double precision, which exceeds the tolerance: the
files hold a single-precision sum. A case whose expected file was not shipped is skipped.
Skipped unless NOA_DATA_PATH is set.
"""
import importlib

import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

cv = importlib.import_module("noa_python.signal.convolve")

pytestmark = [pytest.mark.assets, requires_assets("signal")]


def index(key):
    if assets_path("signal") is None:
        return {"tests": {}}
    return load_asset_index("signal")[key]


def report(capsys, text):
    with capsys.disabled():
        print("\n" + text, end="")


def read_or_skip(name, shape):
    path = assets_path("signal") / name
    if not path.exists():
        pytest.skip(f"{name} was not shipped")
    data = read_mrc(path)
    assert data.dtype == np.float32
    # The 1-D filter file has a second row to make it an image: keep the first.
    return data.ravel()[: int(np.prod(shape))].reshape(shape).copy()


def input_shape(node, name):
    for entry in node["inputs"].values():
        if entry["path"] == name:
            return tuple(entry["shape"])
    raise KeyError(name)


def describe(x):
    """Enough about an input to judge an exact agreement: its spread and how many values it takes."""
    return f"std {float(x.std()):.3g}, {np.unique(x).size} distinct values of {x.size}"


def asymmetry(f):
    return float(abs(f - f[tuple(slice(None, None, -1) for _ in f.shape)]).max())


@pytest.mark.parametrize("case", sorted(index("convolve")["tests"], key=int))
def test_convolve_files(xp, capsys, case):
    node = index("convolve")
    test = node["tests"][case]
    fshape = next(tuple(f["shape"]) for f in node["filters"].values() if f["path"] == test["filter"])
    shape = input_shape(node, test["input"])
    expected = read_or_skip(test["expected"], shape)
    x = read_or_skip(test["input"], shape)
    f = read_or_skip(test["filter"], fshape)
    X, F = xp.asarray(x), xp.asarray(f)
    worst = 0.0
    for rank in range(len(fshape), 4):  # as noa's test: every rank the filter fits in
        got = cv.convolve(X, F.reshape((1,) * (rank - len(fshape)) + fshape), rank=rank)
        assert type(got) is xp.ndarray and got.dtype == np.float32 and got.shape == shape
        difference = float(abs(to_np(got) - expected).max())
        worst = max(worst, difference)
        np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-5, err_msg=f"rank {rank}")
    # Without the batch axes of 1.
    squeezed = tuple(s for s in shape if s > 1)
    got = cv.convolve(X.reshape(squeezed), F.reshape((1,) * (len(squeezed) - len(fshape)) + fshape), rank=len(squeezed))
    np.testing.assert_allclose(to_np(got).reshape(shape), expected, rtol=0, atol=1e-5)
    # Control: the other border changes the result by far more than the tolerance.
    f3 = (1,) * (3 - len(fshape)) + fshape
    control = float(abs(to_np(cv.convolve(X, F.reshape(f3), rank=3, border="reflect")) - expected).max())
    # The same sum in double precision, rounded once: which of the two the file holds.
    double = to_np(cv.convolve(X, xp.asarray(f.astype(np.float64)).reshape(f3), rank=3))
    report(
        capsys,
        f"convolve {case} {xp.__name__}: input {shape} ({describe(x)}), filter {fshape} "
        f"(asymmetry {asymmetry(f):.1e}), max |expected| = {float(abs(expected).max()):.3g}, "
        f"max |diff| = {worst:.3e} ({int(np.count_nonzero(to_np(got).reshape(shape) != expected))} elements differ), "
        f"summed in double: {float(abs(double - expected).max()):.3e}, control (REFLECT): {control:.3e}",
    )
    assert control > 1e-2


@pytest.mark.parametrize("case", sorted(index("convolve_separable")["tests"], key=int))
def test_convolve_separable_files(xp, capsys, case):
    node = index("convolve_separable")
    test = node["tests"][case]
    shape = input_shape(index("convolve"), test["input"])
    expected = read_or_skip(test["expected"], shape)
    x = read_or_skip(test["input"], shape)
    f = read_or_skip(test["filter"], (int(node["filter"]["size"]),))
    X, F = xp.asarray(x), xp.asarray(f)
    filters = [F if axis in test["dim"] else None for axis in range(3)]  # depth, height, width
    got = cv.convolve_separable(X, *filters)  # rank 3 on the BDHW array, as noa's test
    assert type(got) is xp.ndarray and got.dtype == np.float32 and got.shape == shape
    difference = float(abs(to_np(got) - expected).max())
    control = float(abs(to_np(cv.convolve_separable(X, *filters, border="reflect")) - expected).max())
    report(
        capsys,
        f"convolve_separable {case} {xp.__name__}: input {shape} ({describe(x)}), dim {test['dim']} "
        f"(filter asymmetry {asymmetry(f):.1e}), max |expected| = {float(abs(expected).max()):.3g}, "
        f"max |diff| = {difference:.3e} ({int(np.count_nonzero(to_np(got) != expected))} elements differ), "
        f"control (REFLECT): {control:.3e}",
    )
    np.testing.assert_allclose(to_np(got), expected, rtol=0, atol=1e-5)
    assert control > 1e-2
