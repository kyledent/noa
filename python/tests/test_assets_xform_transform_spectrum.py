# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""transform_spectrum_2d/3d against the files of noa's own test-suite (noa-data, assets/xform).

The sections ``transform_spectrum_2d`` and ``transform_spectrum_3d`` of tests.yaml, used by
tests/noa/xform/TestXformTransformSpectrum.cpp ("vs scipy"). The expected images are not output
of the C++ library: noa-data's generator does the same operation with NumPy and SciPy on the full
centred FFT (phase ramp, ``scipy.ndimage.affine_transform`` of order 1 *in Fourier space*, phase
ramp, cutoff mask). So they are an independent implementation of the same method, linear
interpolation of the spectrum included, and not a real-space transform. The test follows the C++
one step by step:

    rfft (ORTHO) -> phase_shift "h2hc" by -center, with the cutoff
    -> transform_spectrum "hc2h" with inverse(rotation @ scale(1 / scale)), post-shift center + shift
    -> irfft (ORTHO), compared with the file.

noa asks for 1e-4 (2-D) and 5e-3 (3-D) absolute.

**2-D files of odd-sized images with a shift are scaled by a cosine.** noa's own 2-D test fails on
case 4 (largest difference 0.0099) and stops there, so case 5 is never compared. The reason is in
the generator, not in noa: for 2-D images it builds its phase ramps in the non-centred order and
multiplies the centred spectrum with them. Along an even axis with an integer shift that is a
sign, which cancels between the two ramps; along an odd axis of size ``n`` it is the constant
phase ``exp(i pi s / n)`` for a shift ``s``, and the generator then keeps the real part. The file
is therefore the right image times ``cos(pi * sum(shift / size))`` over the odd axes: 0.99143 for
case 4 and 0.97167 for case 5, i.e. 0.0099 and 0.030 at the maximum of the image, which is what
is measured. (3-D ramps are built centred.) The test prints the difference from the file as it
is, says whether it is within noa's tolerance, and asserts the tolerance against the file divided
by that cosine, which is 1 for the other cases.

A case is skipped when its files were not shipped. Skipped unless NOA_DATA_PATH is set.
"""
import math

import numpy as np
import pytest
from conftest import to_np
from oracle import assets_path, load_asset_index, read_mrc, requires_assets

from noa_python import fft as nf
from noa_python.signal.phase_shift import phase_shift
from noa_python.xform import euler as ne
from noa_python.xform import geometry as g
from noa_python.xform import transform_spectrum as nts
from noa_python.xform.interpolation import Interp

pytestmark = [pytest.mark.assets, requires_assets("xform")]
NOA_TOLERANCE_2D = 1e-4
NOA_TOLERANCE_3D = 5e-3
NORM = nf.Norm.ORTHO


def index(key):
    return load_asset_index("xform")[key] if assets_path("xform") is not None else {"tests": {}}


def cases(key):
    tests = index(key)["tests"]
    return sorted(tests, key=int) if isinstance(tests, dict) else list(range(len(tests)))


def enum_of(cls, name):
    return cls[name.split("_", 1)[1]]  # "INTERP_LINEAR" -> LINEAR


def load(path, rank):
    if not path.exists():
        pytest.skip(f"{path.name} was not shipped with the assets")
    data = read_mrc(path)
    if rank == 2:
        return data[0, 0]  # (1, 1, H, W) in the file
    return data.reshape(data.shape[-4] * data.shape[-3], *data.shape[-2:])  # (D, H, W), however it is encoded


def run(xp, x, matrix, center, shift, cutoff, interp, pre_shift_cutoff=None):
    """The steps of the C++ test. ``phase_shift`` leaves the frequencies beyond its cutoff as they
    are (not shifted, not zeroed); ``pre_shift_cutoff`` is for looking at what that does."""
    rank, shape = x.ndim, tuple(x.shape)
    spectrum = nf.r2c(x, rank=rank, norm=NORM)
    centred = phase_shift("h2hc", spectrum, shape, -center, cutoff if pre_shift_cutoff is None else pre_shift_cutoff)
    out = nts.transform_spectrum(
        "hc2h", centred, shape, matrix, center + shift, rank=rank, interp=interp, fftfreq_cutoff=cutoff
    )
    assert type(out) is xp.ndarray and out.dtype == np.complex64
    return nf.c2r(out, shape, rank=rank, norm=NORM)


def coarse(a, rows, cols):
    """Largest value in each cell of a rows x cols partition of the last two axes."""
    a = a.reshape(-1, *a.shape[-2:]).max(axis=0)
    ys = np.linspace(0, a.shape[0], rows + 1).astype(int)
    xs = np.linspace(0, a.shape[1], cols + 1).astype(int)
    return np.array([[a[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].max() for j in range(cols)] for i in range(rows)])


def describe(label, got, expected, tolerance):
    diff = abs(to_np(got).astype(np.float64) - expected.astype(np.float64))
    where = tuple(int(i) for i in np.unravel_index(int(diff.argmax()), diff.shape))
    verdict = "within" if diff.max() <= tolerance else "BEYOND"
    text = (
        f"\n{label}: max |diff| = {diff.max():.3e} at {where} ({verdict} noa's {tolerance:g}); "
        f"elements beyond: {int((diff > tolerance).sum())} of {diff.size}; mean |diff| = {diff.mean():.2e}; "
        f"expected in [{expected.min():.3f}, {expected.max():.3f}], expected there = {expected[where]:.4f}"
    )
    return diff, text


@pytest.mark.parametrize("case", cases("transform_spectrum_2d"))
def test_transform_spectrum_2d_vs_scipy_files(xp, capsys, case):
    param, folder = index("transform_spectrum_2d"), assets_path("xform")
    test = param["tests"][case]
    interp = enum_of(Interp, test["interp"])
    center = np.asarray(test["center"], dtype=np.float32)
    shift = np.asarray(test["shift"], dtype=np.float32)
    cutoff = float(test["cutoff"])
    scale = np.asarray(test["scale"], dtype=np.float64)
    rotation = to_np(g.rotate(math.radians(test["rotate"])))
    matrix = np.linalg.inv(rotation @ to_np(g.scale(1 / scale))).astype(np.float32)  # noa: .inverse().as<f32>()
    x = load(folder / test["input"], 2)
    expected = load(folder / test["expected"], 2)

    got = run(xp, xp.asarray(x), matrix, center, shift, cutoff, interp)
    assert type(got) is xp.ndarray and got.dtype == np.float32 and got.shape == expected.shape
    label = (f"transform_spectrum_2d {case} {tuple(x.shape)} rotate={test['rotate']} center={test['center']} "
             f"shift={test['shift']} cutoff={cutoff} {interp.name} {xp.__name__}")
    diff, text = describe(label, got, expected, NOA_TOLERANCE_2D)

    # The cosine the generator multiplies 2-D images of odd size with (see the module docstring).
    odd = np.array([n % 2 == 1 for n in x.shape])
    factor = math.cos(math.pi * float(np.sum((shift.astype(np.float64) / np.array(x.shape))[odd])))
    corrected, corrected_text = describe("    against the file / %.5f" % factor, got, expected / factor, NOA_TOLERANCE_2D)
    # The files hold linear interpolation of the spectrum: a wider window is further from them.
    cubic = abs(to_np(run(xp, xp.asarray(x), matrix, center, shift, cutoff, "CUBIC")) - expected / factor).max()
    everything = to_np(run(xp, xp.asarray(x), matrix, center, shift, cutoff, interp, pre_shift_cutoff=1.0))
    with capsys.disabled():
        print(text + corrected_text + f"\n    the same case with CUBIC, against the file / cosine: {cubic:.3e}"
              f"\n    LINEAR with every frequency pre-shifted (phase_shift cutoff 1), against the file / cosine: "
              f"{abs(everything - expected / factor).max():.3e}", end="")
        with np.printoptions(precision=1, linewidth=200):
            print("\n    max |diff| from the file as it is, over a 5x7 partition of the image (x1e-4):\n    "
                  + str(coarse(diff, 5, 7) * 1e4).replace("\n", "\n    "), end="")
    assert corrected.max() <= NOA_TOLERANCE_2D
    assert cubic > 20 * corrected.max()


@pytest.mark.parametrize("case", cases("transform_spectrum_3d"))
def test_transform_spectrum_3d_vs_scipy_files(xp, capsys, case):
    param, folder = index("transform_spectrum_3d"), assets_path("xform")
    test = param["tests"][case]
    interp = enum_of(Interp, test["interp"])
    center = np.asarray(test["center"], dtype=np.float32)
    shift = np.asarray(test["shift"], dtype=np.float32)
    cutoff = float(test["cutoff"])
    scale = np.asarray(test["scale"], dtype=np.float64)
    # noa: euler2matrix(deg2rad(rotate)) with its default axes, "zyx" intrinsic.
    rotation = to_np(ne.euler2matrix(np.radians(np.asarray(test["rotate"], dtype=np.float64))))
    matrix = np.linalg.inv(rotation @ to_np(g.scale(1 / scale))).astype(np.float32)
    x = load(folder / test["input"], 3)
    expected = load(folder / test["expected"], 3)

    got = run(xp, xp.asarray(x), matrix, center, shift, cutoff, interp)
    assert type(got) is xp.ndarray and got.dtype == np.float32 and got.shape == expected.shape
    label = (f"transform_spectrum_3d {case} {tuple(x.shape)} rotate={test['rotate']} scale={test['scale']} "
             f"center={test['center']} shift={test['shift']} cutoff={cutoff} {interp.name} {xp.__name__}")
    diff, text = describe(label, got, expected, NOA_TOLERANCE_3D)
    everything = to_np(run(xp, xp.asarray(x), matrix, center, shift, cutoff, interp, pre_shift_cutoff=1.0))
    with capsys.disabled():
        print(text + f"\n    with every frequency pre-shifted (phase_shift cutoff 1): max |diff| = "
              f"{abs(everything - expected).max():.3e}", end="")
    assert diff.max() <= NOA_TOLERANCE_3D
