# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/io/ImageFile.hpp, src/noa/io/ImageFile.cpp, src/noa/io/IO.hpp;
# assertions of tests/noa/io/TestIOImageFile.cpp, TestIOMRCFile.cpp and TestIOTiffFile.cpp.
"""noa_python.io: image files.

References are independent of the module: MRC headers are packed and unpacked here with
``struct`` from the rules of ``ImageFileEncoderMrc``, the private MRC reader and writer of
``oracle.py`` are used as a second implementation, and value conversions are compared with
element-by-element Python arithmetic. Byte-level comparisons are exact: nothing is computed.

The tests that need ``mrcfile`` or ``tifffile`` are skipped when the package is absent.
"""
import math
import os
import struct
import subprocess
import sys
import warnings

import numpy as np
import pytest
from conftest import to_np
from oracle import read_mrc as oracle_read_mrc
from oracle import write_mrc as oracle_write_mrc

from noa_python.io import image as nio

pytestmark = pytest.mark.skipif(sys.byteorder != "little", reason="the reference headers are little-endian")

IMOD_STAMP = 1146047817


@pytest.fixture
def mrc():
    return pytest.importorskip("mrcfile")


@pytest.fixture
def tiff():
    return pytest.importorskip("tifffile")


# ----------------------------------------------------------------------------------------------
# Independent references
# ----------------------------------------------------------------------------------------------
def noa_mrc_header(shape, mode, spacing=(0.0, 0.0, 0.0), stats=None, imod=(0, 0)) -> bytes:
    """The 1024 bytes ``ImageFileEncoderMrc::write_header`` writes for a (B, D, H, W) shape."""
    b, d, h, w = shape
    if b == 1:
        n = m = (w, h, d)
        group = 1 if d > 1 else 0
    elif d == 1:
        n, m, group = (w, h, b), (w, h, 1), 0
    else:
        n, m, group = (w, h, b * d), (w, h, d), 401
    sd, sh, sw = (np.float32(s) for s in spacing)
    cell = [float(np.float32(m[0]) * sw), float(np.float32(m[1]) * sh), float(np.float32(m[2]) * sd)]
    dmin, dmax, dmean, rms = (0.0, -1.0, -2.0, -1.0) if stats is None else stats
    header = bytearray(1024)
    struct.pack_into("<3i", header, 0, *n)
    struct.pack_into("<i", header, 12, mode)
    struct.pack_into("<3i", header, 28, *m)
    struct.pack_into("<3f", header, 40, *cell)
    struct.pack_into("<3f", header, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", header, 64, 1, 2, 3)
    struct.pack_into("<3f", header, 76, dmin, dmax, dmean)
    struct.pack_into("<i", header, 88, group)
    header[104:108] = b"SERI"
    struct.pack_into("<2i", header, 152, *imod)
    header[208:212] = b"MAP "
    header[212:216] = bytes([68, 68, 0, 0])
    struct.pack_into("<f", header, 216, rms)
    return bytes(header)


def raw_header(path) -> bytes:
    with open(path, "rb") as f:
        return f.read(1024)


def raw_fields(path) -> dict:
    h = raw_header(path)
    return dict(
        n=struct.unpack_from("<3i", h, 0), mode=struct.unpack_from("<i", h, 12)[0],
        m=struct.unpack_from("<3i", h, 28), cell=struct.unpack_from("<3f", h, 40),
        angles=struct.unpack_from("<3f", h, 52), order=struct.unpack_from("<3i", h, 64),
        stats=struct.unpack_from("<3f", h, 76) + struct.unpack_from("<f", h, 216),
        group=struct.unpack_from("<i", h, 88)[0], extended=struct.unpack_from("<i", h, 92)[0],
        imod=struct.unpack_from("<2i", h, 152), map=h[208:212], stamp=tuple(h[212:216]),
    )


def write_raw_mrc(path, payload: bytes, n, mode, *, m=None, group=0, order="<", stamp=(68, 68, 0, 0),
                  cell=None, extended=0, imod=(0, 0), map_order=(1, 2, 3), stats=(0.0, -1.0, -2.0, -1.0)):
    """A hand-made MRC file, for the header cases the module itself never writes."""
    m = n if m is None else m
    cell = tuple(float(v) for v in m) if cell is None else cell
    header = bytearray(1024)
    struct.pack_into(order + "3i", header, 0, *n)
    struct.pack_into(order + "i", header, 12, mode)
    struct.pack_into(order + "3i", header, 28, *m)
    struct.pack_into(order + "3f", header, 40, *cell)
    struct.pack_into(order + "3f", header, 52, 90.0, 90.0, 90.0)
    struct.pack_into(order + "3i", header, 64, *map_order)
    struct.pack_into(order + "3f", header, 76, *stats[:3])
    struct.pack_into(order + "2i", header, 88, group, extended)
    struct.pack_into(order + "2i", header, 152, *imod)
    header[208:212] = b"MAP "
    header[212:216] = bytes(stamp)
    struct.pack_into(order + "f", header, 216, stats[3])
    with open(path, "wb") as f:
        f.write(header)
        f.write(b"\xab" * extended)
        f.write(payload)


def noise(rng, shape, dtype):
    dtype = np.dtype(dtype)
    if dtype.kind == "c":
        part = np.float32 if dtype == np.complex64 else np.float64
        return (rng.normal(size=shape).astype(part) + 1j * rng.normal(size=shape).astype(part)).astype(dtype)
    if dtype.kind == "f":
        return rng.normal(scale=50.0, size=shape).astype(dtype)
    info = np.iinfo(dtype)
    return rng.integers(max(info.min, -120), min(info.max, 127), size=shape, endpoint=True).astype(dtype)


# ----------------------------------------------------------------------------------------------
# Without the optional packages
# ----------------------------------------------------------------------------------------------
def test_optional_packages_report(capsys):
    """Not a check: records in the log which optional packages this environment has."""
    import importlib

    lines = []
    for name in ("mrcfile", "tifffile", "imagecodecs"):
        try:
            lines.append(f"io-packages: {name} {getattr(importlib.import_module(name), '__version__', '?')}")
        except ImportError:
            lines.append(f"io-packages: {name} ABSENT")
    with capsys.disabled():
        print("\n" + "\n".join(lines))


def test_import_does_not_load_the_file_packages():
    code = ("import sys, noa_python, noa_python.io; "
            "sys.exit(int('mrcfile' in sys.modules or 'tifffile' in sys.modules))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(nio.__file__ + "/..")))
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("package, extension", [("mrcfile", ".mrc"), ("tifffile", ".tif")])
def test_missing_package_names_the_extra(tmp_path, monkeypatch, package, extension):
    monkeypatch.setitem(sys.modules, package, None)  # makes the import fail
    monkeypatch.setitem(sys.modules, package + "." + package, None)
    with pytest.raises(ImportError, match=r"'io' extra"):
        nio.write_image(np.zeros((4, 4), np.float32), tmp_path / ("a" + extension))


def test_encoding_names():
    assert nio.encoding_name(np.float32) == "f32" and nio.encoding_name("F32") == "f32"
    assert nio.encoding_name(np.complex64) == "c32" and nio.encoding_name(np.complex128) == "c64"
    assert nio.encoding_name(np.dtype(">i2")) == "i16"
    assert nio.numpy_dtype("i8") == np.int8 and nio.numpy_dtype("u8") == np.uint8  # noa names, not NumPy codes
    assert nio.numpy_dtype("c32") == np.complex64
    for name in ("u4", "ci16", "c16"):
        with pytest.raises(NotImplementedError):
            nio.numpy_dtype(name)
    for bad in ("float32", "F32 ", "f8", "Unknown"):
        with pytest.raises(ValueError):
            nio.encoding_name(bad)
    for bad in (bool, object, np.dtype("U3")):
        with pytest.raises(TypeError):
            nio.encoding_name(bad)


def test_closest_supported_dtype_table():
    # ImageFileEncoderMrc::closest_supported_dtype, spelled out.
    expected = dict(i8="i8", u8="u8", i16="i16", u16="u16", f16="f16", u4="u4", ci16="ci16",
                    i32="f32", u32="f32", i64="f32", u64="f32", f32="f32", f64="f32",
                    c16="c32", c32="c32", c64="c32")
    for extension in (".mrc", ".mrcs", ".st"):
        assert {k: nio.closest_supported_dtype(extension, k) for k in expected} == expected
    for extension in (".tif", ".tiff"):
        assert all(nio.closest_supported_dtype(extension, k) == k for k in expected)
    assert nio.closest_supported_dtype(".mrc", np.float64) == "f32"
    assert [nio.is_supported_extension(e) for e in (".mrc", ".mrcs", ".st", ".tif", ".tiff", ".MRC", ".map", "")] \
        == [True] * 5 + [False] * 3


def test_ranked_and_as_nd():
    # Shape::ranked, written out for the 4-D shapes the file functions use.
    assert nio.ranked((1, 11, 8, 9), 1) == (88, 1, 1, 9)
    assert nio.ranked((1, 11, 8, 9), 2) == (11, 1, 8, 9)
    assert nio.ranked((1, 11, 8, 9), 3) == (1, 11, 8, 9)
    assert nio.ranked((2, 3, 4, 5), 2) == (6, 1, 4, 5)
    assert nio.ranked((2, 3, 4, 5), 3) == (2, 3, 4, 5)
    assert nio.ranked((7, 4, 5), 2) == (7, 4, 5) and nio.ranked((7, 4, 5), 1) == (28, 1, 5)
    assert nio.ranked((4, 5), 3) == (4, 5)
    for bad in (0, 4, -1):
        with pytest.raises(ValueError):
            nio.ranked((1, 2, 3, 4), bad)
    assert nio._as_nd((4, 5), 4) == (1, 1, 4, 5) and nio._as_nd((2, 3, 4, 5), 4) == (2, 3, 4, 5)
    assert nio._as_nd((2, 3, 4, 5), 3) == (6, 4, 5) and nio._as_nd((2, 3, 4, 5), 2) == (24, 5)
    assert nio._as_nd((2, 3, 4, 5), 1) == (120,)


# ----------------------------------------------------------------------------------------------
# Value conversion: against element-by-element Python arithmetic
# ----------------------------------------------------------------------------------------------
def clamp_cast_reference(value, dst):
    """noa's clamp_cast for one real value, in Python numbers."""
    dst = np.dtype(dst)
    if dst.kind == "f":
        if isinstance(value, float) and (math.isnan(value) or dst == np.float64):
            return value
        top = float(np.finfo(dst).max)
        return min(max(value, -top), top)
    info = np.iinfo(dst)
    if isinstance(value, float):
        if math.isnan(value):
            return 0
        if value <= info.min:
            return info.min
        if value >= info.max:
            return info.max
        return int(value)  # toward zero
    return min(max(value, info.min), info.max)


@pytest.mark.parametrize("src", [np.float32, np.float64, np.float16])
@pytest.mark.parametrize("dst", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64])
def test_convert_real_to_integer_with_clamp(src, dst):
    values = np.array([0.0, -0.9, 0.9, -1.7, 1.7, 126.5, 127.0, 127.9, 128.0, -128.9, -129.0, 255.5, 256.0,
                       32767.4, 32768.0, -32769.0, 65504.0, -65504.0, 3.0e9, -3.0e9, 6.0e9, 1.0e19, 2.0e19,
                       -1.0e19, np.inf, -np.inf, np.nan], dtype=np.float64)
    with np.errstate(over="ignore"):
        a = values.astype(src)
    out = nio._convert(a, dst, True)
    assert out.dtype == dst
    assert out.tolist() == [clamp_cast_reference(v, dst) for v in a.tolist()]


@pytest.mark.parametrize("src", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("dst", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64,
                                 np.float16, np.float32, np.float64])
def test_convert_integer_with_clamp(src, dst):
    info = np.iinfo(src)
    candidates = [0, 1, -1, 127, 128, -128, -129, 255, 256, 32767, 32768, -32768, -32769, 65504, 65505, 65535,
                  65536, -65505, 2**31 - 1, 2**31, -2**31, 2**32 - 1, 2**32, 2**63 - 1, 2**63, 2**64 - 1,
                  info.min, info.max]
    a = np.array([v for v in candidates if info.min <= v <= info.max], dtype=src)
    out = nio._convert(a, dst, True)
    assert out.dtype == dst
    expected = [clamp_cast_reference(v, dst) for v in a.tolist()]
    if np.dtype(dst).kind == "f":
        expected = np.array(expected, dtype=np.float64).astype(dst).tolist()  # nearest representable
    assert out.tolist() == expected


def test_convert_float_narrowing_and_complex():
    a = np.array([1.0e39, -1.0e39, 1.5, np.inf, -np.inf], np.float64)
    top = float(np.finfo(np.float32).max)
    assert nio._convert(a, np.float32, True).tolist() == [top, -top, 1.5, top, -top]
    with np.errstate(over="ignore"):
        assert nio._convert(a, np.float32, False).tolist() == [np.inf, -np.inf, 1.5, np.inf, -np.inf]
    assert nio._convert(np.array([1.0e6, -1.0e6, 0.5], np.float32), np.float16, True).tolist() == [65504.0, -65504.0, 0.5]
    assert np.isnan(nio._convert(np.array([np.nan]), np.float32, True))[0]
    c = np.array([1.0e39 - 2.0e39j, 0.25 + 0.5j], np.complex128)
    out = nio._convert(c, np.complex64, True)
    assert out.dtype == np.complex64 and out.tolist() == [complex(top, -top), 0.25 + 0.5j]
    for a, dst in ((np.zeros(2, np.float32), np.complex64), (np.zeros(2, np.complex64), np.float32),
                   (np.zeros(2, np.int16), np.complex128)):
        with pytest.raises(ValueError):
            nio._convert(a, dst, True)
    same = np.arange(4, dtype=np.int16)
    assert nio._convert(same, np.int16, True) is same


def test_convert_without_clamp_drops_the_fraction(rng):
    a = rng.uniform(-1000, 1000, size=257).astype(np.float32)
    assert nio._convert(a, np.int16, False).tolist() == [int(v) for v in a.tolist()]


# ----------------------------------------------------------------------------------------------
# Refusals that need no file package
# ----------------------------------------------------------------------------------------------
def test_write_refusals(tmp_path):
    image = np.zeros((4, 6), np.float32)
    cases = [
        (ValueError, dict(array=image, path=tmp_path / "a.map")),
        (ValueError, dict(array=image, path=tmp_path / "a.MRC")),
        (ValueError, dict(array=image, path=tmp_path / "a")),
        (ValueError, dict(array=np.zeros((1, 1, 1, 4, 6), np.float32), path=tmp_path / "a.mrc")),
        (ValueError, dict(array=np.zeros((0, 6), np.float32), path=tmp_path / "a.mrc")),
        (TypeError, dict(array=np.zeros((4, 6), bool), path=tmp_path / "a.mrc")),
        (TypeError, dict(array=[[1.0, 2.0]], path=tmp_path / "a.mrc")),
        (ValueError, dict(array=image, path=tmp_path / "a.mrc", spacing=(1.0, -1.0, 1.0))),
        (ValueError, dict(array=image, path=tmp_path / "a.mrc", spacing=(1.0, 1.0))),
        (ValueError, dict(array=image, path=tmp_path / "a.mrc", rank=4)),
        (ValueError, dict(array=image, path=tmp_path / "a.mrc", dtype="float32")),
        (ValueError, dict(array=image, path=tmp_path / "a.mrc", compression="unknown")),
        (ValueError, dict(array=image, path=tmp_path / "a.mrc", dtype="c32")),  # real into complex
        (ValueError, dict(array=image.astype(np.complex64), path=tmp_path / "a.mrc", dtype="f32")),
        (ValueError, dict(array=image.astype(np.complex64), path=tmp_path / "a.mrc", dtype="i16")),
        (NotImplementedError, dict(array=image, path=tmp_path / "a.mrc", dtype="u4")),
        (NotImplementedError, dict(array=image.astype(np.complex64), path=tmp_path / "a.mrc", dtype="ci16")),
        (NotImplementedError, dict(array=image.astype(np.complex64), path=tmp_path / "a.tif", dtype="c16")),
        (ValueError, dict(array=np.zeros((2, 3, 4, 6), np.float32), path=tmp_path / "a.tif")),  # volumes
        (ValueError, dict(array=np.zeros((3, 4, 6), np.float32), path=tmp_path / "a.tiff")),  # one volume
    ]
    for error, arguments in cases:
        with pytest.raises(error):
            nio.write_image(**arguments)
    assert list(tmp_path.iterdir()) == []  # nothing was created by a refused call


def test_unrecognised_content_is_refused(tmp_path):
    path = tmp_path / "noise.mrc"
    path.write_bytes(bytes(range(256)) * 8)  # 2048 bytes: no machine stamp at 212, no TIFF magic
    with pytest.raises(ValueError, match="not supported by any encoder"):
        nio.ImageFile(path)
    short = tmp_path / "short.mrc"
    short.write_bytes(noa_mrc_header((1, 1, 4, 4), 2))  # exactly 1024 bytes: noa wants more than the header
    with pytest.raises(ValueError):
        nio.read_image(short)
    with pytest.raises(OSError):
        nio.read_image(tmp_path / "absent.mrc")


# ----------------------------------------------------------------------------------------------
# MRC: what is written
# ----------------------------------------------------------------------------------------------
KEPT = [(np.int8, "i8", 0), (np.int16, "i16", 1), (np.uint16, "u16", 6), (np.float16, "f16", 12),
        (np.float32, "f32", 2), (np.complex64, "c32", 4)]
WIDENED = [(np.int32, "f32", 2), (np.uint32, "f32", 2), (np.int64, "f32", 2), (np.uint64, "f32", 2),
           (np.float64, "f32", 2), (np.complex128, "c32", 4)]

# array shape, rank, BDHW shape in the file
LAYOUTS = [
    ((7,), 0, (1, 1, 1, 7)),
    ((6, 7), 0, (1, 1, 6, 7)),
    ((1, 6, 7), 0, (1, 1, 6, 7)),
    ((5, 6, 7), 0, (1, 5, 6, 7)),  # three axes: one volume
    ((5, 6, 7), 2, (5, 1, 6, 7)),  # rank 2: a stack of images
    ((5, 6, 7), 3, (1, 5, 6, 7)),
    ((5, 6, 7), 1, (30, 1, 1, 7)),
    ((5, 1, 6, 7), 0, (5, 1, 6, 7)),
    ((1, 5, 6, 7), 0, (1, 5, 6, 7)),
    ((1, 5, 6, 7), 2, (5, 1, 6, 7)),
    ((3, 5, 6, 7), 0, (3, 5, 6, 7)),  # a stack of volumes
    ((3, 5, 6, 7), 2, (15, 1, 6, 7)),
    ((3, 5, 6, 7), 3, (3, 5, 6, 7)),
    ((3, 2, 1, 1), 0, (3, 2, 1, 1)),
    ((4, 1, 1, 1), 0, (4, 1, 1, 1)),
]


@pytest.mark.parametrize("dtype, encoding, mode", KEPT + WIDENED)
def test_mrc_dtype_round_trip(mrc, tmp_path, rng, dtype, encoding, mode):
    a = noise(rng, (3, 4, 5, 6), dtype)
    path = tmp_path / "a.mrc"
    nio.write_image(a, path)
    imod = (IMOD_STAMP, 1) if encoding == "i8" else (0, 0)  # signed bytes carry IMOD's flag
    assert raw_header(path) == noa_mrc_header(a.shape, mode, imod=imod)
    assert os.path.getsize(path) == 1024 + a.size * nio.numpy_dtype(encoding).itemsize

    file = nio.ImageFile(path)
    assert (file.shape, file.dtype, file.encoder_name()) == (a.shape, encoding, "mrc")
    assert file.spacing == (0.0, 0.0, 0.0) and not file.stats.has_any()
    assert file.compression == "none" and not file.is_compressed()

    stored = a.astype(nio.numpy_dtype(encoding))  # exact for these value ranges
    out, header = nio.read_image(path, dtype=None)
    assert out.dtype == stored.dtype and out.flags.c_contiguous and out.flags.writeable
    assert out.tobytes() == stored.tobytes()
    assert header == file.header
    # The raw data block is the array, section after section.
    with open(path, "rb") as f:
        f.seek(1024)
        assert f.read() == stored.tobytes()

    back = nio.read_image(path, dtype=dtype).data  # into the original type
    assert back.dtype == np.dtype(dtype) and np.array_equal(back, stored.astype(dtype))


def test_mrc_default_read_type_is_float32(mrc, tmp_path, rng):
    a = noise(rng, (2, 5, 4), np.int16)
    nio.write_image(a, tmp_path / "a.mrc")
    out = nio.read_image(tmp_path / "a.mrc").data
    assert out.dtype == np.float32 and out.shape == (1, 2, 5, 4) and np.array_equal(out, a.reshape(out.shape))
    assert nio.ImageFile(tmp_path / "a.mrc").read_all().dtype == np.float32


@pytest.mark.parametrize("shape, rank, bdhw", LAYOUTS)
def test_mrc_layouts(mrc, tmp_path, rng, shape, rank, bdhw):
    a = noise(rng, shape, np.float32)
    path = tmp_path / "a.mrcs"
    spacing = (1.5, 2.25, 3.0)  # exact in single precision
    nio.write_image(a, path, rank=rank, spacing=spacing)
    assert raw_header(path) == noa_mrc_header(bdhw, 2, spacing)

    fields = raw_fields(path)
    b, d, h, w = bdhw
    assert fields["n"] == (w, h, b * d) and fields["map"] == b"MAP " and fields["stamp"] == (68, 68, 0, 0)
    assert fields["group"] == (401 if b > 1 and d > 1 else 1 if d > 1 else 0)
    assert fields["m"] == (w, h, d if (b == 1 or d > 1) else 1)
    assert fields["order"] == (1, 2, 3) and fields["angles"] == (90.0, 90.0, 90.0) and fields["extended"] == 0
    assert fields["stats"] == (0.0, -1.0, -2.0, -1.0)

    out, header = nio.read_image(path)
    assert header.shape == bdhw and out.shape == bdhw and np.array_equal(out, a.reshape(bdhw))
    assert header.spacing == spacing
    # The private reader of the tests applies the same header rules, written separately.
    other = oracle_read_mrc(path)
    assert other.shape == bdhw and np.array_equal(other, a.reshape(bdhw))


def test_mrc_layout_control(mrc, tmp_path, rng):
    """The header comparison tells a volume from a stack: the two differ in mz and the space group only."""
    a = noise(rng, (5, 6, 7), np.float32)
    nio.write_image(a, tmp_path / "volume.mrc")
    nio.write_image(a, tmp_path / "stack.mrc", rank=2)
    volume, stack = raw_header(tmp_path / "volume.mrc"), raw_header(tmp_path / "stack.mrc")
    assert volume != stack
    assert [i for i in range(1024) if volume[i] != stack[i]] == [36, 88]  # low bytes of mz (5 vs 1), ispg (1 vs 0)
    assert volume != noa_mrc_header((5, 1, 6, 7), 2) and stack == noa_mrc_header((5, 1, 6, 7), 2)
    assert nio.ImageFile(tmp_path / "volume.mrc").shape == (1, 5, 6, 7)
    assert nio.ImageFile(tmp_path / "stack.mrc").shape == (5, 1, 6, 7)


def test_mrc_rank_as_in_noa_test(mrc, tmp_path, rng):
    # TestIOImageFile.cpp, "io::ImageFile - rank".
    a0 = noise(rng, (11, 1, 16, 12), np.float32)
    a1 = noise(rng, (11, 16, 12), np.float32)
    nio.write_image(a0, tmp_path / "test0.mrc")
    nio.write_image(a1, tmp_path / "test1.mrc", rank=2)
    assert nio.ImageFile(tmp_path / "test0.mrc").shape == nio.ImageFile(tmp_path / "test1.mrc").shape == (11, 1, 16, 12)
    for rank, expected in ((1, (176, 1, 1, 12)), (2, (11, 1, 16, 12)), (3, (1, 11, 16, 12))):
        nio.write_image(a1, tmp_path / "test2.mrc", rank=rank, backup=False)
        assert nio.ImageFile(tmp_path / "test2.mrc").shape == expected


def test_mrc_read_ndim_and_rank(mrc, tmp_path, rng):
    a = noise(rng, (2, 3, 4, 5), np.float32)
    path = tmp_path / "a.mrc"
    nio.write_image(a, path)
    for arguments, shape in ((dict(), (2, 3, 4, 5)), (dict(ndim=3), (6, 4, 5)), (dict(ndim=2), (24, 5)),
                             (dict(ndim=1), (120,)), (dict(rank=3), (2, 3, 4, 5)), (dict(rank=2), (6, 1, 4, 5)),
                             (dict(rank=1), (24, 1, 1, 5)), (dict(ndim=3, rank=2), (6, 4, 5)),
                             (dict(ndim=3, rank=1), (24, 1, 5))):
        out, header = nio.read_image(path, **arguments)
        assert out.shape == shape and header.shape == (2, 3, 4, 5), arguments
        assert np.array_equal(out, a.reshape(shape))
    for bad in (dict(ndim=0), dict(ndim=5), dict(rank=4)):
        with pytest.raises(ValueError):
            nio.read_image(path, **bad)


@pytest.mark.parametrize("shape", [(1, 1, 6, 7), (5, 1, 6, 7), (1, 5, 6, 7), (3, 5, 6, 7)])
def test_mrc_spacing_round_trip(mrc, tmp_path, shape):
    spacing = (1.23, 0.4567, 2.345)  # not representable: noa stores cell = f32(m) * f32(spacing)
    path = tmp_path / "a.mrc"
    nio.write_image(np.zeros(shape, np.float32), path, spacing=spacing)
    b, d, h, w = shape
    m = (w, h, d if (b == 1 or d > 1) else 1)
    cell = tuple(np.float32(m[i]) * np.float32(spacing[2 - i]) for i in range(3))
    assert raw_fields(path)["cell"] == tuple(float(c) for c in cell)
    expected = tuple(float(cell[i] / np.float32(m[i])) for i in (2, 1, 0))
    got = nio.ImageFile(path).spacing
    assert got == expected
    # One single-precision product and quotient: within 2 ulp of the single-precision value.
    assert np.allclose(got, np.float32(spacing), rtol=2.4e-7, atol=0)
    # TestIOImageFile.cpp compares the spacing as f32.
    nio.write_image(np.zeros((10, 1, 8, 8), np.float32), path, spacing=(1.0, 2.0, 3.0), backup=False)
    assert nio.read_image(path).header.spacing == (1.0, 2.0, 3.0)


def test_mrc_stats(mrc, tmp_path):
    a = np.zeros((2, 4, 4), np.float32)
    path = tmp_path / "a.mrc"
    stats = nio.ImageFileStats(min=-1.0, max=1.0, mean=0.25, stddev=0.5)
    nio.write_image(a, path, stats=stats)
    assert raw_fields(path)["stats"] == (-1.0, 1.0, 0.25, 0.5)
    assert raw_header(path) == noa_mrc_header((1, 2, 4, 4), 2, stats=(-1.0, 1.0, 0.25, 0.5))
    assert nio.ImageFile(path).stats == stats and stats.has_all()
    # Fewer than four: none is stored. The statistics are never computed from the data.
    partial = nio.ImageFileStats(min=-1.0, max=1.0)
    assert partial.has_any() and not partial.has_all()
    nio.write_image(a + 3, path, stats=partial, backup=False)
    assert raw_fields(path)["stats"] == (0.0, -1.0, -2.0, -1.0)
    assert nio.ImageFile(path).stats == nio.ImageFileStats()


def test_mrc_explicit_dtype_and_clamp(mrc, tmp_path):
    values = [-1.0e6, -32768.9, -1.7, -0.5, 0.5, 1.7, 32767.2, 1.0e6, float("nan")]
    a = np.array(values, np.float32).reshape(1, 9)
    path = tmp_path / "a.mrc"
    nio.write_image(a, path, dtype="i16")
    file = nio.ImageFile(path)
    assert file.dtype == "i16" and raw_fields(path)["mode"] == 1
    assert file.read_all(None).ravel().tolist() == [-32768, -32768, -1, 0, 0, 1, 32767, 32767, 0]
    assert nio.read_image(path, np.uint8).data.ravel().tolist() == [0, 0, 0, 0, 0, 1, 255, 255, 0]  # clamp on read
    assert nio.read_image(path, np.int8, clamp=True).data.ravel().tolist() == [-128, -128, -1, 0, 0, 1, 127, 127, 0]
    # The format replaces an encoding it does not have: i32 becomes f32, a NumPy dtype works as well.
    nio.write_image(a, path, dtype="i32", backup=False)
    assert nio.ImageFile(path).dtype == "f32"
    nio.write_image(a, path, dtype=np.uint16, backup=False)
    assert nio.ImageFile(path).dtype == "u16"
    assert nio.read_image(path, None).data.ravel().tolist() == [0, 0, 0, 0, 0, 1, 32767, 65535, 0]
    nio.write_image(a, path, dtype="F16", backup=False)
    assert nio.read_image(path, None).data.dtype == np.float16
    assert nio.read_image(path, np.float64).data.ravel()[[0, 7]].tolist() == [-65504.0, 65504.0]


def test_mrc_unclamped_write_as_in_noa_test(mrc, tmp_path, rng):
    # TestIOMRCFile.cpp, "writing to an existing file": f32 in [-1000, 1000] stored as i16 without clamp.
    a = rng.uniform(-1000, 1000, size=(3, 1, 8, 9)).astype(np.float32)
    path = tmp_path / "a.mrc"
    nio.write_image(a, path, dtype="i16", clamp=False)
    out = nio.read_image(path, np.float32, clamp=False).data
    assert out.ravel().tolist() == [float(int(v)) for v in a.ravel().tolist()]


def test_mrc_f16_as_in_noa_test(mrc, tmp_path, rng):
    # TestIOImageFile.cpp, "io::ImageFile": half-precision values written as f16 and read as f32.
    a1 = rng.uniform(-128, 128, size=(10, 1, 16, 16)).astype(np.float16)
    path = tmp_path / "test0.mrc"
    nio.write_image(a1, path, dtype="f16", spacing=(1.0, 2.0, 3.0))
    file = nio.ImageFile(path)
    assert file.shape == a1.shape and file.dtype == "f16" and file.spacing == (1.0, 2.0, 3.0)
    assert np.array_equal(nio.read_image(path).data, a1.astype(np.float32))


def test_mrc_complex_and_real_do_not_mix(mrc, tmp_path, rng):
    nio.write_image(noise(rng, (4, 5), np.complex64), tmp_path / "c.mrc")
    nio.write_image(noise(rng, (4, 5), np.float32), tmp_path / "r.mrc")
    with pytest.raises(ValueError):
        nio.read_image(tmp_path / "c.mrc")  # the default type is float32
    with pytest.raises(ValueError):
        nio.read_image(tmp_path / "r.mrc", np.complex64)
    assert nio.read_image(tmp_path / "c.mrc", np.complex128).data.dtype == np.complex128


def test_mrc_bytes_round_trip_with_their_sign(mrc, tmp_path):
    """Mode 0 holds both: the IMOD stamp is written, and bit 1 of the IMOD flags says "signed"."""
    path = tmp_path / "a.mrc"
    high = np.arange(0, 256, dtype=np.uint8).reshape(16, 16)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nio.write_image(high, path)
    assert raw_header(path) == noa_mrc_header((1, 1, 16, 16), 0, imod=(IMOD_STAMP, 0))
    with open(path, "rb") as f:
        f.seek(1024)
        assert f.read() == high.tobytes()
    assert nio.ImageFile(path).dtype == "u8"
    out = nio.read_image(path, None).data
    assert out.dtype == np.uint8 and np.array_equal(out.ravel(), high.ravel())
    assert nio.read_image(path, np.float32).data.ravel()[200] == 200.0

    signed = np.arange(-128, 128, dtype=np.int8).reshape(16, 16)
    nio.write_image(signed, path, backup=False)
    assert raw_header(path) == noa_mrc_header((1, 1, 16, 16), 0, imod=(IMOD_STAMP, 1))
    assert nio.ImageFile(path).dtype == "i8"
    out = nio.read_image(path, None).data
    assert out.dtype == np.int8 and np.array_equal(out.ravel(), signed.ravel())


# ----------------------------------------------------------------------------------------------
# MRC: what is read (hand-made headers)
# ----------------------------------------------------------------------------------------------
def test_mrc_read_mode_0_signedness(mrc, tmp_path):
    payload = bytes(range(256))
    for imod, encoding in (((0, 0), "i8"), ((IMOD_STAMP, 0), "u8"), ((IMOD_STAMP, 1), "i8"), ((IMOD_STAMP, 3), "i8"),
                           ((IMOD_STAMP, 2), "u8"), ((7, 0), "i8"), ((7, 1), "i8")):
        path = tmp_path / "a.mrc"
        write_raw_mrc(path, payload, (16, 16, 1), 0, imod=imod)
        file = nio.ImageFile(path)
        assert file.dtype == encoding and file.shape == (1, 1, 16, 16), imod
        expected = list(range(256)) if encoding == "u8" else [v if v < 128 else v - 256 for v in range(256)]
        assert file.read_all(None).ravel().tolist() == expected
        assert file.read_all(np.float32).ravel().tolist() == [float(v) for v in expected]


@pytest.mark.parametrize("order, stamp", [("<", (68, 65, 0, 0)), ("<", (68, 68, 0, 0)), (">", (17, 17, 0, 0))])
@pytest.mark.parametrize("dtype, mode", [(np.int16, 1), (np.float32, 2), (np.complex64, 4), (np.uint16, 6),
                                         (np.float16, 12)])
def test_mrc_read_byte_order_and_extended_header(mrc, tmp_path, rng, order, stamp, dtype, mode):
    a = noise(rng, (3, 4, 5), dtype)
    path = tmp_path / "a.mrc"
    write_raw_mrc(path, a.astype(np.dtype(dtype).newbyteorder(order)).tobytes(), (5, 4, 3), mode, group=1,
                  order=order, stamp=stamp, extended=96, cell=(10.0, 6.0, 1.5), imod=(IMOD_STAMP, 1),
                  stats=(-2.0, 3.0, 0.5, 1.25))
    out, header = nio.read_image(path, None)
    assert header.shape == (1, 3, 4, 5) and header.dtype == nio.encoding_name(dtype)
    assert header.spacing == (0.5, 1.5, 2.0)  # (cell z / mz, cell y / my, cell x / mx)
    assert header.stats == nio.ImageFileStats(-2.0, 3.0, 0.5, 1.25)
    assert out.dtype == np.dtype(dtype) and out.dtype.isnative and np.array_equal(out, a.reshape(1, 3, 4, 5))


def test_mrc_read_shape_rules(mrc, tmp_path):
    payload = np.arange(2 * 3 * 4 * 5, dtype=np.float32)
    path = tmp_path / "a.mrc"

    def shape_of(**header):
        write_raw_mrc(path, payload.tobytes(), (5, 4, 6), 2, **header)
        out, h = nio.read_image(path)
        assert np.array_equal(out.ravel(), payload)
        return h.shape

    assert shape_of(group=0) == (6, 1, 4, 5)  # mz == nz is tolerated for a stack of images
    assert shape_of(group=0, m=(5, 4, 1)) == (6, 1, 4, 5)
    assert shape_of(group=1) == (1, 6, 4, 5)
    assert shape_of(group=401, m=(5, 4, 3)) == (2, 3, 4, 5)
    assert shape_of(group=401, m=(5, 4, 2)) == (3, 2, 4, 5)
    assert shape_of(group=630, m=(5, 4, 6)) == (1, 6, 4, 5)
    for bad in (dict(group=2), dict(group=400), dict(group=631), dict(group=1, m=(5, 4, 3)),
                dict(group=0, m=(4, 4, 6)), dict(group=401, m=(5, 4, 4)), dict(group=401, m=(5, 3, 3)),
                dict(group=401, m=(5, 4, 0)), dict(group=1, map_order=(2, 1, 3)), dict(group=1, map_order=(3, 2, 1)),
                dict(group=1, cell=(-5.0, 4.0, 6.0))):
        write_raw_mrc(path, payload.tobytes(), (5, 4, 6), 2, **bad)
        with pytest.raises(ValueError):
            nio.ImageFile(path)

    # One section: the space group does not matter, the grid must equal the shape.
    image = np.arange(20, dtype=np.float32)
    for group in (0, 1, 401, 77):
        write_raw_mrc(path, image.tobytes(), (5, 4, 1), 2, group=group)
        assert nio.ImageFile(path).shape == (1, 1, 4, 5)
    write_raw_mrc(path, image.tobytes(), (5, 4, 1), 2, m=(5, 4, 2))
    with pytest.raises(ValueError):
        nio.ImageFile(path)
    write_raw_mrc(path, image.tobytes(), (5, 4, 0), 2)
    with pytest.raises(ValueError):
        nio.ImageFile(path)


def test_mrc_read_unset_spacing_and_stats(mrc, tmp_path):
    path = tmp_path / "a.mrc"
    image = np.arange(20, dtype=np.float32)
    write_raw_mrc(path, image.tobytes(), (5, 4, 1), 2, cell=(0.0, 0.0, 0.0))
    file = nio.ImageFile(path)
    assert file.spacing == (0.0, 0.0, 0.0) and not file.stats.has_any()


# MRC2014: max < min, mean < min(min, max) and rms < 0 mean "not set", each on its own.
@pytest.mark.parametrize("stored, expected", [
    ((0.0, -1.0, -2.0, -1.0), (None, None, None, None)),
    ((0.0, -1.0, 2.0, -1.0), (None, None, None, None)),  # the marker of earlier versions of noa
    ((0.0, -1.0, 2.0, 0.5), (None, None, None, None)),  # recognised without the rms
    ((1.0, -1.0, 2.0, -1.0), (None, None, 2.0, None)),  # not that marker: the mean is set
    ((-2.0, 3.0, 0.5, 1.25), (-2.0, 3.0, 0.5, 1.25)),
    ((-2.0, 3.0, 0.5, -1.0), (-2.0, 3.0, 0.5, None)),
    ((-2.0, 3.0, -4.0, 1.25), (-2.0, 3.0, None, 1.25)),
    ((0.0, -1.0, -2.0, 1.25), (None, None, None, 1.25)),
    ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
    ((float("nan"),) * 4, (None, None, None, None)),
])
def test_mrc_read_which_stats_are_set(mrc, tmp_path, stored, expected):
    path = tmp_path / "a.mrc"
    write_raw_mrc(path, np.arange(20, dtype=np.float32).tobytes(), (5, 4, 1), 2, stats=stored)
    assert nio.ImageFile(path).stats == nio.ImageFileStats(*expected)


# A resolution without a unit is not a pixel size.
@pytest.mark.parametrize("unit, scale", [(1, 0.0), (2, 2.54e8), (3, 1.0e8)])
def test_tiff_resolution_unit(tiff, tmp_path, unit, scale):
    path = tmp_path / "a.tif"
    tiff.imwrite(path, np.zeros((4, 6), np.float32), photometric="minisblack", metadata=None,
                 resolution=((10**8, 1), (5 * 10**7, 1)), resolutionunit=unit)
    assert nio.ImageFile(path).spacing[1:] == pytest.approx((scale / 5e7, scale / 1e8))


def test_mrc_read_modes_without_a_numpy_type(mrc, tmp_path):
    path = tmp_path / "a.mrc"
    write_raw_mrc(path, bytes(4 * 4 * 4), (4, 4, 1), 3)  # complex int16
    file = nio.ImageFile(path)
    assert file.dtype == "ci16" and file.shape == (1, 1, 4, 4)
    with pytest.raises(NotImplementedError):
        file.read_all(None)
    with pytest.raises(NotImplementedError):
        nio.read_image(path, np.complex64)

    write_raw_mrc(path, bytes(2 * 4), (4, 4, 1), 101)  # 4-bit: two values per byte
    file = nio.ImageFile(path)
    assert file.dtype == "u4" and file.shape == (1, 1, 4, 4)
    with pytest.raises(NotImplementedError):
        file.read_all()
    write_raw_mrc(path, bytes(10), (5, 4, 1), 101)
    with pytest.raises(ValueError):  # odd width
        nio.ImageFile(path)

    for mode in (16, 5, 7, -1, 100):
        write_raw_mrc(path, bytes(64), (4, 4, 1), mode)
        with pytest.raises(ValueError):
            nio.ImageFile(path)


def test_mrc_read_bad_stamp(mrc, tmp_path):
    path = tmp_path / "a.mrc"
    for stamp in ((68, 65, 1, 0), (68, 68, 0, 9), (17, 17, 0, 1), (17, 68, 0, 0), (0, 0, 0, 0)):
        write_raw_mrc(path, bytes(64), (4, 4, 1), 2, stamp=stamp)
        with pytest.raises(ValueError):
            nio.ImageFile(path)


# ----------------------------------------------------------------------------------------------
# MRC: against the private reader and writer of the tests
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("shape", [(6, 7), (5, 6, 7), (3, 5, 6, 7), (1, 1, 6, 7), (4, 1, 1, 3)])
def test_mrc_files_of_the_private_writer_are_read(mrc, tmp_path, rng, dtype, shape):
    a = noise(rng, shape, dtype)
    path = tmp_path / "in0.mrc"
    oracle_write_mrc(path, a)
    sections = int(np.prod(shape[:-2]))
    expected_shape = (1, 1) + shape[-2:] if sections == 1 else (sections, 1) + shape[-2:]  # a stack of images
    out, header = nio.read_image(path, None)
    assert header.shape == expected_shape == oracle_read_mrc(path).shape
    assert header.dtype == nio.encoding_name(dtype) and header.spacing == (1.0, 1.0, 1.0)
    assert not header.stats.has_any() or header.stats == nio.ImageFileStats(0.0, 0.0, 0.0, 0.0)
    assert out.tobytes() == a.tobytes() == oracle_read_mrc(path).tobytes()
    assert np.array_equal(nio.read_image(path, None, ndim=len(shape)).data.reshape(shape), a)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.uint16, np.float16, np.float32, np.complex64])
@pytest.mark.parametrize("shape, rank", [((6, 7), 0), ((5, 6, 7), 0), ((5, 6, 7), 2), ((3, 5, 6, 7), 0)])
def test_mrc_files_of_the_module_are_read_by_the_private_reader(mrc, tmp_path, rng, dtype, shape, rank):
    a = noise(rng, shape, dtype)
    path = tmp_path / "out0.mrc"
    nio.write_image(a, path, rank=rank, spacing=(2.0, 3.0, 4.0))
    other = oracle_read_mrc(path)
    mine = nio.read_image(path, None).data
    assert other.dtype == mine.dtype == np.dtype(dtype)
    assert other.shape == mine.shape == nio.ImageFile(path).shape
    assert other.tobytes() == mine.tobytes() == a.tobytes()
    assert np.array_equal(oracle_read_mrc(path, shape), a)


# ----------------------------------------------------------------------------------------------
# Files on disk, devices
# ----------------------------------------------------------------------------------------------
def test_backup_and_parent_folders(mrc, tmp_path):
    path = tmp_path / "new" / "deeper" / "a.mrc"
    first, second, third = (np.full((2, 3), v, np.float32) for v in (1.0, 2.0, 3.0))
    nio.write_image(first, path)  # folders are created
    assert sorted(p.name for p in path.parent.iterdir()) == ["a.mrc"]
    nio.write_image(second, path)  # the existing file is moved aside
    assert sorted(p.name for p in path.parent.iterdir()) == ["a.mrc", "a.mrc~"]
    assert np.array_equal(nio.read_image(str(path) + "~").data.ravel(), first.ravel())
    assert np.array_equal(nio.read_image(path).data.ravel(), second.ravel())
    nio.write_image(third, path, backup=False)
    assert np.array_equal(nio.read_image(str(path) + "~").data.ravel(), first.ravel())  # untouched
    assert np.array_equal(nio.read_image(os.fspath(path)).data.ravel(), third.ravel())
    assert os.path.getsize(path) == 1024 + 6 * 4


def test_non_contiguous_and_byte_swapped_input(mrc, tmp_path, rng):
    a = noise(rng, (4, 6, 8), np.float32)
    nio.write_image(a[:, ::2, ::-1], tmp_path / "a.mrc")
    assert np.array_equal(nio.read_image(tmp_path / "a.mrc", ndim=3).data, a[:, ::2, ::-1])
    swapped = a.astype(">f4")
    nio.write_image(swapped, tmp_path / "b.mrc")
    assert raw_fields(tmp_path / "b.mrc")["stamp"] == (68, 68, 0, 0)
    assert np.array_equal(nio.read_image(tmp_path / "b.mrc", ndim=3).data, a)


def test_arrays_of_either_backend(mrc, tmp_path, rng, xp):
    a = noise(rng, (3, 6, 8), np.float32)
    nio.write_image(xp.asarray(a), tmp_path / "a.mrc", rank=2)  # a CuPy array is copied to the host here
    out, header = nio.read_image(tmp_path / "a.mrc")
    assert isinstance(out, np.ndarray) and header.shape == (3, 1, 6, 8)  # on the host unless asked
    on_device = nio.read_image(tmp_path / "a.mrc", xp=xp).data
    assert isinstance(on_device, xp.ndarray) and on_device.dtype == np.float32
    assert np.array_equal(to_np(on_device), a.reshape(3, 1, 6, 8))


# ----------------------------------------------------------------------------------------------
# TIFF
# ----------------------------------------------------------------------------------------------
TIFF_TYPES = [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64,
              np.float16, np.float32, np.float64, np.complex64, np.complex128]


@pytest.mark.parametrize("dtype", TIFF_TYPES)
@pytest.mark.parametrize("shape", [(6, 7), (3, 1, 6, 7), (1, 1, 1, 5)])
def test_tiff_round_trip(tiff, tmp_path, rng, dtype, shape):
    a = noise(rng, shape, dtype)
    path = tmp_path / "a.tif"
    nio.write_image(a, path)
    bdhw = (1,) * (4 - len(shape)) + shape
    file = nio.ImageFile(path)
    assert (file.shape, file.dtype, file.encoder_name()) == (bdhw, nio.encoding_name(dtype), "tiff")
    assert file.spacing == (0.0, 0.0, 0.0) and file.compression == "none" and not file.stats.has_any()
    out = nio.read_image(path, None).data
    assert out.dtype == np.dtype(dtype) and out.tobytes() == a.tobytes()


def test_tiff_stack_from_three_axes(tiff, tmp_path, rng):
    a = noise(rng, (4, 6, 7), np.float32)
    nio.write_image(a, tmp_path / "a.tiff", rank=2)
    out, header = nio.read_image(tmp_path / "a.tiff")
    assert header.shape == (4, 1, 6, 7) and np.array_equal(out, a.reshape(4, 1, 6, 7))
    with tiff.TiffFile(tmp_path / "a.tiff") as tif:
        assert len(tif.pages) == 4


def test_resolution_is_stored_as_the_closest_fraction():
    from noa_python.io.image import _to_rational

    assert _to_rational(1.0e8) == (100000000, 1)
    assert _to_rational(1.0e8 / 2.0) == (50000000, 1)
    numerator, denominator = _to_rational(1.0e8 / 3.0)
    assert abs(numerator / denominator - 1.0e8 / 3.0) < 1e-3 and denominator <= 128
    numerator, denominator = _to_rational(0.3)
    assert abs(numerator / denominator - 0.3) < 1e-12
    assert all(0 < v < 2**32 for v in _to_rational(4.0e9) + _to_rational(1.0e-9 * 2**31))
    with pytest.raises(ValueError):
        _to_rational(5.0e9)


def test_tiff_spacing_stats_and_conversion(tiff, tmp_path, rng):
    a = rng.uniform(-300, 300, size=(2, 1, 5, 6)).astype(np.float32)
    path = tmp_path / "a.tif"
    nio.write_image(a, path, spacing=(1.0, 2.0, 3.0), stats=nio.ImageFileStats(min=-1.0, max=1.0), dtype="u8")
    file = nio.ImageFile(path)
    # 1e8 / spacing is stored as a rational, then inverted in single precision.
    assert file.dtype == "u8" and np.allclose(file.spacing, (1.0, 2.0, 3.0), rtol=1e-6, atol=0)
    assert file.stats == nio.ImageFileStats(min=-1.0, max=1.0)
    assert file.read_all(None).ravel().tolist() == [min(max(int(v), 0), 255) for v in a.ravel().tolist()]
    nio.write_image(a, path, spacing=(0.0, 2.0, 3.0), backup=False)  # the depth spacing is not stored
    assert np.allclose(nio.ImageFile(path).spacing, (1.0, 2.0, 3.0), rtol=1e-6, atol=0)
    with pytest.raises(ValueError):
        nio.write_image(a, path, spacing=(1.0, 0.0, 3.0), backup=False)


def test_tiff_rows_are_stored_bottom_up(tiff, tmp_path, rng):
    a = noise(rng, (2, 5, 6), np.uint16)
    path = tmp_path / "a.tif"
    nio.write_image(a, path, rank=2)
    plain = tiff.imread(path)  # tifffile ignores the orientation: rows as stored, which is as given
    assert np.array_equal(plain.reshape(2, 5, 6), a)
    tiff.imwrite(tmp_path / "top.tif", a, photometric="minisblack")  # no orientation tag: top-left
    out = nio.read_image(tmp_path / "top.tif", None, ndim=3).data
    assert np.array_equal(out, a[:, ::-1])  # noa puts the origin at the bottom-left
    assert not np.array_equal(out, a)  # control: the flip is not a no-op on noise


@pytest.mark.parametrize("compression", ["lzw", "deflate"])
def test_tiff_compression_as_in_noa_test(tiff, tmp_path, compression):
    # TestIOTiffFile.cpp: i32 (3, 1, 64, 65), LZW, spacing (1, 2, 3), min -1 and max 1.
    a = np.arange(3 * 64 * 65, dtype=np.int32).reshape(3, 1, 64, 65)
    path = tmp_path / "file1.tif"
    try:
        nio.write_image(a, path, spacing=(1.0, 2.0, 3.0), dtype="i32", compression=compression,
                        stats=nio.ImageFileStats(min=-1.0, max=1.0))
    except Exception as error:  # noqa: BLE001 - tifffile needs imagecodecs for some codecs
        if "imagecodecs" in str(error).lower():
            pytest.skip(f"tifffile cannot write {compression} here: {error}")
        raise
    file = nio.ImageFile(path)
    assert file.shape == a.shape and file.dtype == "i32" and file.encoder_name() == "tiff"
    assert file.is_compressed() and file.compression == compression
    assert np.allclose(file.spacing, (1.0, 2.0, 3.0), rtol=1e-6, atol=0)
    assert (file.stats.min, file.stats.max) == (-1.0, 1.0)
    assert np.array_equal(file.read_all(np.int32), a)
