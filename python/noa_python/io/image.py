# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/io/IO.hpp, src/noa/io/ImageFile.hpp, src/noa/io/ImageFile.cpp
# and the value conversions of src/noa/io/Encoding.cpp.
"""Image files: MRC and TIFF, with noa's conventions.

The file formats themselves are read and written by ``mrcfile`` and ``tifffile`` (the ``io``
extra); this module adds what noa decides on top of them:

* a file always maps to a 4-D ``(B, D, H, W)`` shape: 2-D images are ``(B, 1, H, W)``, one
  volume is ``(1, D, H, W)`` and a stack of volumes is ``(B, D, H, W)``;
* the spacing is ``(D, H, W)`` in angstrom per pixel, 0 meaning "not set";
* the file data type ("encoding") is chosen from the array dtype, or the closest one the format
  has, and values are converted as noa converts them (truncation toward zero, optional clamp);
* what is written in the MRC header, field by field.

Encodings are named as in noa: ``i8 u8 i16 u16 i32 u32 i64 u64 f16 f32 f64 c16 c32 c64 u4 ci16``.
**A string is always a noa name**: ``"c32"`` is a complex number made of two float32
(``numpy.complex64``) and ``"i8"`` is ``numpy.int8``, not NumPy's type codes of the same
spelling. Pass a NumPy dtype object (``numpy.int64``) to avoid the ambiguity. ``c16``, ``u4`` and
``ci16`` have no NumPy dtype: their headers are read, their data is not.

This is the one module of the package that copies between devices: a CuPy array given to
:func:`write_image` is brought to the host, and :func:`read_image` returns a NumPy array unless
``xp=cupy`` asks for the transfer.
"""
from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from .. import backend

_INSTALL_HINT = "it is part of the 'io' extra: pip install \"noa-python[io]\""

#: noa encoding name -> NumPy dtype, for the encodings NumPy has.
_NUMPY_OF = {
    "i8": np.dtype(np.int8), "u8": np.dtype(np.uint8),
    "i16": np.dtype(np.int16), "u16": np.dtype(np.uint16),
    "i32": np.dtype(np.int32), "u32": np.dtype(np.uint32),
    "i64": np.dtype(np.int64), "u64": np.dtype(np.uint64),
    "f16": np.dtype(np.float16), "f32": np.dtype(np.float32), "f64": np.dtype(np.float64),
    "c32": np.dtype(np.complex64), "c64": np.dtype(np.complex128),
}
_NAME_OF = {dtype: name for name, dtype in _NUMPY_OF.items()}
_NO_NUMPY = ("c16", "u4", "ci16")
_ENCODINGS = tuple(_NUMPY_OF) + _NO_NUMPY

_MRC_EXTENSIONS = (".mrc", ".mrcs", ".st")
_TIFF_EXTENSIONS = (".tif", ".tiff")
_COMPRESSIONS = ("none", "lzw", "deflate")

_IMOD_STAMP = 1146047817
_MRC_MODE_OF = {"i8": 0, "u8": 0, "i16": 1, "f32": 2, "c32": 4, "u16": 6, "f16": 12}


# ----------------------------------------------------------------------------------------------
# Small types
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ImageFileStats:
    """Statistics of the whole file. ``None`` is "not set" (noa uses sentinel values).

    MRC files are written with the four of them or none, and may be read with only some of them set.
    TIFF stores the minimum and maximum only.
    """

    min: float | None = None
    max: float | None = None
    mean: float | None = None
    stddev: float | None = None

    def has_any(self) -> bool:
        return any(v is not None for v in (self.min, self.max, self.mean, self.stddev))

    def has_all(self) -> bool:
        return all(v is not None for v in (self.min, self.max, self.mean, self.stddev))


@dataclass(frozen=True)
class ImageFileHeader:
    """What noa keeps of an image file header."""

    shape: tuple[int, int, int, int]  #: (B, D, H, W) of the file
    spacing: tuple[float, float, float]  #: (D, H, W), angstrom per pixel; 0 is "not set"
    dtype: str  #: noa encoding name of the stored values
    compression: str  #: "none", "lzw", "deflate" or "unknown"
    stats: ImageFileStats


class ReadOutput(NamedTuple):
    data: object
    header: ImageFileHeader


# ----------------------------------------------------------------------------------------------
# Encodings and shapes
# ----------------------------------------------------------------------------------------------
def encoding_name(dtype) -> str:
    """The noa encoding name of a noa name (either case) or of a NumPy dtype."""
    if isinstance(dtype, str):
        if dtype in _ENCODINGS:
            return dtype
        if dtype.lower() in _ENCODINGS and dtype == dtype.upper():
            return dtype.lower()
        raise ValueError(f"invalid dtype {dtype!r}: strings are noa encoding names {_ENCODINGS}")
    try:
        return _NAME_OF[np.dtype(dtype).newbyteorder("=")]
    except (KeyError, TypeError):
        raise TypeError(f"{dtype!r} is not a numeric type noa can store") from None


def numpy_dtype(encoding) -> np.dtype:
    """The NumPy dtype of an encoding; ``c16``, ``u4`` and ``ci16`` have none."""
    name = encoding_name(encoding)
    if name not in _NUMPY_OF:
        raise NotImplementedError(f"the {name} encoding has no NumPy dtype and is not ported")
    return _NUMPY_OF[name]


def _closest_static_type(name: str) -> str:
    return {"u4": "u8", "ci16": "c32"}.get(name, name)


def _mrc_closest_supported(name: str) -> str:
    if name in ("i8", "u8", "i16", "u16", "f16", "u4", "ci16"):
        return name
    if name in ("i32", "u32", "i64", "u64", "f32", "f64"):
        return "f32"
    return "c32"  # c16, c32, c64


def is_supported_extension(extension: str) -> bool:
    """Whether a new file with this extension (with its dot, case-sensitive) can be written."""
    return extension in _MRC_EXTENSIONS or extension in _TIFF_EXTENSIONS


def closest_supported_dtype(extension: str, dtype) -> str:
    """The encoding a new file with this extension would get for values of ``dtype``.

    MRC keeps i8, u8, i16, u16, f16 (and u4, ci16), stores every other real type as f32 and
    every complex type as c32. TIFF keeps everything. An unknown extension leaves it unchanged.
    """
    name = encoding_name(dtype)
    return _mrc_closest_supported(name) if extension in _MRC_EXTENSIONS else name


def _as_nd(shape, ndim: int) -> tuple:
    """noa's ``Shape::as_nd``: pad with ones on the left, or fold the outer axes together."""
    shape = tuple(int(s) for s in shape)
    if ndim >= len(shape):
        return (1,) * (ndim - len(shape)) + shape
    extra = len(shape) - ndim
    return (int(np.prod(shape[: extra + 1], dtype=np.int64)),) + shape[extra + 1:]


def ranked(shape, rank: int) -> tuple:
    """noa's ``Shape::ranked``: fold every axis that is not one of the last ``rank`` into the first.

    ``ranked((1, 11, 128, 128), 2) == (11, 1, 128, 128)``. The number of axes does not change.
    """
    shape = tuple(int(s) for s in shape)
    if rank not in (1, 2, 3):
        raise ValueError(f"invalid rank: should be 1, 2 or 3, got {rank}")
    n = len(shape)
    if n <= rank:
        return shape
    b = n - rank
    return (int(np.prod(shape[:b], dtype=np.int64)),) + (1,) * (b - 1) + shape[b:]


# ----------------------------------------------------------------------------------------------
# Value conversion (Encoding.cpp: static_cast, or clamp_cast with clamp=True)
# ----------------------------------------------------------------------------------------------
def _convert(a: np.ndarray, dst, clamp: bool) -> np.ndarray:
    src, dst = a.dtype, np.dtype(dst)
    if src == dst:
        return a
    if (src.kind == "c") != (dst.kind == "c"):
        raise ValueError(f"{encoding_name(src)} values cannot be converted to {encoding_name(dst)}: "
                         "noa converts real to real and complex to complex only")
    if src.kind == "c":
        part = np.dtype(f"f{dst.itemsize // 2}")
        out = np.empty(a.shape, dst)
        out.real = _convert(a.real, part, clamp)
        out.imag = _convert(a.imag, part, clamp)
        return out
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if not clamp:
            return a.astype(dst)  # out-of-range values are undefined, as in noa
        if dst.kind == "f":
            if src.kind == "f":
                if dst.itemsize >= src.itemsize:
                    return a.astype(dst)
                top = src.type(np.finfo(dst).max)
                return np.clip(a, -top, top).astype(dst)
            info = np.iinfo(src)
            top = int(np.finfo(dst).max) if dst == np.float16 else None
            if top is None or (info.min >= -top and info.max <= top):
                return a.astype(dst)
            return np.clip(a, src.type(max(info.min, -top)), src.type(min(info.max, top))).astype(dst)
        info = np.iinfo(dst)
        if src.kind == "f":
            # NaN -> 0; at or beyond a limit -> that limit; otherwise the fraction is dropped.
            low = a <= np.array(info.min, dtype=np.float64).astype(src)
            high = a >= np.array(info.max, dtype=np.float64).astype(src)
            out = np.where(low | high | np.isnan(a), src.type(0), a).astype(dst)
            out[low] = info.min
            out[high] = info.max
            return out
        own = np.iinfo(src)
        lo, hi = max(own.min, info.min), min(own.max, info.max)
        if (lo, hi) == (own.min, own.max):
            return a.astype(dst)
        return np.clip(a, src.type(lo), src.type(hi)).astype(dst)


# ----------------------------------------------------------------------------------------------
# Optional dependencies
# ----------------------------------------------------------------------------------------------
def _mrcfile_class():
    try:
        from mrcfile.mrcfile import MrcFile
    except ImportError as error:
        raise ImportError(f"MRC files need the 'mrcfile' package; {_INSTALL_HINT}") from error
    return MrcFile


def _tifffile_module():
    try:
        import tifffile
    except ImportError as error:
        raise ImportError(f"TIFF files need the 'tifffile' package; {_INSTALL_HINT}") from error
    return tifffile


def _sniff(path: str) -> str:
    """Which encoder recognises the file content: MRC is asked first, then TIFF, as in noa."""
    with open(path, "rb") as f:
        head = f.read(216)
        size = f.seek(0, os.SEEK_END)
    if size > 1024:
        stamp = head[212:216]
        if stamp[:2] in (b"DA", b"DD", b"\x11\x11") and stamp[2:] == b"\x00\x00":
            return "mrc"
    if len(head) >= 4 and head[:2] in (b"II", b"MM") and head[2:4] in (b"\x2a\x00", b"\x00\x2a"):
        return "tiff"
    raise ValueError(f"{path} is not supported by any encoder (neither an MRC nor a TIFF file)")


# ----------------------------------------------------------------------------------------------
# MRC (ImageFileEncoderMrc)
# ----------------------------------------------------------------------------------------------
def _mrc_read_header(path: str) -> ImageFileHeader:
    MrcFile = _mrcfile_class()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with MrcFile(path, mode="r", header_only=True) as mrc:
            h = mrc.header
            raw = h.tobytes()
            stamp = tuple(int(v) for v in h.machst)
            n = (int(h.nx), int(h.ny), int(h.nz))
            m = (int(h.mx), int(h.my), int(h.mz))
            cell = (np.float32(h.cella.x), np.float32(h.cella.y), np.float32(h.cella.z))
            order = (int(h.mapc), int(h.mapr), int(h.maps))
            stats = (float(h.dmin), float(h.dmax), float(h.dmean), float(h.rms))
            mode, group, extended = int(h.mode), int(h.ispg), int(h.nsymbt)

    if stamp in ((68, 65, 0, 0), (68, 68, 0, 0)):
        byte_order = "<"
    elif stamp == (17, 17, 0, 0):
        byte_order = ">"
    else:
        raise ValueError(f"{path}: the endianness was not recognised, machine stamp {stamp}")
    # mrcfile has no name for IMOD's two fields at bytes 152 and 156.
    imod_stamp, imod_flags = (int(v) for v in np.frombuffer(raw, dtype=byte_order + "i4", count=2, offset=152))

    if min(n) <= 0:
        raise ValueError(f"{path}: nx, ny, nz should be greater than zero, got {n}")
    if n[2] == 1:
        if m != n:
            raise ValueError(f"{path}: one section, so mx, my, mz {m} should equal nx, ny, nz {n}")
        shape = (1, 1, n[1], n[0])
    elif group == 0:  # stack of images; mz is not checked, as in noa
        if m[:2] != n[:2]:
            raise ValueError(f"{path}: stack of images, so mx, my {m[:2]} should equal nx, ny {n[:2]}")
        shape = (n[2], 1, n[1], n[0])
    elif group == 1:
        if m != n:
            raise ValueError(f"{path}: volume, so mx, my, mz {m} should equal nx, ny, nz {n}")
        shape = (1, n[2], n[1], n[0])
    elif 401 <= group <= 630:
        if m[2] <= 0 or n[2] % m[2] != 0:
            raise ValueError(f"{path}: stack of volumes, but nz={n[2]} is not a multiple of mz={m[2]}")
        if m[:2] != n[:2]:
            raise ValueError(f"{path}: stack of volumes, so mx, my {m[:2]} should equal nx, ny {n[:2]}")
        shape = (n[2] // m[2], m[2], n[1], n[0])
    else:
        raise ValueError(f"{path}: space group {group} with nz={n[2]} is not recognised")

    with np.errstate(all="ignore"):  # single precision, as in noa
        spacing = tuple(float(cell[i] / np.float32(m[i])) for i in (2, 1, 0))
    if not all(s >= 0 for s in spacing):
        raise ValueError(f"{path}: the pixel size should not be negative, got {spacing}")
    if extended < 0:
        raise ValueError(f"{path}: the extended header size should be positive, got {extended}")

    if mode == 0:
        # IMOD: with the stamp, bit 1 of the flags says the bytes are signed. Without it, MRC2014: signed.
        dtype = "u8" if (imod_stamp == _IMOD_STAMP and not imod_flags & 1) else "i8"
    elif mode in (1, 2, 3, 4, 6, 12):
        dtype = {1: "i16", 2: "f32", 3: "ci16", 4: "c32", 6: "u16", 12: "f16"}[mode]
    elif mode == 101:
        if shape[3] % 2:
            raise ValueError(f"{path}: mode 101 (u4) needs an even width, got shape {shape}")
        dtype = "u4"
    else:
        raise ValueError(f"{path}: MRC mode {mode} is not supported")

    if order != (1, 2, 3):
        raise ValueError(f"{path}: map order {order} is not supported, only (1, 2, 3) is")

    return ImageFileHeader(shape, spacing, dtype, "none", _mrc_stats(*stats))


def _mrc_stats(dmin: float, dmax: float, dmean: float, rms: float) -> ImageFileStats:
    """The statistics that are set. MRC2014: max < min, mean < min(min, max) and rms < 0 mean "not set"."""
    if (dmin, dmax, dmean) == (0.0, -1.0, 2.0):  # files written by earlier versions of noa and of this package
        return ImageFileStats()
    has_range = dmax >= dmin
    return ImageFileStats(
        min=dmin if has_range else None,
        max=dmax if has_range else None,
        mean=dmean if dmean >= min(dmin, dmax) else None,
        stddev=rms if rms >= 0 else None,
    )


def _mrc_read_data(path: str, header: ImageFileHeader) -> np.ndarray:
    numpy_dtype(header.dtype)  # refuses u4 and ci16
    MrcFile = _mrcfile_class()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with MrcFile(path, mode="r") as mrc:
            data = np.asarray(mrc.data).reshape(-1)
    if data.size != int(np.prod(header.shape, dtype=np.int64)):
        raise ValueError(f"{path}: {data.size} values in the file, the header says {header.shape}")
    if header.dtype == "u8":
        data = data.view(np.uint8)  # mrcfile reads mode 0 as int8
    return data.astype(data.dtype.newbyteorder("="), copy=False).reshape(header.shape)


def _mrc_write(path: str, data: np.ndarray, encoding: str, spacing, stats: ImageFileStats) -> None:
    """``ImageFileEncoderMrc::write_header`` followed by the data. ``data`` is (B, D, H, W)."""
    MrcFile = _mrcfile_class()
    b, d, h, w = data.shape
    if b == 1:  # an image or a volume
        n = m = (w, h, d)
        group = 1 if d > 1 else 0
    elif d == 1:  # a stack of images
        n, m, group = (w, h, b), (w, h, 1), 0
    else:  # a stack of volumes: nz is the total number of sections, mz the sections per volume
        n, m, group = (w, h, b * d), (w, h, d), 401
    spacing32 = [np.float32(s) for s in spacing]  # (D, H, W)
    cell = tuple(float(np.float32(m[i]) * spacing32[2 - i]) for i in range(3))
    if stats.has_all():
        dmin, dmax, dmean, rms = (float(np.float32(v)) for v in (stats.min, stats.max, stats.mean, stats.stddev))
    else:
        dmin, dmax, dmean, rms = 0.0, -1.0, -2.0, -1.0  # MRC2014: not set

    sections = data.reshape(b * d, h, w)
    if encoding == "u8":
        sections = sections.view(np.int8)  # mode 0 holds the bytes; mrcfile would widen uint8 to mode 6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with MrcFile(path, mode="w+", overwrite=True) as mrc:
            mrc.set_data(sections)
            # Replace the header mrcfile derived from the data by the one noa writes.
            hd = mrc.header
            raw = np.asarray(hd).reshape(1).view(np.uint8)
            raw[:] = 0
            hd.nx, hd.ny, hd.nz = n
            hd.mode = _MRC_MODE_OF[encoding]
            hd.mx, hd.my, hd.mz = m
            hd.cella = cell
            hd.cellb = (90.0, 90.0, 90.0)
            hd.mapc, hd.mapr, hd.maps = 1, 2, 3
            hd.dmin, hd.dmax, hd.dmean, hd.rms = dmin, dmax, dmean, rms
            hd.ispg = group
            hd.exttyp = b"SERI"
            hd.map = b"MAP "
            hd.machst = [68, 68, 0, 0] if sys.byteorder == "little" else [17, 17, 0, 0]
            if encoding in ("u8", "i8"):
                # As noa: the IMOD stamp, and bit 1 of the IMOD flags set when the bytes are signed.
                raw[152:160] = np.array([_IMOD_STAMP, int(encoding == "i8")], dtype="=i4").view(np.uint8)


# ----------------------------------------------------------------------------------------------
# TIFF (ImageFileEncoderTiff)
# ----------------------------------------------------------------------------------------------
def _tiff_encoding(sample_format: int, bits: int) -> str | None:
    table = {
        2: {8: "i8", 16: "i16", 32: "i32", 64: "i64"},
        1: {8: "u8", 16: "u16", 32: "u32", 64: "u64", 4: "u4"},
        3: {16: "f16", 32: "f32", 64: "f64"},
        5: {32: "ci16"},
        6: {32: "c16", 64: "c32", 128: "c64"},
    }
    return table.get(sample_format, {}).get(bits)


def _tag(page, code: int):
    tag = page.tags.get(code)
    return None if tag is None else tag.value


def _rational(value) -> float:
    if isinstance(value, (tuple, list)):
        return float(value[0]) / float(value[1]) if value[1] else float("inf")
    return float(value)


def _to_rational(value: float) -> tuple[int, int]:
    """The closest fraction of two unsigned 32-bit integers, as a TIFF RATIONAL holds.

    Given as integers so that the writer stores it as it is: some versions of tifffile turn a
    float into a fraction with a small denominator, which moved a spacing of 3 to 3.0035.
    """
    limit = 2**32 - 1
    if not 0 < value <= limit:
        raise ValueError(f"a resolution of {value} per cm cannot be stored in a TIFF file")
    fraction = Fraction(value).limit_denominator(max(1, min(limit, int(limit / value))))
    if fraction.numerator == 0:
        raise ValueError(f"a resolution of {value} per cm cannot be stored in a TIFF file")
    return fraction.numerator, fraction.denominator


def _tiff_page_info(page, index: int):
    if page.is_tiled:
        raise ValueError("only images divided in strips are supported, not tiles")
    if int(page.planarconfig) != 1:
        raise ValueError("separate planes are not supported")
    if int(page.photometric) > 2:
        raise ValueError("only bi-level or grayscale images are supported")
    if int(page.samplesperpixel) != 1:
        raise ValueError(f"samples per pixel should be 1, got {page.samplesperpixel}")
    encoding = _tiff_encoding(int(page.sampleformat), int(page.bitspersample))
    if encoding is None:
        raise ValueError(f"the data type of directory {index} was not recognised")
    height, width = int(page.imagelength), int(page.imagewidth)
    if encoding == "u4":
        width *= 2

    spacing = (np.float32(0), np.float32(0))  # (H, W)
    x_resolution = _tag(page, 282)
    unit = _tag(page, 296)
    unit = 2 if unit is None else int(unit)  # the TIFF default is the inch
    if unit > 1 and x_resolution is not None:
        y_resolution = _tag(page, 283)
        x = np.float32(_rational(x_resolution))
        y = x if y_resolution is None else np.float32(_rational(y_resolution))
        scale = np.float32(2.54e8 if unit == 2 else 1.00e8)  # to angstrom per pixel
        with np.errstate(all="ignore"):
            spacing = (scale / y, scale / x)

    smin, smax = _tag(page, 340), _tag(page, 341)
    low = smin if smin is not None else _tag(page, 280)
    high = smax if smax is not None else _tag(page, 281)
    return (height, width), spacing, encoding, int(page.compression), low, high


def _tiff_read_header(path: str) -> ImageFileHeader:
    tifffile = _tifffile_module()
    first = None
    low = high = None
    count = 0
    with tifffile.TiffFile(path) as tif:
        for index, page in enumerate(tif.pages):
            hw, spacing, encoding, compression, page_low, page_high = _tiff_page_info(page, index)
            if page_low is not None:
                low = float(page_low) if low is None else min(low, float(page_low))
            if page_high is not None:
                high = float(page_high) if high is None else max(high, float(page_high))
            if first is None:
                first = (hw, spacing, encoding, compression)
            elif not (hw == first[0] and encoding == first[2] and compression == first[3]
                      and np.allclose(spacing, first[1])):
                raise ValueError(f"{path}: directories with different data type, shape, pixel size or "
                                 "compression are not supported")
            count += 1
    if first is None:
        raise ValueError(f"{path}: no directory in the file")
    (height, width), spacing, encoding, compression = first
    spacing = (float(spacing[0]), float(spacing[1]))
    depth = 0.0 if spacing == (0.0, 0.0) else 1.0
    name = {1: "none", 5: "lzw", 32946: "deflate"}.get(compression, "unknown")
    return ImageFileHeader((count, 1, height, width), (depth,) + spacing, encoding, name, ImageFileStats(min=low, max=high))


def _tiff_read_data(path: str, header: ImageFileHeader) -> np.ndarray:
    dtype = numpy_dtype(header.dtype)  # refuses u4, ci16 and c16
    tifffile = _tifffile_module()
    out = np.empty(header.shape, dtype)
    with tifffile.TiffFile(path) as tif:
        for index, page in enumerate(tif.pages):
            image = np.asarray(page.asarray()).reshape(header.shape[2:])
            orientation = _tag(page, 274)
            orientation = 1 if orientation is None else int(orientation)
            if orientation == 1:  # top-left, the TIFF default: noa keeps the origin at the bottom-left
                image = image[::-1]
            elif orientation != 4:
                raise ValueError(f"{path}: the orientation of slice {index} is not supported; "
                                 "the origin should be at the bottom left or at the top left")
            out[index, 0] = image
    return out


def _tiff_write(path: str, data: np.ndarray, spacing, compression: str, stats: ImageFileStats) -> None:
    tifffile = _tifffile_module()
    extratags = [(274, "H", 1, 4, True)]  # orientation: bottom-left, rows are stored as given
    if stats.min is not None and stats.max is not None and stats.min < stats.max:
        extratags += [(340, "d", 1, float(stats.min), True), (341, "d", 1, float(stats.max), True)]
    options = dict(photometric="minisblack", metadata=None, contiguous=False, extratags=extratags,
                   compression={"none": None, "lzw": "lzw", "deflate": 32946}[compression])
    height_spacing, width_spacing = float(np.float32(spacing[1])), float(np.float32(spacing[2]))
    if not np.allclose((height_spacing, width_spacing), 0):
        if height_spacing <= 0 or width_spacing <= 0:
            raise ValueError("the H and W spacing of a TIFF file should both be set, or neither")
        options.update(resolution=(_to_rational(1.0e8 / width_spacing), _to_rational(1.0e8 / height_spacing)),
                       resolutionunit=3)  # per cm
    with tifffile.TiffWriter(path) as tif:
        for image in data[:, 0]:
            tif.write(np.ascontiguousarray(image), **options)


# ----------------------------------------------------------------------------------------------
# Public interface
# ----------------------------------------------------------------------------------------------
class ImageFile:
    """The header of an existing image file, and its data on request (noa's read-only ``ImageFile``).

    The file is recognised by its content, not its name. Nothing stays open between calls.
    New files are written by :func:`write_image`; slice-wise reading and writing are not ported.
    """

    def __init__(self, path):
        self._path = os.fspath(path)
        self._encoder = _sniff(self._path)
        self._header = (_mrc_read_header if self._encoder == "mrc" else _tiff_read_header)(self._path)

    path = property(lambda self: self._path)
    header = property(lambda self: self._header)
    shape = property(lambda self: self._header.shape, doc="(B, D, H, W)")
    spacing = property(lambda self: self._header.spacing, doc="(D, H, W), angstrom per pixel")
    dtype = property(lambda self: self._header.dtype, doc="noa encoding name of the stored values")
    compression = property(lambda self: self._header.compression)
    stats = property(lambda self: self._header.stats)

    def is_compressed(self) -> bool:
        return self._header.compression != "none"

    def encoder_name(self) -> str:
        return self._encoder

    def read_all(self, dtype=np.float32, *, clamp: bool = False) -> np.ndarray:
        """The whole file as a new (B, D, H, W) NumPy array of ``dtype``.

        ``dtype=None`` keeps the stored type. ``clamp`` limits the values to the range of
        ``dtype``; without it, values out of range are undefined (noa's default here is False,
        and True in :func:`read_image`).
        """
        target = numpy_dtype(_closest_static_type(self.dtype) if dtype is None else dtype)
        data = (_mrc_read_data if self._encoder == "mrc" else _tiff_read_data)(self._path, self._header)
        data = _convert(data, target, clamp)
        if not (data.flags.writeable and data.flags.c_contiguous):
            data = np.array(data, order="C")
        return data


def read_image(path, dtype=np.float32, *, ndim: int = 4, rank: int = 0, clamp: bool = True, xp=None) -> ReadOutput:
    """Read a whole image file. Returns ``(data, header)``.

    ``data`` is a new C-contiguous NumPy array of ``dtype`` (float32 by default; ``None`` keeps
    the stored type). The file maps to (B, D, H, W); ``ndim`` (noa's ``N``, 1 to 4) folds the
    outer axes together, e.g. ``ndim=3`` gives (B*D, H, W). With ``rank`` 1, 2 or 3, the result is
    then reshaped with :func:`ranked`, which is how a volume stored as a stack of images is
    corrected: ``rank=2`` gives (B*D, 1, H, W). ``header.shape`` stays the shape in the file.

    Values are converted as by a C++ cast (the fraction is dropped), limited to the range of
    ``dtype`` when ``clamp`` is true. Real files cannot be read as complex, or the reverse.

    The array is on the host. ``xp=cupy`` copies it to the current device; that is the only
    transfer this function makes (equivalently, ``cupy.asarray(read_image(path).data)``).
    """
    if not 1 <= int(ndim) <= 4:
        raise ValueError(f"ndim should be 1 to 4, got {ndim}")
    file = ImageFile(path)
    data = file.read_all(dtype, clamp=clamp)
    shape = _as_nd(data.shape, int(ndim))
    if rank != 0:
        shape = ranked(shape, rank)
    data = data.reshape(shape)
    if xp is not None:
        data = xp.asarray(data)
    return ReadOutput(data, file.header)


def write_image(array, path, *, rank: int = 0, spacing=(0.0, 0.0, 0.0), dtype=None, compression: str = "none",
                stats: ImageFileStats | None = None, clamp: bool = True, backup: bool = True) -> None:
    """Save an array of at most four axes into a new MRC (``.mrc .mrcs .st``) or TIFF (``.tif .tiff``) file.

    The array is padded with ones on the left to (B, D, H, W); with ``rank`` 1, 2 or 3 that shape
    is then passed through :func:`ranked`. So a 3-D array is written as one volume, and with
    ``rank=2`` as a stack of images. TIFF files hold images only (D == 1).

    ``spacing`` is (D, H, W) in angstrom per pixel. ``dtype`` is the encoding wanted in the file
    (default: from the array dtype); the format may replace it by the closest it has, see
    :func:`closest_supported_dtype`. Values are converted as by a C++ cast, limited to the range
    of the encoding when ``clamp`` is true. ``stats`` are stored as given, never computed: MRC
    needs the four of them, TIFF the minimum and maximum. ``compression`` ("none", "lzw",
    "deflate") applies to TIFF and is ignored for MRC.

    As in noa, an existing file is first moved to ``path + "~"`` (``backup=False`` overwrites
    it), and missing parent folders are created.

    A CuPy array is copied to the host here.

    uint8 and int8 data both go to MRC mode 0, told apart as IMOD does: the IMOD stamp is written and
    bit 1 of the IMOD flags is set for signed bytes. A mode 0 file without the stamp is read as int8.
    """
    path = os.fspath(path)
    extension = os.path.splitext(path)[1]
    if not is_supported_extension(extension):
        raise ValueError(f'extension "{extension}" is not supported by any encoder')
    is_mrc = extension in _MRC_EXTENSIONS

    if backend.is_cupy(array):
        array = array.get()
    if not isinstance(array, np.ndarray):
        raise TypeError("expected a NumPy or CuPy array")
    if array.ndim > 4:
        raise ValueError(f"the array should have at most four axes, got shape {array.shape}")
    value_type = encoding_name(array.dtype)  # refuses bool, object, ...
    array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("="), copy=False))

    encoding = closest_supported_dtype(extension, value_type) if dtype is None else encoding_name(dtype)
    if is_mrc:
        encoding = _mrc_closest_supported(encoding)
    if compression not in _COMPRESSIONS:
        raise ValueError(f"compression should be one of {_COMPRESSIONS}, got {compression!r}")
    stats = ImageFileStats() if stats is None else stats

    shape = _as_nd(array.shape, 4)
    if rank != 0:
        shape = ranked(shape, rank)
    spacing = tuple(float(s) for s in spacing)
    if len(spacing) != 3 or not all(s >= 0 for s in spacing):
        raise ValueError(f"the spacing should be three positive (D, H, W) values, got {spacing}")
    if min(shape) <= 0:
        raise ValueError(f"the data shape should be non-zero positive, got {shape}")
    if not is_mrc and shape[1] != 1:
        raise ValueError(f"TIFF files do not support 3d volumes, but got BDHW shape {shape}")

    data = _convert(array.reshape(shape), numpy_dtype(encoding), clamp)  # refuses u4, ci16, c16
    if os.path.isfile(path):
        if backup:
            os.replace(path, path + "~")
    elif os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)

    if is_mrc:
        _mrc_write(path, data, encoding, spacing, stats)
    else:
        _tiff_write(path, data, spacing, compression, stats)
