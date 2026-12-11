# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Drive the C++ oracle (``oracle/noa_oracle``) from tests.

Arrays travel in MRC files. The reader and writer here cover only what the oracle needs
(float32 and complex64, little-endian, no extended header), so the tests need no MRC package.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess

import numpy as np
import pytest

_MODES = {np.dtype(np.float32): 2, np.dtype(np.complex64): 4}
_DTYPES = {mode: dtype for dtype, mode in _MODES.items()}
_DTYPES.update({0: np.dtype(np.int8), 1: np.dtype(np.int16), 6: np.dtype(np.uint16), 12: np.dtype(np.float16)})


def oracle_path() -> str | None:
    path = os.environ.get("NOA_ORACLE")
    return path if path and os.access(path, os.X_OK) else None


def oracle_device() -> str:
    return os.environ.get("NOA_ORACLE_DEVICE", "cpu")


requires_oracle = pytest.mark.skipif(oracle_path() is None, reason="NOA_ORACLE is not set to a built noa_oracle")


def as_bdhw(shape) -> tuple[int, int, int, int]:
    """Left-pad a shape with ones to four axes."""
    shape = tuple(int(s) for s in shape)
    if len(shape) > 4:
        raise ValueError("the oracle takes at most four axes")
    return (1,) * (4 - len(shape)) + shape


def write_mrc(path, array) -> None:
    """Write an array as a stack of 2-D images; the oracle is told the real shape in the spec."""
    array = np.ascontiguousarray(array)
    mode = _MODES[array.dtype]
    b, d, h, w = as_bdhw(array.shape)
    nz = b * d
    header = bytearray(1024)
    struct.pack_into("<3i", header, 0, w, h, nz)
    struct.pack_into("<i", header, 12, mode)
    struct.pack_into("<3i", header, 28, w, h, nz)  # mx, my, mz
    struct.pack_into("<3f", header, 40, float(w), float(h), float(nz))  # cell: 1 A per pixel
    struct.pack_into("<3f", header, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", header, 64, 1, 2, 3)  # map order x, y, z
    struct.pack_into("<i", header, 88, 0)  # space group 0: a stack of images
    header[208:212] = b"MAP "
    header[212:216] = bytes([68, 65, 0, 0])  # little-endian machine stamp
    with open(path, "wb") as f:
        f.write(header)
        f.write(array.tobytes())


def read_mrc(path, shape=None) -> np.ndarray:
    """Read the data of an MRC file.

    With ``shape``, the data is given that shape. Without, the 4-D BDHW shape is read from the
    header by noa's rules (``ImageFile.cpp``): one section is ``(1, 1, H, W)``; space group 0 is
    a stack of images ``(nz, 1, H, W)``; space group 1 is a volume ``(1, nz, H, W)``; space
    groups 401 to 630 are a stack of volumes with ``mz`` sections each.
    """
    root = os.environ.get("NOA_DATA_PATH")
    if root and not os.path.exists(path) and os.path.abspath(str(path)).startswith(os.path.abspath(root) + os.sep):
        pytest.skip(f"{os.path.basename(str(path))} is not in the noa-data assets that were provided")
    with open(path, "rb") as f:
        header = f.read(1024)
        nx, ny, nz, mode = struct.unpack_from("<4i", header, 0)
        (mz,) = struct.unpack_from("<i", header, 36)
        space_group, extended = struct.unpack_from("<2i", header, 88)
        f.seek(1024 + extended)
        data = np.frombuffer(f.read(), dtype=_DTYPES[mode])
    if data.size != nx * ny * nz:
        raise ValueError(f"{path}: {data.size} elements, header says {nx}x{ny}x{nz}")
    if shape is None:
        if nz == 1:
            shape = (1, 1, ny, nx)
        elif space_group == 0:
            shape = (nz, 1, ny, nx)
        elif space_group == 1:
            shape = (1, nz, ny, nx)
        elif 401 <= space_group <= 630:
            shape = (nz // mz, mz, ny, nx)
        else:
            raise ValueError(f"{path}: space group {space_group} is not recognised")
    return data.reshape(shape).copy()


def assets_path(module: str):
    """Folder of one module of the noa-data assets, or None when NOA_DATA_PATH is not set.

    The assets are generated outputs of the noa-data repository, which has no licence: they are
    read here and never copied into this repository.
    """
    import pathlib

    root = os.environ.get("NOA_DATA_PATH")
    folder = pathlib.Path(root) / "assets" / module if root else None
    return folder if folder is not None and folder.is_dir() else None


def load_asset_index(module: str) -> dict:
    """The module's tests.yaml, or the tests.json copy made for environments without PyYAML."""
    folder = assets_path(module)
    as_json = folder / "tests.json"
    if as_json.exists():
        return json.loads(as_json.read_text())
    import yaml

    return yaml.safe_load((folder / "tests.yaml").read_text())


def requires_assets(module: str):
    return pytest.mark.skipif(assets_path(module) is None, reason=f"NOA_DATA_PATH has no assets/{module}")


def run_oracle(tmp_path, op: str, inputs, output_shapes, **arguments):
    """Call one noa function. Returns the outputs as NumPy arrays (one per entry of
    ``output_shapes``) and the text the oracle printed."""
    spec = {"op": op, "device": oracle_device(), **arguments}
    if os.environ.get("NOA_ORACLE_ALLOCATOR"):
        spec.setdefault("allocator", os.environ["NOA_ORACLE_ALLOCATOR"])
    if os.environ.get("NOA_ORACLE_OUTPUT"):
        spec.setdefault("output", os.environ["NOA_ORACLE_OUTPUT"])
    spec["inputs"], spec["outputs"] = [], []
    for i, array in enumerate(inputs):
        path = tmp_path / f"in{i}.mrc"
        write_mrc(path, array)
        spec["inputs"].append(str(path))
        if array.dtype == np.complex64:
            spec.setdefault("dtype", "c32")
    for i in range(len(output_shapes)):
        spec["outputs"].append(str(tmp_path / f"out{i}.mrc"))
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    done = subprocess.run([oracle_path(), str(spec_path)], capture_output=True, text=True, timeout=600)
    if done.returncode != 0:
        raise RuntimeError(f"noa_oracle failed ({done.returncode}) on {op}: {done.stderr.strip()}")
    outputs = [read_mrc(path, shape) for path, shape in zip(spec["outputs"], output_shapes)]
    return outputs, done.stdout
