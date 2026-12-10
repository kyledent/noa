# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
# Ported from noa (T. Frosio), src/noa/IO.hpp.
"""Image file input and output: MRC through ``mrcfile``, TIFF through ``tifffile``.

Both packages are optional (the ``io`` extra) and are imported only when a file of that format
is opened.
"""
from .image import (  # noqa: F401
    ImageFile,
    ImageFileHeader,
    ImageFileStats,
    ReadOutput,
    closest_supported_dtype,
    encoding_name,
    is_supported_extension,
    numpy_dtype,
    ranked,
    read_image,
    write_image,
)
