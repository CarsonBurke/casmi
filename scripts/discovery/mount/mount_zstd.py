"""One reproducible encoder for the three previously signed compressed stores."""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

DIGEST = "9501ab40e92a57491cadd2d02df46b596f24e74e6c0476b8500793f822fa0072"
TEMP = threading.local()


def local():
    return next(Path(sys.prefix).glob("lib/python*/site-packages/pillow.libs/libzstd-*.so.1.5.7"))


@lru_cache(maxsize=1)
def library():
    env = os.environ.get("CASMI_STABLE_ZSTD")
    path = Path(env) if env else local()
    if path.stat().st_size > 2 << 20 or hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("changed offline encoder")
    lib = ctypes.CDLL(str(path.resolve()))
    if lib.ZSTD_versionNumber() != 10507:
        raise ValueError("unsupported encoder")
    size, ptr = ctypes.c_size_t, ctypes.c_void_p
    lib.ZSTD_compressBound.argtypes = [size]
    lib.ZSTD_compressBound.restype = size
    lib.ZSTD_compress.argtypes = [ptr, size, ptr, size, ctypes.c_int]
    lib.ZSTD_compress.restype = size
    lib.ZSTD_isError.argtypes = [size]
    lib.ZSTD_isError.restype = ctypes.c_uint
    return lib


def compress(raw):
    source = np.frombuffer(raw, dtype=np.uint8)
    lib = library()
    bound = lib.ZSTD_compressBound(source.size)
    buf = getattr(TEMP, "block", None)
    if buf is None or len(buf) < bound:
        TEMP.block = buf = ctypes.create_string_buffer((bound + 65535) & ~65535)
    n = lib.ZSTD_compress(buf, len(buf), source.ctypes.data, source.size, 3)
    if lib.ZSTD_isError(n) or not 0 < n <= len(buf):
        raise ValueError("invalid compressed range")
    return ctypes.string_at(buf, n)
