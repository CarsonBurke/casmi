"""Portable lossless physical range codec for the four MSB-first presence channels."""

from __future__ import annotations

import sys

import numpy as np
import pyarrow as pa
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

WIDTH = 1152
TILE = 8192
FORMAT = "casmi.compact.presence-gaps-le.v1"


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


@intrinsic
def _trailing_zeroes(typingctx, x):
    if x != types.uint64:
        return None

    def lower(context, builder, sig, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.int64(x), lower


@njit(cache=True, nogil=True)
def _encode(values):
    # An extended gap consumes two bytes but covers at least 128 bit positions.
    # One byte per bit plus the row marker is a strict bound for any bit pattern.
    out = np.empty(values.size * 64 + len(values), np.uint8)
    cursor = 0
    for i in range(len(values)):
        prev = -1
        for j in range(values.shape[1]):
            val = values[i, j]
            while val:
                pos = j * 64 + _trailing_zeroes(val)
                delta = pos - prev
                if delta < 128:
                    out[cursor] = delta
                else:
                    out[cursor] = 128 | (delta & 127)
                    cursor += 1
                    out[cursor] = delta >> 7
                prev = pos
                cursor += 1
                val = val & (val - np.uint64(1))
        out[cursor] = 0
        cursor += 1
    return out[:cursor]


@njit(cache=True, nogil=True)
def _restore(raw, out):
    j = 0
    for i in range(len(out)):
        position = -1
        while j < len(raw) and raw[j]:
            delta = np.int64(raw[j])
            j += 1
            if delta & 128:
                if j >= len(raw) or raw[j] == 0 or raw[j] >= 128:
                    return False
                delta = (delta & 127) | (np.int64(raw[j]) << 7)
                j += 1
            position += delta
            if position >= WIDTH * 8:
                return False
            out[i, position // 8] |= 1 << (position & 7)
        if j >= len(raw):
            return False
        j += 1
    return j == len(raw)


def encode(x):
    require(
        x.dtype == np.uint8
        and x.ndim == 2
        and 0 < len(x) <= TILE
        and x.shape[1] == WIDTH
        and x.flags.c_contiguous
        and sys.byteorder == "little",
        "invalid bit block",
    )
    raw = _encode(x.view(np.uint64))
    return pa.Codec("zstd", compression_level=3).compress(raw), len(raw)


def decode(payload, unpacked, rows):
    require(0 < rows <= TILE and rows <= unpacked <= rows * (8 * WIDTH + 1), "invalid block size")
    raw = np.frombuffer(pa.Codec("zstd").decompress(payload, unpacked), dtype=np.uint8)
    out = np.zeros((rows, WIDTH), dtype=np.uint8)
    require(len(raw) == unpacked and _restore(raw, out), "invalid presence gaps")
    return out
