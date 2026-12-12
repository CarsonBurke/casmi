"""Gather only the needed fingerprint pages in feature-store order."""

from __future__ import annotations

import mmap

import numpy as np

from casmi import cache, chem
from casmi.inverse import fingerprint


def _announce(column, starts, stops):
    if not isinstance(column, np.memmap) or column._mmap is None or column.base is not column._mmap:
        return
    size = column.strides[0]
    offset = column.offset % mmap.ALLOCATIONGRANULARITY
    first = (starts * size + offset) // mmap.PAGESIZE * mmap.PAGESIZE
    last = stops * size + offset
    for a, b in zip(*cache.page_spans(first, last, gap=0), strict=True):
        column._mmap.madvise(mmap.MADV_WILLNEED, a, b - a)


def gather(source, rows, destination):
    """Each nonzero count contributes exactly one bit in MSB-first order."""
    idx, _, offsets = source.arrays()
    cache.random_access(offsets)
    cache.random_access(idx)
    order = rows.argsort()
    width = destination.shape[1] * 8
    if len(rows) != len(destination) or (len(rows) and (rows.min() < 0 or rows.max() + 1 >= len(offsets))):
        raise ValueError("invalid feature address")
    valid = np.zeros(len(rows), bool)
    for i in range(0, len(rows), 4096):
        take = order[i : i + 4096]
        address = rows[take].astype(np.int64)
        _announce(offsets, address, address + 2)
        lo, hi = offsets[address].astype(np.int64), offsets[address + 1].astype(np.int64)
        lengths = hi - lo
        if np.any((lo < 0) | (hi > len(idx)) | (lengths < 0) | (lengths > width)):
            raise ValueError("invalid CSR boundaries")
        _announce(idx, lo, hi)
        slot = np.repeat(np.arange(len(take)), lengths)
        pos = np.arange(len(slot)) + (hi - lengths.cumsum())[slot]
        features = idx[pos]
        if np.any(features >= width):
            raise ValueError("feature outside packed vocabulary")
        on = np.zeros((len(take), width), bool)
        on[slot, features] = True
        destination[take] = np.packbits(on, axis=1, bitorder="big")
        valid[take] = lengths > 0
        cache.release_random()
    return valid


def pack(names, workers):
    packed = np.empty((len(names), 1152), np.uint8)
    valid = np.ones(len(names), bool)
    for source, output in ((chem.morgan_cache(), packed[:, :256]), (fingerprint.fp_cache(), packed[:, 256:])):
        rows = source.rows(names, workers=workers)
        valid &= gather(source, rows, output)
    return packed, valid
