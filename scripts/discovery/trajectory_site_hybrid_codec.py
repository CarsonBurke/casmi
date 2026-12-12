"""Exact physical inventory and observed-event encodings for mixed training."""

from __future__ import annotations

import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
from numba import njit

from casmi.compile_cache import grant
from scripts.discovery import trajectory_site_transfer_build as source
from scripts.discovery.refit_model_data import require


@njit(cache=True, nogil=True)
def _inventory(rows, ranks, dictionary, count):
    codes = np.empty(len(rows), np.int64)
    mask = (1 << 40) - 1
    for i in range(len(rows)):
        a = rows[i, 0] & ~mask
        b, c = rows[i, 1], rows[i, 2]
        mixed = (a >> 40) ^ (b * 293033069) ^ (c * 673720367)
        spot = ((mixed ^ (mixed >> 25)) * 2654435761 >> 19) & (len(ranks) - 1)
        while True:
            pos = ranks[spot]
            if pos < 0:
                if count >= len(dictionary):
                    raise ValueError("inventory alphabet overflow")
                ranks[spot] = pos = count
                dictionary[pos, 0] = a
                dictionary[pos, 1] = b
                dictionary[pos, 2] = c
                count += 1
                break
            if dictionary[pos, 0] == a and dictionary[pos, 1] == b and dictionary[pos, 2] == c:
                break
            spot = (spot + 1) & (len(ranks) - 1)
        codes[i] = (rows[i, 0] & mask) | (pos << 40)
    return codes, count


@njit(cache=True, nogil=True)
def _check_inventory(rows, codes, dictionary):
    for i in range(len(codes)):
        rank = codes[i] >> 40
        a = dictionary[rank, 0] | (codes[i] & ((1 << 40) - 1))
        if a != rows[i, 0] or dictionary[rank, 1] != rows[i, 1] or dictionary[rank, 2] != rows[i, 2]:
            raise ValueError("changed boundary bytes")


@njit(cache=True, nogil=True)
def _events(raw, offsets):
    # All dictionary addresses below start belong to prior owners. Never
    # compare repeated spectra, even when the actual ticks are identical.
    ranks = np.full(1 << 17, -1, np.int32)
    dictionary = np.empty(len(raw), np.int64)
    codes = np.empty(len(raw), np.uint32)
    ptr = np.zeros(len(offsets), np.int32)
    size = 0
    for row in range(len(offsets) - 1):
        start = size
        for j in range(offsets[row], offsets[row + 1]):
            tag = raw[j] & ~0xFFFF0000
            mixed = (tag & 65535) ^ (tag >> 32)
            spot = ((mixed * 2654435761) >> 14) & (len(ranks) - 1)
            while ranks[spot] >= start and dictionary[ranks[spot]] != tag:
                spot = (spot + 1) & (len(ranks) - 1)
            if ranks[spot] < start:
                if size - start >= 65536:
                    raise ValueError("observed event alphabet overflow")
                ranks[spot] = size
                dictionary[size] = tag
                size += 1
            codes[j] = (ranks[spot] - start) | (raw[j] & 0xFFFF0000)
        ptr[row + 1] = size
    return codes, ptr, dictionary[:size].copy()


@njit(cache=True, nogil=True)
def _check_events(raw, offsets, codes, ptr, dictionary):
    for row in range(len(ptr) - 1):
        for j in range(offsets[row], offsets[row + 1]):
            token = np.int64(codes[j])
            slot = ptr[row] + (token & 65535)
            if slot >= ptr[row + 1] or (dictionary[slot] | (token & 0xFFFF0000)) != raw[j]:
                raise ValueError("changed incidence bytes")


class Output:
    def __init__(self, stream, dtype):
        self.dtype = np.dtype(dtype)
        self.hasher = hashlib.sha256()
        self.stream = stream
        self.count = 0

    def append(self, array):
        require(
            array.dtype == self.dtype and array.ndim == 1 and array.flags.c_contiguous,
            "wrong physical output",
        )
        self.stream.write(array)
        self.hasher.update(array)
        self.count += len(array)

    def receipt(self):
        return dict(dtype=self.dtype.str, shape=[self.count], sha=self.hasher.hexdigest())


class Inventory:
    def __init__(self, capacity=1 << 23):
        self.ranks = np.full(capacity * 2, -1, np.int32)
        self.dictionary = np.empty((capacity, 3), np.int64)
        self.count = 0

    def append(self, stage, name, rows, files):
        data = rows.view(np.int64).reshape(-1, 3)
        with (stage / name).open("xb") as stream:
            out = Output(stream, np.int64)
            for i in range(0, len(data), 1 << 20):
                part = data[i : i + (1 << 20)]
                token, self.count = _inventory(part, self.ranks, self.dictionary, self.count)
                _check_inventory(part, token, self.dictionary)
                out.append(token)
            files[name] = out.receipt()


def _block(raw, offsets):
    local = offsets - offsets[0]
    frames = raw[offsets[0] : offsets[-1]]
    encoded = _events(frames, local)
    _check_events(frames, local, *encoded)
    return encoded


def _groups(raw, offsets):
    workers = min(grant(), 4)
    jobs = deque()
    # Bound outstanding data by bytes, including extreme owner lengths.
    with ThreadPoolExecutor(workers) as pool:
        i = 0
        while i < len(offsets) - 1:
            last = max(i + 1, int(offsets.searchsorted(int(offsets[i]) + (1 << 23), side="right")) - 1)
            jobs.append(pool.submit(_block, raw, offsets[i : last + 1]))
            i = last
            if len(jobs) >= workers + 1:
                yield jobs.popleft().result()
        while jobs:
            yield jobs.popleft().result()


def incidence(stage, role, hits, off, files):
    group = off[::128]
    require(
        (len(off) - 1) % 128 == 0 and group[0] == 0 and group[-1] == len(hits) and np.all(np.diff(off) >= 0),
        "bad event axis",
    )
    raw = hits.view(np.int64).reshape(-1)
    ptr = np.zeros(len(group), np.int32)
    row = 0
    with ExitStack() as stack:
        out = Output(stack.enter_context((stage / (role + "_events")).open("xb")), np.uint32)
        keys = Output(stack.enter_context((stage / (role + "_patterns")).open("xb")), np.int64)
        for token, prefix, pattern in _groups(raw, group):
            count = len(prefix) - 1
            ptr[row + 1 : row + count + 1] = prefix[1:] + keys.count
            row += count
            out.append(token)
            keys.append(pattern)
        require(
            row == len(ptr) - 1 and keys.count == ptr[-1] and out.count == len(hits),
            "incomplete event compression",
        )
    files[role + "_events"] = out.receipt()
    files[role + "_patterns"] = keys.receipt()
    files[role + "_ptr"] = source._column(stage, role + "_ptr", ptr)
    return dict(rows=row, hits=len(hits), patterns=keys.count, maximum=int(np.diff(ptr).max()))
