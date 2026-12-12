"""Rebuild the signed native graph frames from mounted inverse CSR and clipped-site edits.

The legacy record is a three-byte n,m header, n nine-byte atom rows, m directed
endpoint pairs, and m three-byte bond descriptors. db_to_row addresses the
physical isomer order. The only lossy fields were clipped H and shifted charge.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

try:
    import mount_zstd
except ImportError:
    from scripts.discovery import mount_zstd

EXTRA = ("graph/restore.bin",)
PIN = "4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b"
DELTA = "0609e3a7de3f28f2a4d5fc4de3bec9a75997a2161ada79d3f433294c9be89d97"
PHYSICAL = 90_821_723
SHARD = 1_000_000
DB = 91_048_415
TILE = 65_536
PREFIX = 4 + 9 * 65536


@njit(nogil=True)
def _invert(dest, count):
    rows = np.full(count, -1, np.int32)
    written = 0
    for j in range(len(dest)):
        i = dest[j]
        if i == -1:
            continue
        if i < 0 or i >= count or rows[i] >= 0:
            raise ValueError("invalid physical address")
        rows[i] = j
        written += 1
    if written != count:
        raise ValueError("incomplete physical axis")
    return rows


@njit(nogil=True)
def _encode(start, rows, base, off_a, idx_a, off_b, idx_b, edits, size):
    # Reserve dictionary capacity before the row lengths. Backfill labels in
    # encounter order once their count is known, with no payload copy.
    output = np.empty(PREFIX + size, np.uint8)
    pos = PREFIX + 4 * len(rows)
    lookup = np.full(131072, -1, np.int32)
    symbols = np.empty(131072, np.uint16)
    labels = np.empty((65536, 9), np.uint8)
    count = edit = 0
    next_row = edits[0, 0] if len(edits) else -1
    for i in range(len(rows)):
        r = rows[i] - base
        if r < SHARD:
            off, idx = off_a, idx_a
        else:
            r -= SHARD
            off, idx = off_b, idx_b
        if r < 0 or r + 1 >= len(off):
            raise ValueError("wrong graph shard")
        head, stop = off[r], off[r + 1]
        if head < 0 or stop > len(idx) or head + 3 > stop:
            raise ValueError("invalid graph header")
        n = int(idx[head])
        m = idx[head + 1] + 256 * idx[head + 2]
        atoms = head + 3
        bond = atoms + 9 * n
        feat = bond + 2 * m
        if not (1 <= n <= 128 and m <= n * 3 and stop == feat + 3 * m):
            raise ValueError("invalid legacy graph dimensions")
        if pos + 2 * n + (2 + (n > 64)) * m > len(output):
            raise ValueError("overlong destination")
        s = PREFIX + 4 * i
        output[s], output[s + 1] = n, 0
        output[s + 2], output[s + 3] = m & 255, m >> 8
        for j in range(n):
            a = atoms + 9 * j
            h, z = np.int64(idx[a + 2]), np.int64(idx[a + 3]) - 2
            if start + i == next_row and edits[edit, 1] == j:
                hh, zz = edits[edit, 2], edits[edit, 3]
                if not (0 <= hh <= 7 and -8 <= zz <= 23 and min(hh, 4) == h and min(2, max(-2, zz)) == z):
                    raise ValueError("inconsistent clipped atom")
                h, z = hh, zz
                edit += 1
                next_row = edits[edit, 0] if edit < len(edits) else -1
            key = (
                idx[a]
                + (idx[a + 1] << 4)
                + (h << 7)
                + ((z + 8) << 10)
                + (idx[a + 4] << 15)
                + (idx[a + 5] << 16)
                + (idx[a + 6] << 18)
                + (idx[a + 7] << 22)
                + (idx[a + 8] << 25)
            )
            slot = ((key * 2654435761) >> 15) & 131071
            while lookup[slot] >= 0 and lookup[slot] != key:
                slot = (slot + 1) & 131071
            if lookup[slot] < 0:
                if count == 65536:
                    raise ValueError("atom dictionary overflow")
                lookup[slot] = key
                symbols[slot] = count
                for k in range(9):
                    labels[count, k] = idx[a + k]
                labels[count, 2], labels[count, 3] = h, z
                count += 1
            code = symbols[slot]
            output[pos], output[pos + 1] = code & 255, code >> 8
            pos += 2
        for j in range(m):
            u, v = idx[bond + 2 * j], idx[bond + 2 * j + 1]
            f = feat + 3 * j
            flag = idx[f] - 1 + 4 * idx[f + 1] + 8 * idx[f + 2]
            if n <= 64:
                value = u + (v << 6) + (flag << 12)
                output[pos], output[pos + 1] = value & 255, value >> 8
                pos += 2
            else:
                output[pos], output[pos + 1], output[pos + 2] = u, v, flag
                pos += 3
    begin = PREFIX - 4 - count * 9
    if pos - begin != size or edit != len(edits):
        raise ValueError("wrong frame size or unused edits")
    for k in range(4):
        output[begin + k] = (count >> (8 * k)) & 255
    for r in range(count):
        for k in range(9):
            output[begin + 4 + r * 9 + k] = labels[r, k]
    return output[begin:pos]


def _load(shard, n, mode):
    off, idx = (
        np.load(shard / f"graph_{name}.npy", allow_pickle=False, mmap_mode=mode) for name in ("off", "idx")
    )
    if not (
        off.dtype == np.int64
        and off.shape == (n + 1,)
        and idx.dtype == np.uint8
        and idx.ndim == 1
        and off[0] == 0
        and off[-1] == len(idx)
    ):
        raise ValueError("wrong inverse graph layout")
    return off, idx


def _frame(i, rows, base, first, second, edits, proof):
    n, size, sha = proof
    raw = _encode(i * TILE, rows, base, *first, *second, edits, size)
    compressed = mount_zstd.compress(raw)
    if len(compressed) != n or hashlib.sha256(compressed).hexdigest() != sha:
        raise ValueError(f"native graph frame {i} differs")
    return compressed


def _frames(shards, db_to_row, edits, blocks, workers, *, sample=None):
    if not (
        workers >= 1
        and len(shards) == (DB + SHARD - 1) // SHARD
        and db_to_row.dtype == np.int32
        and db_to_row.shape == (DB,)
    ):
        raise ValueError("invalid inverse catalogue")
    rows = _invert(db_to_row, PHYSICAL)
    boundaries = np.searchsorted(edits[:, 0], np.arange(len(blocks) + 1) * TILE)
    last_tile = np.maximum.reduceat(db_to_row, np.arange(0, DB, SHARD)) // TILE
    active = {}
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(len(blocks)) if sample is None else sample:
            ids = rows[i * TILE : (i + 1) * TILE]
            a, b = int(ids.min()) // SHARD, int(ids.max()) // SHARD
            if b > a + 1:
                raise ValueError("unexpected nonlocal graph order")
            # This generation is mass-ordered with short permutations across
            # the cuts. Read a shard once, retaining both sides of an overlap.
            for old in list(active):
                if last_tile[old] < i:
                    del active[old]
            for j in range(a, b + 1):
                if j not in active:
                    n = min(SHARD, DB - j * SHARD)
                    active[j] = _load(Path(shards[j]), n, None if sample is None else "r")
            delta = edits[boundaries[i] : boundaries[i + 1]]
            pending.append(pool.submit(_frame, i, ids, a * SHARD, active[a], active[b], delta, blocks[i]))
            if len(pending) >= workers * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _inputs(folder):
    raw, data = (folder / "identity.json").read_bytes(), (folder / "restore.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN or hashlib.sha256(data).hexdigest() != DELTA:
        raise ValueError("changed graph projection inputs")
    return json.loads(raw), np.load(io.BytesIO(data), allow_pickle=False)


def build(bundle, shards, db_to_row, workers=3):
    """Generate only authenticated graph frames. Leave the signed manifest unchanged."""
    folder = Path(bundle) / "graph"
    doc, edits = _inputs(folder)
    path = folder / "native.zst"
    with path.open("xb") as out:
        for body in _frames(shards, db_to_row, edits, doc["blocks"], workers):
            out.write(body)
        if out.tell() != doc["bytes"]:
            raise ValueError("wrong native graph length")
        return out.tell()
