"""Reconstruct every v1 presence tile directly from two independently ordered old stores."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from time import perf_counter

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

try:
    import mount_catalogue_io as io
    import mount_zstd
except ImportError:
    from scripts.discovery import mount_catalogue_io as io
    from scripts.discovery import mount_zstd

TILE = 8192
WINDOW = 8 * TILE
PIN = "bd7521d132c6f8124974e1b617af800df694b38718058d8af3111198549db25a"


@intrinsic
def trailing(typingctx, x):
    if x != types.uint64:
        return None

    def lower(context, builder, sig, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.int64(x), lower


@njit(nogil=True)
def encode(raw_size, fp, physical, db, start, off1, idx1, off2, idx2):
    """Emit sorted little-endian bit gaps directly. No 104 GB intermediate bitsets."""
    work = np.empty(144, np.uint64)
    # One maximum-density row of slack ensures a corrupted source cannot
    # exhaust the signed bound before the following row-boundary check.
    out = np.empty(raw_size + 9217, np.uint8)
    cursor = 0
    for i in range(len(db)):
        at = physical[i]
        if at < 0 or at >= len(fp):
            raise ValueError("unaddressed Morgan sequence")
        seen = np.uint64(0)
        for k in range(32):
            work[k] = fp[at, k]
            seen |= work[k]
        if not seen:
            raise ValueError("empty Morgan source")
        for k in range(32, 144):
            work[k] = 0
        r = db[i] - start
        if r < 1000000:
            off, idx = off1, idx1
        else:
            r -= 1000000
            off, idx = off2, idx2
        if r < 0 or r + 1 >= len(off):
            raise ValueError("incorrect inverse range")
        lo, hi = off[r], off[r + 1]
        if lo < 0 or hi <= lo or hi > len(idx) or idx[lo] >= 4096:
            raise ValueError("invalid fingerprint interval")
        prev = -1
        for j in range(lo, hi):
            t = int(idx[j])
            if t <= prev or t >= 7168:
                raise ValueError("invalid fingerprint index")
            # Legacy count coordinates were packed MSB-first within each
            # byte, whereas the gap encoder visits LSB-first bit positions.
            work[32 + (t >> 6)] |= np.uint64(1) << np.uint64((t & 63) ^ 7)
            prev = t
        last = -1
        for k in range(144):
            value = work[k]
            while value:
                pos = k * 64 + trailing(value)
                step = pos - last
                if step < 128:
                    out[cursor] = step
                else:
                    out[cursor] = (step & 127) | 128
                    cursor += 1
                    out[cursor] = step >> 7
                cursor += 1
                last = pos
                value &= value - np.uint64(1)
        out[cursor] = 0
        cursor += 1
        if cursor > raw_size:
            raise ValueError("oversized tile")
    if cursor != raw_size:
        raise ValueError("incomplete tile")
    return out[:cursor]


def counts(shard, manifest):
    def load(name, dtype):
        spec = manifest[shard.name + "/" + name]
        return io.array(io.signed(shard / name, spec["sha256"], size=spec["bytes"]), dtype)

    off, idx = load("fp_off.npy", "<i8"), load("fp_idx.npy", "<u2")
    io.require(off[0] == 0 and off[-1] == len(idx) and off.ndim == idx.ndim == 1, "bad CSR")
    return off, idx


def frame(i, offsets, lens, proof, *args):
    payload = mount_zstd.compress(encode(int(lens[i]), *args))
    io.require(
        len(payload) == offsets[i + 1] - offsets[i]
        and hashlib.sha256(payload).digest() == proof[i].tobytes(),
        f"changed physical frame {i}",
    )
    return payload


def frames(bank, idx, root, shards, manifest, workers, *, sample=None):
    receipt = json.loads(io.signed(bank / "receipt.json", PIN))
    raw_index = io.signed(bank / "index.npz", receipt["index"])
    with np.load(BytesIO(raw_index), allow_pickle=False) as z:
        offsets, raw, proof = z["off"], z["raw"], z["sha"]
    db_to_row = io.inverse(root)
    last = np.maximum.reduceat(db_to_row, np.arange(0, io.DB, io.SHARD))
    inverse = io.invert(db_to_row, io.PHYSICAL)
    del db_to_row
    axis = io.compact(idx)
    source = root / "fp.npy"
    if sample is None:
        context = io.Forward(source, io.MORGAN, 128 + io.PHYSICAL * 256)
        positions = range(0, len(axis), WINDOW)
    else:
        context = nullcontext(None)
        original = np.load(source, mmap_mode="r", allow_pickle=False)
        positions = sample
    active, visited, tasks = {}, set(), deque()
    cursor = 0
    with context as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        if stream:
            stream.take(128)
        for a in positions:
            rows = axis[a : a + WINDOW]
            lo = cursor if stream else int(rows[0])
            cursor = int(rows[-1]) + 1
            if stream:
                fp = np.frombuffer(stream.take((cursor - lo) * 256), "<u8").reshape(-1, 32)
            else:
                fp = np.array(original[lo:cursor])
            local = rows - lo
            db = inverse[rows]
            left, right = int(db.min()) // io.SHARD, int(db.max()) // io.SHARD
            io.require(0 <= left <= right <= left + 1, "nonlocal shard")
            # A mass boundary occasionally retreats after first crossing it.
            # Both neighboring shards must stay readable through the crossing.
            for prior in list(active):
                if last[prior] < rows[0]:
                    del active[prior]
            for n in range(left, right + 1):
                if n not in active:
                    io.require(n not in visited, "required a second shard read")
                    active[n] = counts(shards[n], manifest)
                    visited.add(n)
            for b in range(0, len(rows), TILE):
                sl = slice(b, b + TILE)
                task = pool.submit(
                    frame,
                    (a + b) // TILE,
                    offsets,
                    raw,
                    proof,
                    fp,
                    local[sl],
                    db[sl],
                    left * io.SHARD,
                    *active[left],
                    *active[right],
                )
                tasks.append(task)
                if len(tasks) >= 2 * workers:
                    yield tasks.popleft().result()
        if stream:
            stream.take((io.PHYSICAL - cursor) * 256)
            io.require(len(visited) == len(shards), "omitted CSR source")
        while tasks:
            yield tasks.popleft().result()


def build(bank, idx, root, shards, manifest, workers):
    doc = json.loads(io.signed(bank / "receipt.json", PIN))
    digest = hashlib.sha256()
    begin = perf_counter()
    with (bank / "blocks.zst").open("xb", buffering=8 << 20) as out:
        for n, payload in enumerate(frames(bank, idx, root, shards, manifest, workers), 1):
            digest.update(payload)
            io.require(out.write(payload) == len(payload), "short presence block")
            if n % 512 == 0:
                print(
                    "Tiles", n, "bytes", out.tell(), "seconds", round(perf_counter() - begin, 2), flush=True
                )
        io.require(
            out.tell() == doc["bytes"] and digest.hexdigest() == doc["sha256"], "changed presence bank"
        )
    return doc["bytes"]
