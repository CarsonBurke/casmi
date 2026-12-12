"""Read only the selected packed bits into a bounded ring while preserving tile authentication."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import deployment_inverse_bank, observed_bank, observed_bank_release
from scripts.discovery.observed_bank_codec import TILE, WIDTH, require

BANK = "3488e92eb92c22a6c37bb7566e3afcc3daa6c8d87a3ee84e6952db461bc03b41"


@njit(nogil=True, cache=True)
def _expand(raw, rows, select, dest):
    """Zero terminates each row. A two-byte positive gap never contains an embedded zero."""
    n = len(select)
    j = 0
    k = 0
    for i in range(rows):
        if k == n or i != select[k]:
            while j < len(raw) and raw[j] != 0:
                j += 1
        else:
            position = -1
            dest[k, :] = 0
            while j < len(raw) and raw[j] != 0:
                delta = np.int64(raw[j])
                j += 1
                if delta & 128:
                    if j >= len(raw) or raw[j] == 0 or raw[j] >= 128:
                        return False
                    delta = (delta & 127) | (np.int64(raw[j]) << 7)
                    j += 1
                position += delta
                if position >= 8 * WIDTH:
                    return False
                dest[k, position // 8] |= 1 << (position & 7)
            k += 1
        if j >= len(raw):
            return False
        j += 1
    return k == n and j == len(raw)


def decode(index, block, payload, logical, output, *, reference=False):
    count = min(TILE, index.rows - block * TILE)
    require(
        len(payload) == index.off[block + 1] - index.off[block]
        and hashlib.sha256(payload).digest() == index.checksums[block].tobytes()
        and output.shape == (len(logical), WIDTH)
        and output.dtype == np.uint8
        and len(logical) > 0,
        "bad compressed block",
    )
    n = int(index.raw[block])
    require(0 < count <= TILE and count <= n <= count * (8 * WIDTH + 1), "invalid raw size")
    selected = logical - np.int32(block * TILE)
    raw = np.frombuffer(pa.Codec("zstd").decompress(payload, n), np.uint8)
    require(len(raw) == n and _expand(raw, count, selected, output), "wrong selected positions")
    if reference:
        observed = index.unpack(block, payload)
        require(np.array_equal(observed[selected], output), "different packed fingerprints")


def windows(index, logical):
    require(
        logical.ndim == 1
        and logical.dtype == np.int32
        and 0 <= logical[0] <= logical[-1] < index.rows
        and np.all(logical[1:] > logical[:-1]),
        "unordered training addresses",
    )
    marks = np.arange(len(index.off), dtype=np.int32) * TILE
    cuts = np.searchsorted(logical, marks)
    require(cuts[-1] == len(logical), "incomplete physical coverage")
    return [(int(i), int(cuts[i]), int(cuts[i + 1])) for i in np.flatnonzero(np.diff(cuts))]


def fill(fd, index, logical, window, dest, *, reference):
    i, a, b = window
    lo, hi = index.off[i : i + 2]
    payload = os.pread(fd, hi - lo, lo)
    decode(index, i, payload, logical[a:b], dest[: b - a], reference=reference)


def source():
    return observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)


def upload(logical):
    """Only the reader owns the host buffers. The producer reuses a slot after its last DMA."""
    import torch

    begin = perf_counter()
    index = source()
    work = windows(index, logical)
    slots = len(logical)
    workers = max(1, grant() - 1)
    count = min(2 * workers + 2, len(work))
    depth = max(b - a for _, a, b in work)
    bits = torch.empty((slots + 1, WIDTH), device="cuda", dtype=torch.uint8)
    bits[-1].zero_()
    ring = torch.empty((count, depth, WIDTH), pin_memory=True, dtype=torch.uint8)
    view = ring.numpy()
    events = [torch.cuda.Event() for _ in range(count)]
    checked, expected = [], []
    with index.file.open("rb", buffering=0) as handle, ThreadPoolExecutor(workers) as pool:

        def read(i):
            return pool.submit(
                fill, handle.fileno(), index, logical, work[i], view[i % count], reference=i % 251 == 0
            )

        tasks = [read(i) for i in range(count)]
        for i, (_, a, b) in enumerate(work):
            k = i % count
            tasks[k].result()
            bits[a:b].copy_(ring[k, : b - a], non_blocking=True)
            events[k].record()
            if i % 251 == 0:
                checked.extend([a, b - 1])
                expected.append(view[k, [0, b - a - 1]].copy())
            ready = i - min(2, count - 1)
            if ready >= 0 and ready + count < len(work):
                # The slot is read again only when its previous copy has completed.
                j = ready % count
                events[j].synchronize()
                tasks[j] = read(ready + count)
    require(np.array_equal(bits[checked].cpu().numpy(), np.concatenate(expected)), "bad device transfer")
    return bits, dict(slots=slots, blocks=len(work), staged=ring.numel(), upload_s=perf_counter() - begin)


def profile():
    logical = deployment_inverse_bank.load(BANK).logical
    index = source()
    plan = windows(index, logical)
    sample = [plan[k] for k in np.linspace(0, len(plan) - 1, 384, dtype=int)]
    workers = grant()
    dest = np.empty((2 * workers, TILE, WIDTH), np.uint8)
    with index.file.open("rb", buffering=0) as handle, ThreadPoolExecutor(workers) as pool:
        fd = handle.fileno()
        fill(fd, index, logical, sample[0], dest[0], reference=True)
        begin = perf_counter()
        tasks = [None] * len(dest)
        for i, window in enumerate(sample):
            k = i % len(dest)
            if tasks[k] is not None:
                tasks[k].result()
            tasks[k] = pool.submit(fill, fd, index, logical, window, dest[k], reference=i % 16 == 0)
        for task in tasks:
            task.result()
    print(
        "sample",
        perf_counter() - begin,
        "s",
        len(sample),
        "of",
        len(plan),
        "slots",
        sum(b - a for _, a, b in sample),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(usage.process(), scope.report())
