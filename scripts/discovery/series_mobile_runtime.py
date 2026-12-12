"""Runtime for directly measured neutral masses. Emit canonical drawing words before spelling."""

import hashlib
import heapq
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
from numba import njit

from casmi.structure.certify import digest
from scripts.discovery.series_products import combine, extract


def restore(root, pin, mode):
    if mode not in ("prior", "search"):
        raise ValueError("unknown mode")
    root = Path(root)
    raw = (root / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("foreign index")
    spec = json.loads(raw)
    result = {}
    with (root / "index.bin").open("rb") as f:
        for key, entry in spec["columns"].items():
            if mode != entry["mode"]:
                continue
            f.seek(entry["at"])
            buf = f.read(entry["bytes"])
            if hashlib.sha256(buf).hexdigest() != entry["sha"]:
                raise ValueError("bad column")
            block = pa.decompress(buf, decompressed_size=entry["length"], codec="zstd")
            arr = np.frombuffer(block, np.dtype(entry["dtype"])).reshape(entry["shape"])
            result[key] = arr
    return result


@njit(cache=True, nogil=True)
def select(centers, mass, rank, degree, heavy, used, side_mass, size, prior, keep):
    # Separate heap per measured owner. Take only the best precursor likelihood per pair.
    h = [(0.0, 0, 0)]
    h.clear()
    for b in range(len(size)):
        for t, c in enumerate(centers):
            width = max(0.004, c * 2.0e-5)
            lo = np.searchsorted(mass, c - width - side_mass[b] - 1.0e-10)
            hi = np.searchsorted(mass, c + width - side_mass[b] + 1.0e-10, "right")
            for j in range(lo, hi):
                k = rank[j]
                if heavy[k] < size[b] or used[k] & (1 << b):
                    continue
                m = mass[j] + side_mass[b]
                err = abs(m - c)
                if err > width:
                    continue
                val = prior[b] * np.sqrt(float(degree[k]))
                value = val / (1.0 + (err / max(0.00065, c * 2.0e-6)) ** 2)
                if len(h) == keep and value < h[0][0]:
                    continue
                winner = True
                for v, d in enumerate(centers):
                    if v != t and abs(m - d) <= max(0.004, 2.0e-5 * d):
                        alt = val / (1.0 + (abs(m - d) / max(0.00065, d * 2.0e-6)) ** 2)
                        if alt > value or (alt == value and v < t):
                            winner = False
                            break
                if winner:
                    item = (value, np.int64(k), np.int64(b))
                    if len(h) < keep:
                        heapq.heappush(h, item)
                    elif item > h[0]:
                        heapq.heapreplace(h, item)
    pairs = np.full((keep, 2), -1, np.int32)
    scores = np.zeros(keep)
    while h:
        x, i, b = heapq.heappop(h)
        pairs[len(h), 0], pairs[len(h), 1] = i, b
        scores[len(h)] = x
    return pairs, scores


def pick(index, centers, keep=256):
    values = np.asarray(centers, np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values <= 0) or keep < 1:
        raise ValueError("invalid declared neutral mass")
    names = ("mass", "rank", "degree", "heavy", "used", "side_mass", "size", "prior")
    return select(values, *(index[k] for k in names), keep)


@njit(cache=True, nogil=True)
def assemble(pairs, origin, cut, ao, atom, bo, bond, kind, ptr, word):
    h = np.zeros(len(pairs), np.uint64)
    offsets = np.zeros(len(pairs) + 1, np.int64)
    codes = []
    for i in range(len(pairs)):
        j, b = pairs[i, 0], pairs[i, 1]
        if min(j, b) < 0:
            raise ValueError("padded pair")
        p = origin[j]
        labels = atom[ao[p] : ao[p + 1]].astype(np.int64)
        ends = bond[bo[p] : bo[p + 1]].astype(np.int64)
        orders = kind[bo[p] : bo[p + 1]].astype(np.int64)
        a = extract(labels, ends, orders, cut[j], 0)
        if not len(a):
            raise ValueError("unsupported core")
        product = combine(a, word[ptr[b] : ptr[b + 1]])
        if len(product):
            h[i] = digest(product)
        codes.append(product)
        offsets[i + 1] = offsets[i] + len(product)
    raw = np.empty(offsets[-1], np.int32)
    for i in range(len(h)):
        raw[offsets[i] : offsets[i + 1]] = codes[i]
    return h, offsets, raw


def drawings(index, pairs):
    names = ("origin", "cut", "ao", "atom", "bo", "bond", "kind", "ptr", "word")
    return assemble(pairs, *(index[k] for k in names))


def propose(index, centers, keep=256):
    """List of (canonical graph, contributing sites, best prior, summed prior) by count then best."""
    pairs, scores = pick(index, centers, keep)
    pairs = pairs[pairs[:, 0] >= 0]
    hashes, off, raw = drawings(index, pairs)
    result = {}
    for i, key in enumerate(hashes):
        a = raw[off[i] : off[i + 1]]
        if not len(a):
            continue
        row = result.setdefault(key, [a, 0, scores[i], 0.0])
        if not np.array_equal(a, row[0]):
            raise ValueError("product hash collision")
        row[1] += 1
        row[3] += scores[i]
    return [tuple(result[k]) for k in sorted(result, key=lambda k: (-result[k][1], -result[k][2], k))]
