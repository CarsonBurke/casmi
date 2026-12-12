"""Factor full-catalogue physical evidence by exact local bridge signatures.

Each signature fixes both directed endpoint inventories, their local graph
fields and the order of the broken bond. Occurrences retain native order,
including repeated cuts. A hit record is independent of the rest of the
drawing given the signature. No measured peak or physical offer is removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from scripts.discovery import ion_bridge_graph as bridge
from scripts.discovery import ion_bridge_match as match
from scripts.discovery import observed_bridge, rel_sites
from scripts.discovery.refit_model_data import require

BYTES = 56
PEAKS = 96


@dataclass(frozen=True, slots=True, eq=False)
class Inventory:
    # An offer contains k native cuts at code[start:start+k].
    start: np.ndarray
    code: np.ndarray
    # Each record contains cut (24), parent (24), both roots (8).
    signature: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class Mark:
    start: np.ndarray
    data: np.ndarray


@njit(cache=True, inline="always")
def _address(key, mask):
    # Probe with a cheap hash over all fields. Always compare all seven
    # words before merging two rows, even if their hash is the same.
    h = np.uint64(0)
    for k in range(7):
        h ^= key[k]
        h *= np.uint64(0x9E3779B185EBCA87)
        h ^= h >> np.uint64(33)
    return np.int64(h & np.uint64(mask))


@njit(cache=True, inline="always")
def _write(row, whole, side, sites):
    # First four bytes (the drawing-specific atom addresses) are never
    # passed into the feature decoder. Replace them by a shared zero.
    for k in range(4, 24):
        row[k] = side[k]
    for k in range(5, 24):
        row[24 + k] = whole[k]
    for k in range(4):
        row[48 + k] = sites[side[0], k]
        row[52 + k] = sites[side[1], k]


@njit(cache=True, nogil=True)
def _compress(slots, off, cuts, whole, sites):
    start = np.zeros(len(slots) + 1, np.int32)
    for j, draw in enumerate(slots):
        start[j + 1] = start[j] + off[draw + 1] - off[draw]
    n = start[-1]
    capacity = 8
    while capacity < n * 2:
        capacity *= 2
    table = np.full(capacity, -1, np.int32)
    code = np.empty(n, np.int32)
    records = np.empty((n, 7), np.uint64)
    row = np.zeros(BYTES, np.uint8)
    key = row.view(np.uint64)
    count = 0
    for j, draw in enumerate(slots):
        for k in range(off[draw], off[draw + 1]):
            _write(row, whole[draw], cuts[k], sites[draw])
            bucket = _address(key, capacity - 1)
            while True:
                index = table[bucket]
                if index == -1:
                    index = count
                    table[bucket] = count
                    for w in range(7):
                        records[count, w] = key[w]
                    count += 1
                    break
                equal = True
                for w in range(7):
                    if records[index, w] != key[w]:
                        equal = False
                        break
                if equal:
                    break
                bucket = (bucket + 1) & (capacity - 1)
            code[start[j] + k - off[draw]] = index
    return start, code, records[:count].view(np.uint8)


def inventory(cols):
    """Use the same cached graph and oriented bridge operator as deployment."""
    seq = np.arange(len(cols["status"]), dtype=np.int32)
    sites = np.empty((len(seq), rel_sites.SITES, rel_sites.WIDTH), np.uint8)
    rel_sites._gather(
        seq,
        seq,
        cols["status"],
        cols["atom_off"],
        cols["atom"],
        cols["bond_off"],
        cols["bond"],
        cols["bond_feat"],
        sites,
    )
    part, _ = bridge._part(seq, np.full(len(seq), -1, np.int32), cols, None, False)
    return part, sites


def compress(slots, part, sites):
    require(
        slots.ndim == 1
        and slots.dtype == np.int32
        and (not slots.size or (slots.min() >= 0 and slots.max() < len(sites)))
        and sites.shape == (len(part.whole), 48, 8)
        and sites.dtype == np.uint8
        and len(slots) * 128 < 2**31,
        "bad physical drawing index",
    )
    return Inventory(*_compress(slots, part.cut_off, part.cuts, part.whole, sites))


def direct(signatures, values):
    """Each compressed signature is a one-cut drawing with the exact atom counts."""
    n = len(signatures)
    ids = np.arange(n + 1, dtype=np.int32)
    require(
        n < 2**31
        and signatures.shape == (n, BYTES)
        and signatures.dtype == np.uint8
        and values.shape == (PEAKS, 16)
        and values.dtype == np.float32,
        "invalid signature or measurement axis",
    )
    return Mark(
        *match._match(
            ids[None, :-1],
            values[None],
            ids,
            signatures[:, :24],
            signatures[:, 24:48],
            observed_bridge.carriers(),
            max(16, 2 * n),
        )
    )


@njit(cache=True)
def _pair_keys(peaks):
    """All positive same-scan differences indexed by measured mass.

    A high peak near the declared precursor need not be its molecular
    ion. Preserve the exact parent separation for the observation model.
    """
    count = 0
    size = PEAKS * (PEAKS - 1) // 2
    keys = np.empty((size, 2), np.float64)
    head = np.full(match.BINS, -1, np.int32)
    links = np.empty((size * 6, 2), np.int32)
    pair = np.empty((size, 2), np.uint8)
    n = 0
    for i in range(len(peaks)):
        if peaks[i, 0] <= 0:
            continue
        for j in range(i):
            if peaks[j, 0] <= 0 or peaks[i, 5] != peaks[j, 5] or peaks[i, 0] == peaks[j, 0]:
                continue
            a, b = (i, j) if peaks[i, 0] > peaks[j, 0] else (j, i)
            if peaks[a, 2] != peaks[b, 2] or peaks[a, 6] != peaks[b, 6]:
                raise ValueError("inconsistent product scan")
            tol = max(match.MIN_DA, match.RELATIVE * np.float64(peaks[a, 2]))
            delta = np.float64(peaks[a, 0]) - np.float64(peaks[b, 0])
            keys[count, 0], keys[count, 1] = delta, tol
            pair[count, 0], pair[count, 1] = a, b
            for cell in range(match._bucket(delta - tol), match._bucket(delta + tol) + 1):
                if n >= len(links):
                    raise ValueError("unsupported pair error scale")
                bucket = cell & (match.BINS - 1)
                links[n, 0], links[n, 1] = head[bucket], count
                head[bucket] = n
                n += 1
            count += 1
    return keys, head, links, pair


@njit(cache=True, nogil=True)
def _pairs(sig, peaks):
    """Match secondary losses. Direction denotes the side *retaining* charge.

    delta = lost-side mass − h H, where h is a transfer to the retained
    moiety. Carrier cancels for equal-charge ions in one scan assuming
    carrier retention. A difference is a witness, not a unique path.
    """
    keys, head, links, pair = _pair_keys(peaks)
    off = np.empty(len(sig) + 1, np.int32)
    off[0] = n = 0
    buffer = np.empty((max(16, 4 * len(sig)), 8), np.uint8)
    for k, row in enumerate(sig):
        total = match._mass(row, 32)
        part = match._mass(row, 8)
        order = np.int32(row[4])
        if not 1 <= order <= match.TRANSFER:
            raise ValueError("invalid physical bridge order")
        for d in range(2):
            # Direction 1 retains the complement, hence loses part.
            lost = part if d else total - part
            count_h = np.int32(row[9]) if d else np.int32(row[33]) - row[9]
            for h in range(-order, order + 1):
                if count_h - h < 0 or count_h - h > row[33]:
                    continue
                expected = lost - h * match.H
                link = head[match._bucket(expected) & (match.BINS - 1)]
                while link >= 0:
                    pos = links[link, 1]
                    link = links[link, 0]
                    error = keys[pos, 0] - expected
                    if abs(error) > keys[pos, 1]:
                        continue
                    if n == len(buffer):
                        buffer = match._grow(buffer)
                    code = match._code(error)
                    out = buffer[n]
                    out[0], out[1], out[2], out[3] = pair[pos, 0], pair[pos, 1], d, h + 4
                    out[4], out[5], out[6], out[7] = code & 255, code >> 8 & 255, 0, 0
                    n += 1
        off[k + 1] = n
    return off, buffer[:n]


def ladder(signatures, values):
    require(
        signatures.shape == (len(signatures), BYTES)
        and signatures.dtype == np.uint8
        and values.shape == (PEAKS, 16)
        and values.dtype == np.float32,
        "invalid pair query",
    )
    return Mark(*_pairs(signatures, values))


@njit(cache=True, nogil=True)
def _expand(code, start):
    n = 0
    for k in code:
        n += start[k + 1] - start[k]
    return n


def counts(index: Inventory, values):
    """Count full and contracted work, including every supported event."""
    hits = direct(index.signature, values)
    pairs = ladder(index.signature, values)
    return np.array(
        [
            len(index.start) - 1,
            len(index.code),
            len(index.signature),
            _expand(index.code, hits.start),
            len(hits.data),
            _expand(index.code, pairs.start),
            len(pairs.data),
        ],
        dtype=np.int64,
    )
