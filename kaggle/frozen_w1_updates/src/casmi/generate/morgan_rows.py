"""Read the existing morgan-rows-v1 store in the frozen W1 overlay.

Guided selection uses small groups in database order. The writable Morgan cache appends compact hits in that
order too, so a block visited by an append task is shared with at most its neighbors.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

from casmi.cache import ROOT
from casmi.chem import MORGAN_BITS, MORGAN_RADIUS

STORE = ROOT / "data/e2s/morgan_rows"
FORMAT = "morgan-rows-v1"
FINGERPRINT = f"morgan{MORGAN_RADIUS}-{MORGAN_BITS} bits"
FILES = ("meta.json", "count.npy", "hash.npy", "block_start.npy", "gaps.bin")
ESCAPE = 255


@njit(cache=True, boundscheck=True)
def decode_block(gaps, counts, rows, offsets, bits):
    """Write ascending on-bit indices from the requested local rows of one compressed block."""
    offset = 0
    target = 0
    for i in range(rows[-1] + 1):
        keep = i == rows[target]
        bit = -1
        for j in range(counts[i]):
            gap = np.int64(gaps[offset])
            offset += 1
            if gap == ESCAPE:
                gap = np.int64(gaps[offset]) | (np.int64(gaps[offset + 1]) << 8)
                offset += 2
            if keep:
                bit += gap
                if gap <= 0 or bit >= MORGAN_BITS:
                    raise ValueError("invalid Morgan bit gap")
                bits[offsets[target] + j] = bit
        if keep:
            target += 1
            if target == len(rows):
                break


@njit(cache=True)
def fnv1a32(data, offsets):
    """The existing artifact's FNV-1a of each UTF-8 SMILES row."""
    out = np.empty(len(offsets) - 1, np.uint32)
    for i in range(len(out)):
        h = np.uint32(2166136261)
        for j in range(offsets[i], offsets[i + 1]):
            h = (h ^ np.uint32(data[j])) * np.uint32(16777619)
        out[i] = h
    return out


@njit(cache=True)
def pack_bits(bits, offsets, rows):
    """Pack the selected CSR rows directly in `chem.pack_morgan`'s bit layout."""
    out = np.zeros((len(rows), MORGAN_BITS // 64), np.uint64)
    for i, row in enumerate(rows):
        for k in range(offsets[row], offsets[row + 1]):
            bit = bits[k]
            shift = 8 * ((bit >> 3) & 7) + 7 - (bit & 7)
            out[i, bit >> 6] |= np.uint64(1) << np.uint64(shift)
    return out


def smiles_hash(smiles):
    import pyarrow as pa

    arr = smiles.to_arrow().cast(pa.large_string())
    _, offsets, data = arr.buffers()
    ends = np.frombuffer(offsets, np.int64, len(arr) + 1, arr.offset * 8)
    return fnv1a32(np.frombuffer(data, np.uint8) if data is not None else np.zeros(0, np.uint8), ends)


class MorganRows:
    """Read-only mappings over the pinned database's compact Morgan records."""

    def __init__(self, path: Path, database_sha: str, database_rows: int | None):
        meta = json.loads((path / "meta.json").read_text())
        db = meta["source"]["database"]
        self.rows, self.block = int(meta["rows"]), int(meta["block"])
        if (meta.get("format") != FORMAT or meta.get("fingerprint") != FINGERPRINT or db["sha256"] != database_sha
                or db["rows"] != self.rows or (database_rows is not None and database_rows != self.rows)
                or self.rows < 0 or self.block <= 0):
            raise ValueError("Morgan rows do not match the exact database")
        self.count = np.load(path / "count.npy", mmap_mode="r")
        self.hash = np.load(path / "hash.npy", mmap_mode="r")
        self.blocks = np.load(path / "block_start.npy", mmap_mode="r")
        size = (path / "gaps.bin").stat().st_size
        if (self.count.shape != (self.rows,) or self.count.dtype != np.uint16
                or self.hash.shape != (self.rows,) or self.hash.dtype != np.uint32
                or self.blocks.dtype != np.uint64 or self.blocks.shape != (-(-self.rows // self.block) + 1,)
                or self.blocks[0] != 0 or self.blocks[-1] != size or (self.blocks[1:] < self.blocks[:-1]).any()):
            raise ValueError("invalid Morgan rows payload")
        self.gaps = np.memmap(path / "gaps.bin", dtype=np.uint8, mode="r") if size else np.empty(0, np.uint8)

    def bits(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """CSR bits and per-row counts for sorted, distinct database rows. Only their blocks are visited."""
        if len(rows) and (rows[0] < 0 or rows[-1] >= self.rows or (rows[1:] <= rows[:-1]).any()):
            raise ValueError("expected in-range sorted distinct database rows")
        lengths = self.count[rows].astype(np.int64)
        if (lengths > MORGAN_BITS).any():
            raise ValueError("out-of-range Morgan on-bit count")
        offsets = np.r_[0, np.cumsum(lengths)]
        bits = np.empty(offsets[-1], np.uint16)
        blocks = rows // self.block
        cuts = np.r_[0, np.flatnonzero(blocks[1:] != blocks[:-1]) + 1, len(rows)]
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            if lo == hi:
                continue
            b = blocks[lo]
            start = b * self.block
            decode_block(self.gaps[self.blocks[b]:self.blocks[b + 1]], self.count[start:start + self.block],
                         rows[lo:hi] - start, offsets[lo:hi], bits)
        return bits, lengths

    def packed(self, rows: np.ndarray, smiles) -> tuple[np.ndarray, np.ndarray]:
        """Packed hits and their input-row mask. Unpaired drawings are resolved by the caller."""
        ok = (rows >= 0) & (rows < self.rows)
        at = np.flatnonzero(ok)
        ok[at] = self.hash[rows[at]] == smiles_hash(smiles)[at]
        unique, index = np.unique(rows[ok], return_inverse=True)
        bits, lengths = self.bits(unique)
        return pack_bits(bits, np.r_[0, np.cumsum(lengths)], index), ok


@lru_cache(maxsize=2)
def open_bound(path: Path, database_sha: str, database_rows: int | None = None) -> MorganRows | None:
    """Open a complete store staged on local disk. The kernel's links to its local overlay are valid."""
    mount = Path(os.environ.get("CASMI_INPUT") or "/kaggle/input").resolve()
    try:
        if any(not (file := path / name).is_file() or file.resolve().is_relative_to(mount) for name in FILES):
            return None
        return MorganRows(path, database_sha, database_rows)
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return None
