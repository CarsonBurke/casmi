"""The database's Morgan bits (r2/2048, `casmi.chem`'s) by physical database row, compact enough to ship to Kaggle and
read there in a few coalesced passes: what guided seed selection (`casmi.generate.guided.select_seeds`) needs of every
structure in its mass windows.

It is an encoding of `isomers/fp.npy` (dense, 23.25 GB, in the isomer store's order), not new values: each database
row's on-bits, read through `isomers/db_to_row.npy`, as byte gaps; the 0.25 % of rows the isomer store dropped (over 96
heavy atoms, unparsable) are computed once here by `casmi.chem._morgan_bits_chunk`, an unparsable one as no bits, as
the Morgan cache stores it. Rows follow the database file's order, which is by mass, so a mass window is one stretch of
the file and a chunk of queries a few long reads (the Kaggle mount reads 1 MiB scattered at 2 MB/s and 64 MiB runs at
131 MB/s, ABLATIONS.md 2026-11-20).

Each row carries the FNV-1a hash (32 bit) of its SMILES as the database draws it, so a reader holding a row's SMILES
(the window scan's `seed_smiles`) can check that the row is that drawing: the binding to the database copy does not
rest on file bytes (the Kaggle copy of structures.parquet is another encoding of the same rows).

Layout (`DIR`):
  count.npy        uint16 (rows,)  on-bits per row
  hash.npy         uint32 (rows,)  FNV-1a 32 of the row's SMILES (UTF-8)
  block_start.npy  uint64 (blocks + 1,)  byte offset in gaps.bin of each BLOCK-row block's first row
  gaps.bin         per row, its ascending on-bits as gaps from the previous one (the first from -1): a gap under
                   255 as one byte, any other as 255 then the gap as uint16 little-endian
  meta.json        format, fingerprint, rows, block, the sources' identities

    python -m casmi.generate.morgan_rows build DIR [--chunk 131072]
    python -m casmi.generate.morgan_rows verify DIR [--sample 200000]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

from casmi.chem import MORGAN_BITS, MORGAN_RADIUS

FORMAT = "morgan-rows-v1"
FINGERPRINT = f"morgan{MORGAN_RADIUS}-{MORGAN_BITS} bits"
BLOCK = 4096
WORDS = MORGAN_BITS // 64
ESCAPE = 255
# Two row stretches are read as one when the bytes between them are fewer than this: the mount's long reads are
# 60x faster than its scattered ones, so reading past a gap beats a new request.
MERGE_BYTES = 16 << 20
# The longest read (and the buffer it fills): Linux returns at most 2 GiB from one read.
READ_BYTES = 256 << 20


def _pread(path: Path, size: int, offset: int) -> bytes:
    """Exactly `size` bytes of `path` from `offset` (a mount may return a read short)."""
    parts, got = [], 0
    with open(path, "rb") as fh:
        while got < size:
            part = os.pread(fh.fileno(), min(size - got, READ_BYTES), offset + got)
            if not part:
                raise EOFError(f"{path}: {size - got} bytes short at {offset + got}")
            parts.append(part)
            got += len(part)
    return b"".join(parts) if len(parts) != 1 else parts[0]


@njit(cache=True)
def fnv1a32(data: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """FNV-1a 32-bit hash of each string `data[offsets[i]:offsets[i + 1]]` (bytes)."""
    n = len(offsets) - 1
    out = np.empty(n, np.uint32)
    for i in range(n):
        h = np.uint32(2166136261)
        for j in range(offsets[i], offsets[i + 1]):
            h = (h ^ np.uint32(data[j])) * np.uint32(16777619)
        out[i] = h
    return out


def smiles_hash(strings) -> np.ndarray:
    """`fnv1a32` of each SMILES (an iterable of str, or a pyarrow string array; no nulls)."""
    import pyarrow as pa

    arr = strings if isinstance(strings, (pa.Array, pa.ChunkedArray)) else pa.array(list(strings), pa.large_string())
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    arr = arr.cast(pa.large_string())
    if arr.null_count:
        raise ValueError("a null SMILES has no hash")
    _, off, data = arr.buffers()
    offsets = np.frombuffer(off, np.int64, len(arr) + 1, arr.offset * 8)
    return fnv1a32(np.frombuffer(data, np.uint8) if data is not None else np.zeros(0, np.uint8), offsets)


@njit(cache=True)
def _encode(rows: np.ndarray, cols: np.ndarray, n_rows: int, out: np.ndarray, count: np.ndarray,
            start: np.ndarray) -> int:
    """Gap bytes of the on-bits (`rows`, `cols`: sorted by row, then column) of `n_rows` rows into `out`, each row's
    count into `count` and the offset of its first byte into `start`; returns the bytes written."""
    k = 0
    i = 0
    for r in range(n_rows):
        start[r] = k
        prev = -1
        c = 0
        while i < len(rows) and rows[i] == r:
            g = cols[i] - prev
            if g < ESCAPE:
                out[k] = g
                k += 1
            else:
                out[k] = ESCAPE
                out[k + 1] = g & 255
                out[k + 2] = g >> 8
                k += 3
            prev = cols[i]
            c += 1
            i += 1
        count[r] = c
    return k


@njit(cache=True)
def _decode(buf: np.ndarray, count: np.ndarray, first: int, want: np.ndarray, out: np.ndarray) -> None:
    """Packed fingerprints (`casmi.chem.pack_morgan`'s layout) of the rows `want` (sorted, absolute) into `out`,
    from `buf`, the gap bytes of consecutive rows starting at row `first` with `count` their on-bit counts."""
    k = 0
    j = 0
    for r in range(len(count)):
        row = first + r
        take = j < len(want) and want[j] == row
        prev = -1
        for _ in range(count[r]):
            g = np.int64(buf[k])
            if g == ESCAPE:
                g = np.int64(buf[k + 1]) | (np.int64(buf[k + 2]) << 8)
                k += 3
            else:
                k += 1
            bit = prev + g
            prev = bit
            if take:
                # np.packbits is big-endian within a byte; the uint64 view is little-endian over bytes.
                out[j, bit >> 6] |= np.uint64(1) << np.uint64(8 * ((bit >> 3) & 7) + 7 - (bit & 7))
        if take:
            j += 1
            while j < len(want) and want[j] == row:  # a repeated row: the same bits
                out[j] = out[j - 1]
                j += 1


class MorganRows:
    """A morgan-rows store opened for reading (`DIR`)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        if self.meta.get("format") != FORMAT or self.meta.get("fingerprint") != FINGERPRINT:
            raise ValueError(f"{path}: not a {FORMAT} store of {FINGERPRINT}")
        self.rows = int(self.meta["rows"])
        self.block = int(self.meta["block"])
        self.block_start = np.load(self.path / "block_start.npy")
        if len(self.block_start) != -(-self.rows // self.block) + 1:
            raise ValueError(f"{path}: block index does not match the row count")
        self.bytes_read = 0

    def _read(self, name: str, start: int, stop: int, dtype, header: int | None = None) -> np.ndarray:
        """Items start..stop of an .npy array (one read; `header` the data offset)."""
        item = np.dtype(dtype).itemsize
        buf = _pread(self.path / name, (stop - start) * item, header + start * item)
        self.bytes_read += len(buf)
        return np.frombuffer(buf, dtype)

    def _offset(self, name: str) -> int:
        """Where an .npy file's data starts."""
        return np.load(self.path / name, mmap_mode="r").offset

    def fingerprints(self, db_rows: np.ndarray, smiles=None) -> tuple[np.ndarray, np.ndarray]:
        """(len(db_rows), WORDS) uint64 packed fingerprints of the database rows `db_rows`, and the mask of the rows
        the store vouches for: in range and, given `smiles` (one per row, as the database draws it), whose SMILES
        hash matches. Rows outside the mask are zero. The rows are read in coalesced stretches."""
        db_rows = np.asarray(db_rows, np.int64)
        out = np.zeros((len(db_rows), WORDS), np.uint64)
        ok = (db_rows >= 0) & (db_rows < self.rows)
        order = np.argsort(db_rows, kind="stable")
        order = order[ok[order]]
        if not len(order):
            return out, ok
        want = db_rows[order]
        blocks = np.unique(want // self.block)
        gap = self.block_start[blocks[1:]] - self.block_start[blocks[:-1] + 1]  # bytes between touched blocks
        cuts = np.flatnonzero(gap >= MERGE_BYTES) + 1
        # Then no stretch longer than READ_BYTES: a cut wherever a stretch's bytes so far would pass it.
        parts = []
        for part in np.split(blocks, cuts):
            while len(part):
                span = self.block_start[part + 1] - self.block_start[part[0]]  # bytes read to each block's end
                k = max(1, int(np.searchsorted(span, READ_BYTES, "right")))
                parts.append(part[:k])
                part = part[k:]
        heads = {n: self._offset(n) for n in ("count.npy", "hash.npy")}
        dense = np.zeros((len(want), WORDS), np.uint64)
        hashes = np.empty(len(want), np.uint32)
        for part in parts:
            lo, hi = int(part[0]) * self.block, min(int(part[-1] + 1) * self.block, self.rows)
            a, b = np.searchsorted(want, lo), np.searchsorted(want, hi)
            count = self._read("count.npy", lo, hi, np.uint16, heads["count.npy"])
            start = int(self.block_start[lo // self.block])
            buf = _pread(self.path / "gaps.bin", int(self.block_start[-(-hi // self.block)]) - start, start)
            self.bytes_read += len(buf)
            _decode(np.frombuffer(buf, np.uint8), count, lo, want[a:b], dense[a:b])
            hashes[a:b] = self._read("hash.npy", lo, hi, np.uint32, heads["hash.npy"])[want[a:b] - lo]
        out[order] = dense
        if smiles is not None:
            given = smiles_hash(smiles)
            good = np.zeros(len(db_rows), bool)
            good[order] = hashes == given[order]
            ok &= good
            out[~ok] = 0
        return out, ok


def open_store(path: Path) -> MorganRows | None:
    """The store at `path`, or None when there is none."""
    return MorganRows(path) if (Path(path) / "meta.json").is_file() else None


def build(out: Path, db: Path, iso: Path, chunk: int = 1 << 17) -> dict:
    """The store at `out` of the database `db` from the isomer store `iso` (its fp.npy and db_to_row.npy)."""
    import pyarrow.parquet as pq

    from casmi.chem import _morgan_bits_chunk

    iso_meta = json.loads((iso / "meta.json").read_text())
    fp = np.load(iso / "fp.npy", mmap_mode="r")
    db_to_row = np.load(iso / "db_to_row.npy", mmap_mode="r")
    pf = pq.ParquetFile(db)
    n = pf.metadata.num_rows
    if len(db_to_row) != n or iso_meta["database"]["rows"] != n:
        raise ValueError("the isomer store's row map is not of this database")
    if chunk % BLOCK:
        raise ValueError(f"chunk must be a multiple of {BLOCK}")
    out.mkdir(parents=True, exist_ok=True)
    count = np.empty(n, np.uint16)
    hashes = np.empty(n, np.uint32)
    block_start = np.empty(-(-n // BLOCK) + 1, np.uint64)
    computed = 0
    t0 = time.monotonic()
    pos = 0
    with open(out / "gaps.bin.tmp", "wb") as gaps:
        a = 0
        for batch in pf.iter_batches(batch_size=chunk, columns=["smiles"]):
            smiles = batch.column(0)
            b = a + len(smiles)
            hashes[a:b] = smiles_hash(smiles)
            rows = np.asarray(db_to_row[a:b])
            have = rows >= 0
            bits = np.unpackbits(np.asarray(fp[rows[have]]).view(np.uint8), axis=1)
            r, c = np.nonzero(bits)
            r = np.flatnonzero(have)[r]  # rows of this batch
            miss = np.flatnonzero(~have)
            if len(miss):
                idx, _, lens = _morgan_bits_chunk(smiles.take(miss).to_pylist())
                computed += len(miss)
                r = np.concatenate([r, np.repeat(miss, lens)])
                c = np.concatenate([c, idx.astype(np.int64)])
                order = np.lexsort((c, r))
                r, c = r[order], c[order]
            buf = np.empty(len(r) * 3, np.uint8)
            cnt = np.empty(b - a, np.int64)
            first = np.empty(b - a, np.int64)
            k = _encode(r, c, b - a, buf, cnt, first)
            heads = np.arange(-(-a // BLOCK) * BLOCK, b, BLOCK)  # the blocks starting in this batch
            block_start[heads // BLOCK] = pos + first[heads - a]
            gaps.write(buf[:k].tobytes())
            pos += k
            if cnt.max(initial=0) > np.iinfo(np.uint16).max or k > len(buf):
                raise ValueError("on-bit count beyond uint16")
            count[a:b] = cnt
            a = b
            print(f"rows {b}/{n}, {pos / 1e9:.2f} GB, {computed} computed, {time.monotonic() - t0:.0f} s", flush=True)
    assert a == n
    block_start[-1] = pos
    np.save(out / "count.npy", count)
    np.save(out / "hash.npy", hashes)
    np.save(out / "block_start.npy", block_start)
    (out / "gaps.bin.tmp").replace(out / "gaps.bin")
    meta = {"format": FORMAT, "fingerprint": FINGERPRINT, "rows": n, "block": BLOCK, "gap_bytes": pos,
            "computed_rows": computed, "hash": "fnv1a32 of the SMILES (UTF-8) as the database draws it",
            "source": {"isomers_build": iso_meta.get("build"), "database": iso_meta["database"]},
            "built_s": round(time.monotonic() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def verify(path: Path, db: Path, sample: int) -> dict:
    """The store against `casmi.chem._morgan_chunk` of the database SMILES on a random sample of rows, and the hash
    check on them."""
    import pyarrow.parquet as pq

    from casmi.chem import _morgan_chunk

    store = MorganRows(path)
    pf = pq.ParquetFile(db)
    starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])
    rows = np.sort(np.random.default_rng(1).choice(store.rows, sample, replace=False))
    smiles = []
    for g in range(pf.num_row_groups):
        sel = rows[(rows >= starts[g]) & (rows < starts[g + 1])] - starts[g]
        if len(sel):
            smiles += pf.read_row_group(g, columns=["smiles"]).column(0).take(sel).to_pylist()
    want = _morgan_chunk(smiles)
    t0 = time.monotonic()
    got, ok = store.fingerprints(rows, smiles)
    out = {"sample": sample, "vouched": int(ok.sum()), "equal": int((got == want).all(1).sum()),
           "read_s": round(time.monotonic() - t0, 2), "bytes_read": store.bytes_read,
           # SMILES shifted by one row: the hash must refuse them.
           "shifted_vouched": int(store.fingerprints(rows[:1000], smiles[1:1001])[1].sum()),
           "zero_rows": int((want == 0).all(1).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out", type=Path)
    b.add_argument("--chunk", type=int, default=1 << 17)
    v = sub.add_parser("verify")
    v.add_argument("path", type=Path)
    v.add_argument("--sample", type=int, default=200_000)
    for p in (b, v):
        p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3],
                       help="the repository whose data/db and data/e2s/isomers are read")
    args = ap.parse_args()
    db = args.root / "data/db/structures.parquet"
    if args.cmd == "build":
        print(json.dumps(build(args.out, db, args.root / "data/e2s/isomers", args.chunk), indent=1))
    else:
        print(json.dumps(verify(args.path, db, args.sample), indent=1))


if __name__ == "__main__":
    main()
