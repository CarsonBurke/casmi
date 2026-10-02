"""Deterministic per-structure values computed once ever and shared by every run (eval versions,
ablations, the test pipeline): a run computes only what no earlier run has.

  cached_values      small values per string key (metric keys, identities, edit products) in one parquet table
  FingerprintCache   sparse fingerprints in an append-only CSR store (tens of millions of rows)
"""

from __future__ import annotations

import fcntl
import multiprocessing as mp
import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/cache"


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """Exclusive lock on `path` (created if missing) across processes, so concurrent runs extending one
    cache serialise instead of losing or corrupting each other's rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _imap(fn: Callable, items: list, workers: int, chunk: int, desc: str) -> Iterator:
    chunks = [items[i : i + chunk] for i in range(0, len(items), chunk)]
    with mp.get_context("forkserver").Pool(workers) as pool:
        yield from tqdm(pool.imap(fn, chunks), total=len(chunks), desc=desc)


def cached_values(path: Path, keys: list[str], compute: Callable[[list[str]], list[tuple]], schema: dict,
                  workers: int, chunk: int = 512, key: str = "smiles") -> pl.DataFrame:
    """(key, *schema) for every distinct entry of `keys` (SMILES unless the caller encodes more). Missing
    ones are computed by `compute` (a picklable function from a chunk of keys to one tuple per key) and
    added to `path`."""
    schema = {key: pl.String, **schema}
    want = pl.DataFrame({key: keys}, schema={key: pl.String}).unique()
    with locked(path.with_suffix(".lock")):
        cache = pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=schema)
        todo = sorted(want.join(cache, on=key, how="anti")[key].to_list())
        if todo:
            rows = [r for part in _imap(compute, todo, workers, chunk, path.stem) for r in part]
            new = pl.DataFrame([(k, *r) for k, r in zip(todo, rows, strict=True)], schema=schema, orient="row")
            cache = pl.concat([cache, new])
            tmp = path.with_suffix(".tmp")
            cache.write_parquet(tmp)
            os.replace(tmp, path)
    return cache.join(want, on=key, how="semi")


class FingerprintCache:
    """Append-only CSR store of sparse fingerprints keyed by SMILES.

    Layout: idx.bin (feature indices), val.bin (counts), off.bin (int64 row offsets, n + 1 of them) and
    index/*.parquet (smiles, row). Rows are written before the parquet that indexes them, so the index
    is the commit record: rows beyond it (an interrupted append) are truncated by the next append.
    """

    def __init__(self, root: Path, fingerprint_chunk: Callable, idx_dtype=np.uint16, val_dtype=np.uint8):
        self.root = root
        self.fingerprint_chunk = fingerprint_chunk  # chunk of SMILES -> (idx, val, lengths)
        self.idx_dtype, self.val_dtype = np.dtype(idx_dtype), np.dtype(val_dtype)

    def index(self) -> pl.DataFrame:
        parts = sorted((self.root / "index").glob("*.parquet"))
        if not parts:
            return pl.DataFrame(schema={"smiles": pl.String, "row": pl.Int64})
        return pl.concat([pl.read_parquet(p) for p in parts])

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(idx, val, off) of the committed rows, memory-mapped."""
        n = self.index().height
        off = np.fromfile(self.root / "off.bin", np.int64, count=n + 1) if n else np.zeros(1, np.int64)
        def mm(name, dtype):
            return np.memmap(self.root / name, dtype, "r", shape=(int(off[-1]),)) if off[-1] else np.zeros(0, dtype)
        return mm("idx.bin", self.idx_dtype), mm("val.bin", self.val_dtype), off

    def rows(self, smiles: pl.Series, workers: int = 20, chunk: int = 4096, commit_rows: int = 1 << 20) -> np.ndarray:
        """Cache row of every entry of `smiles`, fingerprinting those not cached yet."""
        with locked(self.root / "lock"):
            index = self.index()
            todo = sorted(smiles.unique().to_frame("smiles").join(index, on="smiles", how="anti")["smiles"].to_list())
            if todo:
                self._append(todo, index.height, workers, chunk, commit_rows)
                index = self.index()
        rows = smiles.to_frame("smiles").join(index, on="smiles", how="left", maintain_order="left")["row"]
        assert rows.null_count() == 0
        return rows.to_numpy()

    def _append(self, smiles: list[str], n: int, workers: int, chunk: int, commit_rows: int) -> None:
        (self.root / "index").mkdir(parents=True, exist_ok=True)
        files = {k: self.root / f"{k}.bin" for k in ("idx", "val", "off")}
        off = np.fromfile(files["off"], np.int64, count=n + 1) if n else np.zeros(1, np.int64)
        end = int(off[-1])
        sizes = {"idx": end * self.idx_dtype.itemsize, "val": end * self.val_dtype.itemsize, "off": (n + 1) * 8}
        pending: list[str] = []
        with ExitStack() as stack:
            streams = {k: stack.enter_context(open(f, "ab")) for k, f in files.items()}
            for k, f in streams.items():  # drop rows of an interrupted append (and start off.bin with 0)
                f.truncate(sizes[k])

            def commit() -> None:
                nonlocal n
                for f in streams.values():
                    f.flush()
                    os.fsync(f.fileno())
                pl.DataFrame({"smiles": pending, "row": np.arange(n, n + len(pending))}).write_parquet(
                    self.root / "index" / f"{n:012d}.parquet")
                n += len(pending)
                pending.clear()

            starts = range(0, len(smiles), chunk)
            results = _imap(self.fingerprint_chunk, smiles, workers, chunk, "fingerprints")
            for start, (idx, val, lens) in zip(starts, results, strict=True):
                streams["idx"].write(np.ascontiguousarray(idx, self.idx_dtype).tobytes())
                streams["val"].write(np.ascontiguousarray(val, self.val_dtype).tobytes())
                streams["off"].write((end + np.cumsum(lens, dtype=np.int64)).tobytes())
                end += int(np.sum(lens))
                pending.extend(smiles[start : start + chunk])
                if len(pending) >= commit_rows:
                    commit()
            if pending:
                commit()
