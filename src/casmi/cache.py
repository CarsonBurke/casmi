"""Deterministic per-structure values computed once ever and shared by every run (eval versions,
ablations, the test pipeline): a run computes only what no earlier run has.

  cached_values      small values per string key (metric keys, identities, edit products)
  FingerprintCache   sparse fingerprints in an append-only CSR store (tens of millions of rows)

Every cache holds RDKit output, so all live under one directory per RDKit version (`CACHE`); a cache
whose values also depend on our own code carries that code's identity in its name.

Both are append-only sets of immutable parquet parts. A part is written under a temporary name and
renamed into place, so a reader (which takes no lock) sees whole parts only, and a crash leaves at
most a stray temporary file. Writers serialise on a lock file.
"""

from __future__ import annotations

import fcntl
import multiprocessing as mp
import os
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import polars as pl
import rdkit
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/cache" / f"rdkit-{rdkit.__version__}"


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


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_part(df: pl.DataFrame, path: Path) -> None:
    """Write `df` to `path` atomically and durably (temporary name outside the parts' glob, then rename)."""
    tmp = path.with_name(f".{path.name}.tmp")
    df.write_parquet(tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _parts(root: Path, schema: dict) -> pl.LazyFrame:
    parts = sorted(root.glob("*.parquet"))
    return pl.scan_parquet(parts) if parts else pl.LazyFrame(schema=schema)


def _imap(fn: Callable, items: list, workers: int, chunk: int, desc: str) -> Iterator:
    chunks = [items[i : i + chunk] for i in range(0, len(items), chunk)]
    with mp.get_context("forkserver").Pool(workers) as pool:
        yield from tqdm(pool.imap(fn, chunks), total=len(chunks), desc=desc)


def cached_values(root: Path, keys: list[str], compute: Callable[[list[str]], list[tuple]], schema: dict,
                  workers: int, chunk: int = 512, key: str = "smiles") -> pl.DataFrame:
    """(key, *schema) for every distinct entry of `keys` (SMILES unless the caller encodes more).

    Missing ones are computed by `compute` (a picklable function from a chunk of keys to one tuple per
    key) and added to the cache directory `root` as a new part. Only the requested rows are loaded."""
    schema = {key: pl.String, **schema}
    want = pl.DataFrame({key: keys}, schema={key: pl.String}).unique()
    with locked(root / "lock"):
        todo = sorted(want.lazy().join(_parts(root, schema), on=key, how="anti").collect()[key].to_list())
        if todo:
            rows = [r for part in _imap(compute, todo, workers, chunk, root.name) for r in part]
            new = pl.DataFrame([(k, *r) for k, r in zip(todo, rows, strict=True)], schema=schema, orient="row")
            write_part(new, root / f"{time.time_ns():020d}.parquet")
    return _parts(root, schema).join(want.lazy(), on=key, how="semi").collect()


class FingerprintCache:
    """Append-only CSR store of sparse fingerprints keyed by SMILES.

    Layout: idx.bin (feature indices), val.bin (counts; absent for bit fingerprints, `val_dtype=None`),
    off.bin (int64 row offsets, n + 1 of them) and index/*.parquet (smiles, row). Rows are written and synced before the part that indexes them, so the
    index is the commit record: rows beyond it (an interrupted append) are truncated by the next append.
    """

    INDEX_SCHEMA = {"smiles": pl.String, "row": pl.Int64}

    def __init__(self, root: Path, fingerprint_chunk: Callable, idx_dtype=np.uint16, val_dtype=np.uint8):
        self.root = root
        self.fingerprint_chunk = fingerprint_chunk  # chunk of SMILES -> (idx, val or None, lengths)
        self.idx_dtype = np.dtype(idx_dtype)
        self.val_dtype = None if val_dtype is None else np.dtype(val_dtype)
        self.columns = {"idx": self.idx_dtype} | ({} if val_dtype is None else {"val": self.val_dtype})

    def index(self) -> pl.LazyFrame:
        return _parts(self.root / "index", self.INDEX_SCHEMA)

    def __len__(self) -> int:
        """Committed rows (from the parts' metadata)."""
        return self.index().select(pl.len()).collect().item()

    def arrays(self) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """(idx, val, off) of the committed rows, memory-mapped; val is None for bit fingerprints."""
        n = len(self)
        off = np.memmap(self.root / "off.bin", np.int64, "r", shape=(n + 1,)) if n else np.zeros(1, np.int64)

        def mm(name, dtype):
            return np.memmap(self.root / name, dtype, "r", shape=(int(off[-1]),)) if off[-1] else np.zeros(0, dtype)

        return (mm("idx.bin", self.idx_dtype), None if self.val_dtype is None else mm("val.bin", self.val_dtype), off)

    def rows(self, smiles: pl.Series, workers: int = 20, chunk: int = 4096, commit_rows: int = 1 << 20) -> np.ndarray:
        """Cache row of every entry of `smiles`, fingerprinting those not cached yet."""
        want = smiles.unique().to_frame("smiles").lazy()
        with locked(self.root / "lock"):
            todo = sorted(want.join(self.index(), on="smiles", how="anti").collect()["smiles"].to_list())
            if todo:
                self._append(todo, len(self), workers, chunk, commit_rows)
        found = self.index().join(want, on="smiles", how="semi").collect()
        rows = smiles.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
        assert rows.null_count() == 0
        return rows.to_numpy()

    def _append(self, smiles: list[str], n: int, workers: int, chunk: int, commit_rows: int) -> None:
        (self.root / "index").mkdir(parents=True, exist_ok=True)
        files = {k: self.root / f"{k}.bin" for k in (*self.columns, "off")}
        off = np.fromfile(files["off"], np.int64, count=n + 1) if n else np.zeros(1, np.int64)
        end = int(off[-1])
        sizes = {k: end * dtype.itemsize for k, dtype in self.columns.items()} | {"off": (n + 1) * 8}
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
                write_part(pl.DataFrame({"smiles": pending, "row": np.arange(n, n + len(pending))}, schema=self.INDEX_SCHEMA),
                           self.root / "index" / f"{n:012d}.parquet")
                n += len(pending)
                pending.clear()

            starts = range(0, len(smiles), chunk)
            results = _imap(self.fingerprint_chunk, smiles, workers, chunk, "fingerprints")
            for start, (idx, val, lens) in zip(starts, results, strict=True):
                for k, values in (("idx", idx), ("val", val)):
                    if k in self.columns:
                        streams[k].write(np.ascontiguousarray(values, self.columns[k]).tobytes())
                streams["off"].write((end + np.cumsum(lens, dtype=np.int64)).tobytes())
                end += int(np.sum(lens))
                pending.extend(smiles[start : start + chunk])
                if len(pending) >= commit_rows:
                    commit()
            if pending:
                commit()
