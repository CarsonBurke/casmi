"""Deterministic per-structure values computed once ever and shared by every run (eval versions,
ablations, the test pipeline): a run computes only what no earlier run has.

  cached_values      small values per string key (metric keys, identities, edit products)
  CSRCache           variable-length records (CSR column groups) in an append-only memory-mapped store
  FingerprintCache   sparse fingerprints in a CSRCache (tens of millions of rows)
  file_arrays        arrays derived from one file, computed once per version of it
  read_ahead         asynchronous read-ahead of entries of a memory-mapped array (random_access: nothing else read ahead)

Every cache holds RDKit output, so all live under one directory per RDKit version (`CACHE`); a cache
whose values also depend on our own code carries that code's identity in its name.

All are append-only sets of immutable parquet parts. A part is written under a temporary name and
renamed into place, so a reader (which takes no lock) sees whole parts only, and a crash leaves at
most a stray temporary file. Writers serialise on a lock file.
"""

from __future__ import annotations

import fcntl
import mmap
import multiprocessing as mp
import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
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
    return _imap_tasks(fn, [items[i : i + chunk] for i in range(0, len(items), chunk)], workers, desc)


def _imap_tasks(fn: Callable, tasks: list, workers: int, desc: str) -> Iterator:
    with mp.get_context("forkserver").Pool(workers) as pool:
        yield from tqdm(pool.imap(fn, tasks), total=len(tasks), desc=desc)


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


def file_arrays(root: Path, source: Path, compute: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Arrays derived from the file `source`, computed (`compute`) once per version of it (its size and
    modification time) and read back after: <root>/<source name>.<size>.<mtime ns>/<array>.npy. Whatever
    else the arrays depend on belongs in `root`'s name. A version is written whole under a temporary name
    and renamed into place, and replaces the file's earlier versions: those recording the same resolved
    source (`source.txt`; files of one name in other directories keep theirs, as do versions from before
    the record)."""
    stat = source.stat()
    path = root / f"{source.name}.{stat.st_size}.{stat.st_mtime_ns}"
    if not path.exists():
        with locked(root / "lock"):
            if not path.exists():  # checked again under the lock: another run may have written it meanwhile
                arrays = compute()
                tmp = root / f".{path.name}.tmp"
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir()
                for name, a in arrays.items():
                    with open(tmp / f"{name}.npy", "wb") as f:
                        np.save(f, a)
                        os.fsync(f.fileno())
                origin = str(source.resolve())
                (tmp / "source.txt").write_text(origin)
                for old in root.glob(f"{source.name}.*"):
                    record = old / "source.txt"
                    if record.exists() and record.read_text() == origin:
                        shutil.rmtree(old)
                os.replace(tmp, path)
                _fsync_dir(root)
    return {p.stem: np.load(p) for p in sorted(path.glob("*.npy"))}


def random_access(array: np.ndarray) -> None:
    """Tells the kernel a memory-mapped `array` is read at random (`madvise(MADV_RANDOM)`), so a page fault
    reads its page alone and not megabytes around it, which a random reader never uses (and, of a store
    larger than memory, evicts what it does). For a reader that announces its reads (`read_ahead`). Nothing
    for an array that is not a map."""
    mapped = getattr(array, "_mmap", None)
    if isinstance(array, np.memmap) and mapped is not None:
        mapped.madvise(mmap.MADV_RANDOM)


def read_ahead(array: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> None:
    """Asks the kernel to read entries starts[k]:stops[k] of a memory-mapped `array` into the page cache,
    without waiting for them (`madvise(MADV_WILLNEED)`). A later read then finds them there, where it would
    otherwise fault them in a few pages at a time, each fault a blocking read: of a store larger than
    memory, that wait is most of what collating a batch costs. Nothing for an array that is not a whole map."""
    mapped = getattr(array, "_mmap", None)
    if not isinstance(array, np.memmap) or mapped is None or array.base is not mapped:  # a view starts elsewhere in its map
        return
    entry = array.strides[0] if array.ndim else array.itemsize
    base = array.offset % mmap.ALLOCATIONGRANULARITY  # where the array starts in its map (numpy maps from a page boundary)
    first = (base + np.asarray(starts, np.int64) * entry) // mmap.PAGESIZE * mmap.PAGESIZE
    end = base + np.asarray(stops, np.int64) * entry
    for a, e in zip(*page_spans(first, end), strict=True):
        mapped.madvise(mmap.MADV_WILLNEED, a, e - a)


READ_AHEAD_GAP = 16 * mmap.PAGESIZE  # spans this close are asked for as one: a call costs more than reading the gap


def page_spans(first: np.ndarray, end: np.ndarray, gap: int = READ_AHEAD_GAP) -> tuple[list[int], list[int]]:
    """Byte spans [first, end) (empty ones dropped) merged where they overlap or lie within `gap` bytes of each
    other, in order: what `read_ahead` asks for, one `madvise` a span. A batch's records sit in a few runs of nearby
    rows (molecules and spectra in row order), so this is a few hundred calls where one a record is thousands, each
    a system call that may wait on the kernel's reclaim when memory is short."""
    keep = end > first
    first, end = np.asarray(first)[keep], np.asarray(end)[keep]
    if not len(first):
        return [], []
    o = np.argsort(first, kind="stable")
    first, end = first[o], end[o]
    reach = np.maximum.accumulate(end)
    new = np.r_[True, first[1:] > reach[:-1] + gap]
    at = np.flatnonzero(new)
    return first[at].tolist(), np.maximum.reduceat(end, at).tolist()


# Columns of a `CSRCache` by the row offsets they share (None: exactly one entry per row, no offsets):
# per column its dtype and the shape of one entry.
Groups = dict[str | None, dict[str, tuple[np.dtype, tuple[int, ...]]]]


class CSRCache:
    """Append-only memory-mapped records keyed by SMILES, as CSR column groups.

    Layout: per column `<column>.bin` (its entries, back to back), per group with offsets `<offsets>.bin`
    (int64 row offsets into the group's columns, n + 1 of them) and index/*.parquet (smiles, row). Rows
    are written and synced before the part that indexes them, so the index is the commit record: bytes
    beyond it (an interrupted append) are truncated by the next append. `compute_chunk` (picklable) maps
    a chunk of SMILES to every column's entries, concatenated in order, and each group's row lengths.
    """

    INDEX_SCHEMA = {"smiles": pl.String, "row": pl.Int64}

    def __init__(self, root: Path, compute_chunk: Callable, groups: Groups):
        self.root, self.compute_chunk = root, compute_chunk
        self.groups = {g: {c: (np.dtype(d), tuple(s)) for c, (d, s) in cols.items()} for g, cols in groups.items()}

    def index(self) -> pl.LazyFrame:
        return _parts(self.root / "index", self.INDEX_SCHEMA)

    def generation(self) -> str | None:
        """What identifies this cache's row numbers: its first index part (parts are immutable and rows only
        appended, so a row number holds for as long as that part is there). None for an empty cache."""
        parts = sorted((self.root / "index").glob("*.parquet"))
        if not parts:
            return None
        stat = parts[0].stat()
        return f"{parts[0].stem}.{stat.st_size}.{stat.st_mtime_ns}"

    def __len__(self) -> int:
        """Committed rows (from the parts' metadata)."""
        return self.index().select(pl.len()).collect().item()

    def columns(self) -> dict[str, np.ndarray]:
        """Every column and offsets array over the committed rows, memory-mapped."""
        n = len(self)
        out = {}
        for group, cols in self.groups.items():
            if group is None:
                end = n
            else:
                off = np.memmap(self.root / f"{group}.bin", np.int64, "r", shape=(n + 1,)) if n else np.zeros(1, np.int64)
                out[group], end = off, int(off[-1])
            for name, (dtype, shape) in cols.items():
                out[name] = (np.memmap(self.root / f"{name}.bin", dtype, "r", shape=(end, *shape)) if end
                             else np.zeros((0, *shape), dtype))
        return out

    def found(self, smiles: pl.Series) -> pl.DataFrame:
        """The index entries (smiles, row) of those of `smiles` the cache holds: a streaming semi join, so the
        index is read in morsels against a hash table of `smiles` only. In memory, the join loads the whole index
        (+14.6 GB at graph_drawn's 91.7M rows, 3.5 s); streaming it, +3.9 GB, 1.2 s (1.86M SMILES; an `is_in`
        filter: +4.2 GB, 102 s)."""
        want = smiles.unique().to_frame("smiles").lazy()
        return self.index().join(want, on="smiles", how="semi").collect(engine="streaming")

    def rows(self, smiles: pl.Series, workers: int = 20, chunk: int = 4096, commit_rows: int = 1 << 20) -> np.ndarray:
        """Cache row of every entry of `smiles`, computing those not cached yet."""
        want = smiles.unique()
        found = self.found(want)
        if len(found) < len(want):  # checked again under the lock, so a run needing nothing new never waits on one
            with locked(self.root / "lock"):
                found = self.found(want)
                todo = sorted(set(want.to_list()) - set(found["smiles"].to_list()))
                if todo:
                    n = len(self)
                    self._append(todo, n, workers, chunk, commit_rows, *self.plan(todo, chunk, workers))
                    found = pl.concat([found, pl.DataFrame({"smiles": todo, "row": np.arange(n, n + len(todo))},
                                                           schema=found.schema)])
        rows = smiles.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
        assert rows.null_count() == 0
        return rows.to_numpy()

    def plan(self, smiles: list[str], chunk: int, workers: int) -> tuple[Callable | None, list | None]:
        """How `rows` computes the records of `smiles` it appends: (compute, one task per chunk) as `extend` takes
        them, or (None, None) for `compute_chunk` over the SMILES. A cache that derives its records from another
        store's (`casmi.molstore.mol_cache`) resolves them here, once, and hands workers what to read."""
        return None, None

    def extend(self, smiles: list[str], compute: Callable, tasks: list, chunk: int, workers: int = 20,
               commit_rows: int = 1 << 20) -> np.ndarray:
        """Appends `smiles`, in this order, as rows `len(self)` on: a store whose rows follow another's order (a
        database's rows first). The rows of chunk i (`smiles[i * chunk:(i + 1) * chunk]`) are `compute(tasks[i])`,
        which returns what `compute_chunk` returns for those SMILES (and must equal it: the cache's later rows are
        `compute_chunk`'s); a task can carry what spares recomputing them. None of `smiles` may be cached already.
        Returns their rows."""
        assert len(tasks) == -(-len(smiles) // chunk)
        with locked(self.root / "lock"):
            n = len(self)
            if n:
                assert self.found(pl.Series(smiles, dtype=pl.String)).is_empty(), f"{self.root.name}: some SMILES are cached already"
            self._append(smiles, n, workers, chunk, commit_rows, compute, tasks)
        return np.arange(n, n + len(smiles))

    def _append(self, smiles: list[str], n: int, workers: int, chunk: int, commit_rows: int,
                compute: Callable | None = None, tasks: list | None = None) -> None:
        (self.root / "index").mkdir(parents=True, exist_ok=True)
        ends, sizes = {}, {}  # per group its committed entries; per file its committed bytes
        for group, cols in self.groups.items():
            if group is None:
                ends[group] = n
            else:
                path = self.root / f"{group}.bin"
                ends[group] = int(np.fromfile(path, np.int64, count=1, offset=8 * n)[0]) if n else 0
                sizes[group] = 8 * (n + 1)
            for name, (dtype, shape) in cols.items():
                sizes[name] = ends[group] * dtype.itemsize * int(np.prod(shape))
        pending: list[str] = []
        with ExitStack() as stack:
            streams = {k: stack.enter_context(open(self.root / f"{k}.bin", "ab")) for k in sizes}
            for k, f in streams.items():  # drop rows of an interrupted append (and start offsets with 0)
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
            if tasks is None:
                results = _imap(self.compute_chunk, smiles, workers, chunk, self.root.name)
            else:
                results = _imap_tasks(compute, tasks, workers, self.root.name)
            for start, (values, lengths) in zip(starts, results, strict=True):
                rows = len(smiles[start : start + chunk])
                for group, cols in self.groups.items():  # a malformed chunk would corrupt every later row
                    entries = rows if group is None else int(np.sum(lengths[group]))
                    assert group is None or len(lengths[group]) == rows
                    assert all(len(values[name]) == entries for name in cols), f"{self.root.name}: malformed chunk"
                for group, cols in self.groups.items():
                    for name, (dtype, _) in cols.items():
                        streams[name].write(np.ascontiguousarray(values[name], dtype).tobytes())
                    if group is not None:
                        lens = np.asarray(lengths[group], np.int64)
                        streams[group].write((ends[group] + np.cumsum(lens)).tobytes())
                        ends[group] += int(lens.sum())
                pending.extend(smiles[start : start + chunk])
                if len(pending) >= commit_rows:
                    commit()
            if pending:
                commit()


def _fingerprint_columns(fingerprint_chunk: Callable, smiles: list[str]) -> tuple[dict, dict]:
    idx, val, lens = fingerprint_chunk(smiles)
    return {"idx": idx, "val": val}, {"off": lens}


class FingerprintCache(CSRCache):
    """Sparse fingerprints keyed by SMILES: one CSR group of feature indices `idx` and counts `val` (absent
    for bit fingerprints, `val_dtype=None`) sharing the row offsets `off`."""

    def __init__(self, root: Path, fingerprint_chunk: Callable, idx_dtype=np.uint16, val_dtype=np.uint8):
        # fingerprint_chunk: chunk of SMILES -> (idx, val or None, lengths)
        columns = {"idx": (idx_dtype, ())} | ({} if val_dtype is None else {"val": (val_dtype, ())})
        super().__init__(root, partial(_fingerprint_columns, fingerprint_chunk), {"off": columns})

    def arrays(self) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """(idx, val, off) of the committed rows, memory-mapped; val is None for bit fingerprints."""
        cols = self.columns()
        return cols["idx"], cols.get("val"), cols["off"]
