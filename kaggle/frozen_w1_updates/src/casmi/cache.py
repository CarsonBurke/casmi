"""Deterministic per-structure values computed once ever and shared by every run (eval versions,
ablations, the test pipeline): a run computes only what no earlier run has.

  cached_values      small values per string key (metric keys, identities, edit products)
  CSRCache           variable-length records (CSR column groups) in an append-only memory-mapped store,
                     looked up through a memory-mapped sorted hash of its keys (`KeyIndex`)
  FingerprintCache   sparse fingerprints in a CSRCache (tens of millions of rows)
  file_arrays        arrays derived from one file, computed once per version of it
  read_ahead         asynchronous read-ahead of entries of a memory-mapped array (random_access: nothing else read ahead)

Every cache holds RDKit output, so all live under one directory per RDKit version (`CACHE`); a cache
whose values also depend on our own code carries that code's identity in its name.

All are append-only sets of immutable parquet parts. A part is written under a temporary name and
renamed into place, so a reader (which takes no lock) sees whole parts only, and a crash leaves at
most a stray temporary file. `cached_values` writers take no lock (concurrent duplicates resolve to the
oldest part); index and array writers serialise on a lock file.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import shutil
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import rdkit
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
_CACHE_BASE = Path(os.environ["CASMI_CACHE_ROOT"]) if os.environ.get("CASMI_CACHE_ROOT") else ROOT / "data/cache"
CACHE = _CACHE_BASE / f"rdkit-{rdkit.__version__}"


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


def _lookup(root: Path, schema: dict, key: str, want: pl.Series) -> pl.DataFrame:
    """The parts' rows whose `key` is in `want`, read one record batch at a time, so the peak is one batch plus the
    found rows (a polars join over the scanned parts held +3.5 GB for 67k of the 20M metric keys). Membership is
    built once: the wanted keys' sorted 64-bit hashes, binary-searched per batch (a per-batch `is_in` rebuilds its
    hash set every batch: 359 s for 1M wanted keys over the 71M identities). Hash collisions are removed by one exact
    `is_in` over the found rows."""
    hashes = np.unique(want.hash().to_numpy())
    found = []
    if not len(hashes):
        return pl.DataFrame(schema=schema)
    for path in sorted(root.glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=list(schema), batch_size=1 << 18):
            h = pl.from_arrow(batch.column(key)).hash().to_numpy()
            at = np.minimum(np.searchsorted(hashes, h), len(hashes) - 1)
            hit = np.flatnonzero(hashes[at] == h)
            if len(hit):
                found.append(pl.from_arrow(batch.take(pa.array(hit))).select(list(schema)).cast(schema))
    if not found:
        return pl.DataFrame(schema=schema)
    # A key that more than one part holds (parts written outside the lock, or merged caches) is read from the
    # oldest part, so callers joining on `key` get one row a key.
    return pl.concat(found).filter(pl.col(key).is_in(want.implode())).unique(key, keep="first", maintain_order=True)


def _imap(fn: Callable, items: list, workers: int, chunk: int, desc: str) -> Iterator:
    return _imap_tasks(fn, [items[i : i + chunk] for i in range(0, len(items), chunk)], workers, desc)


def _imap_tasks(fn: Callable, tasks: list, workers: int, desc: str) -> Iterator:
    if workers == 0:
        yield from map(fn, tasks)
        return
    with mp.get_context("forkserver").Pool(workers) as pool:
        # Rows commit in input order. Keep a small window so a slow chunk or
        # an fsync cannot leave every completed record buffered in the parent.
        pending = deque()
        with tqdm(total=len(tasks), desc=desc) as progress:
            for task in tasks:
                pending.append(pool.apply_async(fn, (task,)))
                if len(pending) == workers * 2:
                    yield pending.popleft().get()
                    progress.update()
            while pending:
                yield pending.popleft().get()
                progress.update()


def cached_values(root: Path, keys: list[str], compute: Callable[[list[str]], list[tuple]], schema: dict,
                  workers: int, chunk: int = 512, key: str = "smiles") -> pl.DataFrame:
    """(key, *schema) for every distinct entry of `keys` (SMILES unless the caller encodes more).

    Missing ones are computed by `compute` (a picklable function from a chunk of keys to one tuple per
    key) and added to the cache directory `root` as a new part. Only the requested rows are loaded, a record batch at a
    time (`_lookup`), one row per key."""
    schema = {key: pl.String, **schema}
    want = pl.DataFrame({key: keys}, schema={key: pl.String}).unique()
    # No lock: parts are renamed into place whole, so lookups see complete parts only, and a key that two
    # concurrent runs both compute lands in two parts, which `_lookup` resolves to the oldest. A lock held
    # across `compute` would serialise every run extending this cache behind the slowest one.
    root.mkdir(parents=True, exist_ok=True)
    found = _lookup(root, schema, key, want[key])
    todo = sorted(want.join(found.select(key), on=key, how="anti")[key].to_list())
    if todo:
        rows = [r for part in _imap(compute, todo, workers, chunk, root.name) for r in part]
        new = pl.DataFrame([(k, *r) for k, r in zip(todo, rows, strict=True)], schema=schema, orient="row")
        write_part(new, root / f"{time.time_ns():020d}.parquet")
        found = pl.concat([found, new])
    return found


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


def key_hashes(keys: list[str]) -> np.ndarray:
    """(n, 2) uint64: the 128-bit BLAKE2b digest of each key's UTF-8 bytes, as (primary, check) halves. Stable across
    processes and library versions (unlike `pl.Expr.hash`), so it can be stored. Two keys share both halves with
    probability ~n / 2**128 per lookup: nil at any store size, so equal digests are equal keys."""
    digest = b"".join(hashlib.blake2b(k.encode(), digest_size=16).digest() for k in keys)
    return np.frombuffer(digest, "<u8").reshape(-1, 2) if keys else np.zeros((0, 2), np.uint64)


KEY_HASH = "blake2b-128"
KEY_ARRAYS = ("hash", "check", "row")  # sorted by hash: digest halves and the key's row


def _hash_row_group(task: tuple[str, int, int]) -> np.ndarray:
    """`key_hashes` of one row group of an index part, whose rows must start at `first` and follow in order."""
    import pyarrow.parquet as pq

    path, group, first = task
    table = pq.ParquetFile(path).read_row_group(group, columns=["smiles", "row"])
    assert (table.column("row").to_numpy() == np.arange(first, first + table.num_rows)).all(), f"{path}: rows out of order"
    return key_hashes(table.column("smiles").to_pylist())


def merge_sorted(old: dict[str, np.ndarray], new: dict[str, np.ndarray], out: Path, chunk: int = 1 << 22) -> None:
    """Writes `old` and `new` (each `KEY_ARRAYS`, sorted by hash; `old` typically memory-mapped) merged and sorted
    by hash to `out`/<name>.npy, `chunk` entries of `old` at a time: memory is `new` plus a chunk, whatever the
    size of `old`."""
    n, m = len(old["hash"]), len(new["hash"])
    pos = np.searchsorted(old["hash"], new["hash"], side="right")  # where each new entry goes among the old
    dst = {k: np.lib.format.open_memmap(out / f"{k}.npy", "w+", old[k].dtype if n else new[k].dtype, (n + m,))
           for k in KEY_ARRAYS}
    at = 0
    for a in range(0, max(n, 1), chunk):
        b = min(a + chunk, n)
        lo, hi = np.searchsorted(pos, [a, b], side="left") if b < n else (np.searchsorted(pos, a, side="left"), m)
        for k in KEY_ARRAYS:
            merged = np.insert(np.asarray(old[k][a:b]), pos[lo:hi] - a, new[k][lo:hi])
            dst[k][at:at + len(merged)] = merged
        at += b - a + hi - lo
    assert at == n + m
    for a in dst.values():
        a.flush()
        with open(a.filename, "rb+") as f:
            os.fsync(f.fileno())


class KeyIndex:
    """A `CSRCache`'s keys as a memory-mapped sorted hash (`key_hashes`) over its first `rows` rows, the prefix
    its index parts held when the hash was written: <root>/keys/<rows>/{hash,check,row}.npy and keys.json.
    Lookups binary-search it, so memory is the query's, not the cache's. Rows past the prefix (parts committed
    since) are found in those parts. Written by `CSRCache` appends (`refresh`), under the cache's lock; each
    version is a new directory renamed into place, so a reader (no lock) sees a whole one; an older version is
    renamed out of the versions' glob before it is deleted, so no reader meets a part-deleted one (a reader that has
    one open keeps reading it). A version a reader cannot read is not used: lookups then join every part."""

    def __init__(self, root: Path):
        self.root = root / "keys"

    def versions(self) -> list[Path]:
        return sorted(p for p in self.root.glob("[0-9]*") if p.is_dir()) if self.root.exists() else []

    def open(self, generation: str | None) -> tuple[int, dict[str, np.ndarray] | None]:
        """(rows covered, arrays) of the newest version written for `generation`, or (0, None) when there is none
        it can read."""
        for _ in range(3):  # a writer may retire a version between listing and opening it
            versions = self.versions()
            if not versions:
                return 0, None
            try:
                meta = json.loads((versions[-1] / "keys.json").read_text())
                if meta["generation"] != generation or meta["hash"] != KEY_HASH:
                    return 0, None
                return meta["rows"], {k: np.load(versions[-1] / f"{k}.npy", mmap_mode="r") for k in KEY_ARRAYS}
            except FileNotFoundError:
                continue
            except (ValueError, KeyError, OSError) as e:  # unreadable (a crash without durable contents): not used
                print(f"{versions[-1]}: unreadable key index ({e!r}); joining every index part", flush=True)
                return 0, None
        return 0, None

    def retire(self, version: Path) -> None:
        """Removes `version`: renamed out of the versions' glob first, so a reader never meets it half deleted."""
        gone = self.root / f".old-{version.name}-{time.time_ns()}"
        os.replace(version, gone)
        shutil.rmtree(gone)

    def lookup(self, arrays: dict[str, np.ndarray], keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """(positions in `keys`, rows) of the keys the index holds."""
        q = key_hashes(keys)
        h = arrays["hash"]
        lo = np.searchsorted(h, q[:, 0], side="left")
        hi = np.searchsorted(h, q[:, 0], side="right")
        one = np.flatnonzero(hi - lo == 1)
        ok = np.asarray(arrays["check"][lo[one]]) == q[one, 1]
        pos, rows = [one[ok]], [np.asarray(arrays["row"][lo[one[ok]]])]
        for i in np.flatnonzero(hi - lo > 1).tolist():  # keys sharing a primary half: compare the check halves
            run = np.flatnonzero(np.asarray(arrays["check"][lo[i]:hi[i]]) == q[i, 1])
            if len(run):
                pos.append(np.array([i]))
                rows.append(np.asarray(arrays["row"][lo[i] + run[:1]]))
        return np.concatenate(pos), np.concatenate(rows).astype(np.int64)

    def refresh(self, parts: list[Path], rows: int, generation: str, workers: int, batch: int = 1 << 24) -> None:
        """Extends the newest version over every part in `parts` (the cache's index parts, in row order, each named
        by its first row; `rows` committed in all), merging the parts of about `batch` new keys at a time. Keys are
        hashed one parquet row group a task (`workers` processes); memory is ~48 B a key of a batch (its arrays,
        sort order and one permuted copy) plus a merge chunk; the caller holds the cache's lock."""
        covered, arrays = self.open(generation)
        first = np.array([int(p.stem) for p in parts] + [rows], np.int64)
        assert first[0] == 0 and (np.diff(first) > 0).all(), f"{self.root}: parts are not named by their first row"
        todo = [i for i in range(len(parts)) if first[i] >= covered]
        assert not todo or first[todo[0]] == covered, f"{self.root}: the key index ends inside a part"
        if not todo:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        for stale in [*self.root.glob(".tmp-*"), *self.root.glob(".old-*")]:  # an interrupted refresh or removal
            shutil.rmtree(stale)
        if arrays is None:  # versions of another generation or hash, or unreadable, are not extended: replaced
            for old in self.versions():
                self.retire(old)
        groups, start = [], todo[0]
        for i in todo:
            if first[i + 1] - first[start] >= batch or i == todo[-1]:
                groups.append([parts[j] for j in range(start, i + 1)])
                start = i + 1
        import pyarrow.parquet as pq

        for group in groups:
            tasks = []
            for path in group:
                start, meta = int(path.stem), pq.ParquetFile(path).metadata
                for g in range(meta.num_row_groups):
                    tasks.append((str(path), g, start))
                    start += meta.row_group(g).num_rows
            n = start - covered
            q = np.empty((n, 2), np.uint64)
            at = 0
            for d in (_imap_tasks(_hash_row_group, tasks, min(workers, len(tasks)), self.root.name)
                      if workers > 1 and len(tasks) > 1 else map(_hash_row_group, tasks)):
                q[at:at + len(d)] = d
                at += len(d)
            assert at == n
            order = np.argsort(q[:, 0], kind="stable")
            new = {"hash": q[order, 0], "check": q[order, 1], "row": covered + order.astype(np.int64)}
            del q, order
            covered += n
            tmp = self.root / f".tmp-{covered:012d}"
            tmp.mkdir()
            empty = {k: np.zeros(0, new[k].dtype) for k in KEY_ARRAYS}
            merge_sorted(arrays if arrays is not None else empty, new, tmp)
            with open(tmp / "keys.json", "w") as f:
                f.write(json.dumps({"rows": covered, "generation": generation, "hash": KEY_HASH}))
                f.flush()
                os.fsync(f.fileno())
            _fsync_dir(tmp)
            os.replace(tmp, self.root / f"{covered:012d}")
            _fsync_dir(self.root)
            for old in self.versions()[:-1]:  # one version on disk between batches
                self.retire(old)
            arrays = {k: np.load(self.root / f"{covered:012d}" / f"{k}.npy", mmap_mode="r") for k in KEY_ARRAYS}


# Columns of a `CSRCache` by the row offsets they share (None: exactly one entry per row, no offsets):
# per column its dtype and the shape of one entry.
Groups = dict[str | None, dict[str, tuple[np.dtype, tuple[int, ...]]]]


def wait_ready_marker(env_var: str, label: str, timeout_s: float = 3600.0) -> bool:
    """Wait for an atomic JSON readiness sentinel named by `env_var` (`{"ok": true, ...}`).

    Returns True if `env_var` is unset or the marker reported `ok=True`; returns False on failure/timeout.
    """
    wait_path = os.environ.get(env_var)
    if not wait_path:
        return True
    marker = Path(wait_path)
    t0 = time.monotonic()
    logged = False
    while not marker.is_file():
        if not logged:
            print(f"{label}: waiting for background localization to finish...", flush=True)
            logged = True
        if time.monotonic() - t0 > timeout_s:
            print(f"{label}: wait timed out after {timeout_s:.0f}s", flush=True)
            return False
        time.sleep(0.25)
    try:
        info = json.loads(marker.read_text())
        ok = bool(info.get("ok"))
    except (OSError, ValueError):
        return False
    if logged:
        print(f"{label}: ready after {time.monotonic() - t0:.1f}s wait (ok={ok})", flush=True)
    return ok


def wait_inverse_catalogue(timeout_s: float = 1800.0) -> Path | None:
    """Return local inverse catalogue root once any async background mirror (`CASMI_INVERSE_CATALOGUE_WAIT`) finishes."""
    source = os.environ.get("CASMI_INVERSE_CATALOGUE")
    if not source:
        return None
    wait_path = os.environ.get("CASMI_INVERSE_CATALOGUE_WAIT")
    if wait_path:
        marker = Path(wait_path)
        t0 = time.monotonic()
        logged = False
        while not marker.is_file():
            if not logged:
                print("inverse catalogue: waiting for background mirror to finish...", flush=True)
                logged = True
            if time.monotonic() - t0 > timeout_s:
                print(f"inverse catalogue: wait timed out after {timeout_s:.0f}s; computing locally", flush=True)
                return None
            time.sleep(0.25)
        try:
            info = json.loads(marker.read_text())
            if not info.get("ok"):
                return None
        except (OSError, ValueError):
            return None
        if logged:
            print(f"inverse catalogue: mirror ready after {time.monotonic() - t0:.1f}s wait", flush=True)
    root = Path(source)
    return root if root.is_dir() else None


class CSRCache:
    """Append-only memory-mapped records keyed by SMILES, as CSR column groups.

    Layout: per column `<column>.bin` (its entries, back to back), per group with offsets `<offsets>.bin`
    (int64 row offsets into the group's columns, n + 1 of them) and index/*.parquet (smiles, row), one part per
    commit named by its first row. Rows are written and synced before the part that indexes them, so the index
    is the commit record: bytes beyond it (an interrupted append) are truncated by the next append. keys/ holds
    the index's sorted hash (`KeyIndex`), which lookups read; parts written since are its tail, and an append
    merges a tail of `KEY_TAIL` rows or more into it. `compute_chunk` (picklable) maps
    a chunk of SMILES to every column's entries, concatenated in order, and each group's row lengths.
    """

    INDEX_SCHEMA = {"smiles": pl.String, "row": pl.Int64}
    KEY_TAIL = 1 << 21  # rows past the key index that an append merges into it (bounds what lookups join)
    LOOKUP_CHUNK = 1 << 20  # keys hashed at a time by `found`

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

    def index_parts(self) -> list[Path]:
        return sorted((self.root / "index").glob("*.parquet"))

    def found(self, smiles: pl.Series) -> pl.DataFrame:
        """The index entries (smiles, row) of those of `smiles` the cache holds. The rows the key index covers are
        found by binary search in its memory-mapped hash; the parts committed since by a join with those parts
        only (fewer than `KEY_TAIL` rows after any append). Memory is the query's and the tail's, whatever the
        cache's size; a join over the whole index took +3.6 GB at molgraph's 47.8M rows and +9.6 GB at
        graph_drawn's 98.6M (`data/tmp/cache_index_20261119`)."""
        want = smiles.unique()
        keys = KeyIndex(self.root)
        covered, arrays = keys.open(self.generation())
        parts = self.index_parts()
        out = []
        if arrays is not None:
            stems = [int(p.stem) for p in parts]
            assert covered in stems or covered == stems[-1] + pl.scan_parquet(parts[-1]).select(pl.len()).collect().item(), \
                f"{self.root}: the key index covers rows the index does not hold"
            for lo in range(0, len(want), self.LOOKUP_CHUNK):  # keys as Python strings a chunk at a time
                part = want.slice(lo, self.LOOKUP_CHUNK)
                pos, rows = keys.lookup(arrays, part.to_list())
                out.append(pl.DataFrame({"smiles": part.gather(pos), "row": rows}, schema=self.INDEX_SCHEMA))
        tail = [p for p in parts if int(p.stem) >= covered]
        if tail:
            out.append(pl.scan_parquet(tail).join(want.to_frame("smiles").lazy(), on="smiles", how="semi")
                       .collect(engine="streaming"))
        return pl.concat(out) if out else pl.DataFrame(schema=self.INDEX_SCHEMA)

    def refresh_keys(self, workers: int = 8, min_tail: int | None = None) -> None:
        """Merges the parts past the key index into it when they hold `min_tail` rows or more (default `KEY_TAIL`;
        0 builds or completes it now). Takes the cache's lock."""
        with locked(self.root / "lock"):
            self._refresh_keys(workers, self.KEY_TAIL if min_tail is None else min_tail)

    def _refresh_keys(self, workers: int, min_tail: int) -> None:
        generation = self.generation()
        if generation is None:
            return
        keys = KeyIndex(self.root)
        covered, _ = keys.open(generation)
        rows = len(self)
        if rows - covered >= max(min_tail, 1):
            keys.refresh(self.index_parts(), rows, generation, workers)

    def rows(self, smiles: pl.Series, workers: int = 20, chunk: int = 4096, commit_rows: int = 1 << 20) -> np.ndarray:
        """Cache row of every entry of `smiles`, computing those not cached yet, in at most `workers` processes and
        no more than the CPUs this process may run on (more only add memory: Kaggle's kernel has 4, and the inverse
        scorer's calls take the default)."""
        workers = max(1, min(workers, len(os.sched_getaffinity(0))))
        want = smiles.unique()
        found = self.found(want)
        if len(found) < len(want):  # checked again under the lock, so a run needing nothing new never waits on one
            with locked(self.root / "lock"):
                found = self.found(want)
                todo = sorted(set(want.to_list()) - set(found["smiles"].to_list()))
                if todo:
                    n = len(self)
                    cat_root = wait_inverse_catalogue()
                    if cat_root is not None and self.root.name in {"fp_morgan3-4096_ap2048_tt1024", "molgraph_a9_b3_max128",
                                                      "morgan2-2048"}:
                        from casmi.inverse.catalogue import MORGAN, plan, plan_morgan

                        workers = min(workers, 8)
                        if self.root.name == MORGAN:
                            todo, prepared = plan_morgan(self, todo, chunk, workers, cat_root)
                        else:
                            prepared = plan(self, todo, chunk, workers, cat_root)
                    else:
                        prepared = self.plan(todo, chunk, workers)
                    self._append(todo, n, workers, chunk, commit_rows, *prepared)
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
                        streams[name].write(np.ascontiguousarray(values[name], dtype))
                    if group is not None:
                        lens = np.asarray(lengths[group], np.int64)
                        streams[group].write((ends[group] + np.cumsum(lens)).tobytes())
                        ends[group] += int(lens.sum())
                pending.extend(smiles[start : start + chunk])
                if len(pending) >= commit_rows:
                    commit()
            if pending:
                commit()
        self._refresh_keys(min(workers, 8), self.KEY_TAIL)

    @contextmanager
    def stream_writer(self, workers: int, commit_rows: int = 1 << 20):
        """Context manager yielding `write(smiles_chunk, values, lengths)` under the cache's lock.

        Enables a single fused worker pool (`casmi.stage1_fast.prepopulate_stage1_caches`) to stream
        records into multiple `CSRCache` stores simultaneously without re-parsing SMILES or re-hashing keys.
        """
        with locked(self.root / "lock"):
            n = len(self)
            (self.root / "index").mkdir(parents=True, exist_ok=True)
            ends, sizes = {}, {}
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
            wrote_any = False
            with ExitStack() as stack:
                streams = {k: stack.enter_context(open(self.root / f"{k}.bin", "ab")) for k in sizes}
                for k, f in streams.items():
                    f.truncate(sizes[k])

                def commit() -> None:
                    nonlocal n
                    if not pending:
                        return
                    for f in streams.values():
                        f.flush()
                        os.fsync(f.fileno())
                    write_part(pl.DataFrame({"smiles": pending, "row": np.arange(n, n + len(pending))}, schema=self.INDEX_SCHEMA),
                               self.root / "index" / f"{n:012d}.parquet")
                    n += len(pending)
                    pending.clear()

                def write(chunk_smiles: list[str], values: dict, lengths: dict) -> None:
                    nonlocal wrote_any
                    rows = len(chunk_smiles)
                    if not rows:
                        return
                    wrote_any = True
                    for group, cols in self.groups.items():
                        entries = rows if group is None else int(np.sum(lengths[group]))
                        assert group is None or len(lengths[group]) == rows
                        assert all(len(values[name]) == entries for name in cols), f"{self.root.name}: malformed chunk"
                    for group, cols in self.groups.items():
                        for name, (dtype, _) in cols.items():
                            streams[name].write(np.ascontiguousarray(values[name], dtype))
                        if group is not None:
                            lens = np.asarray(lengths[group], np.int64)
                            streams[group].write((ends[group] + np.cumsum(lens)).tobytes())
                            ends[group] += int(lens.sum())
                    pending.extend(chunk_smiles)
                    if len(pending) >= commit_rows:
                        commit()

                yield write
                if pending:
                    commit()
            if wrote_any:
                self._refresh_keys(min(workers, 8), self.KEY_TAIL)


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


def main() -> None:
    """python -m casmi.cache keys ROOT...: build or complete the key index of each `CSRCache` at ROOT."""
    import argparse

    from casmi.usage import Scope, process

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("cmd", choices=["keys"])
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    reports = {}
    for root in args.roots:
        with Scope() as scope:
            t = time.time()
            cache = CSRCache(root, None, {})
            cache.refresh_keys(args.workers, min_tail=0)
        reports[root.name] = {"rows": len(cache), "wall_s": time.time() - t, "scope": scope.report(), "main": process()}
        print(root.name, json.dumps({k: reports[root.name][k] for k in ("rows", "wall_s")}),
              reports[root.name]["scope"]["anon_peak_gb"], flush=True)
    if args.report:
        args.report.write_text(json.dumps(reports, default=str, indent=1))


if __name__ == "__main__":
    main()
