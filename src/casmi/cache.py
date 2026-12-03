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

All are append-only sets of immutable parts. A part is written under a temporary name, synced and
renamed into place, so a reader (which takes no lock) sees whole parts only, and a crash leaves at
most a stray temporary file. Writers serialise on a lock file per store; a `cached_values` key computed
by two runs at once keeps the first commit (`ValueStore`).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import shutil
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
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


def _default_cache_root(root: Path = ROOT) -> Path:
    """Resolve the shared cache root, avoiding empty shadow caches inside git worktrees.

    `CASMI_CACHE_ROOT` always wins (used by pytest for isolated temp caches). Otherwise, if `root`
    is a git worktree whose local `data` is not a symlink to the main repo, share the main repo's
    `data/cache` when present so worktrees never silently recompute cold RDKit stores.
    """
    env = os.environ.get("CASMI_CACHE_ROOT")
    if env:
        return Path(env)
    data_dir = root / "data"
    local_cache = data_dir / "cache"
    if not data_dir.is_symlink() and not local_cache.exists():
        git_marker = root / ".git"
        if git_marker.is_file():
            try:
                line = git_marker.read_text(encoding="utf-8").strip()
                if line.startswith("gitdir:"):
                    gd = Path(line.split(":", 1)[1].strip())
                    gd = (root / gd).resolve() if not gd.is_absolute() else gd.resolve()
                    if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                        main_cache = gd.parent.parent.parent / "data/cache"
                        if main_cache.is_dir():
                            return main_cache
            except OSError:
                pass
    return local_cache


# CASMI_CACHE_ROOT stands in for data/cache (the test suite points it at a private directory before anything imports
# casmi, so every module's cache paths, and every subprocess's, derive from it). Not resolved: a link stays a link.
CACHE = _default_cache_root(ROOT) / f"rdkit-{rdkit.__version__}"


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


def write_durable(text: str, path: Path) -> None:
    """Write `text` to `path` atomically and durably, as `write_part` does a part."""
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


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


class _Indexed:
    """`fn` of an (index, task) pair, returning the index with the result: what `_imap_tasks` hands its pool."""

    def __init__(self, fn: Callable):
        self.fn = fn

    def __call__(self, item: tuple[int, object]) -> tuple[int, object]:
        return item[0], self.fn(item[1])


def _imap_tasks(fn: Callable, tasks: list, workers: int, desc: str, pool=None) -> Iterator:
    """`fn` of each task, in order, on `workers` processes: a pool started for the call, or `pool` (held by the
    caller across calls; `workers` is then its size).

    Tasks run in any order, one at a time a worker (`imap_unordered`, chunksize 1), and their results are yielded in
    input order from a reorder buffer: a slow task holds back only the yield, never the next submission. At most
    `4 x workers` tasks are submitted and not yet yielded, so a slow consumer (a commit, an fsync) bounds what the
    parent buffers."""
    if pool is None and (workers <= 1 or len(tasks) <= 1):  # a pool of one, or for one task, only adds a process start
        yield from map(fn, tasks)
        return
    window = threading.Semaphore(max(workers, 1) * 4)
    stopped = threading.Event()

    def fed():  # runs on the pool's task-feeding thread
        for item in enumerate(tasks):
            window.acquire()
            if stopped.is_set():  # the consumer left: feed no more, so a held pool's next call is not stuck behind
                return
            yield item

    with ExitStack() as stack:
        if pool is None:
            pool = stack.enter_context(mp.get_context("forkserver").Pool(workers))
        done, head = {}, 0
        try:
            with tqdm(total=len(tasks), desc=desc) as progress:
                for i, result in pool.imap_unordered(_Indexed(fn), fed(), chunksize=1):
                    done[i] = result
                    while head in done:
                        yield done.pop(head)
                        head += 1
                        window.release()
                        progress.update()
        finally:
            stopped.set()
            for _ in range(len(tasks)):  # wake the feeder wherever it waits
                window.release()


def file_arrays(root: Path, source: Path, compute: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Arrays derived from the file `source`, computed (`compute`) once per version of it (its size and
    modification time) and read back after, memory-mapped read-only: <root>/<source name>.<size>.<mtime ns>/<array>.npy. Whatever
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
    # Mapped, read-only: every process (and every concurrent job) shares the page cache instead of holding a private
    # copy (1.6 GB per inverse-training process, 1.7 GB per libmatch one).
    # Plain views of the maps: `np.memmap` slicing costs microseconds a call (`casmi.molstore.MolStore`).
    return {p.stem: np.asarray(np.load(p, mmap_mode="r")) for p in sorted(path.glob("*.npy"))}


def missing(want: pl.Series, found: pl.Series) -> list[str]:
    """The distinct entries of `want` (distinct already) not in `found`, sorted. Nothing to build when every one was
    found, the common case; otherwise a hash anti-join in polars. Two Python sets of every key (about 350 B a key: 10
    GB at a 30M-SMILES pool) were built on every lookup before."""
    if found.len() >= want.len():
        return []
    return want.filter(~want.is_in(found.implode())).sort().to_list()


def not_held(store: KeyedStore, keys: list[str], n: int) -> pl.Series:
    """Per entry of `keys`, whether `store` (holding `n` rows) lacks it: a mask, without a Python set of the held."""
    given = pl.Series("smiles", keys, dtype=pl.String)
    if not n:
        return pl.Series(np.ones(len(keys), bool))
    return ~given.is_in(store.found(given)["smiles"].implode())


def random_access(array: np.ndarray) -> None:
    """Tells the kernel a memory-mapped `array` is read at random (`madvise(MADV_RANDOM)`), so a page fault
    reads its page alone and not megabytes around it, which a random reader never uses (and, of a store
    larger than memory, evicts what it does). For a reader that announces its reads (`read_ahead`). Nothing
    for an array that is not a map."""
    mapped = getattr(array, "_mmap", None)
    if isinstance(array, np.memmap) and mapped is not None:
        mapped.madvise(mmap.MADV_RANDOM)
        if array.mode == "r":  # unmapping a private ('c') map's page would drop its writes (`release_random`)
            _RANDOM.add(mapped)


_RANDOM: weakref.WeakSet = weakref.WeakSet()  # this process's read-only maps advised random (`release_random`)


def release_random() -> None:
    """Unmaps from this process every page of its read-only maps read at random (`random_access`), one
    `madvise(MADV_DONTNEED)` a map: the pages stay in the page cache, a later read of one a minor fault, but the
    process stops holding them. A reader calls it when done with a batch's records. Otherwise each page it ever
    read stays mapped (a loader worker over a store larger than memory: gigabytes of resident clean pages a
    worker, measured 2.9 GB each over seven), and the kernel keeps a page that a process maps and touches longer
    than unmapped cache, while other processes' memory is reclaimed or swapped instead."""
    for mapped in list(_RANDOM):
        if not mapped.closed:
            mapped.madvise(mmap.MADV_DONTNEED)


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
# The most one `madvise(MADV_WILLNEED)` is relied on to read: the kernel truncates each call to about its read-ahead
# window and silently drops the rest (measured on this host, a cold 32 MiB span asked for in one call: 3-12% of it
# resident; in calls of 256 KiB, the devices' read_ahead_kb: all of it, at ~0.1 ms a call). Unsplit, a batch of a
# store read in row order (a candidate table's pack, its records in the order the reads take them) is one span of
# megabytes a column, nearly all of it then faulted in a page at a time.
READ_AHEAD_CHUNK = 256 << 10


def page_spans(first: np.ndarray, end: np.ndarray, gap: int = READ_AHEAD_GAP,
               chunk: int = READ_AHEAD_CHUNK) -> tuple[list[int], list[int]]:
    """Byte spans [first, end) (empty ones dropped) merged where they overlap or lie within `gap` bytes of each
    other, then cut into pieces of at most `chunk` bytes (`chunk` a multiple of the page), in order: what
    `read_ahead` asks for, one `madvise` a piece. A batch's records sit in a few runs of nearby rows (molecules and
    spectra in row order), so this is a few hundred calls where one a record is thousands, each a system call that
    may wait on the kernel's reclaim when memory is short."""
    keep = end > first
    first, end = np.asarray(first)[keep], np.asarray(end)[keep]
    if not len(first):
        return [], []
    o = np.argsort(first, kind="stable")
    first, end = first[o], end[o]
    reach = np.maximum.accumulate(end)
    new = np.r_[True, first[1:] > reach[:-1] + gap]
    at = np.flatnonzero(new)
    first, end = first[at], np.maximum.reduceat(end, at)
    pieces = -(-(end - first) // chunk)
    starts = np.repeat(first, pieces) + chunk * (np.arange(pieces.sum()) - np.repeat(np.cumsum(pieces) - pieces, pieces))
    return starts.tolist(), np.minimum(starts + chunk, np.repeat(end, pieces)).tolist()


def pread_into(fd: int, buf, offset: int) -> None:
    """Fills the writable buffer `buf` with `fd`'s bytes from `offset`: a read may return short (a mount's, or
    Linux's 2 GiB cap on one read), so it reads until full. EOFError if the file ends first. Releases the GIL, so
    a caller's threads keep many reads in flight (`page_spans` merges the ranges they read)."""
    view = memoryview(buf).cast("B")
    done = 0
    while done < len(view):
        got = os.preadv(fd, [view[done:]], offset + done)
        if got == 0:
            raise EOFError(f"fd {fd}: {len(view) - done} bytes short at {offset + done}")
        done += got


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


class KeyedStore:
    """Rows keyed by a string (a SMILES, or whatever a caller encodes), numbered in commit order: what a store's
    lookups and commits share. index/*.parquet holds (smiles, row), one part per commit named by its first row;
    a store writes and syncs a commit's records before the part that indexes them, so the index is the commit
    record. keys/ holds the index's sorted hash (`KeyIndex`), which lookups binary-search; parts written since are
    its tail, and a commit merges a tail of `KEY_TAIL` rows or more into it. Writers serialise on `<root>/lock`."""

    INDEX_SCHEMA = {"smiles": pl.String, "row": pl.Int64}
    KEY_TAIL = 1 << 21  # rows past the key index that an append merges into it (bounds what lookups join)
    LOOKUP_CHUNK = 1 << 20  # keys hashed at a time by `found`

    def __init__(self, root: Path):
        self.root = root

    def _index_part(self, keys: list[str] | pl.Series, n: int) -> None:
        """Commits rows `n`... as `keys` (their records already written and synced)."""
        (self.root / "index").mkdir(parents=True, exist_ok=True)
        write_part(pl.DataFrame({"smiles": keys, "row": np.arange(n, n + len(keys))}, schema=self.INDEX_SCHEMA),
                   self.root / "index" / f"{n:012d}.parquet")

    def index(self) -> pl.LazyFrame:
        return _parts(self.root / "index", self.INDEX_SCHEMA)

    def generation(self) -> str | None:
        """What identifies this cache's row numbers (`generation_of`)."""
        return generation_of(self.root)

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


def generation_of(root: Path) -> str | None:
    """What identifies the row numbers of the cache at `root`: its first index part (parts are immutable and rows
    only appended, so a row number holds for as long as that part is there; a rebuild writes another). None for an
    empty cache."""
    parts = sorted((Path(root) / "index").glob("*.parquet"))
    if not parts:
        return None
    stat = parts[0].stat()
    return f"{parts[0].stem}.{stat.st_size}.{stat.st_mtime_ns}"


class CSRCache(KeyedStore):
    """Append-only memory-mapped records keyed by SMILES, as CSR column groups (`KeyedStore`).

    Layout: per column `<column>.bin` (its entries, back to back), per group with offsets `<offsets>.bin`
    (int64 row offsets into the group's columns, n + 1 of them). Bytes beyond the index (an interrupted append) are
    truncated by the next append. `compute_chunk` (picklable) maps a chunk of SMILES to every column's entries,
    concatenated in order, and each group's row lengths; it is None for the shared structure stores, whose `rows` is
    `casmi.structure.featurise.ensure` (every record of theirs made in one place, from one parse a structure).
    """

    def __init__(self, root: Path, compute_chunk: Callable | None, groups: Groups):
        super().__init__(root)
        self.compute_chunk = compute_chunk
        self.groups = {g: {c: (np.dtype(d), tuple(s)) for c, (d, s) in cols.items()} for g, cols in groups.items()}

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
                todo = missing(want, found["smiles"])
                if todo:
                    n = len(self)
                    source = os.environ.get("CASMI_INVERSE_CATALOGUE")
                    if source and self.root.name == "morgan2-2048":  # the stores featurise makes copy theirs there
                        from casmi.inverse.catalogue import plan_morgan

                        workers = min(workers, 8)
                        self._append(todo, n, workers, chunk, commit_rows, *plan_morgan(self, todo, chunk, Path(source)))
                    else:
                        self._append(todo, n, workers, chunk, commit_rows)
                    found = pl.concat([found, pl.DataFrame({"smiles": todo, "row": np.arange(n, n + len(todo))},
                                                           schema=found.schema)])
        rows = smiles.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
        assert rows.null_count() == 0
        return rows.to_numpy()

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

    def add(self, smiles: list[str], values: dict[str, np.ndarray], lengths: dict[str, np.ndarray] | None = None) -> int:
        """Appends rows computed by the caller, outside the lock, for the `smiles` not held by the time the lock is
        taken (another run may have committed some meanwhile); a SMILES listed twice is added once, as its first row.
        `values[column]`: for a column of one entry a row, row i's entry at i; for a column of an offsets group, every
        row's entries back to back, `lengths[group][i]` of them for row i. Unlike `rows`, which computes under the
        lock, a run never waits on another run's computation, only on its commit; two runs may both compute a row,
        and the first to commit adds it. Returns the rows added."""
        with self.appending(smiles) as out:
            return out.write_new(smiles, values, lengths or {})

    @contextmanager
    def appending(self, expect: list[str] | None = None, commit_rows: int = 1 << 20, workers: int = 0
                  ) -> Iterator[Appender]:
        """An `Appender` for this cache, under its lock: chunks of rows written as they come, committed every
        `commit_rows` and when it closes (then the key index is refreshed, on `workers` processes). `expect`: the
        SMILES the caller may write (`Appender.write_new` skips those held already), looked up once."""
        with locked(self.root / "lock"):
            self._writable()
            out = Appender(self, expect, commit_rows)
            try:
                yield out
            finally:
                out.close()
            self._refresh_keys(min(workers, 8), self.KEY_TAIL)

    def _writable(self) -> None:
        """Raises if this cache must not be appended to now; called under the lock before every append (`appending`,
        `_append`). A cache whose layout can move under it (`casmi.molstore.GraphRecordCache`) checks it here."""

    def _append(self, smiles: list[str], n: int, workers: int, chunk: int, commit_rows: int,
                compute: Callable | None = None, tasks: list | None = None) -> None:
        """Appends `smiles` as rows `n` on (`n` is `len(self)`; the caller holds the lock), chunk i computed by
        `compute(tasks[i])`, or by `compute_chunk` over the SMILES."""
        self._writable()
        if tasks is None:
            results = _imap(self.compute_chunk, smiles, workers, chunk, self.root.name)
        else:
            results = _imap_tasks(compute, tasks, workers, self.root.name)
        out = Appender(self, None, commit_rows)
        assert out.n == n, f"{self.root.name}: rows were committed past {n}"
        try:
            for start, (values, lengths) in zip(range(0, len(smiles), chunk), results, strict=True):
                out.write(smiles[start : start + chunk], values, lengths)
        finally:
            out.close()
        self._refresh_keys(min(workers, 8), self.KEY_TAIL)


def _fsync_all(fds: list[int]) -> None:
    """fsyncs `fds` at once on threads (fsync releases the GIL; one after another, a commit of a store's five
    files cost .1-.2 s at the end of an append, with every worker idle)."""
    if len(fds) <= 1:
        for fd in fds:
            os.fsync(fd)
        return
    with ThreadPoolExecutor(len(fds)) as pool:
        list(pool.map(os.fsync, fds))


class Appender:
    """Rows appended to a `CSRCache` a chunk at a time, by one writer holding its lock (`CSRCache.appending`,
    `CSRCache._append`): each chunk's columns written to the files as it comes, the index part (the commit) written
    every `commit_rows` rows and on `close`. Opening drops the bytes of an interrupted append past the index."""

    def __init__(self, cache: CSRCache, expect: list[str] | None, commit_rows: int):
        self.cache, self.commit_rows = cache, commit_rows
        self.n = n = len(cache)
        self.held: set[str] = set()
        if expect is not None and n:
            self.held = set(cache.found(pl.Series(expect, dtype=pl.String))["smiles"].to_list())
        self.group_of = {name: g for g, cols in cache.groups.items() for name in cols}
        (cache.root / "index").mkdir(parents=True, exist_ok=True)
        self.ends, sizes = {}, {}  # per group its committed entries; per file its committed bytes
        for group, cols in cache.groups.items():
            if group is None:
                self.ends[group] = n
            else:
                path = cache.root / f"{group}.bin"
                self.ends[group] = int(np.fromfile(path, np.int64, count=1, offset=8 * n)[0]) if n else 0
                sizes[group] = 8 * (n + 1)
            for name, (dtype, shape) in cols.items():
                sizes[name] = self.ends[group] * dtype.itemsize * int(np.prod(shape))
        self.pending: list[str] = []
        self._stack = ExitStack()
        self.streams = {k: self._stack.enter_context(open(cache.root / f"{k}.bin", "ab"))  # noqa: SIM115 (the stack closes them)
                        for k in sizes}
        for k, f in self.streams.items():  # drop rows of an interrupted append (and start offsets with 0)
            f.truncate(sizes[k])

    def write(self, smiles: list[str], values: dict[str, np.ndarray], lengths: dict[str, np.ndarray]) -> None:
        """Appends a chunk: `smiles` (none held, none twice) and their columns, as `compute_chunk` gives them."""
        rows = len(smiles)
        for group, cols in self.cache.groups.items():  # a malformed chunk would corrupt every later row
            entries = rows if group is None else int(np.sum(lengths[group]))
            assert group is None or len(lengths[group]) == rows
            assert all(len(values[name]) == entries for name in cols), f"{self.cache.root.name}: malformed chunk"
        for group, cols in self.cache.groups.items():
            for name, (dtype, _) in cols.items():
                self.streams[name].write(np.ascontiguousarray(values[name], dtype))
            if group is not None:
                lens = np.asarray(lengths[group], np.int64)
                self.streams[group].write((self.ends[group] + np.cumsum(lens)).tobytes())
                self.ends[group] += int(lens.sum())
        self.pending.extend(smiles)
        if len(self.pending) >= self.commit_rows:
            self.commit()

    def write_new(self, smiles: list[str], values: dict[str, np.ndarray], lengths: dict[str, np.ndarray]) -> int:
        """`write` of the rows of `smiles` not held (by the cache when it was opened, of those `expect`ed, or written
        since), each once; the others' entries are dropped. Returns the rows written."""
        lengths = {g: np.asarray(v, np.int64) for g, v in lengths.items()}
        assert set(lengths) == set(self.cache.groups) - {None}, \
            f"{self.cache.root.name}: lengths for exactly the offsets groups"
        keep, listed = np.zeros(len(smiles), bool), set()
        for i, s in enumerate(smiles):  # held, or listed before: not added again
            if s not in self.held and s not in listed:
                keep[i] = True
                listed.add(s)
        new = [s for s, k in zip(smiles, keep, strict=True) if k]
        if not new:
            return 0
        if not keep.all():  # the entries of the rows kept (a copy only when some are dropped)
            values = {name: np.asarray(v)[keep if self.group_of[name] is None
                                          else np.repeat(keep, lengths[self.group_of[name]])]
                      for name, v in values.items()}
            lengths = {g: v[keep] for g, v in lengths.items()}
        self.write(new, values, lengths)
        self.held.update(new)  # only `write_new` reads `held`: `_append`'s plain writes keep no SMILES alive
        return len(new)

    def commit(self) -> None:
        """Syncs the rows written and writes the index part that commits them."""
        if not self.pending:
            return
        for f in self.streams.values():
            f.flush()
        _fsync_all([f.fileno() for f in self.streams.values()])
        pending, self.pending = self.pending, []  # an interrupt during the index part never commits these twice
        self.cache._index_part(pending, self.n)
        self.n += len(pending)

    def close(self) -> None:
        """Commits what is pending and closes the files (a failed append leaves its uncommitted bytes for the next
        append to drop)."""
        try:
            self.commit()
        finally:
            self._stack.close()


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


class ValueStore(KeyedStore):
    """Small values of a fixed schema per string key (`cached_values`' store), looked up in the query's time, not the
    store's: rows found through the key index (`KeyedStore`), their values read from memory-mapped Arrow IPC parts
    (values/<first row>.arrow, one per commit, written and synced before the index part that commits it) in
    zstd-compressed record batches of about `BATCH_BYTES` each, so a lookup decompresses the batches holding its rows
    and nothing else. The store's parquet scan took 26-35 s and 1.7 GB of reads
    for any lookup into the 83M identities, 1,000 keys or 50,000 (data/tmp/omni2_20261121/lookup_cost.py).

    Commits take the lock and keep the first commit of a key: two runs may both compute one, and the later one's
    row is dropped. A store first used where `cached_values`' old layout (<root>/*.parquet parts) is, imports
    those parts (their key column first, the schema's columns cast), and any written later by older code (`LEGACY`,
    the parts imported). An imported key held by two parts keeps two rows; `get` reads the first. Migrating a store
    of the 83M identities took 450 s, 279 CPU-s and 4.1 GB; it then held 3.8 GB (values 1.1, index 0.8, key index
    1.9) against the old 1.7 GB, and a warm lookup of 1,000 keys took 0.23 s, of 100,000 1.05 s (a cold one 12.5 s:
    the key index's and the parts' pages read in)."""

    LEGACY = "legacy.json"  # the old-layout parts imported, by name
    COMMIT_ROWS = 1 << 20  # a values part's rows at most, and its uncompressed bytes about
    COMMIT_BYTES = 1 << 29
    BATCH_BYTES = 1 << 16  # a values part's record batches, uncompressed (zstd on disk)

    def __init__(self, root: Path, schema: dict):
        if not schema:
            raise ValueError("a value store holds at least one value column")
        super().__init__(root)
        self.schema = schema

    def _conform(self, table: pa.Table) -> pl.DataFrame:
        """A part's values as this store's schema: its columns, cast. A part written under another schema (by
        older code, or imported under the first legacy part's, `main`) reads as the caller's wherever it casts."""
        return pl.from_arrow(table).select(list(self.schema)).cast(self.schema)

    def value_parts(self) -> list[Path]:
        return sorted((self.root / "values").glob("*.arrow"))

    def get(self, keys: pl.Series, key: str = "smiles") -> pl.DataFrame:
        """(`key`, *schema) of the distinct `keys` held, one row a key, in no particular order (`key` names the key
        column, which a value column may not; the index's own "smiles" may be a value column's name)."""
        assert key not in self.schema, f"key column {key!r} is also a value column"
        self._import_legacy()
        self._heal_keys()
        found = self.found(keys).sort("row").unique("smiles", keep="first", maintain_order=True)
        if found.is_empty():
            return pl.DataFrame(schema={key: pl.String, **self.schema})
        rows = found["row"].to_numpy()
        parts = self.value_parts()
        first = np.array([int(p.stem) for p in parts], np.int64)
        which = np.searchsorted(first, rows, side="right") - 1
        cuts = np.flatnonzero(np.diff(which)) + 1
        values = []
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(rows)], strict=True):
            part = int(which[lo])
            with pa.memory_map(str(parts[part])) as source:
                # One thread: a batch is tens of kB, and Arrow's pool costs ~1 ms a batch to decompress one in parallel
                # (0.2 ms on the calling thread, data/tmp/omni2_20261121/migtest).
                reader = pa.ipc.open_file(source, options=pa.ipc.IpcReadOptions(use_threads=False))
                per = int(reader.schema.metadata[b"rows_per_batch"])
                local = rows[lo:hi] - first[part]
                batch = local // per
                ends = np.r_[np.flatnonzero(np.diff(batch)) + 1, len(local)]
                taken = []
                for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True):  # each batch holding a row, decompressed once
                    i = int(batch[a])
                    taken.append(reader.get_batch(i).take(pa.array(local[a:b] - i * per)))
                values.append(self._conform(pa.Table.from_batches(taken, schema=reader.schema)))
        return found.select(pl.col("smiles").alias(key)).hstack(pl.concat(values))

    def _heal_keys(self) -> None:
        """Merges a tail of `KEY_TAIL` rows or more into the key index: what a commit does, which a crash between a
        legacy import's last commit and its merge left undone (every lookup would join the whole tail)."""
        parts = self.index_parts()
        if not parts:
            return
        rows = int(parts[-1].stem) + pq.ParquetFile(parts[-1]).metadata.num_rows  # parts are named by first row
        if rows - KeyIndex(self.root).open(self.generation())[0] >= self.KEY_TAIL:
            self.refresh_keys()

    def put(self, keys: list[str], values: pl.DataFrame) -> int:
        """Commits `values` (the schema's columns, row i for the distinct `keys[i]`) for the keys not held by the time
        the lock is taken. Returns the rows added."""
        assert len(keys) == values.height
        with locked(self._lock()):
            n = len(self)
            keep = not_held(self, keys, n)
            new = [k for k, ok in zip(keys, keep, strict=True) if ok]
            self._commit(new, values.filter(keep), n)
        return len(new)

    def _lock(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root / "lock"

    def _commit(self, keys: list[str] | pl.Series, values: pl.DataFrame, n: int, refresh: bool = True) -> int:
        """Appends rows `n`... (the caller holds the lock), parts of `COMMIT_ROWS` rows or about `COMMIT_BYTES`.
        Returns the next row."""
        (self.root / "values").mkdir(parents=True, exist_ok=True)
        table = values.select(list(self.schema)).cast(self.schema).to_arrow()
        step = int(np.clip(self.COMMIT_BYTES * max(table.num_rows, 1) // max(table.nbytes, 1), 1, self.COMMIT_ROWS))
        for lo in range(0, len(keys), step):
            chunk = table.slice(lo, step)
            # Batches of about `BATCH_BYTES` uncompressed, whatever a row weighs (45 B an identity, ~30 kB an
            # isomer list): a lookup decompresses the batches holding its rows, so about that much a row it asks for.
            per = int(np.clip(self.BATCH_BYTES * max(chunk.num_rows, 1) // max(chunk.nbytes, 1), 1, 1 << 16))
            path = self.root / "values" / f"{n:012d}.arrow"
            tmp = path.with_name(f".{path.name}.tmp")
            schema = chunk.schema.with_metadata({"rows_per_batch": str(per)})
            with (pa.OSFile(str(tmp), "wb") as sink,
                  pa.ipc.new_file(sink, schema, options=pa.ipc.IpcWriteOptions(compression="zstd")) as writer):
                for at in range(0, chunk.num_rows, per):  # exactly `per` rows a batch (the last fewer), whatever the chunking
                    columns = [c.combine_chunks() for c in chunk.slice(at, per).columns]
                    writer.write_batch(pa.record_batch(columns, schema=schema))
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp, path)
            _fsync_dir(path.parent)
            self._index_part(keys[lo:lo + step], n)
            n += chunk.num_rows
        if refresh:
            self._refresh_keys(8, self.KEY_TAIL)
        return n

    def _imported(self) -> list[str]:
        """The legacy parts imported (`LEGACY`); none where the manifest is unreadable (a crash before it was
        durable, by older code): its parts are imported again, rows held twice, the first read."""
        try:
            return json.loads((self.root / self.LEGACY).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _import_legacy(self) -> None:
        """Imports the old layout's parts not imported yet (see the class docstring), under the lock, conformed to
        the schema and gathered into commits of up to `COMMIT_ROWS` rows or `COMMIT_BYTES`: a lookup opens few
        parts, and the import holds about one commit (a part larger than that is read a commit's rows at a time)."""
        old = sorted(self.root.glob("*.parquet")) if self.root.exists() else []
        if not old or {p.name for p in old} <= set(self._imported()):
            return
        with locked(self._lock()):
            done = self._imported()
            n, pending, names = len(self), [], []

            def flush() -> int:  # the gathered rows as one commit, then the parts whole in them in the manifest (a
                # crash between re-imports them: rows held twice, the first read)
                if not pending:
                    return n
                table = pl.concat(pending)
                m = self._commit(table["key"], table.drop("key"), n, refresh=False)
                done.extend(names)
                write_durable(json.dumps(done), self.root / self.LEGACY)
                pending.clear()
                names.clear()
                return m

            for path in old:
                if path.name in done:
                    continue
                f = pq.ParquetFile(path)
                key = f.schema_arrow.names[0]
                for batch in f.iter_batches(batch_size=self.COMMIT_ROWS, columns=[key, *self.schema]):
                    part = self._conform(pa.Table.from_batches([batch])).insert_column(
                        0, pl.Series("key", batch.column(0), dtype=pl.String))
                    if pending and (sum(p.height for p in pending) + part.height > self.COMMIT_ROWS
                                    or sum(p.estimated_size() for p in pending) + part.estimated_size() > self.COMMIT_BYTES):
                        n = flush()
                    pending.append(part)
                names.append(path.name)
            flush()
            self._refresh_keys(8, self.KEY_TAIL)


def cached_values(root: Path, keys: list[str], compute: Callable[[list[str]], list[tuple]], schema: dict,
                  workers: int, chunk: int = 512, key: str = "smiles") -> pl.DataFrame:
    """(key, *schema) for every distinct entry of `keys` (SMILES unless the caller encodes more), one row a key.

    Missing ones are computed by `compute` (a picklable function from a chunk of keys to one tuple per key), outside
    the lock, and committed to the store at `root` (`ValueStore`); a lookup costs the keys it asks for."""
    store = ValueStore(root, schema)
    want = pl.Series(key, keys, dtype=pl.String).unique()
    if want.null_count():
        raise ValueError(f"{root.name}: a null key")
    found = store.get(want, key)
    todo = missing(want, found[key])
    if todo:
        rows = [r for part in _imap(compute, todo, workers, chunk, root.name) for r in part]
        new = pl.DataFrame([(k, *r) for k, r in zip(todo, rows, strict=True)], schema={key: pl.String, **schema},
                           orient="row")
        store.put(todo, new.drop(key))
        found = pl.concat([found, new])
    return found


def main() -> None:
    """python -m casmi.cache keys ROOT...: build or complete the key index of each `CSRCache` at ROOT.
    python -m casmi.cache values ROOT...: import each `cached_values` store's old-layout parts (`ValueStore`), so
    no run's first lookup pays for it."""
    import argparse

    from casmi.usage import Scope, process

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("cmd", choices=["keys", "values"])
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    reports = {}
    for root in args.roots:
        with Scope() as scope:
            t = time.time()
            if args.cmd == "values":
                old = sorted(root.glob("*.parquet"))
                schema = dict(list(pl.read_parquet_schema(old[0]).items())[1:]) if old else {}
                cache = ValueStore(root, schema)
                cache._import_legacy()
            else:
                cache = CSRCache(root, None, {})
                cache.refresh_keys(args.workers, min_tail=0)
        reports[root.name] = {"rows": len(cache), "wall_s": time.time() - t, "scope": scope.report(), "main": process()}
        print(root.name, json.dumps({k: reports[root.name][k] for k in ("rows", "wall_s")}),
              reports[root.name]["scope"]["anon_peak_gb"], flush=True)
    if args.report:
        args.report.write_text(json.dumps(reports, default=str, indent=1))


if __name__ == "__main__":
    main()
