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

ROOT = Path(__file__).resolve().parents[3]


def _default_cache_root(root: Path = ROOT) -> Path:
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


CACHE = _default_cache_root(ROOT) / f"rdkit-{rdkit.__version__}"


@contextmanager
def locked(path: Path) -> Iterator[None]:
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
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def write_part(df: pl.DataFrame, path: Path) -> None:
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
    def __init__(self, fn: Callable):
        self.fn = fn

    def __call__(self, item: tuple[int, object]) -> tuple[int, object]:
        return item[0], self.fn(item[1])


def _imap_tasks(fn: Callable, tasks: list, workers: int, desc: str, pool=None) -> Iterator:
    if pool is None and (workers <= 1 or len(tasks) <= 1):
        yield from map(fn, tasks)
        return
    window = threading.Semaphore(max(workers, 1) * 4)
    stopped = threading.Event()

    def fed():
        for item in enumerate(tasks):
            window.acquire()
            if stopped.is_set():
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
            for _ in range(len(tasks)):
                window.release()


def file_arrays(root: Path, source: Path, compute: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    stat = source.stat()
    path = root / f"{source.name}.{stat.st_size}.{stat.st_mtime_ns}"
    if not path.exists():
        with locked(root / "lock"):
            if not path.exists():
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
    return {p.stem: np.asarray(np.load(p, mmap_mode="r")) for p in sorted(path.glob("*.npy"))}


def missing(want: pl.Series, found: pl.Series) -> list[str]:
    if found.len() >= want.len():
        return []
    return want.filter(~want.is_in(found.implode())).sort().to_list()


def not_held(store: KeyedStore, keys: list[str], n: int) -> pl.Series:
    given = pl.Series("smiles", keys, dtype=pl.String)
    if not n:
        return pl.Series(np.ones(len(keys), bool))
    return ~given.is_in(store.found(given)["smiles"].implode())


def random_access(array: np.ndarray) -> None:
    mapped = getattr(array, "_mmap", None)
    if isinstance(array, np.memmap) and mapped is not None:
        mapped.madvise(mmap.MADV_RANDOM)
        if array.mode == "r":
            _RANDOM.add(mapped)


_RANDOM: weakref.WeakSet = weakref.WeakSet()


def release_random() -> None:
    for mapped in list(_RANDOM):
        if not mapped.closed:
            mapped.madvise(mmap.MADV_DONTNEED)


def read_ahead(array: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> None:
    mapped = getattr(array, "_mmap", None)
    if not isinstance(array, np.memmap) or mapped is None or array.base is not mapped:
        return
    entry = array.strides[0] if array.ndim else array.itemsize
    base = array.offset % mmap.ALLOCATIONGRANULARITY
    first = (base + np.asarray(starts, np.int64) * entry) // mmap.PAGESIZE * mmap.PAGESIZE
    end = base + np.asarray(stops, np.int64) * entry
    for a, e in zip(*page_spans(first, end), strict=True):
        mapped.madvise(mmap.MADV_WILLNEED, a, e - a)


READ_AHEAD_GAP = 16 * mmap.PAGESIZE
READ_AHEAD_CHUNK = 256 << 10


def page_spans(first: np.ndarray, end: np.ndarray, gap: int = READ_AHEAD_GAP,
               chunk: int = READ_AHEAD_CHUNK) -> tuple[list[int], list[int]]:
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
    view = memoryview(buf).cast("B")
    done = 0
    while done < len(view):
        got = os.preadv(fd, [view[done:]], offset + done)
        if got == 0:
            raise EOFError(f"fd {fd}: {len(view) - done} bytes short at {offset + done}")
        done += got


def key_hashes(keys: list[str]) -> np.ndarray:
    digest = b"".join(hashlib.blake2b(k.encode(), digest_size=16).digest() for k in keys)
    return np.frombuffer(digest, "<u8").reshape(-1, 2) if keys else np.zeros((0, 2), np.uint64)


KEY_HASH = "blake2b-128"
KEY_ARRAYS = ("hash", "check", "row")


def _hash_row_group(task: tuple[str, int, int]) -> np.ndarray:
    path, group, first = task
    table = pq.ParquetFile(path).read_row_group(group, columns=["smiles", "row"])
    assert (table.column("row").to_numpy() == np.arange(first, first + table.num_rows)).all(), f"{path}: rows out of order"
    return key_hashes(table.column("smiles").to_pylist())


def merge_sorted(old: dict[str, np.ndarray], new: dict[str, np.ndarray], out: Path, chunk: int = 1 << 22) -> None:
    n, m = len(old["hash"]), len(new["hash"])
    pos = np.searchsorted(old["hash"], new["hash"], side="right")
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
    def __init__(self, root: Path):
        self.root = root / "keys"

    def versions(self) -> list[Path]:
        return sorted(p for p in self.root.glob("[0-9]*") if p.is_dir()) if self.root.exists() else []

    def open(self, generation: str | None) -> tuple[int, dict[str, np.ndarray] | None]:
        for _ in range(3):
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
            except (ValueError, KeyError, OSError) as e:
                print(f"{versions[-1]}: unreadable key index ({e!r}); joining every index part", flush=True)
                return 0, None
        return 0, None

    def retire(self, version: Path) -> None:
        gone = self.root / f".old-{version.name}-{time.time_ns()}"
        os.replace(version, gone)
        shutil.rmtree(gone)

    def lookup(self, arrays: dict[str, np.ndarray], keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
        q = key_hashes(keys)
        h = arrays["hash"]
        lo = np.searchsorted(h, q[:, 0], side="left")
        hi = np.searchsorted(h, q[:, 0], side="right")
        one = np.flatnonzero(hi - lo == 1)
        ok = np.asarray(arrays["check"][lo[one]]) == q[one, 1]
        pos, rows = [one[ok]], [np.asarray(arrays["row"][lo[one[ok]]])]
        for i in np.flatnonzero(hi - lo > 1).tolist():
            run = np.flatnonzero(np.asarray(arrays["check"][lo[i]:hi[i]]) == q[i, 1])
            if len(run):
                pos.append(np.array([i]))
                rows.append(np.asarray(arrays["row"][lo[i] + run[:1]]))
        return np.concatenate(pos), np.concatenate(rows).astype(np.int64)

    def refresh(self, parts: list[Path], rows: int, generation: str, workers: int, batch: int = 1 << 24) -> None:
        covered, arrays = self.open(generation)
        first = np.array([int(p.stem) for p in parts] + [rows], np.int64)
        assert first[0] == 0 and (np.diff(first) > 0).all(), f"{self.root}: parts are not named by their first row"
        todo = [i for i in range(len(parts)) if first[i] >= covered]
        assert not todo or first[todo[0]] == covered, f"{self.root}: the key index ends inside a part"
        if not todo:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        for stale in [*self.root.glob(".tmp-*"), *self.root.glob(".old-*")]:
            shutil.rmtree(stale)
        if arrays is None:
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
            for old in self.versions()[:-1]:
                self.retire(old)
            arrays = {k: np.load(self.root / f"{covered:012d}" / f"{k}.npy", mmap_mode="r") for k in KEY_ARRAYS}


Groups = dict[str | None, dict[str, tuple[np.dtype, tuple[int, ...]]]]


class KeyedStore:
    INDEX_SCHEMA = {"smiles": pl.String, "row": pl.Int64}
    KEY_TAIL = 1 << 21
    LOOKUP_CHUNK = 1 << 20

    def __init__(self, root: Path):
        self.root = root

    def _index_part(self, keys: list[str] | pl.Series, n: int) -> None:
        (self.root / "index").mkdir(parents=True, exist_ok=True)
        write_part(pl.DataFrame({"smiles": keys, "row": np.arange(n, n + len(keys))}, schema=self.INDEX_SCHEMA),
                   self.root / "index" / f"{n:012d}.parquet")

    def index(self) -> pl.LazyFrame:
        return _parts(self.root / "index", self.INDEX_SCHEMA)

    def generation(self) -> str | None:
        return generation_of(self.root)

    def __len__(self) -> int:
        return self.index().select(pl.len()).collect().item()

    def columns(self) -> dict[str, np.ndarray]:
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
        want = smiles.unique()
        keys = KeyIndex(self.root)
        covered, arrays = keys.open(self.generation())
        parts = self.index_parts()
        out = []
        if arrays is not None:
            stems = [int(p.stem) for p in parts]
            assert covered in stems or covered == stems[-1] + pl.scan_parquet(parts[-1]).select(pl.len()).collect().item(), \
                f"{self.root}: the key index covers rows the index does not hold"
            for lo in range(0, len(want), self.LOOKUP_CHUNK):
                part = want.slice(lo, self.LOOKUP_CHUNK)
                pos, rows = keys.lookup(arrays, part.to_list())
                out.append(pl.DataFrame({"smiles": part.gather(pos), "row": rows}, schema=self.INDEX_SCHEMA))
        tail = [p for p in parts if int(p.stem) >= covered]
        if tail:
            out.append(pl.scan_parquet(tail).join(want.to_frame("smiles").lazy(), on="smiles", how="semi")
                       .collect(engine="streaming"))
        return pl.concat(out) if out else pl.DataFrame(schema=self.INDEX_SCHEMA)

    def refresh_keys(self, workers: int = 8, min_tail: int | None = None) -> None:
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
    parts = sorted((Path(root) / "index").glob("*.parquet"))
    if not parts:
        return None
    stat = parts[0].stat()
    return f"{parts[0].stem}.{stat.st_size}.{stat.st_mtime_ns}"


class CSRCache(KeyedStore):
    def __init__(self, root: Path, compute_chunk: Callable | None, groups: Groups):
        super().__init__(root)
        self.compute_chunk = compute_chunk
        self.groups = {g: {c: (np.dtype(d), tuple(s)) for c, (d, s) in cols.items()} for g, cols in groups.items()}

    def rows(self, smiles: pl.Series, workers: int = 20, chunk: int = 4096, commit_rows: int = 1 << 20) -> np.ndarray:
        workers = max(1, min(workers, len(os.sched_getaffinity(0))))
        want = smiles.unique()
        found = self.found(want)
        if len(found) < len(want):
            with locked(self.root / "lock"):
                found = self.found(want)
                todo = missing(want, found["smiles"])
                if todo:
                    n = len(self)
                    source = os.environ.get("CASMI_INVERSE_CATALOGUE")
                    if source and self.root.name == "morgan2-2048":
                        from casmi.models.inverse.catalogue import plan_morgan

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
        assert len(tasks) == -(-len(smiles) // chunk)
        with locked(self.root / "lock"):
            n = len(self)
            if n:
                assert self.found(pl.Series(smiles, dtype=pl.String)).is_empty(), f"{self.root.name}: some SMILES are cached already"
            self._append(smiles, n, workers, chunk, commit_rows, compute, tasks)
        return np.arange(n, n + len(smiles))

    def add(self, smiles: list[str], values: dict[str, np.ndarray], lengths: dict[str, np.ndarray] | None = None) -> int:
        with self.appending(smiles) as out:
            return out.write_new(smiles, values, lengths or {})

    @contextmanager
    def appending(self, expect: list[str] | None = None, commit_rows: int = 1 << 20, workers: int = 0
                  ) -> Iterator[Appender]:
        with locked(self.root / "lock"):
            self._writable()
            out = Appender(self, expect, commit_rows)
            try:
                yield out
            finally:
                out.close()
            self._refresh_keys(min(workers, 8), self.KEY_TAIL)

    def _writable(self) -> None:
        ...

    def _append(self, smiles: list[str], n: int, workers: int, chunk: int, commit_rows: int,
                compute: Callable | None = None, tasks: list | None = None) -> None:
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
    if len(fds) <= 1:
        for fd in fds:
            os.fsync(fd)
        return
    with ThreadPoolExecutor(len(fds)) as pool:
        list(pool.map(os.fsync, fds))


class Appender:
    def __init__(self, cache: CSRCache, expect: list[str] | None, commit_rows: int):
        self.cache, self.commit_rows = cache, commit_rows
        self.n = n = len(cache)
        self.held: set[str] = set()
        if expect is not None and n:
            self.held = set(cache.found(pl.Series(expect, dtype=pl.String))["smiles"].to_list())
        self.group_of = {name: g for g, cols in cache.groups.items() for name in cols}
        (cache.root / "index").mkdir(parents=True, exist_ok=True)
        self.ends, sizes = {}, {}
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
        for k, f in self.streams.items():
            f.truncate(sizes[k])

    def write(self, smiles: list[str], values: dict[str, np.ndarray], lengths: dict[str, np.ndarray]) -> None:
        rows = len(smiles)
        for group, cols in self.cache.groups.items():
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
        lengths = {g: np.asarray(v, np.int64) for g, v in lengths.items()}
        assert set(lengths) == set(self.cache.groups) - {None}, \
            f"{self.cache.root.name}: lengths for exactly the offsets groups"
        keep, listed = np.zeros(len(smiles), bool), set()
        for i, s in enumerate(smiles):
            if s not in self.held and s not in listed:
                keep[i] = True
                listed.add(s)
        new = [s for s, k in zip(smiles, keep, strict=True) if k]
        if not new:
            return 0
        if not keep.all():
            values = {name: np.asarray(v)[keep if self.group_of[name] is None
                                          else np.repeat(keep, lengths[self.group_of[name]])]
                      for name, v in values.items()}
            lengths = {g: v[keep] for g, v in lengths.items()}
        self.write(new, values, lengths)
        self.held.update(new)
        return len(new)

    def commit(self) -> None:
        if not self.pending:
            return
        for f in self.streams.values():
            f.flush()
        _fsync_all([f.fileno() for f in self.streams.values()])
        pending, self.pending = self.pending, []
        self.cache._index_part(pending, self.n)
        self.n += len(pending)

    def close(self) -> None:
        try:
            self.commit()
        finally:
            self._stack.close()


def _fingerprint_columns(fingerprint_chunk: Callable, smiles: list[str]) -> tuple[dict, dict]:
    idx, val, lens = fingerprint_chunk(smiles)
    return {"idx": idx, "val": val}, {"off": lens}


class FingerprintCache(CSRCache):
    def __init__(self, root: Path, fingerprint_chunk: Callable, idx_dtype=np.uint16, val_dtype=np.uint8):
        columns = {"idx": (idx_dtype, ())} | ({} if val_dtype is None else {"val": (val_dtype, ())})
        super().__init__(root, partial(_fingerprint_columns, fingerprint_chunk), {"off": columns})

    def arrays(self) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        cols = self.columns()
        return cols["idx"], cols.get("val"), cols["off"]


class ValueStore(KeyedStore):
    LEGACY = "legacy.json"
    COMMIT_ROWS = 1 << 20
    COMMIT_BYTES = 1 << 29
    BATCH_BYTES = 1 << 16

    def __init__(self, root: Path, schema: dict):
        if not schema:
            raise ValueError("a value store holds at least one value column")
        super().__init__(root)
        self.schema = schema

    def _conform(self, table: pa.Table) -> pl.DataFrame:
        return pl.from_arrow(table).select(list(self.schema)).cast(self.schema)

    def value_parts(self) -> list[Path]:
        return sorted((self.root / "values").glob("*.arrow"))

    def get(self, keys: pl.Series, key: str = "smiles") -> pl.DataFrame:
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
                reader = pa.ipc.open_file(source, options=pa.ipc.IpcReadOptions(use_threads=False))
                per = int(reader.schema.metadata[b"rows_per_batch"])
                local = rows[lo:hi] - first[part]
                batch = local // per
                ends = np.r_[np.flatnonzero(np.diff(batch)) + 1, len(local)]
                taken = []
                for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True):
                    i = int(batch[a])
                    taken.append(reader.get_batch(i).take(pa.array(local[a:b] - i * per)))
                values.append(self._conform(pa.Table.from_batches(taken, schema=reader.schema)))
        return found.select(pl.col("smiles").alias(key)).hstack(pl.concat(values))

    def _heal_keys(self) -> None:
        parts = self.index_parts()
        if not parts:
            return
        rows = int(parts[-1].stem) + pq.ParquetFile(parts[-1]).metadata.num_rows
        if rows - KeyIndex(self.root).open(self.generation())[0] >= self.KEY_TAIL:
            self.refresh_keys()

    def put(self, keys: list[str], values: pl.DataFrame) -> int:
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
        (self.root / "values").mkdir(parents=True, exist_ok=True)
        table = values.select(list(self.schema)).cast(self.schema).to_arrow()
        step = int(np.clip(self.COMMIT_BYTES * max(table.num_rows, 1) // max(table.nbytes, 1), 1, self.COMMIT_ROWS))
        for lo in range(0, len(keys), step):
            chunk = table.slice(lo, step)
            per = int(np.clip(self.BATCH_BYTES * max(chunk.num_rows, 1) // max(chunk.nbytes, 1), 1, 1 << 16))
            path = self.root / "values" / f"{n:012d}.arrow"
            tmp = path.with_name(f".{path.name}.tmp")
            schema = chunk.schema.with_metadata({"rows_per_batch": str(per)})
            with (pa.OSFile(str(tmp), "wb") as sink,
                  pa.ipc.new_file(sink, schema, options=pa.ipc.IpcWriteOptions(compression="zstd")) as writer):
                for at in range(0, chunk.num_rows, per):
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
        try:
            return json.loads((self.root / self.LEGACY).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _import_legacy(self) -> None:
        old = sorted(self.root.glob("*.parquet")) if self.root.exists() else []
        if not old or {p.name for p in old} <= set(self._imported()):
            return
        with locked(self._lock()):
            done = self._imported()
            n, pending, names = len(self), [], []

            def flush() -> int:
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
    import argparse

    from casmi.core.usage import Scope, process

    ap = argparse.ArgumentParser()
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
