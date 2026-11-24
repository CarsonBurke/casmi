"""Export the shared inverse caches' exact records as a portable catalogue bound to the released database
(`casmi.inverse.catalogue`), in three steps a queue schedules separately:

    map    hash every database SMILES (BLAKE2b-128, `cache.key_hashes`) one row group a task, then, one hash bucket at
           a time, merge the hashes with each shared cache's sorted key index (`cache.KeyIndex`) and the index parts
           past it. That gives the cache row of every database row (-1 where the cache lacks it), the misses per row
           group, and the catalogue's own key index: the database's hashes in (hash, row) order, the bytes
           `KeyIndex.refresh` writes. Every key index is read once, in order. A lookup per row instead binary-searches
           a 0.9 GB hash at random: about 5 min a row group on this host.
    shard  one row group's shard. Its cache rows' records are copied in cache-row order (pages asked for a batch
           ahead, `cache.read_ahead`) into database-row order. Rows the caches lack are computed by the running
           tree's featurisers. Shards are independent: one queue item each.
    seal   check every shard, write the manifest with its SHA-256 receipts, and move the catalogue into place.

The shared caches are only read, never extended. Misses are computed by the tree on PYTHONPATH. Build with the frozen
tree the kernel serves: the manifest records its featurisers' source digests.

    PYTHONPATH=<tree> python build_inverse_catalogue.py map --catalogue DB --cache data/cache --out OUT
    PYTHONPATH=<tree> python build_inverse_catalogue.py shard --out OUT --group G [G ...]
    PYTHONPATH=<tree> python build_inverse_catalogue.py seal --out OUT [--verify]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import rdkit

import casmi
from casmi.cache import CACHE, KEY_HASH, KeyIndex, _fsync_dir, key_hashes, locked, page_spans, read_ahead
from casmi.inverse.catalogue import ENV, FORMAT, KINDS, MANIFEST, SHARD_FILES, copy_records, shard_columns
from casmi.inverse.data import fp_cache
from casmi.molgraph import graph_cache
from casmi.usage import Scope

BUCKET_BITS = 6  # 64 hash buckets: ~1.4M database keys and ~1.8M keys of each cache a bucket
CHUNK = 4096  # SMILES per featuriser task
COPY_BATCH = 1 << 15  # records a copy thread asks the kernel for at once, a batch ahead of copying them
MAX_WORKERS = 4  # host rule (2026-11-23): no pool above 4 workers
FEATURISERS = ("inverse/fingerprint.py", "molgraph.py", "molstore.py", "chem.py")
WORK = "work"
PAGE = 4096


def file_digest(path: Path) -> dict:
    """sha256 and size of `path`'s bytes (`casmi.receipt.file_digest`'s form; the frozen tree has no receipt)."""
    with path.open("rb") as f:
        return {"sha256": hashlib.file_digest(f, "sha256").hexdigest(), "bytes": path.stat().st_size}


def write_json(path: Path, data) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w") as stream:
        stream.write(json.dumps(data, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    _fsync_dir(path.parent)


def save(path: Path, array: np.ndarray) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as stream:
        np.save(stream, array)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def fsync(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def building(out: Path) -> Path:
    return out.with_name(out.name + ".building")


def caches(cache: Path) -> dict:
    """The shared caches by catalogue prefix ("fp", "graph"), rooted under `cache`."""
    stores = {}
    for store in (fp_cache(), graph_cache()):
        store.root = cache / CACHE.name / store.root.name
        stores[KINDS[store.root.name][0]] = store
    return stores


def featurisers() -> dict:
    src = Path(casmi.__file__).parent
    return {name: file_digest(src / name)["sha256"] for name in FEATURISERS if (src / name).is_file()}


def bucket_edges(h: np.ndarray) -> np.ndarray:
    """Positions in sorted hashes `h` where each bucket starts, and its end: 2**BUCKET_BITS + 1 of them."""
    cuts = np.arange(1, 1 << BUCKET_BITS, dtype=np.uint64) << np.uint64(64 - BUCKET_BITS)
    return np.r_[0, np.searchsorted(h, cuts), len(h)].astype(np.int64)


# map

def _hash_group(task: tuple[str, int, int, str]) -> np.ndarray:
    """Saves one row group's (hash, check, database row) sorted by (hash, row); returns its bucket edges."""
    db, group, base, path = task
    column = pq.ParquetFile(db).read_row_group(group, columns=["smiles"], use_threads=False).column(0)
    if column.null_count:
        raise ValueError(f"catalogue row group {group} has missing drawings")
    q = key_hashes(column.to_pylist())
    order = np.argsort(q[:, 0], kind="stable")
    keys = np.column_stack([q[order], (base + order).astype(np.uint64)])
    save(Path(path), keys)
    return bucket_edges(keys[:, 0])


def key_source(store) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(snapshot, key index arrays, tail) of a shared cache: its newest key index version, memory-mapped, and the keys
    of the index parts committed past it, sorted by hash. Rows appended later are not seen, and the rows seen stay
    valid: a cache only appends."""
    generation = store.generation()
    covered, arrays = KeyIndex(store.root).open(generation) if generation else (0, None)
    if arrays is None:
        covered, arrays = 0, {"hash": np.zeros(0, np.uint64), "check": np.zeros(0, np.uint64), "row": np.zeros(0, np.int64)}
    parts = [p for p in store.index_parts() if int(p.stem) >= covered]
    names, rows = [], []
    for part in parts:
        table = pq.read_table(part, columns=["smiles", "row"])
        names += table.column("smiles").to_pylist()
        rows.append(table.column("row").to_numpy())
    rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    if not (rows == np.arange(covered, covered + len(rows))).all():
        raise ValueError(f"{store.root}: index parts past the key index are not its next rows")
    q = key_hashes(names)
    order = np.argsort(q[:, 0], kind="stable")
    tail = {"hash": q[order, 0].copy(), "check": q[order, 1].copy(), "row": rows[order]}
    return {"generation": generation, "covered": int(covered), "rows": int(covered + len(rows))}, arrays, tail


def match(keys: dict[str, np.ndarray], h: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Row of each query (h, c) among `keys` (sorted by hash), -1 where absent, as `KeyIndex.lookup` finds it."""
    lo, hi = np.searchsorted(keys["hash"], h, "left"), np.searchsorted(keys["hash"], h, "right")
    out = np.full(len(h), -1, np.int64)
    one = np.flatnonzero(hi - lo == 1)
    ok = keys["check"][lo[one]] == c[one]
    out[one[ok]] = keys["row"][lo[one[ok]]]
    for i in np.flatnonzero(hi - lo > 1).tolist():  # primary halves shared: the first equal check half
        run = np.flatnonzero(keys["check"][lo[i]:hi[i]] == c[i])
        if len(run):
            out[i] = keys["row"][lo[i] + run[0]]
    return out


def map_rows(out: Path, db: Path, cache: Path, first: int = 0, past: int | None = None, dataset_id: str | None = None,
             workers: int = MAX_WORKERS) -> dict:
    if os.environ.get(ENV):
        raise ValueError("build the catalogue from the project's shared caches")
    if out.exists():
        raise FileExistsError(out)
    if dataset_id is not None and (len(dataset_id.split("/")) != 2 or not all(dataset_id.split("/"))):
        raise ValueError("dataset-id must be an owner and slug")
    workers = max(1, min(workers, MAX_WORKERS, len(os.sched_getaffinity(0))))
    parquet = pq.ParquetFile(db)
    past = parquet.num_row_groups if past is None else past
    if not 0 <= first < past <= parquet.num_row_groups:
        raise ValueError("invalid catalogue row-group range")
    sizes = [parquet.metadata.row_group(g).num_rows for g in range(parquet.num_row_groups)]
    starts = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    root = building(out)
    work = root / WORK
    (work / "hashes").mkdir(parents=True, exist_ok=True)
    binding = {"format": FORMAT, "rdkit": rdkit.__version__, "catalogue_sha256": file_digest(db)["sha256"],
               "catalogue_rows": parquet.metadata.num_rows, "first_group": first, "past_group": past,
               "dataset_id": dataset_id, "featurisers": featurisers()}
    mark = root / "build.json"
    if mark.exists() and any(json.loads(mark.read_text()).get(k) != v for k, v in binding.items()):
        raise ValueError("partial catalogue belongs to another build")
    write_json(mark, binding | {"catalogue": str(db), "cache": str(cache), "group_rows": sizes[first:past]})

    t0 = time.monotonic()
    groups = range(first, past)
    paths = [work / "hashes" / f"{g:03d}.npy" for g in groups]
    tasks = [(str(db), g, int(starts[g]), str(p)) for g, p in zip(groups, paths, strict=True)]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=mp.get_context("forkserver")) as pool:
            edges = np.stack(list(pool.map(_hash_group, tasks)))  # (groups, buckets + 1)
    else:
        edges = np.stack(list(map(_hash_group, tasks)))
    hashed = time.monotonic()

    hashes = [np.load(p, mmap_mode="r") for p in paths]
    sources = {}
    for prefix, store in caches(cache).items():
        snapshot, arrays, tail = key_source(store)
        sources[prefix] = snapshot, arrays, bucket_edges(arrays["hash"]), tail, bucket_edges(tail["hash"])
    counts = np.diff(edges, axis=1).sum(axis=0)
    at = np.r_[0, np.cumsum(counts)]
    n, base = int(at[-1]), int(starts[first])
    assert n == starts[past] - base
    keys_tmp = root / "keys" / f".tmp-{n:012d}"
    shutil.rmtree(keys_tmp, ignore_errors=True)
    keys_tmp.mkdir(parents=True)
    keys_out = {k: np.lib.format.open_memmap(keys_tmp / f"{k}.npy", "w+", d, (n,))
                for k, d in (("hash", np.uint64), ("check", np.uint64), ("row", np.int64))}
    (work / "map").mkdir(exist_ok=True)
    ends = starts[first + 1:past + 1]

    def bucket(b: int) -> np.ndarray:
        q = np.concatenate([h[e[b]:e[b + 1]] for h, e in zip(hashes, edges, strict=True)])
        q = q[np.lexsort((q[:, 2], q[:, 0]))]
        keys_out["hash"][at[b]:at[b + 1]] = q[:, 0]
        keys_out["check"][at[b]:at[b + 1]] = q[:, 1]
        keys_out["row"][at[b]:at[b + 1]] = q[:, 2].astype(np.int64) - base
        h, c = np.ascontiguousarray(q[:, 0]), np.ascontiguousarray(q[:, 1])
        rows = q[:, 2].astype(np.int64)
        mapped = [rows]
        for _, arrays, e, tail, te in sources.values():
            keys = {k: np.concatenate([np.asarray(arrays[k][e[b]:e[b + 1]]), tail[k][te[b]:te[b + 1]]]) for k in arrays}
            o = np.argsort(keys["hash"], kind="stable")
            mapped.append(match({k: v[o] for k, v in keys.items()}, h, c))
        table = np.stack(mapped)[:, np.argsort(rows)]  # (1 + kinds, m): database row, then each cache's row
        save(work / "map" / f"{b:03d}.npy", table)
        group = np.searchsorted(ends, table[0], "right")
        return np.stack([np.bincount(group[r < 0], minlength=len(ends)) for r in table[1:]])

    with ThreadPoolExecutor(workers) as pool:
        misses = sum(pool.map(bucket, range(1 << BUCKET_BITS)))
    for array in keys_out.values():
        array.flush()
        fsync(Path(array.filename))
    with open(keys_tmp / "keys.json", "w") as f:  # as `KeyIndex.refresh` writes it
        f.write(json.dumps({"rows": n, "generation": binding["catalogue_sha256"], "hash": KEY_HASH}))
        f.flush()
        os.fsync(f.fileno())
    _fsync_dir(keys_tmp)
    for stale in KeyIndex(root).versions():
        shutil.rmtree(stale)
    os.replace(keys_tmp, root / "keys" / f"{n:012d}")
    _fsync_dir(root / "keys")
    report = {"rows": n, "buckets": 1 << BUCKET_BITS,
              "kinds": {p: s[0] | {"misses": int(m.sum())} for (p, s), m in zip(sources.items(), misses, strict=True)},
              "misses_per_group": {p: m.tolist() for p, m in zip(sources, misses, strict=True)},
              "hash_s": round(hashed - t0, 1), "merge_s": round(time.monotonic() - hashed, 1)}
    write_json(work / "map.json", report)
    shutil.rmtree(work / "hashes")
    return report


# shard

def shard_rows(root: Path, base: int, n: int) -> np.ndarray:
    """(1 + kinds, n): rows base:base + n's database rows and cache rows, from every bucket's map."""
    parts = []
    for path in sorted((root / WORK / "map").glob("[0-9]*.npy")):
        table = np.load(path, mmap_mode="r")
        lo, hi = np.searchsorted(table[0], [base, base + n])
        parts.append(np.asarray(table[:, lo:hi]))
    table = np.concatenate(parts, axis=1)
    table = table[:, np.argsort(table[0], kind="stable")]
    if not (table[0] == np.arange(base, base + n)).all():
        raise ValueError("catalogue map does not cover the row group")
    return table


def _compute(task):
    compute, names = task
    return compute(names)


def computed(store, names: list[str], columns: dict, workers: int) -> tuple[dict, np.ndarray]:
    """Values (as `columns`' dtypes) and row lengths of `names` by `store.compute_chunk`, in order."""
    if not names:
        return {}, np.zeros(0, np.int64)
    tasks = [(store.compute_chunk, names[i:i + CHUNK]) for i in range(0, len(names), CHUNK)]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=mp.get_context("forkserver")) as pool:
            parts = list(pool.map(_compute, tasks))
    else:
        parts = list(map(_compute, tasks))
    values = {k: np.concatenate([np.asarray(p[0][k], c.dtype) for p in parts]) for k, c in columns.items()}
    return values, np.concatenate([np.asarray(p[1]["off"], np.int64) for p in parts])


def export_kind(store, prefix: str, rows: np.ndarray, names, path: Path, workers: int) -> dict:
    """Writes `prefix`'s shard files for cache rows `rows` (-1: computed from `names()`'s SMILES at those positions)."""
    columns = store.columns()
    off = columns["off"]
    hit, miss = np.flatnonzero(rows >= 0), np.flatnonzero(rows < 0)
    order = hit[np.argsort(rows[hit], kind="stable")]  # hits in cache-row order: the source read in one pass
    source = rows[order]
    starts = np.asarray(off[source])
    lengths = np.empty(len(rows), np.int64)
    lengths[order] = np.asarray(off[source + 1]) - starts
    t = time.monotonic()
    names_ = KINDS[store.root.name][1:]
    values, miss_lengths = computed(store, names(miss) if len(miss) else [], {k: columns[k] for k in names_}, workers)
    compute_s = time.monotonic() - t
    lengths[miss] = miss_lengths
    stops = np.r_[0, np.cumsum(lengths)]
    save(path / f"{prefix}_off.npy", stops)
    out = {name: np.lib.format.open_memmap(path / f"{prefix}_{name}.npy", "w+", columns[name].dtype, (int(stops[-1]),))
           for name in names_}
    destination = stops[order]
    hit_lengths = lengths[order]

    def ask(a: int, b: int) -> None:
        for name in names_:
            read_ahead(columns[name], starts[a:b], starts[a:b] + hit_lengths[a:b])

    def copy(lo: int, hi: int) -> None:
        ask(lo, min(lo + COPY_BATCH, hi))
        for a in range(lo, hi, COPY_BATCH):
            b = min(a + COPY_BATCH, hi)
            ask(b, min(b + COPY_BATCH, hi))  # the next batch's pages, read while this one is copied
            for name in names_:
                copy_records(columns[name], starts[a:b], hit_lengths[a:b], out[name], destination[a:b])
                # this batch's source pages are done with: dropped, so the cap's page cache holds the batches ahead
                # (asked for, not yet copied) and not the ones behind. Up to the next batch's first page.
                item = columns[name].itemsize
                first = int(starts[a]) * item // PAGE * PAGE
                end = int(starts[b] if b < hi else starts[b - 1] + hit_lengths[b - 1]) * item // PAGE * PAGE
                if end > first and name in sources:
                    os.posix_fadvise(sources[name], first, end - first, os.POSIX_FADV_DONTNEED)

    t = time.monotonic()
    cuts = np.linspace(0, len(order), workers + 1).astype(np.int64)
    sources = {name: os.open(columns[name].filename, os.O_RDONLY) for name in names_ if isinstance(columns[name], np.memmap)}
    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(copy, cuts[:-1], cuts[1:]))
    finally:
        for fd in sources.values():
            os.close(fd)
    for name in names_:
        if len(miss):
            copy_records(values[name], np.r_[0, np.cumsum(miss_lengths)][:-1], miss_lengths, out[name], stops[miss])
        out[name].flush()
    copy_s = time.monotonic() - t
    item = columns[names_[0]].itemsize
    first, end = page_spans(starts * item // 4096 * 4096, (starts + hit_lengths) * item)
    return {"hits": len(hit), "misses": len(miss), "entries": int(stops[-1]),
            "copied_mb": round(sum(columns[k].itemsize for k in names_) * int(hit_lengths.sum()) / 1e6, 1),
            "source_spans": len(first), "source_span_mb": round((np.sum(end) - np.sum(first)) / 1e6, 1) if first else 0.0,
            "compute_s": round(compute_s, 1), "copy_s": round(copy_s, 1)}


def resume_shard(path: Path, rows: int, verify: bool = False) -> dict:
    actual = json.loads((path / "shard.json").read_text())
    if actual["rows"] != rows or set(actual["files"]) != set(SHARD_FILES):
        raise ValueError(f"invalid resumed catalogue shard: {path}")
    for name, receipt in actual["files"].items():
        file = path / name
        if file.stat().st_size != receipt["bytes"] or (verify and file_digest(file) != receipt):
            raise ValueError(f"resumed catalogue shard changed: {path / name}")
    return actual["files"]


def export_shard(out: Path, group: int, workers: int = MAX_WORKERS) -> dict:
    root = building(out)
    bound = json.loads((root / "build.json").read_text())
    if not (root / WORK / "map.json").is_file():
        raise ValueError("map the catalogue before exporting shards")
    first, sizes = bound["first_group"], bound["group_rows"]
    if not first <= group < bound["past_group"]:
        raise ValueError(f"row group {group} is outside the catalogue")
    workers = max(1, min(workers, MAX_WORKERS, len(os.sched_getaffinity(0))))
    n = sizes[group - first]
    meta = pq.ParquetFile(bound["catalogue"]).metadata
    base = sum(meta.row_group(g).num_rows for g in range(group))
    path = root / f"shard-{group:03d}"
    with locked(root / f".shard-{group:03d}.lock"):
        if path.exists():
            resume_shard(path, n)
            return {"group": group, "resumed": True}
        t0 = time.monotonic()
        temp = root / f".shard-{group:03d}.partial"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        table = shard_rows(root, base, n)
        smiles = None

        def names(positions: np.ndarray) -> list[str]:
            nonlocal smiles
            if smiles is None:
                smiles = pq.ParquetFile(bound["catalogue"]).read_row_group(group, columns=["smiles"], use_threads=False).column(0)
            return smiles.take(positions).to_pylist()

        report = {"group": group, "rows": n}
        stores = caches(Path(bound["cache"]))
        for i, (prefix, store) in enumerate(stores.items(), 1):
            report[prefix] = export_kind(store, prefix, table[i], names, temp, workers)
        for store in stores.values():
            shard_columns(temp, KINDS[store.root.name], n)
        shard_columns.cache_clear()
        t = time.monotonic()
        files = {}
        for name in SHARD_FILES:
            fsync(temp / name)
            files[name] = file_digest(temp / name)
        write_json(temp / "shard.json", {"rows": n, "files": files})
        os.replace(temp, path)
        _fsync_dir(root)
        return report | {"digest_s": round(time.monotonic() - t, 1), "wall_s": round(time.monotonic() - t0, 1)}


# seal

def seal(out: Path, verify: bool = False) -> dict:
    root = building(out)
    bound = json.loads((root / "build.json").read_text())
    first, past, sizes = bound["first_group"], bound["past_group"], bound["group_rows"]
    receipts, shards = {}, []
    for group, n in zip(range(first, past), sizes, strict=True):
        dirname = f"shard-{group:03d}"
        if not (root / dirname).is_dir():
            raise ValueError(f"catalogue shard {dirname} is not built")
        files = resume_shard(root / dirname, n, verify)
        receipts.update({f"{dirname}/{name}": digest for name, digest in files.items()})
        receipts[f"{dirname}/shard.json"] = file_digest(root / dirname / "shard.json")
        shards.append({"path": dirname, "rows": n})
    rows = sum(sizes)
    versions = KeyIndex(root).versions()
    if [v.name for v in versions] != [f"{rows:012d}"]:
        raise ValueError("catalogue key index does not cover the shards")
    receipts.update({p.relative_to(root).as_posix(): file_digest(p) for p in sorted(versions[0].iterdir())})
    binding = {k: bound[k] for k in ("format", "rdkit", "catalogue_sha256", "catalogue_rows", "first_group",
                                     "past_group", "dataset_id", "featurisers")}
    manifest = binding | {"rows": rows, "shards": shards, "files": receipts}
    write_json(root / MANIFEST, manifest)
    if bound["dataset_id"] is not None:
        write_json(root / "dataset-metadata.json", {"id": bound["dataset_id"], "title": bound["dataset_id"].split("/")[1],
                                                   "licenses": [{"name": "other"}]})
    shutil.rmtree(root / WORK)
    for stale in [*root.glob(".shard-*"), root / "build.json"]:
        stale.unlink() if stale.is_file() else shutil.rmtree(stale)
    root.rename(out)
    _fsync_dir(out.parent)
    return {"complete": True, "rows": rows, "bytes": sum(r["bytes"] for r in manifest["files"].values()),
            "manifest": file_digest(out / MANIFEST)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    m = steps.add_parser("map")
    m.add_argument("--catalogue", required=True, type=Path)
    m.add_argument("--cache", required=True, type=Path, help="shared data/cache directory")
    m.add_argument("--first-group", type=int, default=0)
    m.add_argument("--past-group", type=int)
    m.add_argument("--dataset-id", help="Kaggle owner/slug for the published dataset metadata")
    s = steps.add_parser("shard")
    s.add_argument("--group", required=True, type=int, nargs="+")
    v = steps.add_parser("seal")
    v.add_argument("--verify", action="store_true", help="re-hash every shard file against its receipt")
    for p in (m, s, v):
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=MAX_WORKERS)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"casmi": casmi.__file__}), flush=True)
    with Scope() as scope:
        if args.step == "map":
            with locked(args.out.with_name(f".{args.out.name}.lock")):
                summary = map_rows(args.out, args.catalogue, args.cache, args.first_group, args.past_group,
                                   args.dataset_id, args.workers)
            print(json.dumps(summary | {"scope": scope.report()}), flush=True)
        elif args.step == "shard":
            for group in args.group:
                with Scope() as each:
                    report = export_shard(args.out, group, args.workers)
                print(json.dumps(report | {"scope": each.report()}), flush=True)
        else:
            with locked(args.out.with_name(f".{args.out.name}.lock")):
                summary = seal(args.out, args.verify)
            print(json.dumps(summary | {"scope": scope.report()}), flush=True)


if __name__ == "__main__":
    main()
