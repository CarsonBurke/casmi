"""Export exact shared inverse cache records in a portable, catalogue-bound dataset."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import rdkit

from casmi.cache import CACHE, KeyIndex, _fsync_dir, locked, write_part
from casmi.inverse.catalogue import ENV, FORMAT, KINDS, MANIFEST, SHARD_FILES, gather, shard_columns
from casmi.inverse.data import fp_cache
from casmi.molgraph import graph_cache
from casmi.receipt import file_digest
from casmi.usage import Scope

CHUNK = 4096


def write_json(path, data):
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w") as stream:
        stream.write(json.dumps(data, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    _fsync_dir(path.parent)


def write_columns(path, prefix, store, rows):
    columns = store.columns()
    off = columns["off"]
    lengths = off[rows + 1] - off[rows]
    stops = np.r_[0, np.cumsum(lengths)]
    np.save(path / f"{prefix}_off.npy", stops)
    for name, src in columns.items():
        if name == "off":
            continue
        out = np.lib.format.open_memmap(path / f"{prefix}_{name}.npy", "w+", src.dtype, (int(stops[-1]),))
        for start in range(0, len(rows), CHUNK):
            end = min(start + CHUNK, len(rows))
            packed, _ = gather({"off": off, name: src}, rows[start:end])
            out[stops[start]:stops[end]] = packed[name]
        out.flush()


def seal_shard(path, rows):
    for kind in KINDS.values():
        shard_columns(path, kind, rows)
    shard_columns.cache_clear()
    files = {}
    for name in SHARD_FILES:
        file = path / name
        with file.open("rb") as stream:
            os.fsync(stream.fileno())
        files[name] = file_digest(file)
    write_json(path / "shard.json", {"rows": rows, "files": files})
    return files


def resume_shard(path, rows, verify=False):
    actual = json.loads((path / "shard.json").read_text())
    if actual["rows"] != rows or set(actual["files"]) != set(SHARD_FILES):
        raise ValueError(f"invalid resumed catalogue shard: {path}")
    for name, receipt in actual["files"].items():
        file = path / name
        if file.stat().st_size != receipt["bytes"] or (verify and file_digest(file) != receipt):
            raise ValueError(f"resumed catalogue shard changed: {path / name}")
    return actual["files"]


def build(db: Path, cache: Path, out: Path, first: int, past: int | None, row_cap: int | None, workers: int,
          max_new_shards: int | None = None, dataset_id: str | None = None):
    if os.environ.get(ENV):
        raise ValueError("build the catalogue from the project's shared caches")
    if out.exists():
        raise FileExistsError(out)
    db_digest = file_digest(db)["sha256"]
    parquet = pq.ParquetFile(db)
    past = parquet.num_row_groups if past is None else past
    if not 0 <= first < past <= parquet.num_row_groups:
        raise ValueError("invalid catalogue row-group range")
    if row_cap is not None and row_cap < 1:
        raise ValueError("row cap must be positive")
    if max_new_shards is not None and max_new_shards < 1:
        raise ValueError("max-new-shards must be positive")
    if dataset_id is not None and (len(dataset_id.split("/")) != 2 or not all(dataset_id.split("/"))):
        raise ValueError("dataset-id must be an owner and slug")
    root = out.with_name(out.name + ".building")
    root.mkdir(parents=True, exist_ok=True)
    binding = {"format": FORMAT, "rdkit": rdkit.__version__, "catalogue_sha256": db_digest,
               "catalogue_rows": parquet.metadata.num_rows, "first_group": first, "past_group": past, "row_cap": row_cap,
               "dataset_id": dataset_id}
    mark = root / "build.json"
    for prior in (mark, root / MANIFEST):
        if prior.exists():
            existing = json.loads(prior.read_text())
            if any(existing.get(key) != value for key, value in binding.items()):
                raise ValueError("partial catalogue belongs to another build")
    write_json(mark, binding)

    fp, graph = fp_cache(), graph_cache()
    for store in (fp, graph, graph.drawn):
        store.root = cache / CACHE.name / store.root.name
    def drawings(group):
        names = pl.from_arrow(parquet.read_row_group(group, columns=["smiles"], use_threads=False))["smiles"][:row_cap]
        if names.null_count():
            raise ValueError(f"catalogue row group {group} has missing drawings")
        return names

    with tempfile.TemporaryDirectory(prefix=".inverse-index-", dir=root.parent) as index_tmp:
        index_sources = Path(index_tmp)
        at, built, shards, receipts = 0, 0, [], {}
        for group in range(first, past):
            dirname = f"shard-{group:03d}"
            n = parquet.metadata.row_group(group).num_rows
            if row_cap is not None:
                n = min(n, row_cap)
            if not (root / dirname).exists():
                if built == max_new_shards:
                    return {"complete": False, "next_group": group, "rows": at, "partial": str(root)}
                names = drawings(group)
                with tempfile.TemporaryDirectory(prefix=".inverse-shard-", dir=root.parent) as temp:
                    shard = Path(temp) / dirname
                    shard.mkdir()
                    for name, store in (("fp", fp), ("graph", graph)):
                        started = time.monotonic()
                        with Scope() as mapping:
                            rows = store.rows(names, workers=workers)
                        mapped = time.monotonic()
                        with Scope() as copying:
                            write_columns(shard, name, store, rows)
                        print(json.dumps({"group": group, "kind": name, "mapping_wall_s": mapped - started,
                                          "copy_wall_s": time.monotonic() - mapped,
                                          "mapping": mapping.report(), "copy": copying.report()}), flush=True)
                    files = seal_shard(shard, len(names))
                    shard.rename(root / dirname)
                    _fsync_dir(root)
                built += 1
                write_part(names.to_frame().with_columns(pl.Series("row", np.arange(at, at + n))),
                           index_sources / f"{at:012d}.parquet")
            else:
                files = resume_shard(root / dirname, n)
            receipts.update({f"{dirname}/{name}": digest for name, digest in files.items()})
            receipts[f"{dirname}/shard.json"] = file_digest(root / dirname / "shard.json")
            at += n
            shards.append({"path": dirname, "rows": n})
            print(f"catalogue group {group}: {at} rows published in build", flush=True)
        offset = 0
        for group, shard in zip(range(first, past), shards, strict=True):
            path = index_sources / f"{offset:012d}.parquet"
            n = shard["rows"]
            if not path.exists():
                resume_shard(root / shard["path"], n, verify=True)
                write_part(drawings(group).to_frame().with_columns(pl.Series("row", np.arange(offset, offset + n))), path)
            offset += n
        KeyIndex(root).refresh(sorted(index_sources.glob("*.parquet")), at, db_digest, workers)
    keys = [p for k in KeyIndex(root).versions() for p in k.iterdir()]
    receipts.update({p.relative_to(root).as_posix(): file_digest(p) for p in keys})
    manifest = binding | {"rows": at, "shards": shards, "files": receipts}
    write_json(root / MANIFEST, manifest)
    if dataset_id is not None:
        write_json(root / "dataset-metadata.json", {"id": dataset_id, "title": dataset_id.split("/")[1],
                                                   "licenses": [{"name": "other"}]})
    mark.unlink()
    root.rename(out)
    _fsync_dir(root.parent)
    return {"complete": True, "rows": at, "bytes": sum(r["bytes"] for r in manifest["files"].values()),
            "manifest": file_digest(out / MANIFEST)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path, help="shared data/cache directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--first-group", type=int, default=0)
    parser.add_argument("--past-group", type=int)
    parser.add_argument("--rows-per-group", type=int, help="bounded prefix per selected group for a rehearsal")
    parser.add_argument("--max-new-shards", type=int, help="checkpoint after this many new row groups")
    parser.add_argument("--dataset-id", help="Kaggle owner/slug for the published dataset metadata")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with Scope() as scope, locked(args.out.with_name(f".{args.out.name}.lock")):
        summary = build(args.catalogue, args.cache, args.out, args.first_group, args.past_group,
                        args.rows_per_group, args.workers, args.max_new_shards, args.dataset_id)
    print(json.dumps(summary | {"scope": scope.report()}), flush=True)


if __name__ == "__main__":
    main()
