"""Bounded, resumable construction of the exact W1 MolStore (CPU jobs through mlq).

Legacy stores do not record their producer. Reuse therefore requires schema checks,
stratified fresh-record agreement, immutable content bindings, and per-record range
validation. This is empirical compatibility evidence, not recovered provenance.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import heapq
import json
import mmap
import multiprocessing as mp
import os
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import rdBase

from casmi import chem, fragments, molstore
from casmi.chem import ELEMENT_MASSES, ELEMENTS
from casmi.molstore import MAX_FRAGMENTS, MAX_K, MolRecord, MolStore, process_smiles

ROOT = Path(__file__).resolve().parents[2]
BATCH = 8192
COPY_BYTES = 8 << 20
OFFSETS = {"atom_off": "atom_feat", "bond_off": "bonds", "frag_off": "frag_lo", "formula_off": "formulas"}
FIELDS = {
    "atom_feat": (np.dtype("int8"), (9,), "atom_off"),
    "bonds": (np.dtype("int16"), (2,), "bond_off"),
    "bond_feat": (np.dtype("int8"), (3,), "bond_off"),
    "frag_lo": (np.dtype("uint64"), (), "frag_off"),
    "frag_hi": (np.dtype("uint64"), (), "frag_off"),
    "frag_cuts": (np.dtype("int8"), (), "frag_off"),
    "frag_cut_bonds": (np.dtype("int16"), (MAX_K,), "frag_off"),
    "frag_formula": (np.dtype("int32"), (), "frag_off"),
    "formulas": (np.dtype("int16"), (len(ELEMENTS),), "formula_off"),
    "formula_mass": (np.dtype("float64"), (), "formula_off"),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(COPY_BYTES), b""):
            h.update(block)
    return h.hexdigest()


def stat(path: Path) -> dict:
    value = path.stat()
    return {"size": value.st_size, "mtime_ns": value.st_mtime_ns, "inode": value.st_ino}


def sync_directory(path: Path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def write_marker(path: Path, value: str) -> None:
    temporary = path.with_suffix(".pending")
    with temporary.open("w") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def source_code() -> dict:
    paths = {"helper": Path(__file__).resolve(), "molstore": Path(molstore.__file__),
             "fragments": Path(fragments.__file__), "chem": Path(chem.__file__)}
    return {"modules": {name: {"path": str(path), "sha256": digest(path)} for name, path in paths.items()},
            "rdkit": rdBase.rdkitVersion, "numpy": np.__version__,
            "recipe": {"max_k": MAX_K, "max_fragments": MAX_FRAGMENTS, "max_atoms": fragments.MAX_ATOMS,
                       "elements": list(ELEMENTS)}}


def identity(path: Path) -> dict:
    before = stat(path)
    result = {"path": str(path.resolve()), "sha256": digest(path), "stat": before}
    if stat(path) != before:
        raise RuntimeError(f"input changed while hashing: {path}")
    return result


def bound(entry: dict) -> None:
    if stat(Path(entry["path"])) != entry["stat"]:
        raise RuntimeError(f"bound input changed: {entry['path']}")


def connect(out: Path) -> sqlite3.Connection:
    os.environ["SQLITE_TMPDIR"] = str(out)
    db = sqlite3.connect(out / "mapping.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA cache_size=-65536")
    db.execute("PRAGMA temp_store=FILE")
    # SQLite's sorting/spill files must be on disk, not the workstation's RAM-backed /tmp.
    db.execute("CREATE TABLE IF NOT EXISTS target(smiles TEXT PRIMARY KEY, source INTEGER, source_row INTEGER) WITHOUT ROWID")
    db.execute("CREATE TABLE IF NOT EXISTS progress(name TEXT PRIMARY KEY, cursor INTEGER NOT NULL) WITHOUT ROWID")
    return db


def cursor(db, name):
    row = db.execute("SELECT cursor FROM progress WHERE name=?", (name,)).fetchone()
    return 0 if row is None else row[0]


def save_cursor(db, name, value):
    db.execute("INSERT INTO progress VALUES (?,?) ON CONFLICT(name) DO UPDATE SET cursor=excluded.cursor", (name, value))


def strings(path: Path, corpus: bool = False, start_row: int = 0):
    columns = ["smiles", "mol_id"] if corpus else ["smiles"]
    file = pq.ParquetFile(path)
    index = 0
    groups = []
    for group in range(file.metadata.num_row_groups):
        count = file.metadata.row_group(group).num_rows
        if index + count > start_row:
            groups = list(range(group, file.metadata.num_row_groups))
            break
        index += count
    for batch in file.iter_batches(batch_size=BATCH, columns=columns, row_groups=groups):
        values = batch.column("smiles").to_pylist()
        if any(not isinstance(s, str) or not s for s in values):
            raise ValueError(f"null/empty/non-string SMILES in {path}")
        if corpus:
            ids = batch.column("mol_id").to_numpy()
            if not np.array_equal(ids, np.arange(index, index + len(values))):
                raise ValueError("corpus structures must be in exact contiguous mol_id order")
        skip = max(0, start_row - index)
        if skip < len(values):
            yield index + skip, values[skip:]
        index += len(values)


def record(store: MolStore, row: int) -> MolRecord:
    bonds, features = store.bond_arrays(row)
    formulas, masses = store.formula_table(row)
    return MolRecord(int(store.status[row]), store.atoms(row), bonds, features,
                     *store.fragments(row), formulas, masses)


def validate_record(rec: MolRecord) -> None:
    for name, (dtype, tail, _) in FIELDS.items():
        array = getattr(rec, name)
        if array.dtype != dtype or array.shape[1:] != tail or array.ndim != 1 + len(tail):
            raise ValueError(f"bad {name} schema")
    na, nb, nf, nu = len(rec.atom_feat), len(rec.bonds), len(rec.frag_lo), len(rec.formulas)
    if rec.status not in (0, 1, 2) or len(rec.bond_feat) != nb or len(rec.formula_mass) != nu:
        raise ValueError("bad status or aligned graph/formula lengths")
    if any(len(getattr(rec, name)) != nf for name in FIELDS if name.startswith("frag_")):
        raise ValueError("unaligned fragment arrays")
    if rec.status == 2:
        if na or nb or nf or nu:
            raise ValueError("unusable record must be empty")
        return
    if not 0 < na <= fragments.MAX_ATOMS or not 0 < nf <= MAX_FRAGMENTS or not nu:
        raise ValueError("record outside default support limits")
    limits = np.array([len(ELEMENTS), 7, 5, 5, 2, 4, 10, 5, 7])
    if (rec.atom_feat < 0).any() or (rec.atom_feat >= limits).any():
        raise ValueError("atom feature index outside vocabulary")
    if (rec.bonds < 0).any() or (rec.bonds >= na).any():
        raise ValueError("bond endpoint outside molecule")
    if (rec.bond_feat < 0).any() or (rec.bond_feat >= [5, 2, 2]).any():
        raise ValueError("bond feature index outside vocabulary")
    if (rec.frag_formula < 0).any() or (rec.frag_formula >= nu).any():
        raise ValueError("fragment formula is not a local formula-table index")
    cuts = rec.frag_cut_bonds
    if (cuts < -1).any() or (cuts >= nb).any() or not np.array_equal((cuts >= 0).sum(1), rec.frag_cuts):
        raise ValueError("invalid boundary bond index/count")
    if (rec.frag_cuts < 0).any() or (rec.frag_cuts > (MAX_K - 1 if rec.status == 1 else MAX_K)).any():
        raise ValueError("cut counts incompatible with default truncation recipe")
    if ((rec.frag_lo | rec.frag_hi) == 0).any():
        raise ValueError("empty fragment mask")
    if na < 64 and (rec.frag_lo >> np.uint64(na)).any():
        raise ValueError("low fragment mask outside molecule")
    if na <= 64 and rec.frag_hi.any():
        raise ValueError("high fragment mask outside molecule")
    if 64 < na < 128 and (rec.frag_hi >> np.uint64(na - 64)).any():
        raise ValueError("high fragment mask outside molecule")
    if (rec.formulas < 0).any() or not np.isfinite(rec.formula_mass).all():
        raise ValueError("invalid formula table")
    if not np.allclose(rec.formula_mass, rec.formulas.astype(np.float64) @ ELEMENT_MASSES, rtol=1e-13, atol=1e-9):
        raise ValueError("formula masses incompatible with current element constants")


def validate_store(store: MolStore) -> None:
    n = len(store)
    if store.status.dtype != np.int8 or store.status.ndim != 1 or not np.isin(store.status, [0, 1, 2]).all():
        raise ValueError("invalid status array")
    for name, (dtype, tail, off) in FIELDS.items():
        arr = getattr(store, name)
        offsets = getattr(store, off)
        if arr.dtype != dtype or arr.shape[1:] != tail or arr.ndim != 1 + len(tail):
            raise ValueError(f"incompatible source array: {name}")
        if offsets.dtype != np.int64 or offsets.shape != (n + 1,) or offsets[0] != 0 or offsets[-1] != len(arr):
            raise ValueError(f"incompatible offsets: {off}/{name}")
        for start in range(0, n, 1 << 18):
            if (np.diff(offsets[start:min(n + 1, start + (1 << 18) + 1)]) < 0).any():
                raise ValueError(f"nonmonotonic offsets: {off}")


class SessionExpired(Exception):
    """The current stage has durably checkpointed before reaching its deadline."""


def audit_source(path: Path, mapping: Path, corpus: bool, progress_path: Path, deadline: float) -> dict:
    store = MolStore(path)
    validate_store(store)
    if pq.ParquetFile(mapping).metadata.num_rows != len(store):
        raise ValueError(f"SMILES/record count mismatch: {path}")
    if not len(store):
        raise ValueError("empty reuse source")
    inputs = {str(file.resolve()): stat(file) for file in [*path.glob("*.npy"), mapping]}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["inputs"] != inputs:
            raise RuntimeError(f"source changed during its audit: {path}")
    else:
        chosen = set(np.linspace(0, len(store) - 1, min(16, len(store)), dtype=int).tolist())
        cohorts = {}
        for status in (0, 1, 2):
            rows = np.flatnonzero(store.status == status)
            selected = rows[np.linspace(0, len(rows) - 1, min(8, len(rows)), dtype=int)] if len(rows) else []
            cohorts[f"status_{status}"] = list(map(int, selected))
            chosen.update(map(int, selected))
        for name in ("atom_off", "frag_off"):
            largest = []
            offsets = getattr(store, name)
            for start in range(0, len(store), BATCH):
                counts = np.diff(offsets[start:min(len(store) + 1, start + BATCH + 1)])
                take = min(8, len(counts))
                top = np.argsort(counts, stable=True)[-take:]
                largest = heapq.nlargest(8, [*largest, *((int(counts[i]), start + int(i)) for i in top)])
            selected = sorted(row for _, row in largest)
            cohorts[f"largest_{name}"] = selected
            chosen.update(selected)
        progress = {"inputs": inputs, "cohorts": cohorts, "chosen": sorted(chosen), "longest": [],
                    "cursor": 0, "sample_smiles": {}, "checked": [], "files": {}, "phase": "longest"}
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(progress_path, progress)

    def checkpoint():
        write_json(progress_path, progress)
        if time.monotonic() >= deadline:
            raise SessionExpired

    if progress["phase"] == "longest":
        chosen = set(progress["chosen"])
        longest = [tuple(item) for item in progress["longest"]]
        for start, values in strings(mapping, corpus, start_row=progress["cursor"]):
            for row, value in enumerate(values, start):
                if row in chosen:
                    progress["sample_smiles"][str(row)] = value
                item = (len(value), row, value)
                if len(longest) < 8:
                    heapq.heappush(longest, item)
                elif item > longest[0]:
                    heapq.heapreplace(longest, item)
            progress["cursor"] = start + len(values)
            progress["longest"] = longest
            checkpoint()
        progress["cohorts"]["longest_smiles"] = sorted(row for _, row, _ in longest)
        progress["sample_smiles"].update({str(row): value for _, row, value in longest})
        progress["phase"] = "samples"
        checkpoint()
    if progress["phase"] == "samples":
        for row in sorted(map(int, progress["sample_smiles"])):
            if row in progress["checked"]:
                continue
            cached = record(store, row)
            validate_record(cached)
            fresh = process_smiles(progress["sample_smiles"][str(row)])
            validate_record(fresh)
            if cached.status != fresh.status:
                raise ValueError(f"reuse parity failed: {path} row {row}, status")
            for name in FIELDS:
                a, b = getattr(cached, name), getattr(fresh, name)
                if a.shape != b.shape:
                    raise ValueError(f"reuse parity failed: {path} row {row}, {name} shape")
                same = np.allclose(a, b, rtol=1e-13, atol=1e-9) if name == "formula_mass" else np.array_equal(a, b)
                if not same:
                    raise ValueError(f"reuse parity failed: {path} row {row}, {name}")
            progress["checked"].append(row)
            checkpoint()
        progress["phase"] = "hashes"
        checkpoint()
    for file in sorted([*path.glob("*.npy"), mapping]):
        if str(file.resolve()) not in progress["files"]:
            progress["files"][str(file.resolve())] = identity(file)
            checkpoint()
    files = {Path(key).name: entry for key, entry in progress["files"].items() if Path(key).suffix == ".npy"}
    return {"path": str(path.resolve()), "mapping": progress["files"][str(mapping.resolve())], "corpus": corpus,
            "files": files, "molecules": len(store), "cohorts": progress["cohorts"], "checked_rows": progress["checked"],
            "evidence_scope": "empirical sampled compatibility; original producer provenance unavailable; all reused ranges checked during prepare"}


class ShardWriter:
    """Disk-streamed records; finalization copies bounded slices into .npy memmaps."""

    def __init__(self, path: Path, signature: str | None = None):
        self.path = path
        self.signature = signature
        path.mkdir(parents=True, exist_ok=True)
        progress = path / "partial.json"
        if progress.exists():
            saved = json.loads(progress.read_text())
            if saved["signature"] != signature:
                raise RuntimeError("partial shard record mapping changed")
            self.counts, self.status = saved["counts"], saved["status"]
        else:
            self.counts, self.status = {off: [] for off in OFFSETS}, []
        self.handles = {}
        for name, (dtype, tail, off) in FIELDS.items():
            file = path / f"{name}.bin"
            expected = sum(self.counts[off]) * dtype.itemsize * int(np.prod(tail or (1,)))
            if expected and (not file.exists() or file.stat().st_size < expected):
                raise RuntimeError("partial shard durable data is missing")
            stream = file.open("r+b" if file.exists() else "w+b")
            stream.truncate(expected)
            stream.seek(expected)
            self.handles[name] = stream
        self.checkpoint()

    def checkpoint(self):
        for stream in self.handles.values():
            stream.flush()
            os.fsync(stream.fileno())
        write_json(self.path / "partial.json", {"signature": self.signature, "counts": self.counts, "status": self.status})

    def append(self, rec: MolRecord):
        validate_record(rec)
        self.status.append(rec.status)
        for off, field in OFFSETS.items():
            self.counts[off].append(len(getattr(rec, field)))
        for name, stream in self.handles.items():
            arr = np.ascontiguousarray(getattr(rec, name))
            if arr.size:
                stream.write(memoryview(arr).cast("B"))

    def finish(self, smiles: list[str], extra: dict) -> dict:
        self.checkpoint()
        for stream in self.handles.values():
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
        totals = {off: sum(values) for off, values in self.counts.items()}
        for name, (dtype, tail, off) in FIELDS.items():
            shape = (totals[off], *tail)
            destination = np.lib.format.open_memmap(self.path / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
            if totals[off]:
                source = np.memmap(self.path / f"{name}.bin", mode="r", dtype=dtype, shape=shape)
                width = max(1, COPY_BYTES // (dtype.itemsize * int(np.prod(tail or (1,)))))
                for start in range(0, len(source), width):
                    destination[start:start + width] = source[start:start + width]
                del source
            destination.flush()
            del destination
        for off, values in self.counts.items():
            np.save(self.path / f"{off}.npy", np.r_[0, np.cumsum(values, dtype=np.int64)])
        np.save(self.path / "status.npy", np.asarray(self.status, np.int8))
        pq.write_table(pa.table({"smiles": smiles}), self.path / "smiles.parquet")
        result = {"molecules": len(smiles), "totals": totals, "first": smiles[0], "last": smiles[-1], **extra}
        result["files"] = {file.name: {"sha256": digest(file), **stat(file)}
                           for file in [*self.path.glob("*.npy"), self.path / "smiles.parquet"]}
        write_json(self.path / "shard.json", result)
        # Retain every authoritative raw field until all final arrays and the
        # completed shard manifest exist, so interrupted finalization can replay.
        for name in FIELDS:
            (self.path / f"{name}.bin").unlink()
        (self.path / "partial.json").unlink()
        return result


def verify_bindings(state: dict):
    if state["source_code"] != source_code():
        raise RuntimeError("cache producer code changed; use the frozen helper/module path")
    bound(state["candidates"])
    for source in state["sources"]:
        if source is not None:
            bound(source["mapping"])
            for entry in source["files"].values():
                bound(entry)


def release_pages(store: MolStore):
    """Drop this process's file-backed data pages; leave small offset/index arrays warm."""
    for name in FIELDS:
        array = getattr(store, name)
        if isinstance(array.base, mmap.mmap):
            array.base.madvise(mmap.MADV_DONTNEED)


def prepare(args) -> tuple[int, dict]:
    out = args.out.resolve()
    state_path = out / "prepare.json"
    end = time.monotonic() + args.session_seconds
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["candidates"]["path"] != str(args.candidates.resolve()) or state["shard_size"] != args.shard_size:
            raise ValueError("resume inputs/shard size differ")
        if state["source_paths"] != [str(path.resolve()) for path in args.sources]:
            raise ValueError("resume reuse sources differ")
        verify_bindings(state)
    else:
        state = {"source_code": source_code(), "candidates": identity(args.candidates), "shard_size": args.shard_size,
                 "source_paths": [str(path.resolve()) for path in args.sources], "sources": [None] * len(args.sources),
                 "prepared": 0, "last_smiles": "", "shards": [], "status": "mapping"}
        write_json(state_path, state)
    with contextlib.closing(connect(out)) as db:
        seen = cursor(db, "targets")
        for start, values in strings(args.candidates, start_row=seen):
            with db:
                db.executemany("INSERT OR IGNORE INTO target(smiles) VALUES (?)", ((s,) for s in values))
                save_cursor(db, "targets", start + len(values))
            if time.monotonic() >= end:
                return 75, {"status": "resume", "stage": "mapping", "candidate_rows_seen": start + len(values)}
        for source_id, path in enumerate(args.sources):
            if state["status"] != "mapping":
                break
            if time.monotonic() >= end:
                return 75, {"status": "resume", "stage": "source_audit", "source": source_id}
            if state["sources"][source_id] is None:
                corpus = not (path / "smiles.parquet").exists()
                corpus_root = args.corpus_structures.resolve().parents[2]
                if corpus and path.resolve() != (corpus_root / "data/molstore/corpus").resolve():
                    raise ValueError("a reuse store without a SMILES sidecar must be the known competition corpus")
                mapping = args.corpus_structures if corpus else path / "smiles.parquet"
                try:
                    state["sources"][source_id] = {"accepted": True, **audit_source(
                        path, mapping, corpus, out / "audits" / f"source_{source_id}.json", end)}
                except SessionExpired:
                    return 75, {"status": "resume", "stage": "source_audit", "source": source_id}
                except (ValueError, FileNotFoundError) as error:
                    state["sources"][source_id] = {"accepted": False, "path": str(path.resolve()),
                                                   "mapping": identity(mapping), "files": {}, "reason": str(error)}
                    print(json.dumps({"stage": "source_audit", "source": source_id,
                                      "status": "rejected", "reason": str(error)}), flush=True)
                write_json(state_path, state)
            source = state["sources"][source_id]
            if not source["accepted"]:
                continue
            seen = cursor(db, f"source_{source_id}")
            for start, values in strings(Path(source["mapping"]["path"]), source["corpus"], start_row=seen):
                with db:
                    db.executemany("UPDATE target SET source=?,source_row=? WHERE smiles=? AND source IS NULL",
                                   ((source_id, row, s) for row, s in enumerate(values, start)))
                    save_cursor(db, f"source_{source_id}", start + len(values))
                if time.monotonic() >= end:
                    return 75, {"status": "resume", "stage": "source_mapping", "source": source_id, "rows_seen": start + len(values)}
        if state["status"] == "mapping":
            state["molecules"] = db.execute("SELECT COUNT(*) FROM target").fetchone()[0]
            state["reuse_counts"] = {str(row[0]): row[1] for row in db.execute("SELECT source,COUNT(*) FROM target GROUP BY source")}
            state["status"] = "building"
            write_json(state_path, state)
        stores = [MolStore(Path(source["path"])) if source["accepted"] else None for source in state["sources"]]
        (out / "shards").mkdir(exist_ok=True)
        with contextlib.ExitStack() as stack:
            pool = None
            while state["prepared"] < state["molecules"] and time.monotonic() < end:
                rows = db.execute("SELECT smiles,source,source_row FROM target WHERE smiles>? ORDER BY smiles LIMIT ?",
                                  (state["last_smiles"], args.shard_size)).fetchall()
                number = state["prepared"]
                final = out / "shards" / f"{number:09d}"
                pending = final.with_name(final.name + ".pending")
                if final.exists():
                    meta = json.loads((final / "shard.json").read_text())
                    if meta["first"] != rows[0][0] or meta["last"] != rows[-1][0] or meta["molecules"] != len(rows):
                        raise RuntimeError("orphaned completed shard disagrees with mapping")
                else:
                    if (pending / "shard.json").exists():
                        meta = json.loads((pending / "shard.json").read_text())
                        if meta["first"] != rows[0][0] or meta["last"] != rows[-1][0] or meta["molecules"] != len(rows):
                            raise RuntimeError("finalized pending shard disagrees with mapping")
                        for name, entry in meta["files"].items():
                            if stat(pending / name) != {key: entry[key] for key in ("size", "mtime_ns", "inode")}:
                                raise RuntimeError("finalized pending shard payload changed")
                    else:
                        if not (pending / "partial.json").exists():
                            shutil.rmtree(pending, ignore_errors=True)
                        signature = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
                        writer = ShardWriter(pending, signature)
                        remaining = rows[len(writer.status):]
                        missing = [s for s, source_id, _ in remaining if source_id is None]
                        if missing and pool is None:
                            pool = stack.enter_context(mp.get_context("spawn").Pool(args.workers))
                        generated = pool.imap(process_smiles, missing, chunksize=4) if missing else iter(())
                        try:
                            for _, source_id, source_row in remaining:
                                writer.append(next(generated) if source_id is None else record(stores[source_id], source_row))
                                if len(writer.status) % 128 == 0:
                                    writer.checkpoint()
                                if time.monotonic() >= end:
                                    writer.checkpoint()
                                    return 75, {"status": "resume", "stage": "partial_shard", "prepared": number,
                                                "partial_records": len(writer.status)}
                            meta = writer.finish([s for s, _, _ in rows],
                                                 {"start": number, "fresh": sum(source_id is None for _, source_id, _ in rows)})
                        finally:
                            for stream in writer.handles.values():
                                stream.close()
                    verify_bindings(state)
                    pending.replace(final)
                    sync_directory(final.parent)
                    for store in stores:
                        if store is not None:
                            release_pages(store)
                state["prepared"] += len(rows)
                state["last_smiles"] = meta["last"]
                state["shards"].append(final.name)
                write_json(state_path, state)
                print(json.dumps({"stage": "prepare", "prepared": state["prepared"], "molecules": state["molecules"]}), flush=True)
        state["status"] = "complete" if state["prepared"] == state["molecules"] else "building"
        write_json(state_path, state)
    return (0 if state["status"] == "complete" else 75), {"status": state["status"], "stage": "prepare",
                                                            "prepared": state["prepared"], "molecules": state["molecules"],
                                                            "reuse_counts": state["reuse_counts"]}


def copy_array(source, destination, start: int):
    width = max(1, COPY_BYTES // (source.dtype.itemsize * int(np.prod(source.shape[1:] or (1,)))))
    for offset in range(0, len(source), width):
        stop = min(len(source), offset + width)
        destination[start + offset:start + stop] = source[offset:stop]


def merge(args) -> tuple[int, dict]:
    out = args.out.resolve()
    prepared = json.loads((out / "prepare.json").read_text())
    verify_bindings(prepared)
    if prepared["status"] != "complete":
        raise ValueError("prepare must be complete before merge")
    output = out / "molstore"
    if (output / "COMPLETED").exists() and (output / "transfer_cache.json").exists():
        if (output / "COMPLETED").read_text().strip() != digest(output / "transfer_cache.json"):
            # Recover a legacy interrupted marker write; the payload's own bound
            # manifest is still verified below before rewriting the marker.
            (output / "COMPLETED").unlink()
        else:
            final = json.loads((output / "transfer_cache.json").read_text())
            for name, metadata in final["files"].items():
                if stat(output / name) != {key: metadata[key] for key in ("size", "mtime_ns", "inode")}:
                    raise RuntimeError(f"completed cache payload changed: {name}")
            return 0, {"status": "complete", "stage": "merge", "path": str(output)}
    output.mkdir(exist_ok=True)
    state_path = out / "merge.json"
    metas = [json.loads((out / "shards" / name / "shard.json").read_text()) for name in prepared["shards"]]
    total = {off: sum(meta["totals"][off] for meta in metas) for off in OFFSETS}
    n = prepared["molecules"]
    if not state_path.exists():
        for name, (dtype, tail, off) in FIELDS.items():
            dest = np.lib.format.open_memmap(output / f"{name}.npy", mode="w+", dtype=dtype, shape=(total[off], *tail))
            dest.flush()
            del dest
        for off in OFFSETS:
            dest = np.lib.format.open_memmap(output / f"{off}.npy", mode="w+", dtype=np.int64, shape=(n + 1,))
            dest[0] = 0
            dest.flush()
            del dest
        dest = np.lib.format.open_memmap(output / "status.npy", mode="w+", dtype=np.int8, shape=(n,))
        dest.flush()
        del dest
        state = {"shard": 0, "molecules": 0, "positions": dict.fromkeys(OFFSETS, 0), "status": "copying"}
        write_json(state_path, state)
    else:
        state = json.loads(state_path.read_text())
    arrays = {name: np.load(output / f"{name}.npy", mmap_mode="r+") for name in [*FIELDS, *OFFSETS, "status"]}
    end = time.monotonic() + args.session_seconds
    while state["shard"] < len(metas) and time.monotonic() < end:
        index = state["shard"]
        shard_path = out / "shards" / prepared["shards"][index]
        for name, metadata in metas[index]["files"].items():
            if stat(shard_path / name) != {key: metadata[key] for key in ("size", "mtime_ns", "inode")}:
                raise RuntimeError(f"prepared shard payload changed: {shard_path}/{name}")
        source = MolStore(shard_path)
        validate_store(source)
        begin = state["molecules"]
        for name, (_, _, off) in FIELDS.items():
            copy_array(getattr(source, name), arrays[name], state["positions"][off])
        for off in OFFSETS:
            arrays[off][begin + 1:begin + len(source) + 1] = getattr(source, off)[1:] + state["positions"][off]
            state["positions"][off] += metas[index]["totals"][off]
        arrays["status"][begin:begin + len(source)] = source.status
        # fsync persists shared-mmap writes without scanning every mapping's
        # entire virtual length. Drop clean pages to keep process RSS bounded.
        for name, value in arrays.items():
            with (output / f"{name}.npy").open("rb") as stream:
                os.fsync(stream.fileno())
            value.base.madvise(mmap.MADV_DONTNEED)
        release_pages(source)
        state["shard"] += 1
        state["molecules"] += len(source)
        write_json(state_path, state)
    if state["shard"] < len(metas):
        return 75, {"status": "resume", "stage": "merge", "molecules": state["molecules"], "shards": state["shard"]}
    del arrays
    # Sidecar streams the exact same global SQLite order used by the record shards.
    if not (output / "smiles.parquet").exists():
        with contextlib.closing(connect(out)) as db, pq.ParquetWriter(output / "smiles.parquet.pending", pa.schema([("smiles", pa.string())])) as writer:
            result = db.execute("SELECT smiles FROM target ORDER BY smiles")
            while rows := result.fetchmany(BATCH):
                writer.write_table(pa.table({"smiles": [row[0] for row in rows]}))
        (output / "smiles.parquet.pending").replace(output / "smiles.parquet")
    validate_store(MolStore(output))
    # File hashes are individually durable; a session resumes finalization rather
    # than rereading already hashed multi-GB arrays.
    state.setdefault("files", {})
    for file in sorted([*output.glob("*.npy"), output / "smiles.parquet"]):
        if file.name not in state["files"]:
            before = stat(file)
            state["files"][file.name] = {"sha256": digest(file), **before}
            if stat(file) != before:
                raise RuntimeError(f"merged output changed while hashing: {file}")
            write_json(state_path, state)
        elif stat(file) != {key: state["files"][file.name][key] for key in ("size", "mtime_ns", "inode")}:
            raise RuntimeError(f"previously hashed merged payload changed: {file}")
        if time.monotonic() >= end:
            return 75, {"status": "resume", "stage": "final_hashes", "files_hashed": len(state["files"])}
    verify_bindings(prepared)
    final = {"status": "complete", "molecules": n, "smiles_sha256": state["files"]["smiles.parquet"]["sha256"],
             "files": state["files"], "source_code": prepared["source_code"], "candidates": prepared["candidates"],
             "reuse_counts": prepared["reuse_counts"], "source_audits": prepared["sources"],
             "prepare_sha256": digest(out / "prepare.json"), "mapping_sha256": digest(out / "mapping.sqlite")}
    write_json(output / "transfer_cache.json", final)
    write_marker(output / "COMPLETED", digest(output / "transfer_cache.json") + "\n")
    state["status"] = "complete"
    write_json(state_path, state)
    return 0, {"status": "complete", "stage": "merge", "path": str(output), "molecules": n}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare-session")
    prepare_parser.add_argument("--candidates", type=Path, required=True)
    prepare_parser.add_argument("--sources", type=Path, nargs="*", default=[])
    prepare_parser.add_argument("--corpus-structures", type=Path, default=ROOT / "data/corpus/structures.parquet")
    prepare_parser.add_argument("--workers", type=int, default=8)
    prepare_parser.add_argument("--shard-size", type=int, default=512)
    merge_parser = commands.add_parser("merge-session")
    for command in (prepare_parser, merge_parser):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--session-seconds", type=float, default=1380)
    args = parser.parse_args()
    if args.session_seconds <= 0 or (args.command == "prepare-session" and (args.workers < 1 or args.shard_size < 1)):
        parser.error("positive session duration, worker count and shard size required")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "transfer_cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code, result = prepare(args) if args.command == "prepare-session" else merge(args)
    print(json.dumps(result), flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
