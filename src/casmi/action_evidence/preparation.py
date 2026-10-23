"""Resumable CPU chemistry preparation, independent of frozen neural exports.

The packed-record copying strategy follows the audited FCP transfer-cache producer;
this module has no dependency on that experiment's executor or mutable source tree.
Only a completed, fully hashed cache with matching chemistry producer bytes can
supply exact-SMILES records. Its empirical original-source compatibility scope is
retained in the new manifest, rather than promoted to historical producer proof.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import rdBase

from casmi import chem, fragments, molstore
from casmi.action_evidence.data import load_groups, sha256
from casmi.action_evidence.producer_equivalence import same_producer
from casmi.molstore import MolRecord, MolStore, process_smiles

# Array -> record-count offset. The on-disk schema is the existing MolStore API.
FIELDS = {
    "atom_feat": (np.dtype("i1"), (9,), "atom_off"),
    "bonds": (np.dtype("i2"), (2,), "bond_off"),
    "bond_feat": (np.dtype("i1"), (3,), "bond_off"),
    "frag_lo": (np.dtype("u8"), (), "frag_off"),
    "frag_hi": (np.dtype("u8"), (), "frag_off"),
    "frag_cuts": (np.dtype("i1"), (), "frag_off"),
    "frag_cut_bonds": (np.dtype("i2"), (3,), "frag_off"),
    "frag_formula": (np.dtype("i4"), (), "frag_off"),
    "formulas": (np.dtype("i2"), (16,), "formula_off"),
    "formula_mass": (np.dtype("f8"), (), "formula_off"),
}
OFFSET_FIELDS = {"atom_off": "atom_feat", "bond_off": "bonds", "frag_off": "frag_lo", "formula_off": "formulas"}


def _atomic_json(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def producer_binding() -> dict:
    return {"modules": {name: sha256(Path(module.__file__)) for name, module in
                         (("molstore", molstore), ("fragments", fragments), ("chem", chem))},
            "preparation_sha256": sha256(Path(__file__)), "rdkit": rdBase.rdkitVersion,
            "numpy": np.__version__, "recipe": {"max_k": molstore.MAX_K,
                "max_fragments": molstore.MAX_FRAGMENTS, "max_atoms": fragments.MAX_ATOMS,
                "elements": list(chem.ELEMENTS)}}


def _file_stamp(path: Path):
    stat = path.stat()
    return {"device": stat.st_dev, "inode": stat.st_ino, "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def _lease_expired(started, seconds):
    return seconds is not None and time.monotonic() - started >= seconds


def _verified_reuse(cache: Path | None, binding: dict, verified_receipt: Path | None = None):
    if cache is None:
        return None, {}, None
    cache = cache.resolve()
    preparation_bytes = (cache / "prepare.json").read_bytes()
    merge_bytes = (cache / "merge.json").read_bytes()
    preparation = json.loads(preparation_bytes)
    merged = json.loads(merge_bytes)
    source = preparation["source_code"]
    if preparation["status"] != "complete" or merged["status"] != "complete":
        raise ValueError("reuse cache is incomplete")
    if (any(source["modules"][name]["sha256"] != digest for name, digest in binding["modules"].items())
            or any(source[key] != binding[key] for key in ("rdkit", "numpy", "recipe"))):
        raise ValueError("reuse cache chemistry producer/configuration differs")
    folder = cache / "molstore"
    expected = {f"{name}.npy" for name in FIELDS} | {f"{name}.npy" for name in OFFSET_FIELDS}
    expected |= {"status.npy", "smiles.parquet"}
    if set(merged["files"]) != expected:
        raise ValueError("reuse cache manifest has incomplete array coverage")
    stamps = {name: _file_stamp(folder / name) for name in merged["files"]}
    validation = {"cache": str(cache), "producer": binding,
                  "prepare_sha256": hashlib.sha256(preparation_bytes).hexdigest(),
                  "merge_sha256": hashlib.sha256(merge_bytes).hexdigest(),
                  "files": {name: {"sha256": entry["sha256"], "stamp": stamps[name]}
                            for name, entry in merged["files"].items()}}
    # An unchanged inode/ctime/mtime/size resumes the prior full hash proof. Any
    # metadata change forces complete hashing; file ctime cannot be restored by
    # ordinary writers. This is recorded as continuity evidence, not a new hash.
    verified = json.loads(verified_receipt.read_text()) if verified_receipt is not None and verified_receipt.exists() else None
    if verified != validation:
        for name, entry in merged["files"].items():
            if sha256(folder / name) != entry["sha256"]:
                raise ValueError(f"reuse cache payload changed: {name}")
        if stamps != {name: _file_stamp(folder / name) for name in merged["files"]}:
            raise ValueError("reuse cache changed while hashing")
        if verified_receipt is not None:
            _atomic_json(verified_receipt, validation)
    store = MolStore(folder)
    smiles = pl.read_parquet(folder / "smiles.parquet")["smiles"].to_list()
    if len(smiles) != len(store) or len(set(smiles)) != len(smiles) or len(store) != merged["molecules"]:
        raise ValueError("reuse cache molecule mapping mismatch")
    for name, (dtype, tail, offset) in FIELDS.items():
        array, offsets = getattr(store, name), getattr(store, offset)
        if array.dtype != dtype or array.shape[1:] != tail or array.ndim != len(tail) + 1:
            raise ValueError(f"reuse cache schema mismatch: {name}")
        if (offsets.dtype != np.int64 or offsets.shape != (len(store) + 1,) or offsets[0] != 0
                or offsets[-1] != len(array) or (np.diff(offsets) < 0).any()):
            raise ValueError(f"reuse cache offsets mismatch: {offset}")
    receipt = {"path": str(cache), "prepare_sha256": hashlib.sha256(preparation_bytes).hexdigest(),
               "merge_sha256": hashlib.sha256(merge_bytes).hexdigest(),
               "claim_scope": "completed current-producer cache; original reused stores have empirical sampled compatibility",
               "source_scopes": [s.get("evidence_scope") for s in preparation["sources"] if s.get("accepted")],
               "full_hash_proof_with_unchanged_file_stamps": validation}
    return store, dict(zip(smiles, range(len(smiles)), strict=True)), receipt


def _record(store: MolStore, index: int) -> MolRecord:
    values = {}
    for name, (_, _, offset) in FIELDS.items():
        offsets = getattr(store, offset)
        values[name] = np.asarray(getattr(store, name)[offsets[index]:offsets[index + 1]])
    return MolRecord(status=int(store.status[index]), **values)


def _pack(records: list[MolRecord]) -> dict:
    arrays = {name: np.concatenate([getattr(record, name) for record in records]) for name in FIELDS}
    arrays.update({offset: np.r_[0, np.cumsum([len(getattr(record, field)) for record in records], dtype=np.int64)]
                   for offset, field in OFFSET_FIELDS.items()})
    arrays["status"] = np.asarray([record.status for record in records], dtype=np.int8)
    return arrays


def _finalize(shards: list[dict], stage: Path, smiles: list[str]):
    stage.mkdir(exist_ok=True)
    totals = {name: sum(shard["totals"][name] for shard in shards) for name in OFFSET_FIELDS}
    arrays = {name: np.lib.format.open_memmap(stage / f"{name}.npy", mode="w+", dtype=dtype,
                                             shape=(totals[offset], *tail))
              for name, (dtype, tail, offset) in FIELDS.items()}
    offsets = {name: np.lib.format.open_memmap(stage / f"{name}.npy", mode="w+", dtype=np.int64,
                                              shape=(len(smiles) + 1,)) for name in OFFSET_FIELDS}
    status = np.lib.format.open_memmap(stage / "status.npy", mode="w+", dtype=np.int8, shape=(len(smiles),))
    position = {name: 0 for name in OFFSET_FIELDS}
    row = 0
    for shard in shards:
        if sha256(Path(shard["path"])) != shard["sha256"]:
            raise ValueError("chemistry shard changed before finalization")
        with np.load(shard["path"], allow_pickle=False) as values:
            n = len(values["status"])
            for name, (_, _, offset) in FIELDS.items():
                start = position[offset]
                arrays[name][start:start + len(values[name])] = values[name]
            for name in offsets:
                offsets[name][row:row + n + 1] = values[name] + position[name]
                position[name] += shard["totals"][name]
            status[row:row + n] = values["status"]
            row += n
        if sha256(Path(shard["path"])) != shard["sha256"]:
            raise ValueError("chemistry shard changed during finalization")
    for array in (*arrays.values(), *offsets.values(), status):
        array.flush()
    pl.DataFrame({"smiles": smiles}).write_parquet(stage / "smiles.parquet")
    files = {file.name: sha256(file) for file in sorted(stage.glob("*.npy"))}
    files["smiles.parquet"] = sha256(stage / "smiles.parquet")
    return files


def prepare_chemistry(packet: Path, workers: int, reuse_cache: Path | None = None, shard_size: int = 256,
                      session_seconds: float | None = None) -> dict:
    """CPU-only durable shards; changing population, code, or reuse source rejects resume.

    ``reuse_cache`` is an explicitly selected completed FCP transfer-cache root.
    Direct legacy MolStores are deliberately ineligible. Records are reused only
    for byte-identical SMILES, preserving atom numbering and fragment enumeration.
    """
    if workers < 1 or shard_size < 1 or (session_seconds is not None and session_seconds <= 0):
        raise ValueError("workers, shard size and session duration must be positive")
    started = time.monotonic()
    load_groups(packet)
    manifest = packet / "chemistry_manifest.json"
    if manifest.exists():
        verify_chemistry(packet)
        return json.loads(manifest.read_text())
    work = packet / "chemistry_preparation"
    work.mkdir(exist_ok=True)
    with (work / "lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("chemistry preparation already has an active writer") from error
        binding = producer_binding()
        source_receipt = work / "reuse_verified.json"
        store, index, reuse = _verified_reuse(reuse_cache, binding, source_receipt)
        smiles = pl.read_parquet(packet / "molecules.parquet")["smiles"].to_list()
        if not smiles or len(set(smiles)) != len(smiles):
            raise ValueError("population molecule table must be nonempty and unique")
        inputs = {"population_sha256": sha256(packet / "manifest.json"),
                  "molecules_sha256": sha256(packet / "molecules.parquet"), "producer": binding,
                  "reuse": reuse, "shard_size": shard_size}
        journal_path = work / "journal.json"
        if journal_path.exists():
            journal = json.loads(journal_path.read_text())
            if journal["inputs"] != inputs:
                raise ValueError("chemistry resume inputs/source binding changed")
        else:
            journal = {"inputs": inputs, "shards": [], "molecules": len(smiles)}
            _atomic_json(journal_path, journal)
        cursor = 0
        for shard in journal["shards"]:
            if sha256(Path(shard["path"])) != shard["sha256"] or shard["start"] != cursor:
                raise ValueError("chemistry checkpoint shard changed")
            cursor += shard["count"]
        with contextlib.ExitStack() as stack:
            # Spawn avoids inheriting Polars/RDKit thread-pool locks.
            pool = stack.enter_context(mp.get_context("spawn").Pool(workers)) if workers > 1 else None
            while cursor < len(smiles):
                if _lease_expired(started, session_seconds):
                    return {"status": "resume", "completed_molecules": cursor, "total_molecules": len(smiles),
                            "journal_sha256": sha256(journal_path)}
                selected = smiles[cursor:cursor + shard_size]
                missing = [s for s in selected if s not in index]
                computed = iter(pool.imap(process_smiles, missing, chunksize=16) if pool else map(process_smiles, missing))
                records = [_record(store, index[s]) if s in index else next(computed) for s in selected]
                arrays = _pack(records)
                path = work / f"shard-{cursor:09d}.npz"
                pending = path.with_suffix(".pending")
                with pending.open("wb") as stream:
                    np.savez(stream, **arrays)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(pending, path)
                journal["shards"].append({"path": str(path.resolve()), "sha256": sha256(path),
                    "start": cursor, "count": len(selected), "reused": len(selected) - len(missing),
                    "totals": {name: int(arrays[name][-1]) for name in OFFSET_FIELDS}})
                cursor += len(selected)
                _atomic_json(journal_path, journal)
        # Verify immutable sources again before exposing a complete store.
        load_groups(packet)
        if sha256(packet / "manifest.json") != inputs["population_sha256"] or producer_binding() != binding:
            raise ValueError("chemistry source/population changed during preparation")
        if reuse_cache is not None and _verified_reuse(reuse_cache, binding, source_receipt)[2] != reuse:
            raise ValueError("reuse binding changed during preparation")
        destination = packet / "molstore"
        if destination.exists():
            recovered = json.loads((destination / "preparation.json").read_text())
            if any(recovered.get(key) != value for key, value in inputs.items()):
                raise ValueError("unpublished chemistry store has different inputs")
            for name, digest in recovered["files"].items():
                if sha256(destination / name) != digest:
                    raise ValueError("unpublished chemistry payload changed")
            _atomic_json(manifest, recovered)
            return recovered
        stage = work / "final.pending"
        files = _finalize(journal["shards"], stage, smiles)
        result = {"schema": "action-evidence-cpu-chemistry-v1", **inputs, "files": files,
                  "molecules": len(smiles), "reused_molecules": sum(s["reused"] for s in journal["shards"]),
                  "newly_computed_molecules": len(smiles) - sum(s["reused"] for s in journal["shards"]),
                  "journal_sha256": sha256(journal_path), "neural_model_states_reused": False}
        _atomic_json(stage / "preparation.json", result)
        os.rename(stage, destination)
        _atomic_json(manifest, result)
        return result


def verify_chemistry(packet: Path) -> MolStore:
    """Require the completed population-bound chemistry artifact before GPU export."""
    load_groups(packet)
    manifest = json.loads((packet / "chemistry_manifest.json").read_text())
    if manifest["schema"] != "action-evidence-cpu-chemistry-v1":
        raise ValueError("unknown chemistry schema")
    if (manifest["population_sha256"] != sha256(packet / "manifest.json")
            or manifest["molecules_sha256"] != sha256(packet / "molecules.parquet")
            or not same_producer(manifest["producer"], producer_binding())):
        raise ValueError("chemistry population/producer binding changed")
    for name, digest in manifest["files"].items():
        if sha256(packet / "molstore" / name) != digest:
            raise ValueError(f"chemistry payload changed: {name}")
    return MolStore(packet / "molstore")
