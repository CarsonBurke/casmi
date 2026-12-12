from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from numba import get_num_threads, njit, prange, set_num_threads
from numpy.lib.format import open_memmap
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.core import chem
from casmi.core.chem import (
    ELEMENT_INDEX,
    ELEMENT_MASSES,
    ELEMENTS,
    MORGAN_BITS,
    MORGAN_RADIUS,
    formula_vector,
    hill,
    metric_key,
    parse_formula,
)
from casmi.core.eval.candidates import label_truth
from casmi.core.fingerprint_bits import _bits, _similarity
from casmi.core.fingerprint_bits import _popcount as _popcount
from casmi.core.holdout import IDENTITY, split_binding
from casmi.core.queries import read_queries
from casmi.core.receipt import differences, file_digest
from casmi.core.structure.digests import skeletons
from casmi.core.structure.skeleton import SKELETON, check_skeleton, skeleton_of

ROOT = Path(__file__).resolve().parents[4]
DB = ROOT / "data/db/structures.parquet"
CORPUS = ROOT / "data/corpus/structures.parquet"
STORE = ROOT / "data/e2s/isomers"
SCRATCH = ROOT / "data/tmp/e2s_20261109/isomers"

MAX_ATOMS = 96
WORDS = MORGAN_BITS // 64
N_ELEMENTS = len(ELEMENTS)

REASONS = ("kept", "unparsable", "fragments", "isotope", "element", "charged", "atoms")
KEPT, UNPARSABLE, FRAGMENTS, ISOTOPE, ELEMENT, CHARGED, ATOMS = range(len(REASONS))

PUBCHEM, COCONUT, LOTUS, LITERATURE, PATENT, RADICAL, DIFFERS = (1 << i for i in range(7))
SOURCES = PUBCHEM | COCONUT | LOTUS | LITERATURE | PATENT
FLAG_NAMES = {"in_pubchem": PUBCHEM, "in_coconut": COCONUT, "in_lotus": LOTUS, "literature": LITERATURE,
              "patent": PATENT, "radical": RADICAL, "formula_differs": DIFFERS}

STRATA = ("np", "annotated", "bulk")
SHARES = (0.4, 0.3, 0.3)
ALPHA = 0.5

METALS = ("Na", "K")
ORDER_SEED = 0x51A7E5EED
DESCRIBE = 2


_GEN = None


def _generator():
    global _GEN
    if _GEN is None:
        RDLogger.DisableLog("rdApp.*")
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    return _GEN


def _reason(mol: Chem.Mol | None) -> int:
    if mol is None:
        return UNPARSABLE
    if len(Chem.GetMolFrags(mol)) != 1:
        return FRAGMENTS
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        return ISOTOPE
    if any(a.GetSymbol() not in ELEMENT_INDEX for a in mol.GetAtoms()):
        return ELEMENT
    if Chem.GetFormalCharge(mol):
        return CHARGED
    return ATOMS if mol.GetNumAtoms() > MAX_ATOMS else KEPT


def _vector(formula: str | None) -> np.ndarray | None:
    try:
        return formula_vector(parse_formula(formula))
    except (KeyError, TypeError, ValueError):
        return None


def describe(smiles: list[str | None], formulas: list[str | None] | None = None) -> dict[str, np.ndarray]:
    n = len(smiles)
    out = {"status": np.zeros(n, np.uint8), "atoms": np.zeros(n, np.uint8), "formula": np.zeros((n, N_ELEMENTS), np.int16),
           "fp": np.zeros((n, WORDS), np.uint64), "skel": np.zeros(n, np.uint64), "radical": np.zeros(n, bool),
           "length": np.zeros(n, np.uint16), "differs": np.zeros(n, bool)}
    gen = _generator()
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if s is not None else None
        out["status"][i] = _reason(mol)
        if out["status"][i]:
            continue
        out["atoms"][i] = mol.GetNumAtoms()
        out["formula"][i] = formula_vector(parse_formula(CalcMolFormula(mol)))
        out["fp"][i] = np.packbits(gen.GetFingerprintAsNumPy(mol)).view(np.uint64)
        out["radical"][i] = any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        out["length"][i] = len(s.encode())
        if formulas is not None:
            source = _vector(formulas[i])
            out["differs"][i] = source is None or not np.array_equal(source, out["formula"][i])
        out["skel"][i] = skeleton_of(mol)
    return out


def _describe(task: tuple[list, list | None]) -> dict[str, np.ndarray]:
    return describe(*task)


def _metric_keys(smiles: list[str]) -> np.ndarray:
    return np.array([metric_key(s) or "" for s in smiles], "S14")


def _pool_map(fn, tasks: list, workers: int) -> Iterator:
    if workers < 2:
        yield from map(fn, tasks)
        return
    with mp.get_context("forkserver").Pool(workers) as pool:
        yield from pool.imap(fn, tasks)


def _batches(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def describe_many(smiles: list[str | None], workers: int, formulas: list[str | None] | None = None,
                  batch: int = 4096) -> dict[str, np.ndarray]:
    tasks = list(zip(_batches(smiles, batch), _batches(formulas, batch) if formulas is not None
                     else [None] * len(_batches(smiles, batch)), strict=True))
    parts = list(_pool_map(_describe, tasks, workers))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else describe([])


_MIX = np.random.default_rng(20261109).integers(1, 1 << 63, N_ELEMENTS, dtype=np.uint64) | np.uint64(1)


def _splitmix(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64, copy=True)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def formula_keys(vectors: np.ndarray) -> np.ndarray:
    return _splitmix((vectors.astype(np.int64).astype(np.uint64) * _MIX).sum(1, dtype=np.uint64))


def _save_array(path: Path, a: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, a)
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _save(directory: Path, arrays: dict[str, np.ndarray], manifest: dict | None = None) -> None:
    tmp = directory.with_name(f".{directory.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name, a in arrays.items():
        with open(tmp / f"{name}.npy", "wb") as f:
            np.save(f, a)
            os.fsync(f.fileno())
    if manifest is not None:
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(directory, ignore_errors=True)
    os.replace(tmp, directory)


def _digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def _database(db: Path) -> dict:
    stat = db.stat()
    return {"path": str(db.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "rows": pq.ParquetFile(db).metadata.num_rows}


def _bind_map(scratch: Path, db: Path) -> None:
    path, now = scratch / "map/manifest.json", {"database": _database(db), "describe": DESCRIBE}
    if path.exists():
        changed = differences(json.loads(path.read_text()), now)
        if changed:
            raise ValueError(f"{scratch / 'map'} describes another database or by another `describe`: {changed}; "
                             "remove it and rerun the map stage")
        return
    parts = sorted((scratch / "map").glob("[0-9]*"))
    if any(p.stat().st_mtime_ns <= now["database"]["mtime_ns"] for p in parts):
        raise ValueError(f"{scratch / 'map'} has parts older than {db} and no manifest: remove it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(now, indent=2) + "\n")


def _load(directory: Path, names: tuple[str, ...] | None = None, mmap: bool = False) -> dict[str, np.ndarray]:
    paths = sorted(directory.glob("*.npy")) if names is None else [directory / f"{n}.npy" for n in names]
    return {p.stem: np.load(p, mmap_mode="r" if mmap else None) for p in paths}


def _log(start: float, message: str) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def build_map(db: Path, scratch: Path, workers: int) -> None:
    start = time.time()
    _bind_map(scratch, db)
    file = pq.ParquetFile(db)
    todo = [g for g in range(file.metadata.num_row_groups) if not (scratch / f"map/{g:04d}").exists()]
    _log(start, f"map: {len(todo)} of {file.metadata.num_row_groups} row groups to do")
    if not todo:
        return
    with mp.get_context("forkserver").Pool(workers) as pool:
        for g in todo:
            table = file.read_row_group(g, columns=["smiles", "formula"])
            smiles, formulas = table["smiles"].to_pylist(), table["formula"].to_pylist()
            parts = list(pool.imap(_describe, zip(_batches(smiles, 4096), _batches(formulas, 4096), strict=True)))
            d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            kept = d["status"] == KEPT
            _save(scratch / f"map/{g:04d}", {"status": d["status"]} | {k: v[kept] for k, v in d.items() if k != "status"})
            _log(start, f"map: row group {g}: {int(kept.sum())} of {len(kept)} kept")


def _map_parts(scratch: Path, db: Path) -> tuple[list[Path], np.ndarray]:
    _bind_map(scratch, db)
    meta = pq.ParquetFile(db).metadata
    parts = [scratch / f"map/{g:04d}" for g in range(meta.num_row_groups)]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        raise FileNotFoundError(f"map stage incomplete: row groups {missing[:5]} ...")
    return parts, np.concatenate([[0], np.cumsum([meta.row_group(g).num_rows for g in range(meta.num_row_groups)])])


def build_index(db: Path, scratch: Path) -> None:
    start = time.time()
    parts, base = _map_parts(scratch, db)
    db_row, key, skel, vectors, dropped = [], [], [], [], np.zeros(len(REASONS), np.int64)
    for g, part in enumerate(parts):
        d = _load(part, ("status", "formula", "skel"))
        dropped += np.bincount(d["status"], minlength=len(REASONS))
        db_row.append((base[g] + np.flatnonzero(d["status"] == KEPT)).astype(np.uint32))
        key.append(formula_keys(d["formula"]))
        skel.append(d["skel"])
        vectors.append(np.unique(d["formula"], axis=0))
    db_row, key, skel = np.concatenate(db_row), np.concatenate(key), np.concatenate(skel)
    vectors = np.unique(np.concatenate(vectors), axis=0)
    group_key = formula_keys(vectors)
    if len(np.unique(group_key)) != len(vectors):
        raise ValueError("two formulas share a formula key: change `_MIX`")
    if vectors[:, [ELEMENT_INDEX[e] for e in METALS]].any():
        raise ValueError(f"kept rows with a covalently bound metal ({METALS}): their identities need another prefilter")
    mass = vectors.astype(np.float64) @ ELEMENT_MASSES
    order = np.lexsort((group_key, mass))
    vectors, group_key, mass = vectors[order], group_key[order], mass[order]
    by_key = np.argsort(group_key)
    group = by_key[np.searchsorted(group_key[by_key], key)].astype(np.int32)
    del key
    at = 0
    for part in parts:
        formula = np.load(part / "formula.npy")
        if not np.array_equal(vectors[group[at:at + len(formula)]], formula):
            raise ValueError(f"{part}: a row's group is not its formula")
        at += len(formula)
    _log(start, f"index: {len(db_row)} rows kept, {len(vectors)} formulas; dropped "
                f"{dict(zip(REASONS[1:], dropped[1:].tolist(), strict=True))}")
    by_class = np.lexsort((skel, group))
    g, s = group[by_class], skel[by_class]
    first = np.concatenate([[True], (g[1:] != g[:-1]) | (s[1:] != s[:-1])])
    size = np.diff(np.concatenate([np.flatnonzero(first), [len(g)]]))
    shared = np.zeros(len(db_row), bool)
    shared[by_class] = np.repeat(size > 1, size)
    _log(start, f"index: {int(shared.sum())} rows ({shared.mean():.4f}) share formula and skeleton with another row, "
                f"in {int((size > 1).sum())} classes; largest {int(size.max())}")
    _save(scratch / "index", {"db_row": db_row, "group": group, "skel": skel, "shared": shared, "dropped": dropped,
                              "group_formula": vectors, "group_mass": mass, "group_key": group_key},
          json.loads((scratch / "map/manifest.json").read_text()))


def _index_arrays(scratch: Path, names: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    made = scratch / "index/manifest.json"
    now = json.loads((scratch / "map/manifest.json").read_text())
    if not made.exists() or json.loads(made.read_text()) != now:
        raise ValueError(f"{scratch / 'index'} was made from other map parts than {scratch / 'map'}'s "
                         f"(database, `describe` {now['describe']}): rerun the index stage")
    return _load(scratch / "index", names)


def build_keys(db: Path, scratch: Path, workers: int) -> None:
    start = time.time()
    file = pq.ParquetFile(db)
    index = _index_arrays(scratch, ("db_row", "shared"))
    rows = index["db_row"][index["shared"]].astype(np.int64)
    _, base = _map_parts(scratch, db)
    todo = [g for g in range(len(base) - 1) if not (scratch / f"keys/{g:04d}").exists()]
    _log(start, f"keys: {len(rows)} rows; {len(todo)} of {len(base) - 1} row groups to do")
    if not todo:
        return
    with mp.get_context("forkserver").Pool(workers) as pool:
        for g in todo:
            mine = rows[np.searchsorted(rows, base[g]):np.searchsorted(rows, base[g + 1])]
            smiles = file.read_row_group(g, columns=["smiles"])["smiles"].take(mine - base[g]).to_pylist()
            keys = list(pool.imap(_metric_keys, _batches(smiles, 256)))
            _save(scratch / f"keys/{g:04d}", {"db_row": mine.astype(np.uint32),
                                              "key": np.concatenate(keys) if keys else np.zeros(0, "S14")})
            _log(start, f"keys: row group {g}: {len(mine)} keys")


def _key_words(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.zeros((len(keys), 16), np.uint8)
    padded[:, :14] = np.frombuffer(keys.tobytes(), np.uint8).reshape(-1, 14)
    words = padded.view(np.uint64)
    return words[:, 0].copy(), words[:, 1].copy()


@njit(cache=True)
def _copy_strings(data, starts, stops, heap, where):
    for i in range(len(starts)):
        n = stops[i] - starts[i]
        heap[where[i]:where[i] + n] = data[starts[i]:stops[i]]


def _string_buffers(column) -> tuple[np.ndarray, np.ndarray]:
    array = column.combine_chunks()
    if array.null_count:
        raise ValueError("null strings in the database")
    off = np.frombuffer(array.buffers()[1], np.int64, len(array) + 1, array.offset * 8)
    return np.frombuffer(array.buffers()[2], np.uint8), off


def build_store(db: Path, scratch: Path, out: Path) -> None:
    start = time.time()
    parts, base = _map_parts(scratch, db)
    index = _index_arrays(scratch)
    db_row, group, skel, shared = index["db_row"], index["group"], index["skel"], index["shared"]
    n, n_groups = len(db_row), len(index["group_key"])

    keyed = np.flatnonzero(shared)
    keys = np.concatenate([np.load(scratch / f"keys/{g:04d}/key.npy") for g in range(len(parts))])
    key_db_row = np.concatenate([np.load(scratch / f"keys/{g:04d}/db_row.npy") for g in range(len(parts))])
    if not np.array_equal(key_db_row, db_row[keyed]):
        raise ValueError("the keys stage does not match the index")
    rand = _splitmix(db_row.astype(np.uint64) ^ np.uint64(ORDER_SEED))
    k0, k1 = _key_words(keys)
    unkeyed = keys == b""
    k0[unkeyed], k1[unkeyed] = keyed[unkeyed], 1 << 63
    by_identity = np.lexsort((rand[keyed], k1, k0, skel[keyed], group[keyed]))
    a = [x[by_identity] for x in (group[keyed], skel[keyed], k0, k1)]
    first = np.concatenate([[True], np.any([x[1:] != x[:-1] for x in a], axis=0)])
    duplicate = np.zeros(n, bool)
    duplicate[keyed[by_identity[~first]]] = True
    rep = np.arange(n, dtype=np.int64)
    rep[keyed[by_identity]] = keyed[by_identity[np.flatnonzero(first)[np.cumsum(first) - 1]]]
    del a, k0, k1, by_identity, first
    _log(start, f"write: {n} rows, {int(duplicate.sum())} tautomeric duplicates of another row "
                f"({duplicate.mean():.4f}), {int(unkeyed.sum())} of {len(keyed)} keyed rows without a key")

    order = np.lexsort((rand, duplicate, group))
    where = np.empty(n, np.int64)
    where[order] = np.arange(n)
    del rand
    group_off = np.concatenate([[0], np.cumsum(np.bincount(group, minlength=n_groups))]).astype(np.int64)
    group_rep = np.bincount(group[~duplicate], minlength=n_groups).astype(np.int64)
    ident = where[rep][order].astype(np.uint32)
    del rep

    file = pq.ParquetFile(db)
    bounds = np.searchsorted(db_row, base)
    atoms, flags = np.zeros(n, np.uint8), np.zeros(n, np.uint8)
    np_likeness, length = np.full(n, np.nan, np.float32), np.zeros(n, np.int64)
    columns = ["in_pubchem", "in_coconut", "in_lotus", "pc_literature", "pc_patents", "np_likeness"]
    for g, part in enumerate(parts):
        d = _load(part, ("atoms", "radical", "differs", "length"))
        dest = where[bounds[g]:bounds[g + 1]]
        t = pl.from_arrow(file.read_row_group(g, columns=columns))[(db_row[bounds[g]:bounds[g + 1]] - base[g]).astype(np.int64)]
        bits = (t["in_pubchem"].to_numpy() * PUBCHEM | t["in_coconut"].to_numpy() * COCONUT
                | t["in_lotus"].to_numpy() * LOTUS | (t["pc_literature"].fill_null(0).to_numpy() > 0) * LITERATURE
                | (t["pc_patents"].fill_null(0).to_numpy() > 0) * PATENT | d["radical"] * RADICAL | d["differs"] * DIFFERS)
        atoms[dest], flags[dest], length[dest] = d["atoms"], bits.astype(np.uint8), d["length"]
        np_likeness[dest] = t["np_likeness"].cast(pl.Float32).fill_null(np.nan).to_numpy()
    own_flags = flags.copy()
    dup_rows = np.flatnonzero(ident != np.arange(n))
    np.bitwise_or.at(flags, ident[dup_rows], own_flags[dup_rows] & SOURCES)
    smiles_off = np.concatenate([[0], np.cumsum(length)]).astype(np.int64)
    db_to_row = np.full(int(base[-1]), -1, np.int32)
    db_to_row[db_row] = where
    key_where = where[keyed]
    key_order = np.argsort(key_where)
    _log(start, "write: small columns done")

    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)
    build = _digest(db_row[order])
    for stale in ("anchors", "masks"):
        shutil.rmtree(out / stale, ignore_errors=True)
    small = {"group_off": group_off, "group_rep": group_rep, "group_formula": index["group_formula"],
             "group_mass": index["group_mass"], "formula_key": np.sort(index["group_key"]),
             "formula_group": np.argsort(index["group_key"]).astype(np.int32), "ident": ident, "skel": skel[order],
             "key_rows": key_where[key_order], "key": keys[key_order], "flags": flags, "atoms": atoms,
             "np_likeness": np_likeness, "db_row": db_row[order], "db_to_row": db_to_row, "smiles_off": smiles_off}
    small |= _strata(flags, ident, group_off)
    for name, a in small.items():
        _save_array(out / f"{name}.npy", a)
    del small, skel, db_to_row, np_likeness, own_flags
    _log(start, "write: small arrays saved")

    progress = scratch / "write/done.json"
    progress.parent.mkdir(parents=True, exist_ok=True)
    large = {"fp": (np.uint64, (n, WORDS)), "ik14": ("S14", (n,)), "smiles_heap": (np.uint8, (int(smiles_off[-1]),))}
    target = {"build": build, "out": str(out.resolve()), "heap": int(smiles_off[-1])}
    state = json.loads(progress.read_text()) if progress.exists() else {}
    fresh = state.get("target") != target or not all((out / f"{f}.npy").exists() for f in large)
    done = set() if fresh else set(state["done"])
    if fresh:
        progress.unlink(missing_ok=True)
        for name in large:
            (out / f"{name}.npy").unlink(missing_ok=True)
    fp, ik14, heap = (open_memmap(out / f"{name}.npy", "w+" if fresh else "r+", dtype, shape)
                      for name, (dtype, shape) in large.items())
    for g, part in enumerate(parts):
        if g in done:
            continue
        dest = where[bounds[g]:bounds[g + 1]]
        local = (db_row[bounds[g]:bounds[g + 1]] - base[g]).astype(np.int64)
        fp[dest] = np.load(part / "fp.npy")
        table = file.read_row_group(g, columns=["ik14", "smiles"])
        data, off = _string_buffers(table["ik14"])
        if not (np.diff(off) == 14).all():
            raise ValueError("a database key is not 14 bytes")
        ik14[dest] = np.frombuffer(data, "S14", len(off) - 1, off[0])[local]
        data, off = _string_buffers(table["smiles"])
        if not np.array_equal(off[local + 1] - off[local], length[dest]):
            raise ValueError("SMILES lengths changed since the map stage")
        _copy_strings(data, off[local], off[local + 1], heap, smiles_off[dest])
        for a in (fp, ik14, heap):
            a.flush()
        done.add(g)
        tmp = progress.with_suffix(".tmp")
        tmp.write_text(json.dumps({"target": target, "done": sorted(done)}))
        os.replace(tmp, progress)
        _log(start, f"write: part {g} placed")
    meta = {"build": build, "rows": n, "groups": n_groups, "identities": int(n - duplicate.sum()),
            "database": _database(db) | file_digest(db), "describe": DESCRIBE,
            "dropped": dict(zip(REASONS[1:], index["dropped"][1:].tolist(), strict=True)),
            "max_atoms": MAX_ATOMS, "elements": list(ELEMENTS), "fingerprint": f"morgan{MORGAN_RADIUS}-{MORGAN_BITS} bits",
            "keyed_rows": int(len(keyed)), "flags": FLAG_NAMES, "strata": list(STRATA), "skeleton": SKELETON}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    progress.unlink()
    _log(start, f"write: store complete at {out}")


def stratum_of(flags: np.ndarray) -> np.ndarray:
    return np.where(flags & (COCONUT | LOTUS), 0, np.where(flags & (LITERATURE | PATENT), 1, 2)).astype(np.int8)


def _strata(flags: np.ndarray, ident: np.ndarray, group_off: np.ndarray) -> dict[str, np.ndarray]:
    rows = np.flatnonzero((ident == np.arange(len(ident))) & ~(flags & RADICAL).astype(bool))
    stratum = stratum_of(flags[rows])
    order = np.argsort(stratum, kind="stable")
    rows, stratum = rows[order], stratum[order]
    out = {"strata_rows": rows.astype(np.uint32), "strata_start": np.searchsorted(stratum, np.arange(len(STRATA) + 1))}
    for s, name in enumerate(STRATA):
        mine = rows[out["strata_start"][s]:out["strata_start"][s + 1]]
        group = np.searchsorted(group_off, mine, side="right") - 1
        first = np.flatnonzero(np.concatenate([[True], group[1:] != group[:-1]])) if len(mine) else np.zeros(0, np.int64)
        out[f"strata_group_{name}"] = group[first].astype(np.int32)
        out[f"strata_off_{name}"] = np.concatenate([first, [len(mine)]]).astype(np.int64)
    return out


@njit(inline="always")
def _uniform(state):
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> np.uint64(31))) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(inline="always")
def _drawable(r, ident, blocked, own):
    return ident[r] == r and r != own and not (blocked.size and blocked[r])


@njit(inline="always")
def _row(lo, j, skip_lo, skip):
    r = lo + j
    return r + skip if r >= skip_lo else r


@njit(inline="always")
def _index(u, n):
    return min(int(u * n), n - 1)


@njit(cache=True)
def _nearest(fp, ident, blocked, anchor, own, lo, n, skip_lo, skip, scan, block, state, top_rows, top_sims):
    m, size, found = min(n, scan), len(top_rows), 0
    a_bits, u = _bits(anchor), _uniform(state)
    first = _index(u, n)
    for j in range(m):
        if m == n:
            at = j
        elif block:
            at = (first + j) % n
        else:
            at = min(int((j + u) * n / m), n - 1)
        r = _row(lo, at, skip_lo, skip)
        if not _drawable(r, ident, blocked, own):
            continue
        s = _similarity(anchor, a_bits, fp, r)
        if found < size:
            pos = found
            found += 1
        elif s > top_sims[size - 1]:
            pos = size - 1
        else:
            continue
        while pos > 0 and top_sims[pos - 1] < s:
            top_rows[pos], top_sims[pos] = top_rows[pos - 1], top_sims[pos - 1]
            pos -= 1
        top_rows[pos], top_sims[pos] = r, s
    return found


@njit(cache=True)
def _pick(rows, found, want, state, out):
    take = min(want, found)
    for i in range(take):
        j = i + _index(_uniform(state), found - i)
        rows[i], rows[j] = rows[j], rows[i]
        out[i] = rows[i]
    return take


@njit(inline="always")
def _taken(out, count, r):
    taken = False
    for i in range(count):
        taken |= out[i] == r
    return taken


@njit(cache=True)
def _fill(ident, blocked, own, lo, n, skip_lo, skip, state, out, count):
    k = len(out)
    if count >= k or n <= 0:
        return count
    if n <= 4 * k + 16:
        rows = np.empty(n, np.int64)
        m = 0
        for j in range(n):
            r = _row(lo, j, skip_lo, skip)
            if _drawable(r, ident, blocked, own) and not _taken(out, count, r):
                rows[m] = r
                m += 1
        return count + _pick(rows, m, k - count, state, out[count:])
    for _ in range(16 * k + 64):
        r = _row(lo, _index(_uniform(state), n), skip_lo, skip)
        if _drawable(r, ident, blocked, own) and not _taken(out, count, r):
            out[count] = r
            count += 1
            if count == k:
                break
    return count


@njit(cache=True)
def _draw(fp, ident, blocked, anchor, own, lo, n, skip_lo, skip, hard, pool, scan, block, state, out):
    out[:] = -1
    count = 0
    if hard > 0 and n > 0:
        rows, sims = np.empty(pool, np.int64), np.empty(pool, np.float64)
        found = _nearest(fp, ident, blocked, anchor, own, lo, n, skip_lo, skip, scan, block, state, rows, sims)
        count = _pick(rows, found, hard, state, out)
    return _fill(ident, blocked, own, lo, n, skip_lo, skip, state, out, count)


@njit(cache=True)
def _draw_many(fp, ident, blocked, group_off, group_rep, a_fp, a_group, a_own, hard, pool, scan, seed, out):
    state = np.array([seed], np.uint64)
    for i in range(len(a_fp)):
        g = a_group[i]
        out[i, :] = -1
        if g >= 0:
            _draw(fp, ident, blocked, a_fp[i], a_own[i], group_off[g], group_rep[g], 0, 0, hard, pool, scan, True,
                  state, out[i])


@njit(cache=True)
def _draw_stored(ident, blocked, group_off, group_rep, a_group, a_own, knn, mols, hard, pool, seed, out):
    state = np.array([seed], np.uint64)
    rows = np.empty(pool, np.int64)
    for i in range(len(mols)):
        m = mols[i]
        g = a_group[m]
        out[i, :] = -1
        if g < 0:
            continue
        found = 0
        for j in range(pool):
            r = knn[m, j]
            if r >= 0 and not (blocked.size and blocked[r]):
                rows[found] = r
                found += 1
        count = _pick(rows, found, hard, state, out[i])
        _fill(ident, blocked, a_own[m], group_off[g], group_rep[g], 0, 0, state, out[i], count)


@njit(parallel=True, cache=True)
def _knn(fp, ident, group_off, group_rep, a_fp, a_group, a_own, knn, sim):
    unblocked = np.zeros(0, np.bool_)
    for i in prange(len(a_fp)):
        g = a_group[i]
        if g < 0:
            continue
        n = group_rep[g]
        rows, sims = np.empty(knn.shape[1], np.int64), np.empty(knn.shape[1], np.float64)
        found = _nearest(fp, ident, unblocked, a_fp[i], a_own[i], group_off[g], n, 0, 0, n, True,
                         np.zeros(1, np.uint64), rows, sims)
        knn[i, :found] = rows[:found]
        sim[i, :found] = sims[:found]


@njit(parallel=True, cache=True)
def _tanimoto_rows(fp, a_fp, rows, out):
    for i in prange(len(a_fp)):
        bits = _bits(a_fp[i])
        for j in range(rows.shape[1]):
            out[i, j] = _similarity(a_fp[i], bits, fp, rows[i, j]) if rows[i, j] >= 0 else np.nan


CHUNK = 1 << 23


def metric_keys_of(smiles: list[str], workers: int = 1) -> np.ndarray:
    return chem.metric_keys(smiles, workers)


def split_identity(splits: Path, corpus: Path = CORPUS) -> dict:
    binding = split_binding(splits, negatives=False, structures=corpus)
    return {name: binding[name] for name in IDENTITY}


class Group(NamedTuple):
    index: int
    start: int
    stop: int
    reps: int


class IsomerStore:
    def __init__(self, path: Path | str = STORE, splits: Path | str | None = None, corpus: Path = CORPUS, *,
                 unmasked: bool = False):
        if (splits is None) != unmasked:
            raise ValueError("open the store with the split directory whose held-out structures its draws must "
                             "avoid, or with unmasked=True (never to train)")
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.skeleton_definition = self.meta.get("skeleton")
        check_skeleton(self.skeleton_definition, self.path)
        for file in sorted(self.path.glob("*.npy")):
            setattr(self, file.stem, np.asarray(np.load(file, mmap_mode="r")))
        for name in ("group_off", "group_rep", "group_mass", "formula_key", "formula_group", "strata_start"):
            setattr(self, name, np.array(getattr(self, name)))
        self.blocked = self.refused = np.zeros(0, bool)
        self.held_mols, self.exclusions = np.zeros(0, np.int64), None
        if splits is not None:
            masks = self.path / "masks" / Path(splits).name
            self.exclusions = masks / "manifest.json"
            manifest = json.loads(self.exclusions.read_text())
            changed = differences(manifest["splits"], split_identity(Path(splits), corpus))
            if changed:
                raise ValueError(f"{masks} was built from another state of {splits}: {changed}; rebuild the masks")
            self._same_build(manifest, masks)
            check_skeleton(manifest.get("skeleton"), masks)
            for name in ("blocked", "held_out", "competitor", "refused"):
                mask = np.asarray(np.load(masks / f"{name}.npy", mmap_mode="r"))
                if mask.shape != (len(self),) or mask.dtype != bool:
                    raise ValueError(f"{masks / name}.npy is not a mask over this store's rows; rebuild the masks")
                setattr(self, name, mask)
            self.held_mols = np.load(masks / "held_mols.npy")
        self._weights: dict[float, list[tuple[np.ndarray, np.ndarray]]] = {}

    @classmethod
    def open(cls, path: Path | str = STORE, splits: Path | str | None = None, corpus: Path = CORPUS, *,
             unmasked: bool = False) -> IsomerStore:
        return cls(path, splits, corpus, unmasked=unmasked)

    def _same_build(self, manifest: dict, what: Path) -> None:
        if manifest.get("build") != self.meta["build"]:
            raise ValueError(f"{what} indexes the rows of another build of {self.path}; rebuild it")

    def __len__(self) -> int:
        return self.meta["rows"]

    @cached_property
    def anchors(self) -> Anchors:
        return Anchors(self)


    def groups_of(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, np.int16).reshape(-1, N_ELEMENTS)
        key = formula_keys(vectors)
        at = np.minimum(np.searchsorted(self.formula_key, key), len(self.formula_key) - 1)
        group = self.formula_group[at].astype(np.int64)
        return np.where((self.formula_key[at] == key) & (self.group_formula[group] == vectors).all(1), group, -1)

    def group(self, formula: str | np.ndarray | int) -> Group:
        if isinstance(formula, (int, np.integer)):
            g = int(formula)
        else:
            vector = _vector(formula) if isinstance(formula, str) else formula
            g = int(self.groups_of(vector)[0]) if vector is not None else -1
        if g < 0:
            raise KeyError(f"no structures of formula {formula!r}")
        return Group(g, int(self.group_off[g]), int(self.group_off[g + 1]), int(self.group_rep[g]))

    def group_of(self, rows: np.ndarray | int) -> np.ndarray:
        return np.searchsorted(self.group_off, rows, side="right") - 1

    def formula(self, group: int) -> str:
        return hill({e: int(c) for e, c in zip(ELEMENTS, self.group_formula[group], strict=True)})

    def window(self, mass: float, ppm: float) -> tuple[int, int]:
        lo, hi = np.searchsorted(self.group_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)], side="left")
        return int(lo), int(hi)

    def blocked_skeletons(self) -> np.ndarray:
        assert self.exclusions is not None, "a store opened without masks blocks nothing"
        return np.load(self.exclusions.with_name("skels.npy"))

    def skeleton_mask(self, skels: np.ndarray) -> np.ndarray:
        skels = np.unique(skels)
        return np.concatenate([np.isin(self.skel[lo:lo + CHUNK], skels) for lo in range(0, len(self), CHUNK)])

    def smiles(self, rows: np.ndarray) -> list[str]:
        off, heap = self.smiles_off, self.smiles_heap
        return [heap[off[r]:off[r + 1]].tobytes().decode() for r in np.asarray(rows).tolist()]

    def metric_keys(self, rows: np.ndarray, workers: int = 1) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        at = np.searchsorted(self.key_rows, rows)
        stored = at < len(self.key_rows)
        stored[stored] = self.key_rows[at[stored]] == rows[stored]
        out = np.zeros(len(rows), "S14")
        out[stored] = self.key[at[stored]]
        out[~stored] = metric_keys_of(self.smiles(rows[~stored]), workers)
        return out

    def matches(self, smiles: list[str], workers: int = 1, *, any_formula: bool = False,
                described: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
        d = described if described is not None else describe_many(smiles, workers)
        group = np.where(d["status"] == KEPT, self.groups_of(d["formula"]), -1)
        skel = skeletons(smiles, workers) if any_formula else np.where(group >= 0, d["skel"], 0)
        wanted = np.unique(skel[skel != 0])
        rows = np.concatenate([lo + np.flatnonzero(np.isin(self.skel[lo:lo + CHUNK], wanted))
                               for lo in range(0, len(self), CHUNK)])
        mine = pl.DataFrame({"i": np.arange(len(smiles)), "skel": skel, "group": group}).filter(pl.col("skel") != 0)
        theirs = pl.DataFrame({"row": rows, "skel": self.skel[rows], "group": self.group_of(rows)})
        pairs = mine.join(theirs, on="skel" if any_formula else ["skel", "group"])
        i, row = pairs["i"].to_numpy(), pairs["row"].to_numpy()
        which, inverse = np.unique(i, return_inverse=True)
        key = metric_keys_of([smiles[j] for j in which.tolist()], workers)[inverse]
        which, inverse = np.unique(row, return_inverse=True)
        same = (key != b"") & (key == self.metric_keys(which, workers)[inverse])
        found = np.unique(np.stack([i[same], self.ident[row[same]].astype(np.int64)], axis=1), axis=0)
        return found[:, 0], found[:, 1]

    def rows_of(self, smiles: list[str], workers: int = 1, described: dict[str, np.ndarray] | None = None) -> np.ndarray:
        out = np.full(len(smiles), -1, np.int64)
        i, row = self.matches(smiles, workers, described=described)
        out[i] = row
        return out

    def rows_by_key(self, ik14: list[str], formulas: list[str]) -> np.ndarray:
        out = np.full(len(ik14), -1, np.int64)
        keys = np.asarray(ik14, "S14")
        for (formula,), part in pl.DataFrame({"formula": formulas}).with_row_index("i").group_by("formula"):
            vector = _vector(formula)
            g = int(self.groups_of(vector)[0]) if vector is not None else -1
            if g < 0:
                continue
            lo, i = int(self.group_off[g]), part["i"].to_numpy()
            mine = self.ik14[lo:int(self.group_off[g + 1])]
            order = np.argsort(mine, kind="stable")
            at = np.minimum(np.searchsorted(mine, keys[i], sorter=order), len(mine) - 1)
            row = lo + order[at]
            out[i] = np.where(self.ik14[row] == keys[i], self.ident[row].astype(np.int64), -1)
        return out

    def idents_by_key(self, ik14: list[str] | np.ndarray) -> np.ndarray:
        keys = np.unique(np.asarray(ik14, "S14"))
        keys = keys[keys != b""]
        if not len(keys):
            return np.zeros(0, np.int64)
        hit = []
        for lo in range(0, len(self), CHUNK):
            x = np.asarray(self.ik14[lo:lo + CHUNK])
            at = np.minimum(np.searchsorted(keys, x), len(keys) - 1)
            hit.append(lo + np.flatnonzero(keys[at] == x))
        return np.unique(self.ident[np.concatenate(hit)].astype(np.int64))

    def identity_mask(self, rows: np.ndarray) -> np.ndarray:
        mask = np.zeros(len(self), bool)
        mask[self.ident[np.asarray(rows, np.int64)]] = True
        return mask[self.ident]

    def nearest(self, fp: np.ndarray, groups: np.ndarray, own: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        knn, sim = np.full((len(fp), k), -1, np.int32), np.full((len(fp), k), np.nan, np.float32)
        _knn(self.fp, self.ident, self.group_off, self.group_rep, np.ascontiguousarray(fp, np.uint64),
             np.asarray(groups, np.int64), np.asarray(own, np.int64), knn, sim)
        return knn, sim

    def tanimoto(self, fp: np.ndarray, rows: np.ndarray) -> np.ndarray:
        out = np.empty(rows.shape, np.float32)
        _tanimoto_rows(self.fp, np.ascontiguousarray(fp, np.uint64), np.ascontiguousarray(rows, np.int64), out)
        return out


    def _anchor(self, anchor, formula, own: int) -> tuple[np.ndarray, int, Group | None]:
        if isinstance(anchor, (int, np.integer)):
            self._trainable(np.array([anchor]))
            return np.array(self.fp[anchor]), int(self.ident[anchor]), self.group(int(self.group_of(anchor)))
        if formula is None:
            raise ValueError("a fingerprint anchor needs its formula")
        self._trainable(np.array([own]))
        try:
            return np.ascontiguousarray(anchor, np.uint64), own, self.group(formula)
        except KeyError:
            return np.ascontiguousarray(anchor, np.uint64), own, None

    def _trainable(self, rows: np.ndarray) -> None:
        rows = np.asarray(rows, np.int64)
        if self.refused.size and self.refused[rows[rows >= 0]].any():
            raise ValueError("a held-out structure as a training anchor")

    @staticmethod
    def _share(k: int, fraction: float) -> int:
        return min(k, max(0, int(np.floor(k * fraction + 0.5))))

    @classmethod
    def _hard(cls, k: int, hard_frac: float, pool: int | None) -> tuple[int, int]:
        hard = cls._share(k, hard_frac)
        return hard, max(4 * hard if pool is None else pool, hard, 1)

    @staticmethod
    def _seed(rng: np.random.Generator) -> np.uint64:
        return np.uint64(rng.integers(1 << 63))

    def draw(self, anchor: int | np.ndarray, k: int, hard_frac: float, rng: np.random.Generator, *,
             formula: str | np.ndarray | int | None = None, own: int = -1, pool: int | None = None,
             scan: int = 4096) -> np.ndarray:
        fp, own, group = self._anchor(anchor, formula, own)
        if group is None:
            return np.zeros(0, np.int64)
        hard, pool = self._hard(k, hard_frac, pool)
        out = np.empty(k, np.int64)
        n = _draw(self.fp, self.ident, self.blocked, fp, own, group.start, group.reps, 0, 0, hard, pool, scan, True,
                  np.array([self._seed(rng)]), out)
        return out[:n]

    def draw_multi(self, anchor: int | np.ndarray, k: int, hard_frac: float, rng: np.random.Generator, *,
                   formula: str | np.ndarray | int | None = None, own: int = -1, ppm: float = 10.0,
                   same_frac: float = 0.85, pool: int | None = None, scan: int = 4096) -> np.ndarray:
        fp, own, group = self._anchor(anchor, formula, own)
        if group is None:
            return np.zeros(0, np.int64)
        lo, hi = self.window(float(self.group_mass[group.index]), ppm)
        start, stop = int(self.group_off[lo]), int(self.group_off[hi])
        state = np.array([self._seed(rng)])
        other = np.empty(k - self._share(k, same_frac), np.int64)
        hard, size = self._hard(len(other), hard_frac, pool)
        n = _draw(self.fp, self.ident, self.blocked, fp, own, start, stop - start - (group.stop - group.start),
                  group.start, group.stop - group.start, hard, size, scan, False, state, other) if len(other) else 0
        same = np.empty(k - n, np.int64)
        hard, size = self._hard(len(same), hard_frac, pool)
        m = _draw(self.fp, self.ident, self.blocked, fp, own, group.start, group.reps, 0, 0, hard, size, scan, True,
                  state, same)
        return np.concatenate([other[:n], same[:m]])

    def draw_batch(self, anchors: np.ndarray, k: int, hard_frac: float, rng: np.random.Generator, *,
                   groups: np.ndarray | None = None, own: np.ndarray | None = None, pool: int | None = None,
                   scan: int = 4096) -> np.ndarray:
        anchors = np.asarray(anchors)
        if anchors.ndim == 1:
            self._trainable(anchors)
            fp, groups, own = self.fp[anchors], self.group_of(anchors), self.ident[anchors]
        else:
            fp, own = anchors, np.full(len(anchors), -1) if own is None else own
            self._trainable(own)
        hard, pool = self._hard(k, hard_frac, pool)
        out = np.empty((len(fp), k), np.int64)
        _draw_many(self.fp, self.ident, self.blocked, self.group_off, self.group_rep, np.ascontiguousarray(fp, np.uint64),
                   np.asarray(groups, np.int64), np.asarray(own, np.int64), hard, pool, scan, self._seed(rng), out)
        return out

    def _formula_weights(self, alpha: float) -> list[tuple[np.ndarray, np.ndarray]]:
        if alpha not in self._weights:
            sizes = [np.diff(getattr(self, f"strata_off_{name}")) for name in STRATA]
            weights = [n.astype(np.float64) ** alpha for n in sizes]
            self._weights[alpha] = [(n, np.cumsum(w) / w.sum()) for n, w in zip(sizes, weights, strict=True)]
        return self._weights[alpha]

    def random(self, n: int, rng: np.random.Generator, shares: tuple[float, ...] = SHARES,
               alpha: float = ALPHA) -> np.ndarray:
        weights = self._formula_weights(alpha)
        share = np.array([s * bool(len(sizes)) for s, (sizes, _) in zip(shares, weights, strict=True)], np.float64)
        out, todo = np.empty(n, np.int64), np.arange(n)
        while len(todo):
            stratum = rng.choice(len(STRATA), len(todo), p=share / share.sum())
            for s, name in enumerate(STRATA):
                mine = todo[stratum == s]
                sizes, cumulative = weights[s]
                g = np.minimum(np.searchsorted(cumulative, rng.random(len(mine)), side="right"), len(sizes) - 1)
                member = getattr(self, f"strata_off_{name}")[g] + (rng.random(len(mine)) * sizes[g]).astype(np.int64)
                out[mine] = self.strata_rows[self.strata_start[s] + member]
            todo = todo[self.blocked[out[todo]]] if self.blocked.size else todo[:0]
        return out


class Anchors:
    def __init__(self, store: IsomerStore):
        self.store = store
        store._same_build(json.loads((store.path / "anchors/manifest.json").read_text()), store.path / "anchors")
        for name, a in _load(store.path / "anchors", mmap=True).items():
            setattr(self, name, np.asarray(a))

    @cached_property
    def trainable(self) -> np.ndarray:
        s = self.store
        ok = ~np.isin(np.arange(len(self.own)), s.held_mols)
        if s.refused.size:
            ok &= ~(s.refused[np.maximum(self.own, 0)] & (self.own >= 0))
        return ok

    def draw(self, mols: np.ndarray, k: int, hard_frac: float, rng: np.random.Generator,
             pool: int | None = None) -> np.ndarray:
        s, mols = self.store, np.asarray(mols, np.int64)
        if not self.trainable[mols].all():
            raise ValueError("a held-out structure as a training anchor")
        hard, pool = s._hard(k, hard_frac, pool)
        out = np.empty((len(mols), k), np.int64)
        _draw_stored(s.ident, s.blocked, s.group_off, s.group_rep, self.group, self.own, self.knn, mols, hard,
                     min(pool, self.knn.shape[1]), s._seed(rng), out)
        return out


def _groups(store: IsomerStore, d: dict[str, np.ndarray]) -> np.ndarray:
    return np.where(d["status"] == KEPT, store.groups_of(d["formula"]), -1)


def build_anchors(out: Path, corpus: Path, workers: int, neighbours: int = 64) -> None:
    start = time.time()
    store = IsomerStore(out, unmasked=True)
    smiles = pl.read_parquet(corpus, columns=["smiles"])["smiles"].to_list()
    d = describe_many(smiles, workers)
    group = _groups(store, d)
    own = store.rows_of(smiles, workers, described=d)
    _log(start, f"anchors: {len(smiles)} structures, {int((group >= 0).sum())} with a formula of the store, "
                f"{int((own >= 0).sum())} in the database")
    knn, sim = store.nearest(d["fp"], group, own, neighbours)
    isomers = np.where(group >= 0, store.group_rep[group] - (own >= 0), 0)
    _save(out / "anchors", {"status": d["status"], "group": group, "own": own, "isomers": isomers, "knn": knn,
                            "sim": sim, "fp": d["fp"]},
          {"build": store.meta["build"], "corpus": file_digest(corpus), "neighbours": neighbours})
    _log(start, f"anchors: saved; {int((isomers > 0).sum())} structures have a database isomer")


def _listed(lists: list[Path], mols: np.ndarray, formulas: list[str]) -> list[str]:
    listed = []
    for path in lists:
        table = pl.scan_parquet(path)
        columns = table.collect_schema().names()
        if "mol_id" in columns:
            table = table.filter(pl.col("mol_id").is_in(mols.tolist()))
        elif "qid" not in columns:
            table = table.filter(pl.col("formula").is_in(formulas))
        listed.append(table.select("smiles").unique().collect()["smiles"])
    return pl.concat(listed).unique().drop_nulls().to_list() if listed else []


def build_masks(out: Path, splits: Path, corpus: Path, lists: list[Path], workers: int, neighbours: int = 64,
                into: Path | None = None) -> None:
    start = time.time()
    store = IsomerStore(out, unmasked=True)
    excluded = np.load(splits / "train_excluded_mols.npy")
    mols = np.union1d(excluded, pl.read_parquet(splits / "queries.parquet", columns=["mol_id"])["mol_id"].to_numpy())
    held = pl.read_parquet(corpus, columns=["smiles", "formula"])[mols]
    smiles = held["smiles"].to_list()
    d = describe_many(smiles, workers)
    i, rows = store.matches(smiles, workers, any_formula=True, described=d)
    held_out = store.identity_mask(rows)
    refused = store.identity_mask(rows[np.isin(mols[i], excluded)])
    _log(start, f"masks: {len(mols)} held-out structures, {len(np.unique(i))} of them in the database as "
                f"{len(np.unique(rows))} identities, {int(held_out.sum())} rows ({int(refused.sum())} refused as anchors)")
    near = [store.nearest(d["fp"], _groups(store, d), store.rows_of(smiles, workers, described=d), neighbours)[0]]
    mine = np.unique(rows)
    near.append(store.nearest(store.fp[mine], store.group_of(mine), mine, neighbours)[0])
    near = np.concatenate(near).ravel()
    listed = _listed(lists, mols, held["formula"].unique().to_list())
    listed_skels = np.unique(skeletons(listed + smiles, workers))
    listed_skels = listed_skels[listed_skels != 0]
    competitor = (store.identity_mask(near[near >= 0]) | store.skeleton_mask(listed_skels)) & ~held_out
    _log(start, f"masks: {len(listed)} listed structures of {len(listed_skels)} skeletons; {int(competitor.sum())} competitor rows")
    blocked = held_out | competitor
    skels = np.union1d(listed_skels, np.asarray(store.skel)[blocked])
    skels = skels[skels != 0]
    _log(start, f"masks: {len(skels)} blocked skeletons")
    directory = into if into is not None else out / "masks" / splits.name
    _save(directory, {"held_out": held_out, "refused": refused, "competitor": competitor, "blocked": blocked,
                      "held_mols": excluded.astype(np.int64), "skels": skels},
          {"build": store.meta["build"], "splits": split_identity(splits, corpus),
           "lists": {str(p): file_digest(p) for p in lists}, "neighbours": neighbours, "competitors": "skeleton",
           "skeleton": SKELETON,
           "rows": {"held_out": int(held_out.sum()), "refused": int(refused.sum()), "competitor": int(competitor.sum())},
           "blocked": _digest(blocked)})
    _log(start, f"masks: saved to {directory}")


QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
SIZES = (1, 2, 8, 64, 1_000, 10_000, 100_000)


def _summary(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, np.float64)
    x = x[~np.isnan(x)]
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "mean": float(x.mean())} | {
        f"q{round(100 * q):02d}": float(v) for q, v in zip(QUANTILES, np.quantile(x, QUANTILES), strict=True)}


def _coverage(group: np.ndarray, own: np.ndarray, isomers: np.ndarray, sim: np.ndarray) -> dict:
    return {"structures": len(group), "formula_in_store": float((group >= 0).mean()),
            "in_database": float((own >= 0).mean()),
            "isomers": {f">={t}": float((isomers >= t).mean()) for t in (1, 8, 64)} | _summary(isomers),
            "nearest": _summary(sim[:, 0]), "eighth_nearest": _summary(sim[:, min(7, sim.shape[1] - 1)])}


def _pair_tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = np.bitwise_count(a & b).sum(1, dtype=np.int64)
    return inter / np.maximum(np.bitwise_count(a).sum(1, dtype=np.int64) + np.bitwise_count(b).sum(1, dtype=np.int64) - inter, 1)


def _store_stats(store: IsomerStore) -> dict:
    reps, n = store.group_rep, len(store)
    flags = np.array(store.flags)
    rep = np.array(store.ident) == np.arange(n)
    bins = np.searchsorted(SIZES, reps, side="right") - 1
    largest = np.argsort(reps)[::-1][:5]
    strata = stratum_of(flags[store.strata_rows])
    return {"rows": n, "formulas": len(reps), "identities": int(rep.sum()), "duplicate_rows": float(1 - rep.mean()),
            "database": store.meta["database"]["rows"], "dropped": store.meta["dropped"],
            "keyed_rows": store.meta["keyed_rows"],
            "flags": {name: float(((flags & bit) > 0).mean()) for name, bit in FLAG_NAMES.items()},
            "strata": {name: {"structures": int((strata == s).sum()), "formulas": len(getattr(store, f"strata_group_{name}"))}
                       for s, name in enumerate(STRATA)},
            "atoms": _summary(store.atoms[::97]),
            "identities_per_formula": _summary(reps) | {"max": int(reps.max())},
            "identities_per_formula_of_a_structure": _summary(reps[store.group_of(np.arange(0, n, 97))]),
            "formulas_by_size": {f">={lo}": {"formulas": int((bins == b).sum()), "structures": float(reps[bins == b].sum() / reps.sum())}
                                 for b, lo in enumerate(SIZES)},
            "largest": {store.formula(g): int(reps[g]) for g in largest}}


def _draw_stats(store: IsomerStore, fp: np.ndarray, group: np.ndarray, own: np.ndarray, rng: np.random.Generator,
                k: int = 16) -> dict:
    out = {}
    for hard_frac, pool, scan in ((0.0, None, 4096), (0.25, None, 4096), (0.5, None, 4096), (1.0, None, 4096),
                                  (1.0, k, 4096), (1.0, k, 1 << 40), (0.5, k // 2, 1 << 40)):
        rows = store.draw_batch(fp, k, hard_frac, rng, groups=group, own=own, pool=pool, scan=scan)
        hard = round(k * hard_frac)
        sim = store.tanimoto(fp, rows)
        out[f"hard_frac={hard_frac} pool={pool or 4 * hard} scan={'all' if scan > 1 << 30 else scan}"] = {
            "all": _summary(sim), "hard": _summary(sim[:, :hard]), "uniform": _summary(sim[:, hard:]),
            "filled": float((rows >= 0).mean())}
    return out


def build_stats(out: Path, scratch: Path, splits: Path, corpus: Path, shortlist: Path, decoys: Path, workers: int,
                sample: int = 4000, seed: int = 0) -> None:
    start = time.time()
    rng = np.random.default_rng(seed)
    store = IsomerStore(out, unmasked=True)
    report = {"store": _store_stats(store)}
    _log(start, "stats: store")

    a = store.anchors
    excluded = np.load(splits / "train_excluded_mols.npy")
    trainable = ~np.isin(np.arange(len(a.group)), excluded)
    report["corpus"] = {"status": {REASONS[s]: int(c) for s, c in enumerate(np.bincount(a.status, minlength=len(REASONS)))},
                        "all": _coverage(a.group, a.own, a.isomers, a.sim),
                        "trainable": _coverage(a.group[trainable], a.own[trainable], a.isomers[trainable], a.sim[trainable])}
    mols = np.flatnonzero(trainable & (a.isomers > 0))
    mols = rng.choice(mols, min(sample, len(mols)), replace=False)
    report["draws"] = {"corpus": _draw_stats(store, a.fp[mols], a.group[mols], a.own[mols], rng)}
    stored = store.tanimoto(a.fp[mols], a.draw(mols, 16, 0.5, rng))
    report["draws"]["corpus stored neighbours hard_frac=0.5"] = {"hard": _summary(stored[:, :8]), "uniform": _summary(stored[:, 8:])}
    _log(start, "stats: corpus")

    structures = pl.read_parquet(corpus, columns=["mol_id", "smiles", "formula"])
    tables = {}
    for name in ("hard", "mined"):
        rows = pl.scan_parquet(decoys / f"{name}.parquet").filter(pl.col("mol_id").is_in(mols.tolist())).collect()
        rows = rows.join(structures.rename({"smiles": "owner", "formula": "owner_formula"}), on="mol_id")
        fp = describe_many(rows["smiles"].to_list(), workers)
        ok = fp["status"] == KEPT
        sim = _pair_tanimoto(a.fp[rows["mol_id"].to_numpy()], fp["fp"])
        same = (rows["formula"] == rows["owner_formula"]).to_numpy()
        tables[name] = {"rows": rows.height, "same_formula": float(same.mean()), "all": _summary(sim[ok]),
                        "same_formula_rows": _summary(sim[ok & same]),
                        "per_structure_median": _summary(pl.DataFrame({"m": rows["mol_id"], "s": sim}).filter(ok)
                                                         .group_by("m").agg(pl.col("s").median())["s"].to_numpy())}
        if "tanimoto" in rows.columns:
            tables[name]["stored_column"] = _summary(rows["tanimoto"].to_numpy())
    rows = (structures.filter(pl.col("mol_id").is_in(mols.tolist()))
            .join(pl.read_parquet(decoys / "decoys.parquet", columns=["formula", "smiles"]).rename({"smiles": "decoy"}), on="formula")
            .filter(pl.col("decoy") != pl.col("smiles"))
            .filter(pl.int_range(pl.len()).shuffle(seed=seed).over("mol_id") < 16))
    fp = describe_many(rows["decoy"].to_list(), workers)
    sim = _pair_tanimoto(a.fp[rows["mol_id"].to_numpy()], fp["fp"])
    tables["decoys"] = {"rows": rows.height, "structures": rows["mol_id"].n_unique(), "all": _summary(sim[fp["status"] == KEPT])}
    report["decoy_tables"] = tables
    _log(start, "stats: decoy tables")

    queries = read_queries(splits / "queries.parquet")
    truths = queries["smiles"].to_list()
    d = describe_many(truths, workers)
    group, own = _groups(store, d), store.rows_of(truths, workers, described=d)
    _, sim = store.nearest(d["fp"], group, own, 64)
    isomers = np.where(group >= 0, store.group_rep[group] - (own >= 0), 0)
    served = pl.read_parquet(shortlist)
    truth = queries.select("qid", true_key="key", true_formula="formula", true_smiles="smiles")
    served = served.with_columns(label_truth(served, truth, workers))
    present = np.isin(queries["qid"].to_numpy(), served.filter("is_true")["qid"].unique().to_numpy())
    sets = {"all": np.ones(len(truths), bool), "truth_present": present}
    for (pool, cls), _ in queries.group_by("pool", "cls", maintain_order=True):
        sets[f"{pool}/{cls}"] = ((queries["pool"] == pool) & (queries["cls"] == cls)).to_numpy()
    for pool in queries["pool"].unique(maintain_order=True).to_list():
        sets[f"{pool} truth_present"] = present & (queries["pool"] == pool).to_numpy()
    report["queries"] = {name: _coverage(group[m], own[m], isomers[m], sim[m]) for name, m in sets.items()}
    usable = present & (isomers > 0)
    report["draws"]["truth_present queries"] = _draw_stats(store, d["fp"][usable], group[usable], own[usable], rng)

    unique = served["smiles"].unique().to_list()
    fp = describe_many(unique, workers)
    served = (served.join(pl.DataFrame({"smiles": unique, "at": np.arange(len(unique)), "kept": fp["status"] == KEPT}), on="smiles")
              .join(queries.with_row_index("q").select("qid", "q", "pool", truth_formula="formula"), on="qid")
              .with_columns(same=pl.col("formula").map_elements(_hill_or_none, return_dtype=pl.String)
                            == pl.col("truth_formula").map_elements(_hill_or_none, return_dtype=pl.String)))
    served = served.with_columns(sim=pl.Series(_pair_tanimoto(d["fp"][served["q"].to_numpy()], fp["fp"][served["at"].to_numpy()])))
    lists = served.group_by("qid", "pool").agg(formulas=pl.col("formula").n_unique(), same=pl.col("same").mean(), rows=pl.len())
    wrong = served.filter(pl.col("kept") & ~pl.col("is_true") & pl.col("qid").is_in(queries["qid"].to_numpy()[present].tolist()))
    per_query = wrong.group_by("qid", "pool").agg(
        all=pl.col("sim").median(), same_formula=pl.col("sim").filter("same").median(),
        nearest=pl.col("sim").max(), top8=pl.col("sim").top_k(8).mean())
    report["served"] = {"lists": lists.height, "truth_present": int(present.sum()), "rows": _summary(lists["rows"].to_numpy()),
                        "formulas_per_list": _summary(lists["formulas"].to_numpy()),
                        "same_formula_share": _summary(lists["same"].to_numpy()),
                        "truth_to_wrong_candidates": {
                            pool: {c: _summary(per_query.filter((pl.col("pool") == pool) if pool != "all" else True)[c].to_numpy())
                                   for c in ("all", "same_formula", "nearest", "top8")}
                            for pool in ["all", *queries["pool"].unique(maintain_order=True).to_list()]}}
    _log(start, "stats: queries and served lists")

    multi = {"formulas": [], "same": [], "rows": []}
    for q in rng.choice(np.flatnonzero(usable), min(500, int(usable.sum())), replace=False):
        rows = store.draw_multi(d["fp"][q], 32, 0.5, rng, formula=int(group[q]), own=int(own[q]))
        groups = store.group_of(rows)
        multi["formulas"].append(len(np.unique(groups)))
        multi["same"].append(float((groups == group[q]).mean()) if len(rows) else np.nan)
        multi["rows"].append(len(rows))
    lo, hi = np.array([store.window(float(store.group_mass[g]), 10.0) for g in group[usable]]).T
    report["draw_multi k=32 hard_frac=0.5"] = {name: _summary(v) for name, v in multi.items()} | {
        "formulas_in_window": _summary(hi - lo), "structures_in_window": _summary(store.group_off[hi] - store.group_off[lo])}

    def composition(rows: np.ndarray) -> dict:
        flags, reps = store.flags[rows], store.group_rep[store.group_of(rows)]
        return {"strata": {name: float((stratum_of(flags) == s).mean()) for s, name in enumerate(STRATA)},
                "flags": {name: float(((flags & bit) > 0).mean()) for name, bit in FLAG_NAMES.items()},
                "formulas": len(np.unique(store.group_of(rows))), "structures": len(np.unique(rows)),
                "identities_per_formula": _summary(reps), "in_formulas>=10000": float((reps >= 10_000).mean()),
                "atoms": _summary(store.atoms[rows]), "np_likeness": _summary(store.np_likeness[rows])}

    n = 200_000
    report["random"] = {"weighted": composition(store.random(n, rng)),
                        "alpha=1": composition(store.random(n, rng, alpha=1.0)),
                        "uniform": composition(np.array(store.strata_rows)[rng.integers(len(store.strata_rows), size=n)])}
    _log(start, "stats: draws")

    if (out / "masks" / splits.name / "manifest.json").exists():
        masked = IsomerStore(out, splits, corpus)
        mols = mols[masked.anchors.trainable[mols]]
        drawn = np.concatenate([
            masked.anchors.draw(mols, 16, 0.5, rng).ravel(), masked.draw_batch(a.fp[mols], 16, 0.5, rng, groups=a.group[mols],
                                                                             own=a.own[mols]).ravel(),
            masked.random(n, rng),
            *(masked.draw_multi(a.fp[m], 32, 0.5, rng, formula=int(a.group[m]), own=int(a.own[m])) for m in mols[:500])])
        drawn = np.unique(drawn[drawn >= 0])
        held = np.union1d(excluded, queries["mol_id"].to_numpy())
        held_keys = metric_keys_of(structures["smiles"].gather(held).to_list(), workers)
        check = rng.choice(drawn, min(20_000, len(drawn)), replace=False)
        top = a.knn[trainable][:, :16]
        report["masks"] = {"held_out_rows": int(masked.held_out.sum()), "competitor_rows": int(masked.competitor.sum()),
                           "refused_rows": int(masked.refused.sum()),
                           "corpus_structures_refused_outside_train_excluded": int((~masked.anchors.trainable & trainable).sum()),
                           "blocked_share": float(masked.blocked.mean()), "drawn_rows": len(drawn),
                           "drawn_blocked": int(masked.blocked[drawn].sum()),
                           "drawn_keys_checked": len(check),
                           "drawn_keys_held_out": int(np.isin(masked.metric_keys(check, workers), held_keys[held_keys != b""]).sum()),
                           "trainable_structures_with_a_blocked_neighbour_in_16": float(
                               (masked.blocked[np.maximum(top, 0)] & (top >= 0)).any(1).mean()),
                           "blocked_share_of_their_16_neighbours": float(
                               (masked.blocked[np.maximum(top, 0)] & (top >= 0)).sum() / max((top >= 0).sum(), 1))}
        _log(start, "stats: masks")
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
    _log(start, f"stats: written to {scratch / 'stats.json'}")


def _hill_or_none(formula: str) -> str | None:
    vector = _vector(formula)
    return None if vector is None else vector.tobytes().hex()


def _memory() -> dict[str, float]:
    fields = dict(line.split()[:2] for line in Path("/proc/self/smaps_rollup").read_text().splitlines()[1:])
    return {"rss_gb": int(fields["Rss:"]) / 2**20, "pss_gb": int(fields["Pss:"]) / 2**20,
            "anonymous_gb": int(fields["Anonymous:"]) / 2**20}


def bench(out: Path, scratch: Path, splits: Path, corpus: Path, seconds: float = 5.0, seed: int = 0) -> None:
    threads = get_num_threads()
    set_num_threads(1)
    rng = np.random.default_rng(seed)
    masked = (out / "masks" / splits.name / "manifest.json").exists()
    store = IsomerStore(out, splits if masked else None, corpus, unmasked=not masked)
    a = store.anchors
    usable = np.flatnonzero((a.isomers > 0) & a.trainable)
    report = {"masked": bool(store.blocked.size), "open": _memory()}
    k = 32

    def batch() -> np.ndarray:
        return rng.choice(usable, 4096)

    def on_demand(hard_frac: float, scan: int) -> int:
        mols = batch()
        return int((store.draw_batch(a.fp[mols], k, hard_frac, rng, groups=a.group[mols], own=a.own[mols], scan=scan) >= 0).sum())

    def multi() -> int:
        return sum(len(store.draw_multi(a.fp[m], k, 0.5, rng, formula=int(a.group[m]), own=int(a.own[m]))) for m in batch()[:256])

    cases = {
        "random": lambda: len(store.random(1 << 18, rng)),
        "Anchors.draw hard_frac=0.5 (stored neighbours)": lambda: int((a.draw(batch(), k, 0.5, rng) >= 0).sum()),
        "Anchors.draw hard_frac=0": lambda: int((a.draw(batch(), k, 0.0, rng) >= 0).sum()),
        "draw_batch hard_frac=0": lambda: on_demand(0.0, 4096),
        "draw_batch hard_frac=0.5 scan=1024": lambda: on_demand(0.5, 1024),
        "draw_batch hard_frac=0.5 scan=4096": lambda: on_demand(0.5, 4096),
        "draw_batch hard_frac=0.5 scan=65536": lambda: on_demand(0.5, 65536),
        "draw_multi hard_frac=0.5": multi,
        "smiles": lambda: len(store.smiles(store.random(1 << 16, rng))),
    }
    for case in cases.values():
        case()
    for name, case in cases.items():
        rates = []
        for _ in range(2):
            draws, begin = 0, time.perf_counter()
            while time.perf_counter() - begin < seconds:
                draws += case()
            rates.append(draws / (time.perf_counter() - begin))
        report[name] = {"first_pass_per_s": rates[0], "per_s": rates[1]} | _memory()
        print(f"bench: {name}: {rates[1]:,.0f} per second (first pass {rates[0]:,.0f}); {report[name]}", flush=True)
    set_num_threads(threads)
    (scratch / "bench.json").write_text(json.dumps(report, indent=2) + "\n")


STAGES = ("map", "index", "keys", "write", "anchors", "masks", "stats", "bench")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--scratch", type=Path, default=SCRATCH)
    ap.add_argument("--out", type=Path, default=STORE)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--shortlist", type=Path, default=ROOT / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet")
    ap.add_argument("--evaluated", type=Path, nargs="*", default=[ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"],
                    help="further tables of evaluation candidates (qid, smiles): competitors, as the shortlist's rows")
    ap.add_argument("--decoys", type=Path, default=ROOT / "data/decoys", help="directory of the decoy tables")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    if args.stage == "map":
        build_map(args.db, args.scratch, args.workers)
    elif args.stage == "index":
        build_index(args.db, args.scratch)
    elif args.stage == "keys":
        build_keys(args.db, args.scratch, args.workers)
    elif args.stage == "write":
        build_store(args.db, args.scratch, args.out)
    elif args.stage == "anchors":
        build_anchors(args.out, args.corpus, args.workers)
    elif args.stage == "masks":
        build_masks(args.out, args.splits, args.corpus,
                    [args.shortlist, *args.evaluated,
                     *(args.decoys / f"{name}.parquet" for name in ("hard", "foreign", "mined", "decoys"))],
                    args.workers)
    elif args.stage == "stats":
        build_stats(args.out, args.scratch, args.splits, args.corpus, args.shortlist, args.decoys, args.workers)
    else:
        bench(args.out, args.scratch, args.splits, args.corpus)


if __name__ == "__main__":
    main()
