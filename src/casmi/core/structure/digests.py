from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import re
import resource
import time
from collections.abc import Container
from pathlib import Path

import numba
import numpy as np
import polars as pl
from numba import njit, prange
from rdkit import Chem, RDLogger

from casmi.core.chem import ELEMENT_INDEX, ELEMENTS
from casmi.core.structure.certify import (
    BOND_LABELS,
    atom_label,
    certificate,
    csr_of,
    digest,
    skeleton_certificate,
)
from casmi.core.structure.skeleton import SKELETON, elementgraph_hash, skeleton_digest, skeleton_of

ISOMER_STORE = Path(__file__).resolve().parents[4] / "data/e2s/isomers"
STORE_RADICAL = 1 << 5
_BOND_MAP = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
_OTHER_BOND = 5

ATOMIC_NUMBER = np.array([Chem.GetPeriodicTable().GetAtomicNumber(e) for e in ELEMENTS], np.int64)
H = ELEMENT_INDEX["H"]
SKELETON_REFUSED, IDENTITY_REFUSED, UNFOLDABLE = 1, 2, 4
KERNEL_FLAGS = SKELETON_REFUSED | IDENTITY_REFUSED | UNFOLDABLE


@njit(cache=True)
def row_digests(element: np.ndarray, hydrogens: np.ndarray, charge: np.ndarray, ends: np.ndarray, kind: np.ndarray,
                atomic: np.ndarray) -> tuple[np.uint64, np.uint64, int]:
    n, m = len(element), len(kind)
    place = np.full(n, -1, np.int64)
    hs = np.empty(n, np.int64)
    k = 0
    for v in range(n):
        hs[v] = hydrogens[v]
        if element[v] != H:
            place[v] = k
            k += 1
    flags = 0
    degree = np.zeros(n, np.int64)
    for b in range(m):
        degree[ends[b, 0]] += 1
        degree[ends[b, 1]] += 1
    for b in range(m):
        i, j = np.int64(ends[b, 0]), np.int64(ends[b, 1])
        if place[i] < 0 and place[j] < 0:
            flags |= UNFOLDABLE
        elif place[i] < 0:
            hs[j] += 1 + hs[i]
        elif place[j] < 0:
            hs[i] += 1 + hs[j]
    for v in range(n):
        if place[v] < 0 and (degree[v] != 1 or charge[v] != 0):
            flags |= UNFOLDABLE
    z = np.empty(k, np.int64)
    label = np.empty(k, np.int64)
    for v in range(n):
        p = place[v]
        if p >= 0:
            z[p] = atomic[element[v]]
            label[p] = z[p] | (np.int64(charge[v]) + 16) << 8 | hs[v] << 13
    heavy = 0
    for b in range(m):
        if place[ends[b, 0]] >= 0 and place[ends[b, 1]] >= 0:
            heavy += 1
    pair = np.empty((heavy, 2), np.int64)
    order = np.empty(heavy, np.int64)
    e = 0
    for b in range(m):
        i, j = place[ends[b, 0]], place[ends[b, 1]]
        if i >= 0 and j >= 0:
            pair[e, 0], pair[e, 1], order[e] = i, j, kind[b]
            e += 1
    cert = skeleton_certificate(z, pair)
    skeleton = digest(cert) if len(cert) else np.uint64(0)
    if len(cert) == 0 and k > 0:
        flags |= SKELETON_REFUSED
    off, nbr, lab = csr_of(k, pair, order)
    cert = certificate(label, off, nbr, lab, BOND_LABELS)
    ident = digest(cert) if len(cert) else np.uint64(0)
    if len(cert) == 0 and k > 0:
        flags |= IDENTITY_REFUSED
    return skeleton, ident, flags


CHUNK = 64


@njit(cache=True, parallel=True)
def _batch_digests(element: np.ndarray, hydrogens: np.ndarray, charge: np.ndarray, atom_off: np.ndarray,
                   ends: np.ndarray, kind: np.ndarray, bond_off: np.ndarray, rows: np.ndarray,
                   atomic: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = len(rows)
    skeleton = np.zeros(r, np.uint64)
    ident = np.zeros(r, np.uint64)
    flags = np.zeros(r, np.uint8)
    for t in prange(r):
        row = rows[t]
        a, b = slice(atom_off[row], atom_off[row + 1]), slice(bond_off[row], bond_off[row + 1])
        s, i, f = row_digests(element[a], hydrogens[a], charge[a], ends[b], kind[b], atomic)
        skeleton[t], ident[t], flags[t] = s, i, f
    return skeleton, ident, flags


def batch_digests(element: np.ndarray, hydrogens: np.ndarray, charge: np.ndarray, atom_off: np.ndarray,
                  ends: np.ndarray, kind: np.ndarray, bond_off: np.ndarray,
                  rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with numba.parallel_chunksize(CHUNK):
        return _batch_digests(element, hydrogens, charge, atom_off, ends, kind, bond_off,
                              np.asarray(rows, np.int64), ATOMIC_NUMBER)


def graph_digests(columns: dict[str, np.ndarray], rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from casmi.core.structure.graph import CHARGE, HS

    atom = columns["atom"]
    return batch_digests(atom[:, 0], atom[:, HS], atom[:, CHARGE], columns["atom_off"], columns["bond"],
                         columns["bond_feat"][:, 0], columns["bond_off"], rows)


def _refused_skeleton(mol: Chem.Mol) -> int:
    plain = Chem.RWMol(mol)
    for a in sorted((a.GetIdx() for a in plain.GetAtoms() if a.GetAtomicNum() == 1), reverse=True):
        plain.RemoveAtom(a)
    return elementgraph_hash(plain.GetMol())


def _smiles_digest(smiles: str) -> int:
    return int.from_bytes(hashlib.blake2b(smiles.encode(), digest_size=8).digest(), "little")


def graph_arrays(mol: Chem.Mol, skip: Container[int] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    atoms = [a for a in mol.GetAtoms() if a.GetIdx() not in skip]
    place = {a.GetIdx(): n for n, a in enumerate(atoms)}
    label = atom_label([a.GetAtomicNum() for a in atoms], [a.GetFormalCharge() for a in atoms], [a.GetTotalNumHs() for a in atoms],
                       [a.GetNumRadicalElectrons() for a in atoms], [a.GetIsotope() for a in atoms])
    bonds = [(place[b.GetBeginAtomIdx()], place[b.GetEndAtomIdx()], _BOND_MAP.get(b.GetBondType(), _OTHER_BOND)) for b in mol.GetBonds()
             if b.GetBeginAtomIdx() in place and b.GetEndAtomIdx() in place]
    table = np.array(bonds, np.int64).reshape(-1, 3)
    return label, np.array([a.GetAtomicNum() for a in atoms], np.int64), np.ascontiguousarray(table[:, :2]), np.ascontiguousarray(table[:, 2])


def _refused_identity(mol: Chem.Mol) -> int:
    return _smiles_digest(Chem.MolToSmiles(mol))


def rdkit_digests(smiles: str, refused: int = 0) -> tuple[int, int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return skeleton_digest(smiles), 0
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    skeleton = _refused_skeleton(mol) if refused & SKELETON_REFUSED else skeleton_of(mol)
    if refused & IDENTITY_REFUSED:
        return skeleton, _refused_identity(mol)
    label, _, ends, bond = graph_arrays(mol)
    off, nbr, lab = csr_of(len(label), ends, bond)
    cert = certificate(label, off, nbr, lab, BOND_LABELS)
    return skeleton, int(digest(cert)) if len(cert) else _refused_identity(mol)


RADICAL, ISOTOPE, OTHER_BOND, NO_GRAPH, DUPLICATE = 8, 16, 32, 64, 128
TEXT = {ISOTOPE: rb"\[\d", OTHER_BOND: rb"->|<-|\$"}


CODE_DIGEST = "793d0874df4c"


def _code_digest() -> str:
    return CODE_DIGEST


def _text_rows(heap: np.ndarray, off: np.ndarray, pattern: bytes) -> np.ndarray:
    hits, step, rx = [], 1 << 28, re.compile(pattern)
    for s in range(0, len(heap), step):
        chunk = np.asarray(heap[s:s + step + 16]).tobytes()
        hits += [s + m.start() for m in rx.finditer(chunk) if m.start() < step]
    return np.unique(np.searchsorted(off, np.array(hits, np.int64), "right") - 1)


PART = 4096


class DigestStore:
    ARRAYS = {"skeleton": np.uint64, "identity": np.uint64, "route": np.uint8}

    def __init__(self, root: Path | None = None):
        if root is None:
            from casmi.core.structure.graph import graph_cache

            root = graph_cache().root / f"digests_{_code_digest()}"
        self.root = Path(root)

    @property
    def meta(self) -> dict:
        path = self.root / "meta.json"
        return json.loads(path.read_text()) if path.exists() else {"rows": 0, "appends": []}

    def __len__(self) -> int:
        return self.meta["rows"]

    def _array(self, name: str) -> np.ndarray:
        n = len(self)
        return np.memmap(self.root / f"{name}.bin", self.ARRAYS[name], "r", shape=(n,)) if n else np.zeros(0, self.ARRAYS[name])

    @property
    def skeleton(self) -> np.ndarray:
        return self._array("skeleton")

    @property
    def identity(self) -> np.ndarray:
        return self._array("identity")

    @property
    def route(self) -> np.ndarray:
        return self._array("route")

    def check(self) -> None:
        if self.meta.get("skeleton") != SKELETON:
            raise ValueError(f"{self.root} holds skeletons of definition {self.meta.get('skeleton')!r}, not {SKELETON!r}: rebuild it")

    def _append(self, arrays: dict[str, np.ndarray], report: dict, **meta) -> None:
        from casmi.core.cache import _fsync_dir

        self.root.mkdir(parents=True, exist_ok=True)
        n, old = len(arrays["route"]), self.meta
        for name, dtype in self.ARRAYS.items():
            assert len(arrays[name]) == n and arrays[name].dtype == dtype
            with open(self.root / f"{name}.bin", "ab") as f:
                f.truncate(old["rows"] * np.dtype(dtype).itemsize)
                f.write(np.ascontiguousarray(arrays[name]).tobytes())
                f.flush()
                os.fsync(f.fileno())
        new = {**old, **meta, "rows": old["rows"] + n, "appends": [*old["appends"], report]}
        tmp = self.root / "meta.json.tmp"
        tmp.write_text(json.dumps(new, indent=1) + "\n")
        tmp.replace(self.root / "meta.json")
        _fsync_dir(self.root)

    def extend(self, upto: int | None = None, chunk: int = 1 << 18, workers: int = 8) -> int:
        from casmi.core.cache import locked
        from casmi.core.structure.graph import graph_cache

        graphs = graph_cache()
        with locked(self.root / "lock"):
            lo, total = len(self), len(graphs)
            hi = total if upto is None else min(int(upto), total)
            if lo:
                self.check()
            database = graphs.root / "database.json"
            if database.exists():
                assert lo >= json.loads(database.read_text())["rows"], "the database rows go first (`build`)"
            if hi <= lo:
                return 0
            cols = graphs.columns()
            index = graphs.index()
            parts = -(-(hi - lo) // PART)
            with contextlib.ExitStack() as stack:
                pool = (stack.enter_context(mp.get_context("forkserver").Pool(min(workers, parts)))
                        if workers > 1 and parts > 1 else None)
                for first in range(lo, hi, chunk):
                    self._extend_chunk(cols, index, first, min(first + chunk, hi), pool)
            return hi - lo

    def _extend_chunk(self, cols: dict, index: pl.LazyFrame, first: int, last: int, pool) -> None:
        assert len(self) == first, "a chunk starts at the committed end"
        wall = time.time()
        smiles = index.filter(pl.col("row").is_between(first, last - 1)).sort("row").collect()["smiles"].to_list()
        assert len(smiles) == last - first
        parts = [smiles[i:i + PART] for i in range(0, len(smiles), PART)]
        radical = np.concatenate(list(pool.imap(_radicals, parts) if pool else map(_radicals, parts)))
        data = [x.encode() for x in smiles]
        heap = np.frombuffer(b"".join(data), np.uint8)
        off = np.r_[0, np.cumsum([len(d) for d in data])].astype(np.int64)
        del data, smiles, parts
        skeleton, identity, route, report = structure_digests(cols, first, np.arange(last - first), radical, heap, off)
        self._append({"skeleton": skeleton, "identity": identity, "route": route},
                     {**report, "first": first, "wall_s": time.time() - wall}, skeleton=SKELETON)


def _radicals(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    out = np.zeros(len(smiles), bool)
    for i, x in enumerate(smiles):
        m = Chem.MolFromSmiles(x)
        out[i] = m is not None and any(a.GetNumRadicalElectrons() for a in m.GetAtoms())
    return out


def structure_digests(cols: dict[str, np.ndarray], first: int, rep: np.ndarray, radical: np.ndarray,
                      heap: np.ndarray, off: np.ndarray, chunk: int = 1 << 22) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    from casmi.core.structure.graph import NONE

    n = len(rep)
    skeleton, identity, route = np.zeros(n, np.uint64), np.zeros(n, np.uint64), np.zeros(n, np.uint8)
    status = np.asarray(cols["status"][first:first + n])
    t_kernel = time.time()
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        ao = np.asarray(cols["atom_off"][first + lo:first + hi + 1])
        bo = np.asarray(cols["bond_off"][first + lo:first + hi + 1])
        part = {"atom": np.asarray(cols["atom"][ao[0]:ao[-1]]), "atom_off": ao - ao[0],
                "bond": np.asarray(cols["bond"][bo[0]:bo[-1]]), "bond_feat": np.asarray(cols["bond_feat"][bo[0]:bo[-1]]),
                "bond_off": bo - bo[0]}
        rows = np.flatnonzero(status[lo:hi] != NONE)
        skeleton[lo + rows], identity[lo + rows], route[lo + rows] = graph_digests(part, rows)
    t_kernel = time.time() - t_kernel
    route[status == NONE] |= NO_GRAPH
    route[radical] |= RADICAL
    for bit, pattern in TEXT.items():
        route[_text_rows(heap, off, pattern)] |= bit
    duplicate = rep != np.arange(n)
    assert not duplicate[rep[duplicate]].any(), "a duplicate's representative is a duplicate"
    route[duplicate] |= DUPLICATE
    fallback = np.flatnonzero(route & (KERNEL_FLAGS | RADICAL | ISOTOPE | OTHER_BOND | NO_GRAPH))
    t_rdkit = time.process_time()
    for r, why in zip(fallback.tolist(), route[fallback].tolist(), strict=True):
        same_graph = not why & (ISOTOPE | OTHER_BOND | NO_GRAPH)
        known = why & SKELETON_REFUSED if same_graph else 0
        if same_graph and not why & RADICAL:
            known |= why & IDENTITY_REFUSED
        if why & DUPLICATE:
            known |= SKELETON_REFUSED
        s, identity[r] = rdkit_digests(heap[off[r]:off[r + 1]].tobytes().decode(), known)
        if not why & DUPLICATE:
            skeleton[r] = s
    t_rdkit = time.process_time() - t_rdkit
    own = duplicate & ((route & (SKELETON_REFUSED | ISOTOPE | OTHER_BOND | NO_GRAPH)) == 0)
    disagree = np.flatnonzero(own & (skeleton != skeleton[rep]))
    skeleton[duplicate] = skeleton[rep[duplicate]]
    bits = {"skeleton_refused": SKELETON_REFUSED, "identity_refused": IDENTITY_REFUSED, "unfoldable": UNFOLDABLE,
            "radical": RADICAL, "isotope": ISOTOPE, "other_bond": OTHER_BOND, "no_graph": NO_GRAPH, "duplicate": DUPLICATE}
    report = {"rows": n, "route": {k: int((route & b != 0).sum()) for k, b in bits.items()},
              "rdkit_rows": int(len(fallback)), "duplicate_skeletons_checked": int(own.sum()),
              "duplicate_skeleton_disagreements": int(len(disagree)), "disagreeing_rows": (first + disagree[:20]).tolist(),
              "zero_skeleton_rows": int((skeleton == 0).sum()), "kernel_wall_s": t_kernel, "rdkit_cpu_s": t_rdkit}
    return skeleton, identity, route, report


def build() -> dict:
    from casmi.core.cache import locked
    from casmi.core.structure.graph import graph_cache

    STORE = ISOMER_STORE
    RDLogger.DisableLog("rdApp.*")
    wall, cpu = time.time(), time.process_time()
    graphs = graph_cache()
    database = json.loads((graphs.root / "database.json").read_text())
    store_meta = json.loads((STORE / "meta.json").read_text())
    assert database["store_build"] == store_meta["build"], "the graph store's database rows are of another store build"
    out = DigestStore()
    with locked(out.root / "lock"):
        assert len(out) == 0, f"{out.root} holds ids already: the database's go first"

        def load(name: str) -> np.ndarray:
            return np.load(STORE / f"{name}.npy", mmap_mode="r")

        rep = np.asarray(load("ident"), np.int64)
        assert len(rep) == database["rows"] == store_meta["rows"]
        skeleton, identity, route, report = structure_digests(
            graphs.columns(), 0, rep, (np.asarray(load("flags")) & STORE_RADICAL) != 0, load("smiles_heap"),
            np.asarray(load("smiles_off")))
        report.update(wall_s=time.time() - wall, cpu_s_main=time.process_time() - cpu,
                      peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        out._append({"skeleton": skeleton, "identity": identity, "route": route}, report, graphs=graphs.root.name,
                    store=str(STORE), store_build=store_meta["build"], database_rows=len(rep), skeleton=SKELETON)
    return report


def sids(smiles: list[str], workers: int = 8) -> np.ndarray:
    from casmi.core.structure.graph import graph_cache

    rows = graph_cache().rows(pl.Series(smiles, dtype=pl.String), workers)
    store = DigestStore()
    need = int(rows.max(initial=-1)) + 1
    if len(store) < need:
        store.extend(upto=need, workers=workers)
    return rows


def skeletons(smiles: list[str], workers: int = 8, *, extend: bool = True) -> np.ndarray:
    if not smiles:
        return np.zeros(0, np.uint64)
    if extend:
        rows = sids(smiles, workers)
        store = DigestStore()
        store.check()
        return np.asarray(store.skeleton[rows], np.uint64)
    from casmi.core.structure.graph import graph_cache

    store = DigestStore()
    out, have = np.zeros(len(smiles), np.uint64), np.zeros(len(smiles), bool)
    if len(store):
        store.check()
        series = pl.Series(smiles, dtype=pl.String)
        found = graph_cache().found(series).filter(pl.col("row") < len(store))
        rows = series.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
        have = rows.is_not_null().to_numpy()
        out[have] = store.skeleton[rows.drop_nulls().to_numpy()]
    lack = np.flatnonzero(~have)
    if len(lack):
        todo = [smiles[i] for i in lack.tolist()]
        out[lack] = np.concatenate(list(_map_chunks(_skeleton_digests, todo, workers)))
    return out


def _skeleton_digests(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    return np.array([skeleton_digest(s) for s in smiles], np.uint64)


def _map_chunks(fn, items: list, workers: int, chunk: int = PART):
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    if workers < 2 or len(chunks) < 2:
        yield from map(fn, chunks)
        return
    import multiprocessing as mp

    with mp.get_context("forkserver").Pool(min(workers, len(chunks))) as pool:
        yield from pool.imap(fn, chunks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "extend"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "build":
        print(json.dumps(build(), indent=1), flush=True)
    else:
        from casmi.core import usage

        with usage.Scope() as scope:
            store = DigestStore()
            before = len(store)
            added = store.extend(workers=args.workers)
        print(json.dumps({"rows_before": before, "rows_added": added, "scope": scope.report()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
