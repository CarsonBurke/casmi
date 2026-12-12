"""Skeleton and identity digests of drawn graphs, in batch, without RDKit (`casmi.structure.certify`), and their
store by structure id.

Input is a drawn graph as arrays: per atom its element index, total hydrogens and formal charge, per bond its two
atoms and type 1-4 (`casmi.structure.graph`'s records and the pack's both hold these). For a graph,
`batch_digests` gives what `casmi.generate.products` derives through RDKit:
  skeleton  `skeleton_of`: the certificate digest of the heavy atoms (by atomic number) and their bonds, bonds to
            a metal cut
  identity  `digests(...)[0]` of the drawing with stereo and hydrogen atoms of its own removed (as
            `database_identities` reads it): the certificate digest of atoms labelled by `atom_label` and bonds
            by type, each hydrogen atom folded into its heavy neighbour's count
and flags for the graphs whose digest these arrays cannot give, which the caller takes through RDKit
(`rdkit_digests`) instead:
  SKELETON_REFUSED  the skeleton's certificate search passed `certify.LEAVES`
  IDENTITY_REFUSED  the identity's did
  UNFOLDABLE        a hydrogen atom RDKit's RemoveHs keeps (charged, bonded to another hydrogen or to more or
                    fewer than one atom), so the folded graph is not RemoveHs's
The arrays hold neither radical electrons nor isotopes, and type a bond RDKit types otherwise (dative, ...) as
single; graphs that have them are the caller's to route to RDKit.

The store (`DigestStore`, `build`): per structure id of the drawn graph store (`casmi.structure.graph`; a
database row's id is its isomer-store row) its skeleton and identity digests and how they were had (`route`).
A tautomeric duplicate (`casmi.e2s.isomers` `ident`: a row whose representative is another) is another drawing,
so its identity is its own; its skeleton is its representative's, copied (tautomers share a skeleton: the
certificate's heavy-atom graph has no bond orders and no hydrogens).

    python -m casmi.structure.digests build      # the database rows; NUMBA_NUM_THREADS sets the kernel's threads
    python -m casmi.structure.digests extend     # every graph row past the store, streamed (`DigestStore.extend`)

Other structures (a corpus truth the database lacks) get ids from `sids`, which appends them to both stores.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import re
import resource
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
from numba import njit, prange
from rdkit import Chem, RDLogger

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.structure import certify, inchi
from casmi.structure.certify import BOND_LABELS, certificate, csr_of, digest, skeleton_certificate
from casmi.structure.skeleton import SKELETON, elementgraph_hash, skeleton_digest, skeleton_of

ATOMIC_NUMBER = np.array([Chem.GetPeriodicTable().GetAtomicNumber(e) for e in ELEMENTS], np.int64)
H = ELEMENT_INDEX["H"]
SKELETON_REFUSED, IDENTITY_REFUSED, UNFOLDABLE = 1, 2, 4
KERNEL_FLAGS = SKELETON_REFUSED | IDENTITY_REFUSED | UNFOLDABLE


@njit(cache=True)
def row_digests(element: np.ndarray, hydrogens: np.ndarray, charge: np.ndarray, ends: np.ndarray, kind: np.ndarray,
                atomic: np.ndarray) -> tuple[np.uint64, np.uint64, int]:
    """(skeleton digest, identity digest, flags) of one drawn graph: per atom (n,) its element index, hydrogens and
    charge; per bond (m, 2) its atoms and (m,) its type; `atomic` the atomic number of each element index."""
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
    for b in range(m):  # fold each hydrogen atom into its one heavy neighbour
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


CHUNK = 64  # graphs a thread takes at a time in a batch


@njit(cache=True, parallel=True)
def _batch_digests(element: np.ndarray, hydrogens: np.ndarray, charge: np.ndarray, atom_off: np.ndarray,
                   ends: np.ndarray, kind: np.ndarray, bond_off: np.ndarray, rows: np.ndarray,
                   atomic: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The kernel of `batch_digests`."""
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
    """`row_digests` of each of `rows` of CSR drawn graphs (atom columns over `atom_off`, bond columns over
    `bond_off`): (skeleton (r,) u64, identity (r,) u64, flags (r,) u8)."""
    with numba.parallel_chunksize(CHUNK):  # graphs of a batch differ in cost a hundredfold: handed out dynamically
        return _batch_digests(element, hydrogens, charge, atom_off, ends, kind, bond_off,
                              np.asarray(rows, np.int64), ATOMIC_NUMBER)


def graph_digests(columns: dict[str, np.ndarray], rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`batch_digests` of `rows` of drawn graph store columns (`casmi.structure.graph`, `CSRCache.columns`)."""
    from casmi.structure.graph import CHARGE, HS

    atom = columns["atom"]
    return batch_digests(atom[:, 0], atom[:, HS], atom[:, CHARGE], columns["atom_off"], columns["bond"],
                         columns["bond_feat"][:, 0], columns["bond_off"], rows)


def _refused_skeleton(mol: Chem.Mol) -> int:
    """`skeleton_of` a molecule whose skeleton certificate is refused, without searching again."""
    plain = Chem.RWMol(mol)
    for a in sorted((a.GetIdx() for a in plain.GetAtoms() if a.GetAtomicNum() == 1), reverse=True):
        plain.RemoveAtom(a)
    return elementgraph_hash(plain.GetMol())


def _refused_identity(mol: Chem.Mol) -> int:
    """`digests(mol)[0]` of a molecule whose identity certificate is refused, without searching again."""
    from casmi.generate.products import _smiles_digest

    return _smiles_digest(Chem.MolToSmiles(mol))


def rdkit_digests(smiles: str, refused: int = 0) -> tuple[int, int]:
    """(skeleton, identity) digests of a SMILES through RDKit, as `database_identities` reads it (stereo and hydrogen
    atoms of its own removed). Where RDKit cannot read it as a molecule, (`skeleton_digest`, 0): the skeleton of what
    it draws if it parses unsanitised, else 0. `refused`: the certificate searches already known to
    pass `certify.LEAVES` on this molecule (`SKELETON_REFUSED`, `IDENTITY_REFUSED`), which are not run again.
    A search refused for a graph without the molecule's radicals or isotopes may succeed on the molecule: give
    `refused` only for the same graph."""
    from casmi.generate.products import graph_arrays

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


# --- the store -------------------------------------------------------------------------------------------------

# `route` bits beyond the kernel's flags: why a structure's digests came (partly) from RDKit or were copied
RADICAL, ISOTOPE, OTHER_BOND, NO_GRAPH, DUPLICATE = 8, 16, 32, 64, 128
TEXT = {ISOTOPE: rb"\[\d", OTHER_BOND: rb"->|<-|\$"}  # SMILES text of a graph the arrays do not hold


def _code_digest() -> str:
    """Identity of the digests: the kernel's, the fallback's and the certificate's code, and which bonds they cut
    (`casmi.structure.inchi`)."""
    from casmi.generate.products import _smiles_digest, graph_arrays
    from casmi.molstore import _without_docstrings

    code = [ast.dump(_without_docstrings(ast.parse(inspect.getsource(x))))
            for x in (certify, inchi, row_digests, rdkit_digests, _refused_skeleton, _refused_identity, skeleton_of, skeleton_digest, elementgraph_hash,
                      graph_arrays, _smiles_digest)]
    return hashlib.sha1("\n".join([*code, repr(ELEMENTS)]).encode()).hexdigest()[:12]


def _text_rows(heap: np.ndarray, off: np.ndarray, pattern: bytes) -> np.ndarray:
    """Rows of a SMILES heap whose SMILES matches `pattern` (no match spans more than 16 bytes)."""
    hits, step, rx = [], 1 << 28, re.compile(pattern)
    for s in range(0, len(heap), step):
        chunk = np.asarray(heap[s:s + step + 16]).tobytes()
        hits += [s + m.start() for m in rx.finditer(chunk) if m.start() < step]
    return np.unique(np.searchsorted(off, np.array(hits, np.int64), "right") - 1)


PART = 4096  # SMILES per RDKit task in a pool


class DigestStore:
    """Per structure id (`casmi.structure.graph` row) its `skeleton` and `identity` digests (u64) and `route` (u8:
    0 the kernel's; else `SKELETON_REFUSED` ... `DUPLICATE` bits, the reasons RDKit gave a digest or the skeleton
    was copied), memory-mapped. Ids are appended only, as the graph store's rows are: first the database's
    (`build`), then structures of no database row (`extend`). `meta.json` (written last at every append: the
    commit record) holds the committed `rows`, the graph store and isomer-store build the ids are of, and each
    append's report."""

    ARRAYS = {"skeleton": np.uint64, "identity": np.uint64, "route": np.uint8}

    def __init__(self, root: Path | None = None):
        if root is None:
            from casmi.structure.graph import graph_cache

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
        """Raises unless every row's skeleton is of `SKELETON`. Stricter than `check_skeleton`'s `SAME_AS`: a
        certificate-v1 digest store differs from v2 at the rows with a bond to a metal (1 of the 102.4M rows of
        `digests_910c9be1810a`, an undrawn organotin), which `scripts/cpufast/skeleton_v2.py` re-digests into the
        v2 store."""
        if self.meta.get("skeleton") != SKELETON:
            raise ValueError(f"{self.root} holds skeletons of definition {self.meta.get('skeleton')!r}, not "
                             f"{SKELETON!r}: carry it over with scripts/cpufast/skeleton_v2.py or rebuild it")

    def _append(self, arrays: dict[str, np.ndarray], report: dict, **meta) -> None:
        """Commit `arrays` as the next ids (the caller holds the lock): bytes past the committed rows (an append
        that died before its commit) are cut first."""
        from casmi.cache import _fsync_dir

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
        """Digests of the graph store rows from this store's end up to `upto` (default: every row; structures of no
        database row), RDKit read once each for what the graph lacks (radicals, isotopes, other bond types). Ids
        are positions, so a row's digests follow every row below it. Streamed: each `chunk` of rows is read,
        digested and committed before the next, so memory is the chunk's, not the backlog's, and an interrupted
        extend resumes where its last commit ended. The rows added."""
        from casmi.cache import locked
        from casmi.structure.graph import graph_cache

        graphs = graph_cache()
        with locked(self.root / "lock"):
            lo, total = len(self), len(graphs)
            hi = total if upto is None else min(int(upto), total)
            if lo:  # the meta's tag is every row's: rows of another definition are not extended under this one
                self.check()
            database = graphs.root / "database.json"
            if database.exists():
                assert lo >= json.loads(database.read_text())["rows"], "the database rows go first (`build`)"
            if hi <= lo:
                return 0
            cols = graphs.columns()
            index = graphs.index()
            parts = -(-(hi - lo) // PART)
            with contextlib.ExitStack() as stack:  # one pool for every chunk, none for a backlog of one part
                pool = (stack.enter_context(mp.get_context("forkserver").Pool(min(workers, parts)))
                        if workers > 1 and parts > 1 else None)
                for first in range(lo, hi, chunk):
                    self._extend_chunk(cols, index, first, min(first + chunk, hi), pool)
            return hi - lo

    def _extend_chunk(self, cols: dict, index: pl.LazyFrame, first: int, last: int, pool) -> None:
        """Digest and commit graph rows first..last-1 (the caller holds the lock); radicals read in `pool`."""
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
    """Whether each SMILES parses to a molecule with radical electrons (no molecule is kept)."""
    RDLogger.DisableLog("rdApp.*")
    out = np.zeros(len(smiles), bool)
    for i, x in enumerate(smiles):
        m = Chem.MolFromSmiles(x)
        out[i] = m is not None and any(a.GetNumRadicalElectrons() for a in m.GetAtoms())
    return out


def structure_digests(cols: dict[str, np.ndarray], first: int, rep: np.ndarray, radical: np.ndarray,
                      heap: np.ndarray, off: np.ndarray, chunk: int = 1 << 22) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(skeleton, identity, route, report) of `len(rep)` structures from id `first` of drawn graph store columns
    `cols` (`CSRCache.columns`): `rep` is each one's representative, an index into these (`casmi.e2s.isomers`
    `ident`; another than itself: a tautomeric duplicate), `radical` whether it has radical electrons, `heap`/`off`
    its SMILES. The kernel gives what it can, RDKit (`rdkit_digests`) the rest without searching again for a
    certificate the kernel found refused on the same graph; a duplicate's skeleton is its representative's."""
    from casmi.structure.graph import NONE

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
        same_graph = not why & (ISOTOPE | OTHER_BOND | NO_GRAPH)  # the kernel read the molecule's graph
        known = why & SKELETON_REFUSED if same_graph else 0  # a radical does not enter the skeleton
        if same_graph and not why & RADICAL:  # it does enter the identity
            known |= why & IDENTITY_REFUSED
        if why & DUPLICATE:  # its skeleton is copied: not searched for
            known |= SKELETON_REFUSED
        s, identity[r] = rdkit_digests(heap[off[r]:off[r + 1]].tobytes().decode(), known)
        if not why & DUPLICATE:
            skeleton[r] = s
    t_rdkit = time.process_time() - t_rdkit
    # tautomers share a skeleton: checked wherever the kernel gave a duplicate's own, then copied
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
    """The store's database ids (every isomer-store row) from the drawn graph store's, which must hold them."""
    from casmi.cache import locked
    from casmi.e2s.isomers import RADICAL as STORE_RADICAL
    from casmi.e2s.isomers import STORE
    from casmi.structure.graph import graph_cache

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
    """The structure id of each SMILES (its drawn graph store row: a database structure's is its isomer-store
    row), drawing those the graph store lacks and digesting through the largest id asked for
    (`DigestStore.extend`). Rows other paths appended to the graph store past that id stay undigested: they are
    paid by the first caller that needs one of them, not by this one. Rows below it are digested too, since an
    id's digests sit at its position."""
    from casmi.structure.graph import graph_cache

    rows = graph_cache().rows(pl.Series(smiles, dtype=pl.String), workers)
    store = DigestStore()
    need = int(rows.max(initial=-1)) + 1
    if len(store) < need:
        store.extend(upto=need, workers=workers)
    return rows


def skeletons(smiles: list[str], workers: int = 8, *, extend: bool = True) -> np.ndarray:
    """The skeleton digest (`casmi.structure.skeleton`, uint64; 0: no skeleton) of each SMILES, by structure id.
    `extend`: the stores draw and digest the structures they lack (`sids`), for good. Without it they are read
    only: a structure they lack gets `skeleton_digest` computed here and kept nowhere (for structures one path
    meets once, e.g. evaluation candidates, whose skeleton is only a prefilter)."""
    if not smiles:
        return np.zeros(0, np.uint64)
    if extend:
        rows = sids(smiles, workers)
        store = DigestStore()
        store.check()
        return np.asarray(store.skeleton[rows], np.uint64)
    from casmi.structure.graph import graph_cache

    store = DigestStore()
    out, have = np.zeros(len(smiles), np.uint64), np.zeros(len(smiles), bool)
    if len(store):  # an empty store (none built here) holds nothing to read
        store.check()
        series = pl.Series(smiles, dtype=pl.String)
        found = graph_cache().found(series).filter(pl.col("row") < len(store))  # rows past the store: not digested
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
    """`fn` over chunks of `items`, in order: in this process, or in `workers` forkserver processes."""
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    if workers < 2 or len(chunks) < 2:
        yield from map(fn, chunks)
        return
    import multiprocessing as mp

    with mp.get_context("forkserver").Pool(min(workers, len(chunks))) as pool:
        yield from pool.imap(fn, chunks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["build", "extend"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "build":
        print(json.dumps(build(), indent=1), flush=True)
    else:
        from casmi import usage

        with usage.Scope() as scope:
            store = DigestStore()
            before = len(store)
            added = store.extend(workers=args.workers)
        print(json.dumps({"rows_before": before, "rows_added": added, "scope": scope.report()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
