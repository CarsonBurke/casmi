"""Packed, memory-mapped molecule store: graph features and bond-cleavage fragments.

Candidate molecules can live in one store shared by every run (`mol_cache`, keyed by SMILES), so that a
run featurises only the molecules no earlier run has. A store of fixed molecules in a fixed order
(the training corpus, indexed by molecule id) is built at a path (`build_store`). Both hold the same records:
  atom_feat      (A, N_ATOM_FEAT) int8      atom_off   (M+1,)
  bonds          (B, 2) int16, bond_feat (B, N_BOND_FEAT) int8   bond_off (M+1,)
  frag_lo/hi     (F,) uint64 atom bitmasks; frag_cuts (F,) int8; frag_cut_bonds (F, K) int16;
  frag_formula   (F,) int32 index into the molecule's unique formulas      frag_off (M+1,)
  formulas       (U, n_elements) int16; formula_mass (U,) float64          formula_off (M+1,)
  status         (M,) int8: 0 ok, 1 fragments truncated to K-1 cuts, 2 unusable molecule
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import inspect
import json
import logging
import math
import multiprocessing as mp
import os
import queue
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit
from rdkit import Chem
from tqdm import tqdm

from casmi import fragments
from casmi.cache import CACHE, CSRCache, random_access, read_ahead
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.compile_cache import grant
from casmi.fragments import H_INDEX, enumerate_fragments, fragment, fragment_formulas, mol_graph

log = logging.getLogger(__name__)

N_ATOM_FEAT = 9
N_BOND_FEAT = 3
MAX_K = 3
MAX_FRAGMENTS = 8192
RAW_3CUT_CAP = 1 << 17  # 131,072 raw 3-cut fragments before formula-deduped selection
_C_INDEX = ELEMENT_INDEX["C"]

_HYB = {
    Chem.HybridizationType.SP: 1,
    Chem.HybridizationType.SP2: 2,
    Chem.HybridizationType.SP3: 3,
    Chem.HybridizationType.SP3D: 4,
    Chem.HybridizationType.SP3D2: 4,
}


def atom_features(mol: Chem.Mol) -> np.ndarray:
    n = mol.GetNumAtoms()
    ri = mol.GetRingInfo()
    if n:
        ri.NumRings()  # preserve rejection of uninitialized ring information
    ring_count, ring_min = [0] * n, [0] * n
    for ring in ri.AtomRings():
        size = min(len(ring), 9)
        for i in ring:
            ring_count[i] += 1
            if not ring_min[i] or size < ring_min[i]:
                ring_min[i] = size
    feats = np.empty((n, N_ATOM_FEAT), np.int8)
    for i in range(n):
        a = mol.GetAtomWithIdx(i)
        feats[i] = (
            ELEMENT_INDEX[a.GetSymbol()],
            min(a.GetDegree(), 6),
            min(a.GetTotalNumHs(), 4),
            max(-2, min(2, a.GetFormalCharge())) + 2,
            int(a.GetIsAromatic()),
            min(ring_count[i], 3),
            ring_min[i],
            _HYB.get(a.GetHybridization(), 0),
            min(a.GetTotalValence(), 6),
        )
    return feats


def bond_features(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    types = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
    bonds, feats = [], []
    for i in range(mol.GetNumBonds()):
        b = mol.GetBondWithIdx(i)
        bonds.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        feats.append((types.get(b.GetBondType(), 1), int(b.GetIsConjugated()), int(b.IsInRing())))
    return np.asarray(bonds, np.int16).reshape(-1, 2), np.asarray(feats, np.int8).reshape(-1, N_BOND_FEAT)


@dataclass
class MolRecord:
    status: int
    atom_feat: np.ndarray
    bonds: np.ndarray
    bond_feat: np.ndarray
    frag_lo: np.ndarray
    frag_hi: np.ndarray
    frag_cuts: np.ndarray
    frag_cut_bonds: np.ndarray
    frag_formula: np.ndarray
    formulas: np.ndarray
    formula_mass: np.ndarray


def _empty_record() -> MolRecord:
    z = np.zeros
    return MolRecord(
        2, z((0, N_ATOM_FEAT), np.int8), z((0, 2), np.int16), z((0, N_BOND_FEAT), np.int8),
        z(0, np.uint64), z(0, np.uint64), z(0, np.int8), z((0, MAX_K), np.int16), z(0, np.int32),
        z((0, len(ELEMENTS)), np.int16), z(0, np.float64),
    )


def unique_formulas(formulas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`np.unique(formulas, axis=0, return_inverse=True)`, several times faster: each row as one integer in
    mixed radix (column ranges as digits, the first column most significant) orders the rows as the
    row-wise sort does. Falls back to the row-wise sort when the ranges' product overflows int64."""
    if not len(formulas):
        return np.unique(formulas, axis=0, return_inverse=True)
    lo = formulas.min(0).astype(np.int64)
    span = formulas.max(0).astype(np.int64) - lo + 1
    if math.prod(span.tolist()) >= 1 << 63:
        return np.unique(formulas, axis=0, return_inverse=True)
    weights = np.r_[np.cumprod(span[:0:-1])[::-1], 1]
    _, first, inverse = np.unique((formulas - lo) @ weights, return_index=True, return_inverse=True)
    return formulas[first], inverse


def process_smiles(smiles: str, max_k: int = MAX_K, max_fragments: int = MAX_FRAGMENTS) -> MolRecord:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _empty_record()
    graph = mol_graph(mol)
    if graph is None:
        return _empty_record()
    status = 0
    frags = fragment(graph, max_k, max_fragments)
    if frags.overflowed:
        frags = fragment(graph, max_k - 1, max_fragments)
        status = 1
        if frags.overflowed:
            return _empty_record()
    uniq, inverse = unique_formulas(frags.formulas)
    bonds, bfeat = bond_features(mol)
    cut_bonds = np.full((len(frags.lo), MAX_K), -1, np.int16)
    cut_bonds[:, : frags.cut_bonds.shape[1]] = frags.cut_bonds
    return MolRecord(
        status,
        atom_features(mol),
        bonds,
        bfeat,
        frags.lo,
        frags.hi,
        frags.n_cuts,
        cut_bonds,
        inverse.astype(np.int32).ravel(),
        uniq.astype(np.int16),
        uniq.astype(np.float64) @ ELEMENT_MASSES,
    )


def record_from_graph(atom_feat: np.ndarray, bonds: np.ndarray, bond_feat: np.ndarray, hydrogens: np.ndarray,
                      max_k: int = MAX_K, max_fragments: int = MAX_FRAGMENTS) -> MolRecord:
    """`process_smiles`'s record from the structure's featurised graph, without RDKit: `atom_feat` as
    `atom_features` gives it, `bonds` and `bond_feat` as `bond_features` does (RDKit's bond order, which
    `frag_cut_bonds` indexes), and the exact hydrogen counts (`atom_feat` clips them at 4). A graph of no atoms
    is an unusable molecule.

    The fragment half repeats `process_smiles`'s: that function's source names the shared store
    (`_featuriser_digest`), so it is left as it is, and `tests/scripts/test_molstore.py` holds the two equal record for
    record."""
    n = len(atom_feat)  # charges as atom_feat clips them: fragmenting reads elements, hydrogens and bonds alone
    if not 0 < n <= fragments.MAX_ATOMS:
        return _empty_record()
    graph = _graph_of(atom_feat, bonds, bond_feat, hydrogens)
    status = 0
    frags = fragment(graph, max_k, max_fragments)
    if frags.overflowed:
        frags = fragment(graph, max_k - 1, max_fragments)
        status = 1
        if frags.overflowed:
            return _empty_record()
    return _fragment_record(status, atom_feat, graph, bond_feat, frags)


def computed_record(atom_feat: np.ndarray, bonds: np.ndarray, bond_feat: np.ndarray, hydrogens: np.ndarray,
                    status: int) -> MolRecord:
    """The record the shared store computes when read (`MolStore`, over a store of `STORED_GROUPS`): its row's
    graph columns and status, the fragments enumerated at the cuts the status says (`MAX_K`, or one fewer for a
    status-1 molecule, whose K-cut enumeration overflowed), so a read never repeats the overflowing pass.
    `record_from_graph`'s record, byte for byte (`compact`'s verify, every row of the store)."""
    if status == 2:
        return _empty_record()
    graph = _graph_of(atom_feat, bonds, bond_feat, hydrogens)
    frags = fragment(graph, MAX_K - int(status), MAX_FRAGMENTS)
    if frags.overflowed:
        raise ValueError(f"a status-{status} record overflows at {MAX_K - int(status)} cuts: its row is not this store's")
    return _fragment_record(int(status), atom_feat, graph, bond_feat, frags)


def _graph_of(atom_feat: np.ndarray, bonds: np.ndarray, bond_feat: np.ndarray, hydrogens: np.ndarray) -> fragments.MolGraph:
    return fragments.MolGraph(atom_feat[:, 0].astype(np.int8), np.asarray(hydrogens, np.int8),
                              (atom_feat[:, 3].astype(np.int8) - 2), np.asarray(bonds, np.int16).reshape(-1, 2),
                              bond_feat[:, 0].astype(np.int8), bond_feat[:, 2].astype(np.bool_))


def _fragment_record(status: int, atom_feat: np.ndarray, graph: fragments.MolGraph, bond_feat: np.ndarray,
                     frags: fragments.Fragments) -> MolRecord:
    uniq, inverse = unique_formulas(frags.formulas)
    cut_bonds = np.full((len(frags.lo), MAX_K), -1, np.int16)
    cut_bonds[:, : frags.cut_bonds.shape[1]] = frags.cut_bonds
    return MolRecord(status, np.asarray(atom_feat, np.int8), graph.bonds, np.asarray(bond_feat, np.int8), frags.lo,
                     frags.hi, frags.n_cuts, cut_bonds, inverse.astype(np.int32).ravel(), uniq.astype(np.int16),
                     uniq.astype(np.float64) @ ELEMENT_MASSES)


_RADIX = 1 << 62  # formula rows keyed in one int64 below this (`unique_formulas`'s, which allows up to 2**63)


@njit(cache=True, nogil=True)
def _fill_computed(rows, status, atom_feat, hydrogens, atom_off, bonds, bond_off, frag_off, formula_off, frag_at,
                   formula_at, lo_out, hi_out, cuts_out, cut_bonds_out, frag_formula_out, formulas_out, max_k,
                   max_fragments, n_elements, h_index, radix):
    """`computed_record`'s fragment and formula columns (all but `formula_mass`) of each of `rows`, written into the
    out arrays from its `frag_at` and `formula_at` entries on, in one compiled pass with the GIL released. Per row
    k, `flags[k]`: 0 written; 1 not written, its formula ranges too wide to key below `radix` (`_RADIX`; the caller
    computes it as `computed_record` does); 2 its counts are not the store's (`frag_off`, `formula_off`)."""
    flags = np.zeros(len(rows), np.int8)
    for k in range(len(rows)):
        r = rows[k]
        s = status[r]
        nf, nu = frag_off[r + 1] - frag_off[r], formula_off[r + 1] - formula_off[r]
        if s == 2:  # `_empty_record`
            if nf != 0 or nu != 0:
                flags[k] = 2
            continue
        a0, a1, b0, b1 = atom_off[r], atom_off[r + 1], bond_off[r], bond_off[r + 1]
        bu, bv = np.empty(b1 - b0, np.int64), np.empty(b1 - b0, np.int64)
        for j in range(b1 - b0):
            bu[j], bv[j] = bonds[b0 + j, 0], bonds[b0 + j, 1]
        lo, hi, cuts, cut_idx, over = enumerate_fragments(a1 - a0, bu, bv, max_k - s, max_fragments)
        m = len(lo)
        if over or m != nf:
            flags[k] = 2
            continue
        el, hy = np.empty(a1 - a0, np.int64), np.empty(a1 - a0, np.int64)
        for j in range(a1 - a0):
            el[j], hy[j] = atom_feat[a0 + j, 0], hydrogens[a0 + j]
        f = fragment_formulas(lo, hi, el, hy, n_elements, h_index)
        if m == 0:
            if nu != 0:
                flags[k] = 2
            continue
        # `unique_formulas`: each row one integer in mixed radix, sorted; rows with one key are one row
        low, weight = np.empty(n_elements, np.int64), np.empty(n_elements, np.int64)
        w, wide = 1, False
        for c in range(n_elements - 1, -1, -1):
            lc, hc = f[0, c], f[0, c]
            for j in range(1, m):
                lc, hc = min(lc, f[j, c]), max(hc, f[j, c])
            low[c], weight[c] = lc, w
            span = hc - lc + 1
            if w > radix // span:
                wide = True
                break
            w *= span
        if wide:
            flags[k] = 1
            continue
        key = np.zeros(m, np.int64)
        for j in range(m):
            for c in range(n_elements):
                key[j] += (f[j, c] - low[c]) * weight[c]
        order = np.argsort(key, kind="mergesort")
        fa, ua, u = frag_at[k], formula_at[k], -1
        for t in range(m):
            j = order[t]
            if t == 0 or key[j] != key[order[t - 1]]:
                u += 1
                if u < nu:
                    formulas_out[ua + u, :] = f[j, :]
            frag_formula_out[fa + j] = u
        if u + 1 != nu:
            flags[k] = 2
            continue
        width = cut_idx.shape[1]
        for j in range(m):
            lo_out[fa + j], hi_out[fa + j], cuts_out[fa + j] = lo[j], hi[j], cuts[j]
            for t in range(cut_bonds_out.shape[1]):
                cut_bonds_out[fa + j, t] = cut_idx[j, t] if t < width else -1
    return flags


# Record columns by the row offsets they share (`casmi.cache.Groups`): the store's arrays.
GROUPS = {
    "atom_off": {"atom_feat": (np.int8, (N_ATOM_FEAT,))},
    "bond_off": {"bonds": (np.int16, (2,)), "bond_feat": (np.int8, (N_BOND_FEAT,))},
    "frag_off": {"frag_lo": (np.uint64, ()), "frag_hi": (np.uint64, ()), "frag_cuts": (np.int8, ()),
                 "frag_cut_bonds": (np.int16, (MAX_K,)), "frag_formula": (np.int32, ())},
    "formula_off": {"formulas": (np.int16, (len(ELEMENTS),)), "formula_mass": (np.float64, ())},
    None: {"status": (np.int8, ())},
}
COLUMNS = {name: spec for cols in GROUPS.values() for name, spec in cols.items()}

# The shared store's own layout (`mol_cache`): each row's graph, its atoms' exact hydrogen counts (`atom_feat` clips
# them at 4) and status, and every record group's row offsets, so a layout over its rows is planned without computing
# one. The fragment and formula columns, 97% of a record's bytes (797G of the store's columns before `compact`),
# are computed when read (`computed_record`, 0.28 ms a record on one core against 12-27 ms to read one at random from
# the stored columns, which decompresses a whole 128 KiB zstd extent of each column file). A store whose
# `frag_lo.bin` is a file holds the full records (`GROUPS`), as it did before `compact` (`stored_groups`).
STORED_GROUPS = {
    "atom_off": {"atom_feat": (np.int8, (N_ATOM_FEAT,)), "hydrogens": (np.int8, ())},
    "bond_off": {"bonds": (np.int16, (2,)), "bond_feat": (np.int8, (N_BOND_FEAT,))},
    "frag_off": {},
    "formula_off": {},
    None: {"status": (np.int8, ())},
}
COMPUTED = [name for g in ("frag_off", "formula_off") for name in GROUPS[g]]  # the record columns computed on read


def stored_groups(root: Path) -> dict:
    """The layout of the shared store at `root`: `GROUPS` while it holds the full records (`frag_lo.bin` a file,
    before `compact`), else `STORED_GROUPS` (a new store's too). `compact` leaves a directory at each removed
    column's path, so code from before it fails to open or append to the store rather than read zeros."""
    return GROUPS if (root / "frag_lo.bin").is_file() else STORED_GROUPS


def _columns(recs: list[MolRecord], hydrogens: list[np.ndarray] | None = None, groups: dict = GROUPS):
    """Records as a chunk of columns (`groups`' columns, entries back to back in order) and every record group's
    row lengths, as `CSRCache` appends them; `hydrogens` (each record's atoms') for a store of `STORED_GROUPS`."""
    extra = {} if hydrogens is None else {"hydrogens": hydrogens}
    values = {}
    for cols in groups.values():
        for name, (dtype, shape) in cols.items():
            parts = extra[name] if name in extra else [getattr(r, name) for r in recs]
            values[name] = np.concatenate([np.asarray(x, dtype).reshape(-1, *shape) for x in parts])
    lengths = {g: np.array([len(getattr(r, next(iter(cols)))) for r in recs], np.int64)
               for g, cols in GROUPS.items() if g is not None}
    return values, lengths


def _record_columns(smiles: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """A chunk's records as columns (entries concatenated in order) and each group's row lengths."""
    recs = [process_smiles(s) for s in smiles]
    values = {name: np.concatenate([np.asarray(getattr(r, name), dtype).reshape(-1, *shape) for r in recs])
              for name, (dtype, shape) in COLUMNS.items()}
    lengths = {g: np.array([len(getattr(r, next(iter(cols)))) for r in recs], np.int64)
               for g, cols in GROUPS.items() if g is not None}
    return values, lengths


def build_store(smiles: list[str], out: Path, workers: int = 20, chunk: int = 256) -> None:
    """Process SMILES in parallel and stream the packed arrays to disk, molecule i being `smiles[i]`."""
    out.mkdir(parents=True, exist_ok=True)
    lengths = {g: [] for g in GROUPS if g is not None}
    chunks = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with contextlib.ExitStack() as stack, mp.get_context("forkserver").Pool(workers) as pool:
        tmp = {name: stack.enter_context(open(out / f"{name}.bin", "wb")) for name in COLUMNS}
        for values, lens in tqdm(pool.imap(_record_columns, chunks), total=len(chunks), desc=f"molstore {out.name}"):
            for name, f in tmp.items():
                f.write(values[name].tobytes())
            for g, n in lens.items():
                lengths[g].append(n)
    for name, (dtype, shape) in COLUMNS.items():
        np.save(out / f"{name}.npy", np.fromfile(out / f"{name}.bin", dtype).reshape(-1, *shape))
        (out / f"{name}.bin").unlink()
    for g, n in lengths.items():
        np.save(out / f"{g}.npy", np.r_[0, np.cumsum(np.concatenate(n))].astype(np.int64))


# Featuriser digests whose code changed but whose records did not, each to the digest of the store it reads: a
# refactor shown byte-identical on real structures keeps the store (hundreds of GB) rather than renaming it. A
# digest absent here names its own store, so any change not shown identical still never reads a stale one.
SAME_RECORDS = {
    # 4bf8d82a (atoms and bonds indexed directly, ring membership summarised once): every column of process_smiles
    # equal on 8,020 eval-pool SMILES and 20 edge cases against main 7f6b7acc
    "901c868be249": "b370d7adc364",
    # ae6f155d (records computed on read from the stored graph columns, `STORED_GROUPS`, `computed_record`): every
    # row's computed record equal to its stored one, every column (scripts/maint/compact_molstore.py verify)
    "ae6f155d4a53": "b370d7adc364",
    # (fastfeat) `_stored_columns` and `_hydrogens` gone: every record is made by `casmi.structure.featurise` from
    # drawn graphs (`record_from_graph`, now in the digest with `clipped` and the drawn featuriser's): equal to the
    # store's full records on 811 sampled real structures (807 from the drawn store's rows), the compact columns to
    # the full records' on 3,723, 0 wrong (data/tmp/gen_20261122/fastfeat/gate, job 23911)
    "eabf3207076a": "b370d7adc364",
    # (fastfeat) the drawn graphs a parse gives read from RDKit's pickles (`casmi.structure.pickled`), the drawn
    # digest with them: equal to the store's full records on 6,649 sampled real structures (6,644 from the drawn
    # store's rows), 0 wrong (data/tmp/gen_20261122/fastfeat/gate, job 24089)
    "8bfe9e55ecc3": "b370d7adc364",
}


def store_digest() -> str:
    """The digest naming the shared store: the featuriser's (`_featuriser_digest`), or the one whose records it
    is shown to repeat (`SAME_RECORDS`)."""
    digest = _featuriser_digest()
    return SAME_RECORDS.get(digest, digest)


def _featuriser_digest() -> str:
    """Identity of everything a record depends on besides RDKit (whose version names `CACHE`): the
    featurising code (all of `casmi.fragments`, this module's record functions), the element table and
    the record layout. Changing any of it names a new shared store, so a stale one is never read (the
    old one is left for deletion)."""
    # the shared store's records are `record_from_graph` of its drawn graphs
    from casmi.structure import graph

    sources = [fragments, atom_features, bond_features, unique_formulas, _empty_record, process_smiles, _record_columns,
               computed_record, _graph_of, _fragment_record, _columns, record_from_graph, graph.clipped]
    code = [ast.dump(_without_docstrings(ast.parse(inspect.getsource(x)))) for x in sources]
    code.append(graph._featuriser_digest())
    tables = repr((ELEMENTS, ELEMENT_MASSES.tolist(), _HYB, GROUPS, STORED_GROUPS, MAX_K, MAX_FRAGMENTS))
    return hashlib.sha1("\n".join([*code, tables]).encode()).hexdigest()[:12]


def _without_docstrings(tree: ast.Module) -> ast.Module:
    """`tree` without its docstrings, so that (with comments and layout, which the syntax tree drops)
    editing them keeps the featuriser's identity."""
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return tree


def mol_cache(cache: Path | None = None) -> CSRCache:
    """The candidate molecules' records shared across runs, keyed by exact SMILES (an InChIKey prefix would
    merge stereoisomers, whose atom order and so records can differ). The name pins the featuriser and
    the fragment limits, which decide a molecule's status. Records it lacks are made from the drawn-graph
    store (`GraphRecordCache`)."""
    from casmi.structure.graph import graph_cache

    root = CACHE if cache is None else cache / CACHE.name
    return GraphRecordCache(root / f"molstore_k{MAX_K}_f{MAX_FRAGMENTS}_{store_digest()}", graph_cache(cache))


class GraphRecordCache(CSRCache):
    """The shared record store, whose records are made by `casmi.structure.featurise` (`rows` is its `ensure`) from
    drawn graphs without RDKit (`record_from_graph`): the drawn store's where it holds the structure, else one
    parse's (which then fills the drawn store too, once it holds its database rows). Records equal
    `process_smiles`'s (`tests/scripts/test_molstore.py`, `tests/core/test_featurise.py`)."""

    def __init__(self, root: Path, graphs: CSRCache):
        groups = stored_groups(root)
        super().__init__(root, None, groups)
        self.computed = groups is STORED_GROUPS  # records computed when read (`STORED_GROUPS`)
        self.graphs = self.drawn = graphs  # the drawn store (`drawn`, as every derived store names it)

    def _writable(self) -> None:
        """Refuses, under the lock, a store whose layout moved since this cache was opened (a compaction,
        `scripts/maint/compact_molstore.py`, or its rollback): rows appended in the old layout would leave the new
        one's columns short. Every append checks it (`CSRCache.rows`, `add`, `appending`)."""
        if stored_groups(self.root) is not (STORED_GROUPS if self.computed else GROUPS):
            raise RuntimeError(f"{self.root}: the store's layout changed since this process opened it; open it again")

    def rows(self, smiles, workers: int = 20, chunk: int | None = None, commit_rows: int = 1 << 20) -> np.ndarray:
        """Store row of every entry of `smiles`, appending the records it lacks."""
        from casmi.structure import featurise

        return featurise.store_rows(self, "molstore", smiles, workers, chunk, commit_rows)


class MolStore:
    """Read-only view over packed records (memory-mapped): the store `build_store` wrote at a path, or the
    committed rows of a shared store (`mol_cache`), molecule i being its row i.

    Columns are plain ndarray views of their maps: slicing a `np.memmap` costs several microseconds of
    subclass bookkeeping per call, which collation does hundreds of thousands of times a batch. The maps
    themselves stay in `_mapped` for page-cache advice (`read_ahead`).

    Over a shared store of `STORED_GROUPS` (`computed`), a molecule's fragments and formulas are computed when read
    (`record`), and the most recent records are held (about `HELD_BYTES`), since a collator reads a batch's formula
    tables and then its fragments. Their columns are not attributes; a reader of many records asks for them in one
    call (`records`, `kpack.pack_store`)."""

    HELD_BYTES = 256 << 20
    computed = False  # a store that holds its records (`kpack.PackedStore` too); set per store below
    has_overlay = False  # True when `fill()` overrides fragment/formula columns (e.g. `Heavy3CutMolStore`)

    def __init__(self, source: Path | CSRCache):
        if isinstance(source, CSRCache):
            arrays = source.columns()
            self.root: Path | None = source.root
        else:
            arrays = {n: np.load(Path(source) / f"{n}.npy", mmap_mode="r") for n in (*COLUMNS, *(g for g in GROUPS if g))}
            self.root = None
        self.computed = "frag_lo" not in arrays and "hydrogens" in arrays
        self._groups = STORED_GROUPS if self.computed else GROUPS
        self._mapped = arrays
        for name, array in arrays.items():
            setattr(self, name, np.asarray(array))
        self._random = False  # whether the kernel was told the reads are random (`read_ahead`)
        self._checked = not self.computed  # the canary (`check_canary`), on the first record computed
        self._canary_error: RuntimeError | None = None
        self._process_state()

    def _process_state(self, shared: bool = False) -> None:
        """This process's own held records, lock and read-ahead thread: a store forked or unpickled into a child (a
        loader's worker) gets fresh ones there (`_own`), not its parent's (a lock a parent's thread held at the fork,
        a thread that stayed behind). A child is `shared`: one of several workers on the job's CPU grant, its
        read-ahead computes on one thread."""
        self._pid = os.getpid()
        self._shared = shared
        self._held: OrderedDict[int, MolRecord] = OrderedDict()
        self._held_bytes = 0
        self._lock = threading.Lock()
        self._pending: dict[int, Future] = {}  # rows `read_ahead` is computing, to the batch computing them
        self._ahead: queue.SimpleQueue | None = None  # the read-ahead thread's batches (`_read_ahead_thread`)

    def _own(self) -> None:
        if self._pid != os.getpid():
            self._process_state(shared=True)

    def __getattr__(self, name: str):  # only for names not set: a computed store's fragment and formula columns
        if name in COMPUTED and self.__dict__.get("computed"):
            raise AttributeError(f"{self.__dict__['root']} computes its {name} column when read: read it through "
                                 "fragments, formula_table, record or records")
        raise AttributeError(name)

    def __len__(self) -> int:
        return len(self.status)

    def __getstate__(self) -> dict:  # a pickled store (a loader worker's) keeps no held records or lock
        state = self.__dict__.copy()
        for name in ("_held", "_held_bytes", "_lock", "_pid", "_shared", "_pending", "_ahead"):
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._process_state(shared=True)

    def read_ahead(self, mols: np.ndarray, threads: int | None = None, compute: bool = True) -> None:
        """Starts reading these molecules' records into the page cache (`casmi.cache.read_ahead`): call it
        for a batch's molecules before collating it (or, better, while collating the one before). A store
        read this way is read at random, and from the first call the kernel is told so
        (`casmi.cache.random_access`): its own read-ahead around each page fault, megabytes a fault on these
        files, is several times what the batch needs.

        A computed store reads its graph columns alone, and starts computing the records not held, in the
        background on `threads` threads (by default the job's CPU grant, `compile_cache.grant`, or one in a
        loader's worker) into the held records, where `record` finds them (waiting for those still computing); not
        with `compute` false (a caller computing them itself, `fill`). The first computes one record here: the
        canary's verdict is the caller's, and the compiled pass and every compiled function a record's computation
        dispatches from Python (`_load_dispatchers`) are loaded before a thread holds numba's compiler lock, which a
        process forked meanwhile (a loader's worker) would find held forever."""
        columns = self._record_columns()
        if not self._random:
            for column, _ in columns:
                random_access(column)
            self._random = True
        mols = np.unique(np.asarray(mols, np.int64))
        for column, off in columns:
            read_ahead(column, off[mols], off[mols + 1])
        if not (self.computed and compute and len(mols)):
            return
        self._own()
        if self._ahead is None:
            self.record(int(mols[0]))
            _load_dispatchers()
        with self._lock:
            want = np.array([i for i in mols.tolist() if i not in self._held and i not in self._pending], np.int64)
            if not len(want):
                return
            if self._ahead is None:
                self._ahead = queue.SimpleQueue()
                # The thread holds the store only while it computes a batch, and ends when the store is freed.
                weakref.finalize(self, self._ahead.put, None)
                threading.Thread(target=_read_ahead_thread, args=(weakref.ref(self), self._ahead),
                                 name="molstore-ahead", daemon=True).start()  # daemon: an exit doesn't wait for batches no one will read
            batch: Future = Future()
            self._ahead.put((batch, want, (1 if self._shared else grant()) if threads is None else threads))
            for i in want.tolist():
                self._pending[i] = batch

    def _hold(self, rows: np.ndarray, threads: int) -> None:
        """Computes the records of `rows` (`records`) into the held ones, each its own copy: a view would keep its
        whole batch alive after the rest was evicted."""
        try:
            for values, lengths in self.records(rows, threads, chunk=len(rows)):
                cols = [(values[name], np.r_[0, np.cumsum(lengths[g])].tolist()) for g, names in GROUPS.items()
                        if g is not None for name in names]  # Python ints: a record's slices cost no numpy scalars
                status = values["status"].tolist()
                for k, i in enumerate(rows.tolist()):
                    self._keep(i, MolRecord(status[k], *[x[e[k] : e[k + 1]].copy() for x, e in cols]))
        except Exception:
            log.warning("%s: computing %d records ahead failed; each is computed again when read", self.root,
                        len(rows), exc_info=True)
            raise
        finally:
            with self._lock:
                for i in rows.tolist():
                    self._pending.pop(i, None)

    def _ahead_died(self, batches: queue.SimpleQueue, error: BaseException) -> None:
        """The read-ahead thread is dying of `error`: fails every batch still queued (their readers compute their rows
        alone, `record`), releases their rows, and leaves the next `read_ahead` to start a thread."""
        with self._lock:
            while True:
                try:
                    item = batches.get_nowait()
                except queue.Empty:
                    break
                if item is not None and item[0].set_running_or_notify_cancel():
                    item[0].set_exception(error)
            for i in [i for i, f in self._pending.items() if f.done()]:
                del self._pending[i]
            if self._ahead is batches:
                self._ahead = None

    def _record_columns(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(map, row offsets) of every stored column holding variable-length records: what `read_ahead` reads."""
        return [(self._mapped[name], getattr(self, group)) for group, cols in self._groups.items() if group is not None
                for name in cols]

    def atoms(self, i: int) -> np.ndarray:
        return self.atom_feat[self.atom_off[i] : self.atom_off[i + 1]]

    def group_sizes(self, group: str, rows: np.ndarray) -> np.ndarray:
        """Per-row entry counts for `group` (`atom_off`, `bond_off`, `frag_off`, `formula_off`)."""
        rows = np.asarray(rows, np.int64)
        off = getattr(self, group)
        return (off[rows + 1] - off[rows]).astype(np.int64)

    def bond_arrays(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.bond_off[i], self.bond_off[i + 1])
        return self.bonds[s], self.bond_feat[s]

    def fragments(self, i: int):
        if self.computed:
            r = self.record(i)
            return r.frag_lo, r.frag_hi, r.frag_cuts, r.frag_cut_bonds, r.frag_formula
        s = slice(self.frag_off[i], self.frag_off[i + 1])
        return self.frag_lo[s], self.frag_hi[s], self.frag_cuts[s], self.frag_cut_bonds[s], self.frag_formula[s]

    def formula_table(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        if self.computed:
            r = self.record(i)
            return r.formulas, r.formula_mass
        s = slice(self.formula_off[i], self.formula_off[i + 1])
        return self.formulas[s], self.formula_mass[s]

    def record(self, i: int) -> MolRecord:
        """Molecule i's whole record: as stored, or computed (`computed_record`; held, `HELD_BYTES`)."""
        i = int(i)
        self._own()
        if not self.computed:
            a, b, f, u = (slice(off[i], off[i + 1]) for off in (self.atom_off, self.bond_off, self.frag_off, self.formula_off))
            return MolRecord(int(self.status[i]), self.atom_feat[a], self.bonds[b], self.bond_feat[b], self.frag_lo[f],
                             self.frag_hi[f], self.frag_cuts[f], self.frag_cut_bonds[f], self.frag_formula[f],
                             self.formulas[u], self.formula_mass[u])
        with self._lock:
            held, batch = self._held.get(i), self._pending.get(i)
            if held is not None:
                self._held.move_to_end(i)
                return held
        if batch is not None:  # `read_ahead` is computing it; if its batch failed, it is computed here, alone
            wait([batch])
            with self._lock:
                held = self._held.get(i)
            if held is not None:
                return held
        return self._keep(i, self._compute(i))

    def _keep(self, i: int, rec: MolRecord) -> MolRecord:
        """Holds record i (the most recent `HELD_BYTES` are held), read-only: it is every reader's, as a map's
        slice is."""
        for x in vars(rec).values():
            if isinstance(x, np.ndarray):
                x.flags.writeable = False
        size = _record_bytes(rec)
        with self._lock:
            if i not in self._held:
                self._held[i] = rec
                self._held_bytes += size
                while self._held_bytes > self.HELD_BYTES and len(self._held) > 1:
                    self._held_bytes -= _record_bytes(self._held.popitem(last=False)[1])
            else:
                self._held.move_to_end(i)
                rec = self._held[i]
        return rec

    def check_canary(self) -> None:
        """Computes the rows `canary.json` names (written by the store's compaction) and checks each record's digest
        (`record_digest`): a numba, numpy or BLAS change (formula_mass is a matrix product) that moved a computed
        record fails here, before any reader uses one. Nothing for a store without the file (one built
        compact)."""
        with _CANARY_LOCK:
            if self._canary_error is not None:
                raise self._canary_error
            if self._checked:
                return
            path = None if self.root is None else self.root / "canary.json"
            if path is not None and path.is_file():
                for row, want in json.loads(path.read_text())["records"].items():
                    got = record_digest(self._compute(int(row), checked=True))
                    if got != want:
                        self._canary_error = RuntimeError(
                            f"{self.root}: row {row}'s computed record is {got}, the store's canary {want}: the "
                            "computation moved (numba, numpy or BLAS?); its records are not the stored ones")
                        raise self._canary_error
            self._checked = True

    def _compute(self, i: int, checked: bool = False) -> MolRecord:
        if not (checked or self._checked):
            self.check_canary()
        a = slice(self.atom_off[i], self.atom_off[i + 1])
        b = slice(self.bond_off[i], self.bond_off[i + 1])
        out = _computed_arrays(int(self.frag_off[i + 1] - self.frag_off[i]), int(self.formula_off[i + 1] - self.formula_off[i]))
        self._fill(np.array([i], np.int64), out, np.zeros(1, np.int64), np.zeros(1, np.int64))
        return MolRecord(int(self.status[i]), np.asarray(self.atom_feat[a], np.int8),
                         np.asarray(self.bonds[b], np.int16).reshape(-1, 2), np.asarray(self.bond_feat[b], np.int8),
                         *(out[name] for name in COMPUTED))

    def fill(self, rows: np.ndarray, out: dict[str, np.ndarray], at: dict[str, np.ndarray], threads: int = 1) -> None:
        """Writes the fragment and formula columns (`COMPUTED`) of the records of `rows` into `out` (each column's
        array, as `COLUMNS` shapes it): record k's fragments from entry `at["frag_off"][k]` on, its formulas from
        `at["formula_off"][k]` on. Computed (`computed_record`'s columns, byte for byte) on `threads` threads in one
        compiled pass each, with the GIL released; copied from a store that holds them."""
        rows = np.asarray(rows, np.int64)
        fa, ua = np.asarray(at["frag_off"], np.int64), np.asarray(at["formula_off"], np.int64)
        if not self.computed:
            for k, i in enumerate(rows.tolist()):
                for g, start in (("frag_off", fa[k]), ("formula_off", ua[k])):
                    s0, s1 = int(getattr(self, g)[i]), int(getattr(self, g)[i + 1])
                    for name in GROUPS[g]:
                        out[name][start : start + s1 - s0] = getattr(self, name)[s0:s1]
            return
        if not self._checked:
            self.check_canary()
        runs = [r for r in np.array_split(np.arange(len(rows)), max(1, min(threads, len(rows) // 8))) if len(r)]
        if len(runs) <= 1:
            self._fill(rows, out, fa, ua)
            return
        with ThreadPoolExecutor(len(runs)) as pool:
            for _ in pool.map(lambda r: self._fill(rows[r], out, fa[r], ua[r]), runs):
                pass

    def _fill(self, rows: np.ndarray, out: dict[str, np.ndarray], fa: np.ndarray, ua: np.ndarray,
              radix: int = _RADIX) -> None:
        fill_computed(vars(self), rows, out, fa, ua, str(self.root), radix)

    def records(self, rows: np.ndarray, threads: int = 1, chunk: int = 8192):
        """The records of `rows`, in order, as chunks of at most `chunk` (columns, each group's row lengths) as
        `_columns` returns them: their fragments and formulas computed on `threads` threads for a computed store
        (`fill`), else sliced from the stored columns."""
        rows = np.asarray(rows, np.int64)
        for k in range(0, len(rows), chunk):
            t = rows[k : k + chunk]
            if not self.computed or self.has_overlay:
                yield _columns([self.record(i) for i in t.tolist()])
                continue
            lengths = {g: getattr(self, g)[t + 1] - getattr(self, g)[t] for g in GROUPS if g is not None}
            values = {"status": np.asarray(self.status[t], np.int8)}
            for g in ("atom_off", "bond_off"):
                off = getattr(self, g)
                for name in GROUPS[g]:
                    values[name] = np.concatenate([getattr(self, name)[off[i] : off[i + 1]] for i in t.tolist()]) \
                        if len(t) else np.empty((0, *COLUMNS[name][1]), COLUMNS[name][0])
            at = {g: np.r_[0, np.cumsum(lengths[g])[:-1]].astype(np.int64) for g in ("frag_off", "formula_off")}
            out = _computed_arrays(int(lengths["frag_off"].sum()), int(lengths["formula_off"].sum()))
            self.fill(t, out, at, threads)
            yield values | out, lengths


def fill_computed(src: dict[str, np.ndarray], rows: np.ndarray, out: dict[str, np.ndarray], fa: np.ndarray,
                  ua: np.ndarray, where: str = "", radix: int = _RADIX) -> None:
    """`MolStore.fill`'s work on one thread, over a store's stored columns `src` (status, atom_feat, hydrogens and
    every group's offsets, the full store's as well: `compact_molstore.py verify` checks this against its stored
    records): the compiled pass (`_fill_computed`), `computed_record` for a row it leaves, then each record's
    formula masses as `_fragment_record` takes them, one matrix product a record."""
    rows, fa, ua = (np.asarray(x, np.int64) for x in (rows, fa, ua))
    _check_room(rows, out, {"frag_off": fa, "formula_off": ua}, src, where)
    flags = _fill_computed(rows, src["status"], src["atom_feat"], src["hydrogens"], src["atom_off"], src["bonds"],
                           src["bond_off"], src["frag_off"], src["formula_off"], fa, ua, out["frag_lo"], out["frag_hi"],
                           out["frag_cuts"], out["frag_cut_bonds"], out["frag_formula"], out["formulas"],
                           MAX_K, MAX_FRAGMENTS, len(ELEMENTS), H_INDEX, radix)
    if (flags == 2).any():
        i = int(rows[np.flatnonzero(flags == 2)[0]])
        raise ValueError(f"{where}: row {i}'s computed record does not have the counts the store holds: the fragment "
                         "code changed without renaming the store (`_featuriser_digest`)")
    ao, bo = src["atom_off"], src["bond_off"]
    for k in np.flatnonzero(flags == 1).tolist():  # formula ranges too wide for the compiled key: as computed_record
        i = int(rows[k])
        a, b = slice(ao[i], ao[i + 1]), slice(bo[i], bo[i + 1])
        rec = computed_record(src["atom_feat"][a], src["bonds"][b], src["bond_feat"][b], src["hydrogens"][a],
                              src["status"][i])
        for name in COMPUTED:
            start = int(fa[k] if name in GROUPS["frag_off"] else ua[k])
            x = getattr(rec, name)
            out[name][start : start + len(x)] = x
    formulas, mass, uo = out["formulas"], out["formula_mass"], src["formula_off"]
    for u0, n in zip(np.asarray(ua).tolist(), (uo[rows + 1] - uo[rows]).tolist(), strict=True):
        if n:
            mass[u0 : u0 + n] = formulas[u0 : u0 + n].astype(np.float64) @ ELEMENT_MASSES


def _read_ahead_thread(ref: weakref.ref, batches: queue.SimpleQueue) -> None:
    """A store's read-ahead thread (`MolStore.read_ahead`): runs its batches in order, each into its future. It holds
    the store only while computing a batch, so a store dropped is freed with its held records, and its finaliser's
    `None` ends the thread. A thread that dies (a `BaseException`) fails its batch and every queued one first: no
    reader waits on a batch forever, and the store's next `read_ahead` starts a thread again."""
    while (item := batches.get()) is not None:
        batch, rows, threads = item
        del item
        store = ref()
        if store is None:
            return
        if batch.set_running_or_notify_cancel():
            try:
                batch.set_result(store._hold(rows, threads))
            except Exception as e:
                batch.set_exception(e)
            except BaseException as e:
                batch.set_exception(e)
                store._ahead_died(batches, e)
                del store, batch, rows  # the exception's traceback holds this frame: no cycle keeps the store
                raise
        del store, batch, rows


@functools.cache
def _load_dispatchers() -> None:
    """Loads every compiled function a record's computation dispatches from Python (`computed_record`, for a row whose
    formula ranges are too wide for `_fill_computed`'s key): a first dispatch holds numba's compiler lock, which a
    process forked meanwhile (a loader's worker) finds held forever. Once a process, and its forks inherit it."""
    process_smiles("CC(=O)O")


def _check_room(rows: np.ndarray, out: dict[str, np.ndarray], at: dict[str, np.ndarray], offsets: dict, where: str) -> None:
    """Raises unless each computed column in `out` has room for the records of `rows` from `at` on (`fill`'s
    compiled writes check no bounds)."""
    for g, start in at.items():
        if len(start) != len(rows):
            raise ValueError(f"{where}: {len(rows)} rows but {len(start)} {g} starts")
        if not len(rows):
            continue
        off = offsets[g]
        n = off[rows + 1] - off[rows]
        need = int((start + n).max())
        if start.min() < 0:
            raise ValueError(f"{where}: a negative {g} start")
        for name in GROUPS[g]:
            if name in COMPUTED and name in out and len(out[name]) < need:
                raise ValueError(f"{where}: {name} has room for {len(out[name])} entries; these records need {need}")


def _computed_arrays(n_frags: int, n_formulas: int) -> dict[str, np.ndarray]:
    """Room for `n_frags` fragments' and `n_formulas` formulas' computed columns (`COMPUTED`)."""
    return {name: np.empty((n_frags if name in GROUPS["frag_off"] else n_formulas, *shape), dtype)
            for name in COMPUTED for dtype, shape in [COLUMNS[name]]}


def record_digest(rec: MolRecord) -> str:
    """A digest of every column of a record (dtype, shape and bytes) and its status."""
    h = hashlib.sha256(str(int(rec.status)).encode())
    for name in COLUMNS:
        if name != "status":
            x = np.ascontiguousarray(getattr(rec, name), COLUMNS[name][0])
            h.update(f"{name}{x.shape}".encode())
            h.update(x.tobytes())
    return h.hexdigest()[:16]


def _record_bytes(rec: MolRecord) -> int:
    return sum(x.nbytes for x in vars(rec).values() if isinstance(x, np.ndarray)) + 512


@njit(cache=True, nogil=True)
def _cut_lability_scores(
    cuts: np.ndarray,
    cut_bonds: np.ndarray,
    bonds: np.ndarray,
    bond_types: np.ndarray,
    bond_in_ring: np.ndarray,
    elements: np.ndarray,
    c_index: int,
) -> np.ndarray:
    """Chemical cleavage lability penalty per fragment (lower = more labile = kept first).

    Prioritizes acyclic single heteroatom bonds (glycosidic C-O, ester C-O, amide C-N = 0)
    over C-C (+2), ring bonds (+4), and multiple/aromatic bonds (+2..+4).
    """
    nf = len(cuts)
    out = np.zeros(nf, np.int32)
    width = cut_bonds.shape[1]
    for f in range(nf):
        k = int(cuts[f])
        if k > width:
            k = width
        score = 0
        for t in range(k):
            b = int(cut_bonds[f, t])
            if b < 0:
                continue
            if bond_in_ring[b]:
                score += 4
            bt = int(bond_types[b])
            if bt == 2:
                score += 2
            elif bt == 4:
                score += 3
            elif bt == 3:
                score += 4
            u, v = int(bonds[b, 0]), int(bonds[b, 1])
            if int(elements[u]) == c_index and int(elements[v]) == c_index:
                score += 2
        out[f] = score
    return out


@njit(cache=True, nogil=True)
def _select_formula_deduped_indices(
    cuts: np.ndarray,
    frag_formula: np.ndarray,
    n_unique: int,
    lability: np.ndarray,
    max_fragments: int,
) -> np.ndarray:
    """Select up to `max_fragments` fragment indices, retaining all `k <= 2` cuts and
    formula-deduplicating `k == 3` cuts by `(rank_within_formula, lability, orig_idx)`.

    Every unique 3-cut formula gets its most labile representative first (`rank == 0`),
    guaranteeing 100% unique 3-cut formula coverage whenever `n_k012 + n_unique_k3 <= max_fragments`,
    then remaining budget is filled round-robin across formulas by lability.
    """
    nf = len(cuts)
    if nf <= max_fragments:
        out = np.empty(nf, np.int64)
        for i in range(nf):
            out[i] = i
        return out

    # Count k <= 2 fragments; if even k <= 2 exceeds max_fragments, keep k <= 1 and dedupe k >= 2.
    keep_cut_le = 2
    n_base = 0
    for i in range(nf):
        if cuts[i] <= 2:
            n_base += 1
    if n_base >= max_fragments:
        keep_cut_le = 1
        n_base = 0
        for i in range(nf):
            if cuts[i] <= 1:
                n_base += 1

    base_idx = np.empty(n_base, np.int64)
    cand_idx = np.empty(nf - n_base, np.int64)
    bi, ci = 0, 0
    for i in range(nf):
        if cuts[i] <= keep_cut_le:
            base_idx[bi] = i
            bi += 1
        else:
            cand_idx[ci] = i
            ci += 1

    rem = max_fragments - n_base
    if rem <= 0:
        return base_idx[:max_fragments]

    # Sort candidates by (lability, orig_idx) using composite int64 key
    n_cand = len(cand_idx)
    lab_key = np.empty(n_cand, np.int64)
    for j in range(n_cand):
        orig = cand_idx[j]
        lab_key[j] = (np.int64(lability[orig]) << np.int64(32)) | np.int64(orig)
    lab_ord = np.argsort(lab_key, kind="mergesort")

    # Assign rank within each unique formula (0 = most labile representative for that formula)
    f_count = np.zeros(n_unique, np.int32)
    prio_key = np.empty(n_cand, np.int64)
    for pos in range(n_cand):
        orig = cand_idx[lab_ord[pos]]
        uf = int(frag_formula[orig])
        rk = int(f_count[uf])
        f_count[uf] = rk + 1
        # Pack (rank: 20 bits, lability: 12 bits, orig_idx: 31 bits) into non-negative int64
        lab_clamped = int(lability[orig])
        if lab_clamped > 4095:
            lab_clamped = 4095
        prio_key[pos] = (np.int64(rk) << np.int64(43)) | (np.int64(lab_clamped) << np.int64(31)) | np.int64(orig)

    take = rem if rem < n_cand else n_cand
    prio_ord = np.argsort(prio_key, kind="mergesort")
    out = np.empty(n_base + take, np.int64)
    for i in range(n_base):
        out[i] = base_idx[i]
    for i in range(take):
        out[n_base + i] = cand_idx[lab_ord[prio_ord[i]]]
    out.sort()
    return out


def fragment_3cut_deduped(
    graph: fragments.MolGraph,
    max_k: int = MAX_K,
    max_fragments: int = MAX_FRAGMENTS,
    raw_cap: int = RAW_3CUT_CAP,
) -> fragments.Fragments:
    """Enumerate up to `max_k` cuts with a high raw cap (`raw_cap`), then apply
    lability-prioritized formula deduplication when raw fragments exceed `max_fragments`.

    Preserves all `k <= 2` cuts and 100% of unique 3-cut formulas (for all realistic heavy NPs)
    within the `max_fragments` budget instead of dropping to `max_k - 1` (2 cuts).
    """
    cap = max(int(max_fragments), int(raw_cap))
    frags = fragments.fragment(graph, max_k, cap)
    return _select_3cut(graph, frags, max_fragments)


def _select_3cut(
    graph: fragments.MolGraph, frags: fragments.Fragments, max_fragments: int
) -> fragments.Fragments:
    """Same selection for freshly enumerated fragments and stored exact depth-three extensions."""
    if len(frags.lo) <= max_fragments and not frags.overflowed:
        return frags
    if len(frags.lo) <= max_fragments:
        return fragments.Fragments(
            frags.lo, frags.hi, frags.n_cuts, frags.cut_bonds, frags.formulas, frags.masses, overflowed=False
        )
    uniq, inverse = unique_formulas(frags.formulas)
    lability = _cut_lability_scores(
        frags.n_cuts,
        frags.cut_bonds,
        graph.bonds,
        graph.bond_types,
        graph.bond_in_ring,
        graph.elements,
        _C_INDEX,
    )
    keep = _select_formula_deduped_indices(
        frags.n_cuts,
        inverse.astype(np.int32).ravel(),
        len(uniq),
        lability,
        int(max_fragments),
    )
    return fragments.Fragments(
        frags.lo[keep],
        frags.hi[keep],
        frags.n_cuts[keep],
        frags.cut_bonds[keep],
        frags.formulas[keep],
        frags.masses[keep],
        overflowed=False,
    )


def process_smiles_3cut_deduped(
    smiles: str,
    max_k: int = MAX_K,
    max_fragments: int = MAX_FRAGMENTS,
    raw_cap: int = RAW_3CUT_CAP,
) -> MolRecord:
    """`process_smiles` with 3-cut formula-deduped heavy-NP retention instead of 2-cut fallback."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _empty_record()
    graph = mol_graph(mol)
    if graph is None:
        return _empty_record()
    frags = fragment_3cut_deduped(graph, max_k=max_k, max_fragments=max_fragments, raw_cap=raw_cap)
    bonds, bfeat = bond_features(mol)
    return _fragment_record(0, atom_features(mol), graph, bfeat, frags)


def record_from_graph_3cut_deduped(
    atom_feat: np.ndarray,
    bonds: np.ndarray,
    bond_feat: np.ndarray,
    hydrogens: np.ndarray,
    max_k: int = MAX_K,
    max_fragments: int = MAX_FRAGMENTS,
    raw_cap: int = RAW_3CUT_CAP,
) -> MolRecord:
    """`record_from_graph` with 3-cut formula-deduped heavy-NP retention instead of 2-cut fallback."""
    n = len(atom_feat)
    if not 0 < n <= fragments.MAX_ATOMS:
        return _empty_record()
    graph = _graph_of(atom_feat, bonds, bond_feat, hydrogens)
    frags = fragment_3cut_deduped(graph, max_k=max_k, max_fragments=max_fragments, raw_cap=raw_cap)
    return _fragment_record(0, atom_feat, graph, bond_feat, frags)


class Heavy3CutMolStore(MolStore):
    """`MolStore` view that transparently upgrades `status == 1` (2-cut-truncated) molecules
    to 3-cut formula-deduped records (`fragment_3cut_deduped`) while keeping `status == 0`
    rows zero-copy against the shared base store.

    Compatible with `kpack.gather_into` (`has_overlay = True` + `group_sizes` + `fill`),
    thread-safe, and bounded to `max_cache_bytes` LRU memory. Host training can opt into
    a sparse, shared disk cache of selected rows with `persistent=True`.
    """

    has_overlay = True

    def __init__(
        self,
        source: Path | CSRCache,
        *,
        max_fragments: int = MAX_FRAGMENTS,
        raw_cap: int = RAW_3CUT_CAP,
        max_cache_bytes: int = 512 << 20,
        persistent: bool = False,
    ):
        if persistent and not isinstance(source, CSRCache):
            raise ValueError("Persistent heavy rows require a generation-bound CSRCache")
        generation = source.generation() if persistent else None
        super().__init__(source)
        self.max_fragments = int(max_fragments)
        self.raw_cap = int(raw_cap)
        self.max_cache_bytes = int(max_cache_bytes)
        self._overlay = None
        if persistent:
            from casmi.heavy_overlay import HeavyOverlay

            self._overlay = HeavyOverlay(self, generation)
        # Warm numba dispatchers on init so worker threads never contend on compile lock
        self._warm_numba()

    def _process_state(self, shared: bool = False) -> None:
        super()._process_state(shared)
        self._up_lock = threading.Lock()
        self._upgraded: OrderedDict[int, MolRecord] = OrderedDict()
        self._upgraded_sizes: OrderedDict[int, tuple[int, int]] = OrderedDict()
        self._upgraded_bytes = 0

    def __getstate__(self) -> dict:
        if self._overlay is not None:
            # Spawned workers reopen the mappings. Serialising the base arrays would copy the entire store.
            self._overlay.check(self)
            return {
                "_persistent_source": (self.root, self._overlay.generation, self.computed),
                "max_fragments": self.max_fragments,
                "raw_cap": self.raw_cap,
                "max_cache_bytes": self.max_cache_bytes,
            }
        state = super().__getstate__()
        for name in ("_up_lock", "_upgraded", "_upgraded_sizes", "_upgraded_bytes"):
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict) -> None:
        if "_persistent_source" not in state:
            super().__setstate__(state)
            return
        root, generation, computed = state.pop("_persistent_source")
        source = CSRCache(root, None, STORED_GROUPS if computed else GROUPS)
        if source.generation() != generation:
            raise ValueError(f"{root}: molstore generation changed before worker start")
        self.__init__(source, persistent=True, **state)

    @staticmethod
    @functools.cache
    def _warm_numba() -> None:
        process_smiles_3cut_deduped("CC(=O)O")

    def _upgrade_row(self, i: int) -> MolRecord:
        i = int(i)
        self._own()
        if self._overlay is not None:
            self._overlay.check(self)
        with self._up_lock:
            rec = self._upgraded.get(i)
            if rec is not None:
                self._upgraded.move_to_end(i)
                return rec
        a = slice(int(self.atom_off[i]), int(self.atom_off[i + 1]))
        b = slice(int(self.bond_off[i]), int(self.bond_off[i + 1]))
        af = np.asarray(self.atom_feat[a], np.int8)
        bd = np.asarray(self.bonds[b], np.int16).reshape(-1, 2)
        bf = np.asarray(self.bond_feat[b], np.int8)
        hy = np.asarray(self.hydrogens[a], np.int8) if self.computed else af[:, 2]
        if self._overlay is None:
            rec = record_from_graph_3cut_deduped(
                af, bd, bf, hy, max_k=MAX_K, max_fragments=self.max_fragments, raw_cap=self.raw_cap
            )
        else:
            rec = self._overlay.get(self, i, af, bd, bf, hy)
        for x in vars(rec).values():
            if isinstance(x, np.ndarray):
                x.flags.writeable = False
        sz = _record_bytes(rec)
        nf_nu = (len(rec.frag_lo), len(rec.formulas))
        with self._up_lock:
            self._remember_sizes(i, nf_nu)
            if sz > self.max_cache_bytes:
                return rec
            if i not in self._upgraded:
                self._upgraded[i] = rec
                self._upgraded_bytes += sz
                while self._upgraded_bytes > self.max_cache_bytes and len(self._upgraded) > 1:
                    self._upgraded_bytes -= _record_bytes(self._upgraded.popitem(last=False)[1])
            else:
                self._upgraded.move_to_end(i)
                rec = self._upgraded[i]
        return rec

    def _remember_sizes(self, i: int, sizes: tuple[int, int]) -> None:
        # Under _up_lock. Persistent rows have cheap headers after a sizing pass evicts records.
        self._upgraded_sizes[i] = sizes
        if self._overlay is not None and len(self._upgraded_sizes) > 16384:
            self._upgraded_sizes.popitem(last=False)

    def precompute_rows(self, rows: np.ndarray, threads: int | None = None) -> int:
        """Warm the 3-cut cache for all `status == 1` entries in `rows`."""
        rows = np.unique(np.asarray(rows, np.int64))
        s1 = rows[(rows >= 0) & (rows < len(self)) & (self.status[np.clip(rows, 0, len(self) - 1)] == 1)]
        if not len(s1):
            return 0
        n_thr = max(1, min(grant() if threads is None else int(threads), len(s1)))
        if n_thr == 1:
            for r in s1.tolist():
                self._upgrade_row(r)
        else:
            # Do not keep upgraded records alive in the executor's completed futures.
            def warm(i: int) -> None:
                self._upgrade_row(i)

            with ThreadPoolExecutor(n_thr) as pool:
                for start in range(0, len(s1), 1024):
                    list(pool.map(warm, s1[start : start + 1024].tolist()))
        return int(len(s1))

    def group_sizes(self, group: str, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        sizes = super().group_sizes(group, rows)
        if group not in ("frag_off", "formula_off") or not len(rows):
            return sizes
        s1_pos = np.flatnonzero(self.status[rows] == 1)
        if not len(s1_pos):
            return sizes
        self._own()
        if self._overlay is not None:
            self._overlay.check(self)
        idx_col = 0 if group == "frag_off" else 1
        for k in s1_pos.tolist():
            r_i = int(rows[k])
            with self._up_lock:
                cached_sz = self._upgraded_sizes.get(r_i)
            if cached_sz is None and self._overlay is not None:
                cached_sz = self._overlay.sizes(r_i)
                if cached_sz is not None:
                    with self._up_lock:
                        self._remember_sizes(r_i, cached_sz)
            if cached_sz is not None:
                sizes[k] = cached_sz[idx_col]
            else:
                rec = self._upgrade_row(r_i)
                sizes[k] = len(rec.frag_lo) if idx_col == 0 else len(rec.formulas)
        return sizes

    def record(self, i: int) -> MolRecord:
        i = int(i)
        if int(self.status[i]) == 1:
            return self._upgrade_row(i)
        return super().record(i)

    def fragments(self, i: int):
        i = int(i)
        if int(self.status[i]) == 1:
            r = self._upgrade_row(i)
            return r.frag_lo, r.frag_hi, r.frag_cuts, r.frag_cut_bonds, r.frag_formula
        return super().fragments(i)

    def formula_table(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        i = int(i)
        if int(self.status[i]) == 1:
            r = self._upgrade_row(i)
            return r.formulas, r.formula_mass
        return super().formula_table(i)

    def fill(self, rows: np.ndarray, out: dict[str, np.ndarray], at: dict[str, np.ndarray], threads: int = 1) -> None:
        rows = np.asarray(rows, np.int64)
        if not len(rows):
            return
        fa = np.asarray(at["frag_off"], np.int64)
        ua = np.asarray(at["formula_off"], np.int64)
        is_s1 = self.status[rows] == 1
        if not is_s1.any():
            super().fill(rows, out, at, threads=threads)
            return
        s0_pos = np.flatnonzero(~is_s1)
        if len(s0_pos):
            super().fill(
                rows[s0_pos],
                out,
                {"frag_off": fa[s0_pos], "formula_off": ua[s0_pos]},
                threads=threads,
            )
        for k in np.flatnonzero(is_s1).tolist():
            rec = self._upgrade_row(int(rows[k]))
            f0, u0 = int(fa[k]), int(ua[k])
            nf, nu = len(rec.frag_lo), len(rec.formulas)
            out["frag_lo"][f0 : f0 + nf] = rec.frag_lo
            out["frag_hi"][f0 : f0 + nf] = rec.frag_hi
            out["frag_cuts"][f0 : f0 + nf] = rec.frag_cuts
            out["frag_cut_bonds"][f0 : f0 + nf] = rec.frag_cut_bonds
            out["frag_formula"][f0 : f0 + nf] = rec.frag_formula
            out["formulas"][u0 : u0 + nu] = rec.formulas
            out["formula_mass"][u0 : u0 + nu] = rec.formula_mass


_CANARY_LOCK = threading.RLock()  # one canary check at a time in a process: a reader waits for its verdict


def _canary_lock_after_fork() -> None:  # a child forked mid-check would otherwise wait on its parent's thread
    global _CANARY_LOCK
    _CANARY_LOCK = threading.RLock()


os.register_at_fork(after_in_child=_canary_lock_after_fork)
def main() -> None:
    import argparse

    import polars as pl

    ap = argparse.ArgumentParser(description="Build a molecule store from a parquet file with a 'smiles' column.")
    ap.add_argument("structures", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    smiles = pl.read_parquet(args.structures, columns=["smiles"])["smiles"].to_list()
    build_store(smiles, args.out, args.workers)
    status = np.load(args.out / "status.npy")
    print({s: int((status == s).sum()) for s in (0, 1, 2)})


if __name__ == "__main__":
    main()
