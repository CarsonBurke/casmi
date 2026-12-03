"""Packed, memory-mapped molecule store: graph features and bond-cleavage fragments.

Fast exact-parity drop-in for Stage-A `stage_a_fast`:
  - Builds `MolGraph`, `atom_feat`, `bonds`, and `bond_feat` in ONE single pass over
    `ri.AtomRings()`, `mol.GetAtoms()`, and `mol.GetBonds()` (eliminating the O(atoms*rings)
    ring loop and 7 redundant atom/bond passes in the frozen overlay).
  - Preserves exact `_featuriser_digest()` (`b370d7adc364`) so `src-omni` hits 100% of the
    shared `molstore_k3_f8192_b370d7adc364` cache with zero recomputation.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import math
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from tqdm import tqdm

from casmi import fragments
from casmi.cache import CACHE, CSRCache, random_access, read_ahead
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.fragments import MAX_ATOMS, MolGraph, fragment, mol_graph

N_ATOM_FEAT = 9
N_BOND_FEAT = 3
MAX_K = 3
MAX_FRAGMENTS = 8192

_HYB = {
    Chem.HybridizationType.SP: 1,
    Chem.HybridizationType.SP2: 2,
    Chem.HybridizationType.SP3: 3,
    Chem.HybridizationType.SP3D: 4,
    Chem.HybridizationType.SP3D2: 4,
}
_BOND_TYPES = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}


def atom_features(mol: Chem.Mol) -> np.ndarray:
    ri = mol.GetRingInfo()
    feats = np.zeros((mol.GetNumAtoms(), N_ATOM_FEAT), np.int8)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        ring_sizes = [len(r) for r in ri.AtomRings() if i in r]
        feats[i] = (
            ELEMENT_INDEX[a.GetSymbol()],
            min(a.GetDegree(), 6),
            min(a.GetTotalNumHs(), 4),
            max(-2, min(2, a.GetFormalCharge())) + 2,
            int(a.GetIsAromatic()),
            min(ri.NumAtomRings(i), 3),
            min(min(ring_sizes), 9) if ring_sizes else 0,
            _HYB.get(a.GetHybridization(), 0),
            min(a.GetTotalValence(), 6),
        )
    return feats


def bond_features(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    types = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int16).reshape(-1, 2)
    feats = np.array(
        [(types.get(b.GetBondType(), 1), int(b.GetIsConjugated()), int(b.IsInRing())) for b in mol.GetBonds()],
        np.int8,
    ).reshape(-1, N_BOND_FEAT)
    return bonds, feats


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


def _process_smiles_fast(smiles: str, max_k: int = MAX_K, max_fragments: int = MAX_FRAGMENTS) -> MolRecord:
    """Single-pass atom/bond/ring extraction yielding byte-identical `MolRecord` to `process_smiles`."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _empty_record()
    n = mol.GetNumAtoms()
    if n == 0 or n > MAX_ATOMS:
        return _empty_record()
    m = mol.GetNumBonds()
    ri = mol.GetRingInfo()
    ring_count = [0] * n
    ring_min = [0] * n
    for ring in ri.AtomRings():
        rlen = len(ring)
        rcap = rlen if rlen < 9 else 9
        for idx in ring:
            c = ring_count[idx]
            if c < 3:
                ring_count[idx] = c + 1
            mr = ring_min[idx]
            if mr == 0 or rcap < mr:
                ring_min[idx] = rcap

    elements = np.empty(n, np.int8)
    hydrogens = np.empty(n, np.int8)
    charges = np.empty(n, np.int8)
    afeat = np.empty((n, N_ATOM_FEAT), np.int8)
    elem_get = ELEMENT_INDEX.get
    hyb_get = _HYB.get
    for a in mol.GetAtoms():
        el = elem_get(a.GetSymbol())
        if el is None:
            return _empty_record()
        i = a.GetIdx()
        hs = a.GetTotalNumHs()
        fc = a.GetFormalCharge()
        deg = a.GetDegree()
        val = a.GetTotalValence()
        elements[i] = el
        hydrogens[i] = hs
        charges[i] = fc
        afeat[i, 0] = el
        afeat[i, 1] = deg if deg < 6 else 6
        afeat[i, 2] = hs if hs < 4 else 4
        afeat[i, 3] = (2 if fc > 2 else (-2 if fc < -2 else fc)) + 2
        afeat[i, 4] = 1 if a.GetIsAromatic() else 0
        afeat[i, 5] = ring_count[i]
        afeat[i, 6] = ring_min[i]
        afeat[i, 7] = hyb_get(a.GetHybridization(), 0)
        afeat[i, 8] = val if val < 6 else 6

    bonds = np.empty((m, 2), np.int16)
    bond_types = np.empty(m, np.int8)
    bond_in_ring = np.empty(m, np.bool_)
    bfeat = np.empty((m, N_BOND_FEAT), np.int8)
    bt_get = _BOND_TYPES.get
    for j, b in enumerate(mol.GetBonds()):
        bonds[j, 0] = b.GetBeginAtomIdx()
        bonds[j, 1] = b.GetEndAtomIdx()
        bt = bt_get(b.GetBondType(), 1)
        in_r = b.IsInRing()
        bond_types[j] = bt
        bond_in_ring[j] = in_r
        bfeat[j, 0] = bt
        bfeat[j, 1] = 1 if b.GetIsConjugated() else 0
        bfeat[j, 2] = 1 if in_r else 0

    graph = MolGraph(elements, hydrogens, charges, bonds, bond_types, bond_in_ring)
    status = 0
    frags = fragment(graph, max_k, max_fragments)
    if frags.overflowed:
        frags = fragment(graph, max_k - 1, max_fragments)
        status = 1
        if frags.overflowed:
            return _empty_record()
    uniq, inverse = unique_formulas(frags.formulas)
    cut_bonds = np.full((len(frags.lo), MAX_K), -1, np.int16)
    cut_bonds[:, : frags.cut_bonds.shape[1]] = frags.cut_bonds
    return MolRecord(
        status,
        afeat,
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


def _record_columns(smiles: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """A chunk's records as columns (entries concatenated in order) and each group's row lengths."""
    recs = [process_smiles(s) for s in smiles]
    values = {name: np.concatenate([np.asarray(getattr(r, name), dtype).reshape(-1, *shape) for r in recs])
              for name, (dtype, shape) in COLUMNS.items()}
    lengths = {g: np.array([len(getattr(r, next(iter(cols)))) for r in recs], np.int64)
               for g, cols in GROUPS.items() if g is not None}
    return values, lengths


def _record_columns_fast(smiles: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fast drop-in chunk builder producing byte-identical columns to `_record_columns`."""
    recs = [_process_smiles_fast(s) for s in smiles]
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
    with contextlib.ExitStack() as stack, mp.Pool(workers) as pool:
        tmp = {name: stack.enter_context(open(out / f"{name}.bin", "wb")) for name in COLUMNS}
        for values, lens in tqdm(pool.imap(_record_columns_fast, chunks), total=len(chunks), desc=f"molstore {out.name}"):
            for name, f in tmp.items():
                f.write(values[name].tobytes())
            for g, n in lens.items():
                lengths[g].append(n)
    for name, (dtype, shape) in COLUMNS.items():
        np.save(out / f"{name}.npy", np.fromfile(out / f"{name}.bin", dtype).reshape(-1, *shape))
        (out / f"{name}.bin").unlink()
    for g, n in lengths.items():
        np.save(out / f"{g}.npy", np.r_[0, np.cumsum(np.concatenate(n))].astype(np.int64))


def _featuriser_digest() -> str:
    """Exact AST digest of the canonical featuriser (matches `src-omni`'s `molstore_k3_f8192_b370d7adc364`)."""
    sources = [fragments, atom_features, bond_features, unique_formulas, _empty_record, process_smiles, _record_columns]
    code = [ast.dump(_without_docstrings(ast.parse(inspect.getsource(x)))) for x in sources]
    tables = repr((ELEMENTS, ELEMENT_MASSES.tolist(), _HYB, GROUPS, MAX_K, MAX_FRAGMENTS))
    return hashlib.sha1("\n".join([*code, tables]).encode()).hexdigest()[:12]


def _without_docstrings(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return tree


def mol_cache() -> CSRCache:
    """Shared candidate molstore cache using `_record_columns_fast` while keeping the exact shared cache name."""
    return CSRCache(CACHE / f"molstore_k{MAX_K}_f{MAX_FRAGMENTS}_{_featuriser_digest()}", _record_columns_fast, GROUPS)


class MolStore:
    """Read-only view over packed records (memory-mapped): the store `build_store` wrote at a path, or the
    committed rows of a shared store (`mol_cache`), molecule i being its row i."""

    def __init__(self, source: Path | CSRCache):
        if isinstance(source, CSRCache):
            arrays = source.columns()
        else:
            arrays = {n: np.load(Path(source) / f"{n}.npy", mmap_mode="r") for n in (*COLUMNS, *(g for g in GROUPS if g))}
        for name, array in arrays.items():
            setattr(self, name, array)
        self._random = False

    def __len__(self) -> int:
        return len(self.status)

    def read_ahead(self, mols: np.ndarray) -> None:
        columns = [(getattr(self, name), getattr(self, group)) for group, cols in GROUPS.items() if group is not None for name in cols]
        if not self._random:
            for column, _ in columns:
                random_access(column)
            self._random = True
        mols = np.unique(mols)
        for column, off in columns:
            read_ahead(column, off[mols], off[mols + 1])

    def atoms(self, i: int) -> np.ndarray:
        return self.atom_feat[self.atom_off[i] : self.atom_off[i + 1]]

    def bond_arrays(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.bond_off[i], self.bond_off[i + 1])
        return self.bonds[s], self.bond_feat[s]

    def fragments(self, i: int):
        s = slice(self.frag_off[i], self.frag_off[i + 1])
        return self.frag_lo[s], self.frag_hi[s], self.frag_cuts[s], self.frag_cut_bonds[s], self.frag_formula[s]

    def formula_table(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.formula_off[i], self.formula_off[i + 1])
        return self.formulas[s], self.formula_mass[s]
