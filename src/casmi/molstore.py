"""Packed, memory-mapped molecule store: graph features and bond-cleavage fragments.

Layout (directory with .npy files, offsets index rows per molecule):
  atom_feat      (A, N_ATOM_FEAT) int8      atom_off   (M+1,)
  bonds          (B, 2) int16, bond_feat (B, N_BOND_FEAT) int8   bond_off (M+1,)
  frag_lo/hi     (F,) uint64 atom bitmasks; frag_cuts (F,) int8; frag_cut_bonds (F, K) int16;
  frag_formula   (F,) int32 index into the molecule's unique formulas      frag_off (M+1,)
  formulas       (U, n_elements) int16; formula_mass (U,) float64          formula_off (M+1,)
  status         (M,) int8: 0 ok, 1 fragments truncated to K-1 cuts, 2 unusable molecule
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from tqdm import tqdm

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.fragments import fragment, mol_graph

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
    uniq, inverse = np.unique(frags.formulas, axis=0, return_inverse=True)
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


_FIELDS = (
    ("atom_feat", "atom_off"),
    ("bonds", "bond_off"),
    ("bond_feat", None),
    ("frag_lo", "frag_off"),
    ("frag_hi", None),
    ("frag_cuts", None),
    ("frag_cut_bonds", None),
    ("frag_formula", None),
    ("formulas", "formula_off"),
    ("formula_mass", None),
)


def build_store(smiles: list[str], out: Path, workers: int = 20, chunk: int = 4096) -> None:
    """Process SMILES in parallel and stream the packed arrays to disk."""
    out.mkdir(parents=True, exist_ok=True)
    counts = {name: [] for name, _ in _FIELDS}
    status = []
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, np.dtype] = {}
    with contextlib.ExitStack() as stack, mp.Pool(workers) as pool:
        tmp = {name: stack.enter_context(open(out / f"{name}.bin", "wb")) for name, _ in _FIELDS}
        for rec in tqdm(pool.imap(process_smiles, smiles, chunksize=64), total=len(smiles), desc=f"molstore {out.name}"):
            status.append(rec.status)
            for name, _ in _FIELDS:
                arr = np.ascontiguousarray(getattr(rec, name))
                tmp[name].write(arr.tobytes())
                counts[name].append(len(arr))
                shapes[name] = arr.shape[1:]
                dtypes[name] = arr.dtype
    for name, off_name in _FIELDS:
        total = int(sum(counts[name]))
        data = np.fromfile(out / f"{name}.bin", dtype=dtypes[name]).reshape((total, *shapes[name]))
        np.save(out / f"{name}.npy", data)
        (out / f"{name}.bin").unlink()
        if off_name is not None:
            np.save(out / f"{off_name}.npy", np.concatenate([[0], np.cumsum(counts[name])]).astype(np.int64))
    np.save(out / "status.npy", np.array(status, np.int8))


class MolStore:
    """Read-only view over a packed store (memory-mapped)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        load = lambda n: np.load(self.path / f"{n}.npy", mmap_mode="r")  # noqa: E731
        for name, off in _FIELDS:
            setattr(self, name, load(name))
            if off is not None:
                setattr(self, off, np.asarray(load(off)))
        self.status = np.asarray(load("status"))

    def __len__(self) -> int:
        return len(self.status)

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
