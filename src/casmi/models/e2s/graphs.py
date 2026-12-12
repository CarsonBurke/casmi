from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import polars as pl
from numba import njit
from rdkit import Chem

from casmi.core.cache import CACHE, CSRCache
from casmi.core.chem import ELEMENT_INDEX, ELEMENTS, metric_key
from casmi.core.molstore import bond_features

MAX_ATOMS = 96
BOND_TYPES = ("none", "single", "double", "triple", "aromatic")
N_BOND_TYPES = len(BOND_TYPES)
NONE, SINGLE, DOUBLE, TRIPLE, AROMATIC = range(N_BOND_TYPES)
_RDKIT_BOND = {SINGLE: Chem.BondType.SINGLE, DOUBLE: Chem.BondType.DOUBLE, TRIPLE: Chem.BondType.TRIPLE,
               AROMATIC: Chem.BondType.AROMATIC}
STATUS = ("ok", "unparsable", "element", "too_large", "tautomer")
OK, UNPARSABLE, ELEMENT, TOO_LARGE = STATUS[:4]
NO_KEY, REBUILD, MISMATCH = "no_key", "rebuild", "mismatch"


@dataclass
class MolTensors:
    element: np.ndarray
    charge: np.ndarray
    hs: np.ndarray
    bonds: np.ndarray

    def __len__(self) -> int:
        return len(self.element)


READING = "drawn"


def check_reading(recorded: str | None, artefact: str) -> None:
    if recorded != READING:
        held = ("no record of its reading (made when E2S read canonical tautomers by default)" if recorded is None
                else f"built on {recorded!r} graphs")
        raise ValueError(f"{artefact}: {held}, but E2S reads structures as drawn; rebuild it")


def graph_mol(smiles: str) -> Chem.Mol | str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return UNPARSABLE
    if any(a.GetSymbol() not in ELEMENT_INDEX for a in mol.GetAtoms()):
        return ELEMENT
    if mol.GetNumAtoms() > MAX_ATOMS:
        return TOO_LARGE
    Chem.RemoveStereochemistry(mol)
    return mol


def mol_tensors(mol: Chem.Mol) -> MolTensors:
    n = mol.GetNumAtoms()
    pairs, feats = bond_features(mol)
    bonds = np.zeros((n, n), np.uint8)
    bonds[pairs[:, 0], pairs[:, 1]] = bonds[pairs[:, 1], pairs[:, 0]] = feats[:, 0]
    atoms = list(mol.GetAtoms())
    return MolTensors(np.array([ELEMENT_INDEX[a.GetSymbol()] for a in atoms], np.int8),
                      np.array([a.GetFormalCharge() for a in atoms], np.int8),
                      np.array([a.GetTotalNumHs() for a in atoms], np.int8), bonds)


def tensors(smiles: str) -> MolTensors | str:
    mol = graph_mol(smiles)
    return mol if isinstance(mol, str) else mol_tensors(mol)


def _unsanitised(t: MolTensors) -> Chem.RWMol:
    mol = Chem.RWMol()
    aromatic = (t.bonds == AROMATIC).any(1)
    for e, q, h, ar in zip(t.element.tolist(), t.charge.tolist(), t.hs.tolist(), aromatic.tolist(), strict=True):
        atom = Chem.Atom(ELEMENTS[e])
        atom.SetFormalCharge(q)
        atom.SetNumExplicitHs(h)
        atom.SetNoImplicit(True)
        atom.SetIsAromatic(ar)
        mol.AddAtom(atom)
    for i, j in zip(*np.nonzero(np.triu(t.bonds)), strict=True):
        code = int(t.bonds[i, j])
        mol.AddBond(int(i), int(j), _RDKIT_BOND[code])
        mol.GetBondBetweenAtoms(int(i), int(j)).SetIsAromatic(code == AROMATIC)
    return mol


def to_mol(t: MolTensors) -> Chem.Mol:
    out = _unsanitised(t).GetMol()
    Chem.SanitizeMol(out)
    return out


def canonical(t: MolTensors) -> tuple[np.ndarray, int]:
    mol = _unsanitised(t)
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    rank = np.array(Chem.CanonicalRankAtoms(mol, breakTies=True, includeChirality=False), np.int64)
    order = np.argsort(rank)
    written = b"".join(np.ascontiguousarray(a).tobytes()
                       for a in (t.element[order], t.hs[order], t.charge[order], t.bonds[order][:, order]))
    return rank, int.from_bytes(hashlib.blake2b(written, digest_size=8).digest(), "little") >> 1


def round_trip(smiles: str, t: MolTensors | None = None) -> str:
    if t is None:
        t = tensors(smiles)
        if isinstance(t, str):
            return t
    want = metric_key(smiles)
    if want is None:
        return NO_KEY
    try:
        got = metric_key(Chem.MolToSmiles(to_mol(t)))
    except Exception:
        return REBUILD
    return OK if got == want else MISMATCH


def _graph_chunk(smiles: list[str]) -> tuple[dict, dict]:
    status, atoms, bonds, n_atoms, n_bonds = [], [], [], [], []
    for s in smiles:
        t = tensors(s)
        if isinstance(t, str):
            status.append(STATUS.index(t))
            n_atoms.append(0)
            n_bonds.append(0)
            continue
        i, j = np.nonzero(np.triu(t.bonds))
        status.append(0)
        atoms.append(np.stack([t.element, t.hs, t.charge], 1))
        bonds.append(np.stack([i, j, t.bonds[i, j]], 1).astype(np.uint8))
        n_atoms.append(len(t))
        n_bonds.append(len(i))
    return ({"status": np.array(status, np.uint8),
             "atom": np.concatenate(atoms) if atoms else np.zeros((0, 3), np.int8),
             "bond": np.concatenate(bonds) if bonds else np.zeros((0, 3), np.uint8)},
            {"atom_off": np.array(n_atoms, np.int64), "bond_off": np.array(n_bonds, np.int64)})


def graph_cache() -> CSRCache:
    return CSRCache(CACHE / f"e2s_graphs_{READING}_max{MAX_ATOMS}", _graph_chunk,
                    {None: {"status": (np.uint8, ())}, "atom_off": {"atom": (np.int8, (3,))},
                     "bond_off": {"bond": (np.uint8, (3,))}})


@njit(cache=True)
def _fill(atom, atom_off, bond, bond_off, rows, n_max, element, hs, charge, bonds, atoms):
    for i in range(len(rows)):
        r = rows[i]
        lo, hi = atom_off[r], atom_off[r + 1]
        if hi - lo > n_max:
            continue
        atoms[i] = hi - lo
        for a in range(hi - lo):
            element[i, a] = atom[lo + a, 0]
            hs[i, a] = atom[lo + a, 1]
            charge[i, a] = atom[lo + a, 2]
        for b in range(bond_off[r], bond_off[r + 1]):
            u, v, t = bond[b, 0], bond[b, 1], bond[b, 2]
            bonds[i, u, v] = t
            bonds[i, v, u] = t


class Graphs:
    def __init__(self, cache: CSRCache | None = None):
        self.cache = cache if cache is not None else graph_cache()
        self.cols = {name: np.asarray(a) for name, a in self.cache.columns().items()}

    def __len__(self) -> int:
        return len(self.cols["status"])

    def warm(self) -> None:
        for a in self.cols.values():
            flat = a.reshape(-1)
            for lo in range(0, len(flat), 1 << 26):
                flat[lo:lo + (1 << 26)].max(initial=0)

    def rows(self, smiles: pl.Series, workers: int = 20) -> np.ndarray:
        rows = self.cache.rows(smiles, max(1, workers), chunk=1024, commit_rows=1 << 17)
        if len(rows) and rows.max() >= len(self):
            self.cols = {name: np.asarray(a) for name, a in self.cache.columns().items()}
        return rows

    def atoms(self, rows: np.ndarray) -> np.ndarray:
        off = self.cols["atom_off"]
        return off[np.asarray(rows) + 1] - off[rows]

    def status(self, rows: np.ndarray) -> np.ndarray:
        return self.cols["status"][rows]

    def dense(self, rows: np.ndarray, n_max: int = MAX_ATOMS, out: dict[str, np.ndarray] | None = None
              ) -> dict[str, np.ndarray]:
        k = len(rows)
        shapes = {"element": ((k, n_max), np.int8), "hs": ((k, n_max), np.int8), "charge": ((k, n_max), np.int8),
                  "bonds": ((k, n_max, n_max), np.uint8), "atoms": ((k,), np.uint8)}
        given = out or {}
        a = {name: given[name] if name in given else np.zeros(*shapes[name]) for name in shapes}
        c = self.cols
        _fill(c["atom"], c["atom_off"], c["bond"], c["bond_off"], np.asarray(rows, np.int64), n_max,
              a["element"], a["hs"], a["charge"], a["bonds"], a["atoms"])
        return a

    def tensors(self, row: int) -> MolTensors | None:
        d = self.dense(np.array([row]))
        n = int(d["atoms"][0])
        return MolTensors(d["element"][0, :n], d["charge"][0, :n], d["hs"][0, :n], d["bonds"][0, :n, :n]) if n else None


def round_trip_report(smiles: list[str], workers: int = 20) -> pl.DataFrame:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    graphs = Graphs()
    rows = graphs.rows(pl.Series("smiles", smiles, pl.String), workers)
    stored = [graphs.tensors(int(r)) for r in rows]
    status = [STATUS[s] for s in graphs.status(rows)]
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as pool:
        outcome = list(pool.map(_stored_round_trip, smiles, stored, status, chunksize=64))
    return pl.DataFrame({"smiles": smiles, "status": status, "outcome": outcome})


def _stored_round_trip(smiles: str, t: MolTensors | None, status: str) -> str:
    return status if t is None else round_trip(smiles, t)


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--round-trip", type=int, default=0, help="structures sampled per table for the round-trip report")
    ap.add_argument("--out", type=Path, help="round-trip report (json)")
    args = ap.parse_args()
    report = {}
    for table in args.tables:
        smiles = pl.read_parquet(table, columns=["smiles"])["smiles"].drop_nulls().unique(maintain_order=True)
        if not args.round_trip:
            rows = Graphs().rows(smiles, args.workers)
            status = np.bincount(Graphs().status(rows), minlength=len(STATUS))
            report[str(table)] = {"structures": len(rows)} | dict(zip(STATUS, status.tolist(), strict=True))
            continue
        sample = smiles.sample(min(args.round_trip, len(smiles)), seed=0).to_list()
        r = round_trip_report(sample, args.workers)
        counts = dict(r.group_by("outcome").len().sort("len", descending=True).iter_rows())
        with_graph = r.filter(pl.col("status") == OK)
        report[str(table)] = {
            "structures": r.height, "outcomes": counts, "with_tensors": with_graph.height,
            "failed_of_all": 1 - counts.get(OK, 0) / r.height,
            "failed_of_with_tensors": 1 - counts.get(OK, 0) / max(1, with_graph.height),
            "examples": {o: r.filter(pl.col("outcome") == o)["smiles"].head(5).to_list() for o in counts if o != OK}}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
