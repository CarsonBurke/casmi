"""Molecules as tensors for E2S: per heavy atom its element, formal charge and hydrogen count, and a symmetric
bond-type matrix over `BOND_TYPES`.

The graph of a structure is that of `graph_mol(smiles)`: the SMILES parsed by RDKit with stereochemistry
removed, read as drawn: no tautomer search (`READING`). A database row is the string the store holds, a generated
row the string its generator wrote, so a trained row and a served row of one string are one graph. Two
tautomers of one metric key (`casmi.chem.metric_key`, tautomer-canonical by design) are two graphs; the key
merges them downstream, where answers are ranked.

Atom order. Atom i is atom i of `Chem.MolFromSmiles(smiles)` for the SMILES string the structure is stored
under: RDKit's parse order of that string, hydrogens implicit. Removing stereochemistry keeps the atoms, their
indices, hydrogen counts and bond orders, so the graph is the parsed string's, in the atom order of
`casmi.molgraph` records and of `casmi.molstore.MolStore` (atom features, bond endpoints, fragment atom masks)
for the same string. Two SMILES strings of one structure are two rows with two orders. Everything downstream of
the tensors (the retired E2S flow model) is permutation-equivariant, so the order carries no information to the model.

Bond typing. `BOND_TYPES` = none, single, double, triple, aromatic, the codes of `casmi.molstore.bond_features`
(0 = no bond): RDKit's perceived aromaticity of the parsed molecule is kept as its own type, not kekulised, so a
bond's type does not depend on a Kekule form. A bond of any other RDKit type (dative, quadruple) is stored as
single, as `bond_features` does; such a structure does not round-trip and counts among the failures.

Node variables. `hs` is the atom's total hydrogen count and `charge` its formal charge, exact (int8). With
aromatic bond classes they make the tensors determine the molecule, and so its key: bonds and elements alone
recovered the key for .874 of structures, with charge .890, with both 1.000 (red-team check, n = 6,000, made
on the canonical tautomers E2S read before the drawn decision).

Storage. An append-only cache keyed by SMILES (`graph_cache`, `casmi.cache.CSRCache`): a structure is computed
once ever (about .3 ms, RDKit's parse) and shared by training, decoys and every scored candidate table. A
structure RDKit cannot parse, with an element outside `casmi.chem.ELEMENTS` or more than `MAX_ATOMS` heavy
atoms has no tensors (`status` says which; `atoms` is 0).

Artefacts that hold graphs or are derived from them (the serving pack, a slice index, wrong-structure and
rival-region builds, the membership store, E2S checkpoints) record the reading they were built on;
`check_reading` refuses one that records another, or none (built before the record, on canonical tautomers).

Round trip. `to_mol` rebuilds a molecule from tensors; `round_trip` says whether it has the structure's metric
key. The key canonicalises the tautomer itself, so a drawn graph's molecule has the key of its SMILES.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import polars as pl
from numba import njit
from rdkit import Chem

from casmi.cache import CACHE, CSRCache
from casmi.chem import ELEMENT_INDEX, ELEMENTS, metric_key
from casmi.molstore import bond_features

MAX_ATOMS = 96
BOND_TYPES = ("none", "single", "double", "triple", "aromatic")
N_BOND_TYPES = len(BOND_TYPES)
NONE, SINGLE, DOUBLE, TRIPLE, AROMATIC = range(N_BOND_TYPES)
_RDKIT_BOND = {SINGLE: Chem.BondType.SINGLE, DOUBLE: Chem.BondType.DOUBLE, TRIPLE: Chem.BondType.TRIPLE,
               AROMATIC: Chem.BondType.AROMATIC}
# Why a structure has tensors or not (`status` of a cache row; `round_trip` adds the last three). Codes are
# stored: "tautomer" (refused by the tautomer canonicaliser) is no longer produced and keeps its code.
STATUS = ("ok", "unparsable", "element", "too_large", "tautomer")
OK, UNPARSABLE, ELEMENT, TOO_LARGE = STATUS[:4]
NO_KEY, REBUILD, MISMATCH = "no_key", "rebuild", "mismatch"


@dataclass
class MolTensors:
    """One molecule: per heavy atom `element` (index into `casmi.chem.ELEMENTS`), formal `charge` and total
    hydrogens `hs` (all int8, (n,)), and `bonds` (n, n) uint8 codes of `BOND_TYPES`, symmetric, zero diagonal."""

    element: np.ndarray
    charge: np.ndarray
    hs: np.ndarray
    bonds: np.ndarray

    def __len__(self) -> int:
        return len(self.element)


READING = "drawn"  # how E2S reads a SMILES, as artefacts record it (`check_reading`)


def check_reading(recorded: str | None, artefact: str) -> None:
    """Raise unless an artefact's recorded reading (its "graph" field) is `READING`. None: the artefact predates
    the record, when E2S read the metric's canonical tautomers by default."""
    if recorded != READING:
        held = ("no record of its reading (made when E2S read canonical tautomers by default)" if recorded is None
                else f"built on {recorded!r} graphs")
        raise ValueError(f"{artefact}: {held}, but E2S reads structures as drawn; rebuild it")


def graph_mol(smiles: str) -> Chem.Mol | str:
    """The molecule whose graph E2S uses for a SMILES (the string as drawn, stereo removed, atoms in its parse
    order), or why there is none (a `STATUS`)."""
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
    """The tensors of a molecule, atoms in its own order."""
    n = mol.GetNumAtoms()
    pairs, feats = bond_features(mol)
    bonds = np.zeros((n, n), np.uint8)
    bonds[pairs[:, 0], pairs[:, 1]] = bonds[pairs[:, 1], pairs[:, 0]] = feats[:, 0]
    atoms = list(mol.GetAtoms())
    return MolTensors(np.array([ELEMENT_INDEX[a.GetSymbol()] for a in atoms], np.int8),
                      np.array([a.GetFormalCharge() for a in atoms], np.int8),
                      np.array([a.GetTotalNumHs() for a in atoms], np.int8), bonds)


def tensors(smiles: str) -> MolTensors | str:
    """The tensors of a SMILES (of its `graph_mol`), or why it has none (a `STATUS`)."""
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
    """The sanitised molecule of these tensors (raises what RDKit raises if they are not one). Hydrogen counts
    are explicit, so an aromatic ring kekulises one way only and a valence the bonds leave open stays open."""
    out = _unsanitised(t).GetMol()
    Chem.SanitizeMol(out)
    return out


def canonical(t: MolTensors) -> tuple[np.ndarray, int]:
    """(rank, digest): `rank[i]` is atom i's place in a canonical order of the molecule's atoms (RDKit's
    canonical ranking of the graph as the tensors give it: no sanitisation, so every stored graph has one), and
    `digest` 63 bits of the molecule written in that order. Neither depends on the order the atoms are stored
    in: two drawings of a structure differ by a relabelling the ranks undo (symmetric atoms may swap, which
    changes nothing), so what is derived from them (the retired E2S flow masks and their random streams) is a function
    of the structure."""
    mol = _unsanitised(t)
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    rank = np.array(Chem.CanonicalRankAtoms(mol, breakTies=True, includeChirality=False), np.int64)
    order = np.argsort(rank)
    written = b"".join(np.ascontiguousarray(a).tobytes()
                       for a in (t.element[order], t.hs[order], t.charge[order], t.bonds[order][:, order]))
    return rank, int.from_bytes(hashlib.blake2b(written, digest_size=8).digest(), "little") >> 1


def round_trip(smiles: str, t: MolTensors | None = None) -> str:
    """Whether the molecule rebuilt from a SMILES's tensors (`t`: as stored; None: computed here) has its metric
    key: `OK`, why it has no tensors (a `STATUS`), `NO_KEY` (the structure itself has no metric key), `REBUILD`
    (RDKit refuses the tensors) or `MISMATCH` (another key)."""
    if t is None:
        t = tensors(smiles)
        if isinstance(t, str):
            return t
    want = metric_key(smiles)
    if want is None:
        return NO_KEY
    try:
        got = metric_key(Chem.MolToSmiles(to_mol(t)))
    except Exception:  # whatever RDKit raises on tensors that are not a molecule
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
    """Graphs cached across runs: per structure its `status`, atoms (`atom`: element, hydrogens, charge) and
    bonds (`bond`: the two atoms, i < j, and the type). The name pins the record and the reading. Cache rows are
    the cache's own: an artefact that stores them (`casmi.e2s.slices.SliceIndex`) records
    the reading, and one built on the canonical-tautomer cache (`e2s_graphs_taut_max96`, no longer read) holds
    rows of another cache (`check_reading`)."""
    return CSRCache(CACHE / f"e2s_graphs_{READING}_max{MAX_ATOMS}", _graph_chunk,
                    {None: {"status": (np.uint8, ())}, "atom_off": {"atom": (np.int8, (3,))},
                     "bond_off": {"bond": (np.uint8, (3,))}})


@njit(cache=True)
def _fill(atom, atom_off, bond, bond_off, rows, n_max, element, hs, charge, bonds, atoms):
    """Writes cache rows `rows[i]` into row i of the dense arrays (zeroed); a structure of more than `n_max`
    atoms is left empty (atoms[i] = 0)."""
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
    """Tensors of a graph cache's structures (`graph_cache()`, or `cache`), by cache row."""

    def __init__(self, cache: CSRCache | None = None):
        self.cache = cache if cache is not None else graph_cache()
        # Plain views of the maps: `np.memmap` slicing costs microseconds a call (`casmi.molstore.MolStore`).
        self.cols = {name: np.asarray(a) for name, a in self.cache.columns().items()}

    def __len__(self) -> int:
        return len(self.cols["status"])

    def warm(self) -> None:
        """Read the maps through once, into the page cache: a loader reads rows at random, and a row of a
        map that is not resident costs a hundred times one that is (measured: 486 against 4 microseconds)."""
        for a in self.cols.values():
            flat = a.reshape(-1)
            for lo in range(0, len(flat), 1 << 26):
                flat[lo:lo + (1 << 26)].max(initial=0)

    def rows(self, smiles: pl.Series, workers: int = 20) -> np.ndarray:
        """Cache rows of SMILES, computing the graphs not cached yet (then the maps are reopened)."""
        # Committed every 128 chunks: a killed build of millions of graphs resumes from its last commit.
        rows = self.cache.rows(smiles, max(1, workers), chunk=1024, commit_rows=1 << 17)
        if len(rows) and rows.max() >= len(self):
            self.cols = {name: np.asarray(a) for name, a in self.cache.columns().items()}
        return rows

    def atoms(self, rows: np.ndarray) -> np.ndarray:
        """Heavy atoms of each row's structure; 0 for one without tensors."""
        off = self.cols["atom_off"]
        return off[np.asarray(rows) + 1] - off[rows]

    def status(self, rows: np.ndarray) -> np.ndarray:
        """Each row's `STATUS` index."""
        return self.cols["status"][rows]

    def dense(self, rows: np.ndarray, n_max: int = MAX_ATOMS, out: dict[str, np.ndarray] | None = None
              ) -> dict[str, np.ndarray]:
        """Rows as padded arrays: `element`, `hs`, `charge` (k, n_max) int8, `bonds` (k, n_max, n_max) uint8 and
        `atoms` (k,) uint8 (0: larger than n_max, or no tensors; its row stays zero). `out` (any of those arrays,
        zeroed) is filled in place instead."""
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
        """One row's tensors; None without."""
        d = self.dense(np.array([row]))
        n = int(d["atoms"][0])
        return MolTensors(d["element"][0, :n], d["charge"][0, :n], d["hs"][0, :n], d["bonds"][0, :n, :n]) if n else None


def round_trip_report(smiles: list[str], workers: int = 20) -> pl.DataFrame:
    """(smiles, status, outcome): each SMILES's cache status and the `round_trip` of its cached tensors."""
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
    """Caches the graphs of tables' `smiles` columns, or reports the round trip of a sample of them."""
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=main.__doc__)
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
