"""Exact stereo-free containment of cached drawn cores and their cleavage complements."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS, formula_vector, hill, parse_formula
from casmi.e2s.graphs import MolTensors, graph_cache as old_graph_cache, to_mol
from casmi.structure.graph import CHARGE, HS, graph_cache

MIN_HEAVY = 10
MAX_EMBEDDINGS = 32
H = ELEMENT_INDEX["H"]
HEAVY = np.array([i for i in range(len(ELEMENTS)) if i != H])
UNREPRESENTED = re.compile(r"\[\d|<-|->|\$")


@dataclass(frozen=True, slots=True)
class Containment:
    """A strict subgraph match and its best connectivity witness among distinct matched atom sets."""

    heavy_atoms: int
    lost_mass: float | None
    loss_formula: str | None
    boundary_bonds: int
    complement_components: int
    attachment_atoms: tuple[int, ...]
    embedding_cap: bool

    @property
    def one_cut(self) -> bool:
        return self.boundary_bonds == self.complement_components == 1

    def compatible(self, neutral_loss: float, tolerance_da: float) -> bool:
        """Test F(parent) − F(donor) against a carrier-corrected observed loss."""
        return (self.lost_mass is not None and neutral_loss > 0
                and abs(self.lost_mass - neutral_loss) <= tolerance_da)


@dataclass(frozen=True, slots=True, eq=False)
class CachedMol:
    mol: Chem.Mol
    counts: np.ndarray
    heavy: int
    charge: int
    neighbors: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int], ...]


@lru_cache(maxsize=65536)
def counts_of(formula: str) -> tuple[int, ...] | None:
    try:
        counts = formula_vector(parse_formula(formula))
    except (ValueError, KeyError):
        return None
    return tuple(int(counts[i]) for i in HEAVY)


def feasible(candidate_formula: str | None, donor_formula: str | None) -> bool:
    """Cheap necessary heavy-element subset screen using the published formula strings."""
    if not candidate_formula or not donor_formula:
        return True
    parent, donor = counts_of(candidate_formula), counts_of(donor_formula)
    if parent is None or donor is None:
        return True
    return (sum(donor) >= MIN_HEAVY and sum(parent) > sum(donor)
            and all(p >= d for p, d in zip(parent, donor, strict=True)))


def reconstruct(columns: dict[str, np.ndarray], row: int, primary: bool) -> CachedMol | None:
    """Rehydrate one molecule from shared exact-H/charge drawn arrays."""
    if columns["status"][row] != 0:
        return None
    lo, hi = columns["atom_off"][row:row + 2]
    start, stop = columns["bond_off"][row:row + 2]
    atoms = columns["atom"][lo:hi]
    raw = columns["bond"][start:stop]
    ij = raw[:, :2]
    codes = columns["bond_feat"][start:stop, 0] if primary else raw[:, 2]
    z, hs, charge = atoms[:, (0, HS, CHARGE)].T if primary else atoms.T
    n = hi - lo
    if not n:
        return None
    bonds = np.zeros((n, n), dtype=np.uint8)
    i, j = ij.T
    bonds[i, j] = bonds[j, i] = codes
    mol = to_mol(MolTensors(z, charge, hs, bonds))
    counts = np.bincount(z, minlength=len(ELEMENTS)).astype(np.int16)
    counts[H] += int(hs.sum())
    return CachedMol(mol, counts, int(counts[HEAVY].sum()), int(charge.sum()),
                     tuple(tuple(int(k) for k in np.flatnonzero(adj)) for adj in bonds),
                     tuple((int(a), int(b)) for a, b in ij))


def localization(parent: CachedMol, match: tuple[int, ...]) -> tuple[int, int, tuple[int, ...]]:
    hits = set(match)
    complement = set(range(len(parent.neighbors))) - hits
    boundaries = [u if u in hits else v for u, v in parent.edges if (u in hits) != (v in hits)]
    components = 0
    while complement:
        components += 1
        stack = [complement.pop()]
        while stack:
            for atom in parent.neighbors[stack.pop()]:
                if atom in complement:
                    complement.remove(atom)
                    stack.append(atom)
    return len(boundaries), components, tuple(sorted(set(boundaries)))


class GraphBook:
    """Batch lookup and lazy RDKit rehydration on exact drawn keys. The shared caches are read-only."""

    def __init__(self, smiles: Iterable[str | None]):
        names = pl.Series(sorted(set(s for s in smiles if s)), dtype=pl.String)
        self.rows: dict[str, tuple[int, int]] = {}
        self.columns: list[dict[str, np.ndarray]] = []
        self.flags: Counter[str] = Counter()
        self.cache_bindings: list[dict] = []
        for coordinate, source in enumerate((graph_cache(), old_graph_cache())):
            if names.is_empty():
                break
            found = source.found(names)
            columns = {k: np.asarray(a) for k, a in source.columns().items()}
            self.columns.append(columns)
            usable = found.filter(pl.Series(columns["status"][found["row"].to_numpy()] == 0))
            self.rows.update({s: (coordinate, row) for s, row in usable.iter_rows()})
            self.cache_bindings.append({"root": str(source.root), "generation": source.generation(),
                                        "found": len(found), "usable": len(usable)})
            names = names.filter(~names.is_in(pl.Series(list(self.rows), dtype=pl.String).implode()))
        self.flags["unavailable_rows"] = len(names)
        self._get = lru_cache(maxsize=8192)(self._load)
        self._cached_pair = lru_cache(maxsize=65536)(self._compare)

    def _load(self, smiles: str) -> CachedMol | None:
        row = self.rows.get(smiles)
        if row is None:
            return None
        if UNREPRESENTED.search(smiles):
            # The cache does not carry isotope labels, dative or quadruple bonds.
            self.flags["unsupported_annotations"] += 1
            return None
        coordinate, index = row
        try:
            return reconstruct(self.columns[coordinate], index, primary=coordinate == 0)
        except (ValueError, RuntimeError):
            self.flags["reconstruction_failures"] += 1
            return None

    def pair(self, candidate: str | None, donor: str | None, candidate_formula: str | None = None,
             donor_formula: str | None = None) -> Containment | None:
        if not candidate or not donor or not feasible(candidate_formula, donor_formula):
            return None
        return self._cached_pair(candidate, donor)

    def _compare(self, candidate: str, reference: str) -> Containment | None:
        donor = self._get(reference)
        if donor is None or donor.heavy < MIN_HEAVY or len(Chem.GetMolFrags(donor.mol)) != 1:
            return None
        parent = self._get(candidate)
        if (parent is None or parent.heavy <= donor.heavy
                or (parent.counts[HEAVY] < donor.counts[HEAVY]).any()):
            return None
        matches = parent.mol.GetSubstructMatches(donor.mol, useChirality=False, maxMatches=MAX_EMBEDDINGS)
        if not matches:
            return None
        boundary, components, sites = min(localization(parent, match) for match in matches)
        residual = parent.counts - donor.counts
        loss_formula = None
        lost_mass = None
        if parent.charge == donor.charge and np.all(residual >= 0):
            loss_formula = hill(dict(zip(ELEMENTS, residual.tolist(), strict=True)))
            lost_mass = float(residual @ ELEMENT_MASSES)
        return Containment(donor.heavy, lost_mass, loss_formula, boundary, components, sites,
                           len(matches) == MAX_EMBEDDINGS)
