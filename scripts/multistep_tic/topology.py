"""Graph-bound cleavage witnesses for the frozen unmatched-intensity read."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.e2s.fragment_overflow import missing_depth_three, overflow_cache
from casmi.forward.resident_data import sealed_stamp
from casmi.fragments import fragment_formulas
from casmi.molstore import MolRecord, mol_cache, unique_formulas
from casmi.structure.graph import CHARGE, HS, clipped

C, H, O = (ELEMENT_INDEX[name] for name in ("C", "H", "O"))
ARMS = ("three_cut", "ring_cleavage", "rda_6ring", "glycosidic_cleavage", "ester_cleavage")
EMPTY = np.empty((0, len(ELEMENTS)), np.int16)


@dataclass(frozen=True)
class DepthThree:
    cuts: np.ndarray
    formula_ids: np.ndarray
    formulas: np.ndarray


class OverflowLookup:
    """Bind the registered complete three-cut suffix to exact packed drawings."""

    def __init__(self, smiles, cache=None):
        base = mol_cache(cache)
        self.store = overflow_cache(base)
        self.binding = self.store.root / "base_generation"
        generation = base.generation()
        if self.binding.read_text().strip() != generation:
            raise ValueError("the three-cut suffix points to a different base generation")
        suffix_files = [self.binding, *self.store.index_parts()]
        suffix_files.extend(self.store.root / f"{field}.bin" for field in (
            "base_row", "frag_off", "frag_cut_bonds", "frag_formula", "formula_off", "formulas",
        ))
        self.stamps = {path: sealed_stamp(path) for path in suffix_files}
        self.metadata = {"base": str(base.root.resolve()), "base_generation": generation,
                         "drawn_graph": str(base.graphs.root.resolve()), "drawn_generation": base.graphs.generation(),
                         "suffix_files": {str(p.resolve()): v for p, v in self.stamps.items()}}
        self.index = dict(self.store.found(pl.Series("smiles", smiles, dtype=pl.String)).iter_rows())
        self.columns = self.store.columns()
        if self.index:
            self.graphs = base.graphs.columns()
            self.graph_index = dict(base.graphs.found(pl.Series("smiles", list(self.index))).iter_rows())

    def row(self, smiles: str, record: MolRecord) -> DepthThree | None:
        if record.status != 1 or smiles not in self.index:
            return None
        graph_id = self.graph_index.get(smiles)
        if graph_id is None:
            raise ValueError("registered three-cut drawing lost its canonical graph row")
        graph = self.graphs
        a, b = (slice(*graph[name][graph_id:graph_id + 2]) for name in ("atom_off", "bond_off"))
        if (not np.array_equal(clipped(graph["atom"][a]), record.atom_feat)
                or not np.array_equal(graph["bond"][b], record.bonds)
                or not np.array_equal(graph["bond_feat"][b], record.bond_feat)):
            raise ValueError("registered three-cut suffix differs from the exact packed drawing")
        row = self.index[smiles]
        col = self.columns
        f, u = (slice(*col[name][row:row + 2]) for name in ("frag_off", "formula_off"))
        return DepthThree(col["frag_cut_bonds"][f], col["frag_formula"][f], col["formulas"][u])

    def verify(self) -> None:
        if any(sealed_stamp(path) != stamp for path, stamp in self.stamps.items()):
            raise ValueError("the registered three-cut suffix changed during the audit")


def native_two_cut(record: MolRecord) -> np.ndarray:
    """Distinct neutral formula rows with a connected native route of depth <=2."""
    if record.status == 1:
        return record.formulas
    route = record.frag_cuts <= 2
    return record.formulas[np.unique(record.frag_formula[route])]


def _depth_three(record: MolRecord, exact_atoms: np.ndarray | None) -> DepthThree:
    atoms = record.atom_feat if exact_atoms is None else exact_atoms
    if exact_atoms is not None and not np.array_equal(clipped(atoms), record.atom_feat):
        raise ValueError("exact atom counts do not belong to this packed drawing")
    # H clipping can only decrease H on any connected component. Exact zero-cut
    # composition of every component therefore proves exact H at every atom.
    if (atoms[:, HS] >= 4).any():
        part = record.frag_cuts == 0
        counts = fragment_formulas(record.frag_lo[part], record.frag_hi[part], atoms[:, 0].astype(np.int64),
                                   atoms[:, HS].astype(np.int64), len(ELEMENTS), H)
        if not np.array_equal(counts, record.formulas[record.frag_formula[part]]):
            raise ValueError("complete three-cut enumeration needs exact H beyond the packed range")
    ext = missing_depth_three(atoms, record.bonds)
    return DepthThree(ext["frag_cut_bonds"], ext["frag_formula"], ext["formulas"])


def _six_cycles(neighbors: list[list[tuple[int, int]]]):
    """Simple six cycles, anchored at their lowest atom index and orientation."""
    def walk(path: tuple[int, ...], edges: tuple[int, ...]):
        first, last = path[0], path[-1]
        for other, bond in neighbors[last]:
            if len(path) == 6:
                if other == first and path[1] < last:
                    yield path, (*edges, bond)
            elif other > first and other not in path:
                yield from walk((*path, other), (*edges, bond))

    for first, adj in enumerate(neighbors):
        if adj:
            yield from walk((first,), ())


def _motifs(record: MolRecord):
    atom, bond, feat = record.atom_feat, record.bonds, record.bond_feat
    ring = feat[:, 2] != 0
    atom_type, order = atom[:, 0], feat[:, 0]
    adj: list[list[tuple[int, int]]] = [[] for _ in atom]
    cyclic: list[list[tuple[int, int]]] = [[] for _ in atom]
    for i, (u, v) in enumerate(bond.tolist()):
        adj[u].append((v, i))
        adj[v].append((u, i))
        if ring[i]:
            cyclic[u].append((v, i))
            cyclic[v].append((u, i))
    carbonyl = {
        a for a in np.flatnonzero(atom_type == C).tolist()
        if any(atom_type[v] == O and order[e] == 2 and len(adj[v]) == 1 for v, e in adj[a])
    }
    ester = np.zeros(len(bond), bool)
    glycosidic = np.zeros(len(bond), bool)
    for oxygen in np.flatnonzero((atom_type == O) & (atom[:, HS] == 0) & (atom[:, CHARGE] == 2)).tolist():
        if len(adj[oxygen]) != 2:
            continue
        for carbon, edge in adj[oxygen]:
            if order[edge] != 1 or atom_type[carbon] != C:
                continue
            ester[edge] = carbon in carbonyl
            glycosidic[edge] = (not ring[edge] and atom[carbon, 4] == 0 and atom[carbon, 6] in (5, 6) and any(
                atom_type[v] == O and order[e] == 1 for v, e in cyclic[carbon]
            ))

    rda = set()
    for atoms, bonds in _six_cycles(cyclic):
        elements = tuple(int(atom_type[a]) for a in atoms)
        orders = tuple(int(order[e]) for e in bonds)
        if elements.count(C) == 6:
            # One double bond is the center of the returned diene, with the
            # scissile bonds two positions away in opposite directions.
            for pivot, bo in enumerate(orders):
                if bo == 2 and all(orders[(pivot + i) % 6] == 1 for i in (-2, -1, 1, 2)):
                    rda.add(tuple(sorted((bonds[(pivot - 2) % 6], bonds[(pivot + 2) % 6]))))
        elif elements.count(O) == 1 and elements.count(C) == 5:
            # Chromenone C ring. RDKit can encode the scissile C–O and C–C
            # bonds as aromatic, so the ring oxygen and C4 carbonyl identify
            # the 1,3 route by the ordered atom pattern.
            start = elements.index(O)
            for direction in (-1, 1):
                c4, c5, c6 = (atoms[(start + direction * i) % 6] for i in (3, 4, 5))
                if c4 in carbonyl and atom[c5, 4] and atom[c6, 4]:
                    first = start if direction == 1 else start - 1
                    third = start + 2 if direction == 1 else start - 3
                    rda.add(tuple(sorted((bonds[first % 6], bonds[third % 6]))))
    return ring, rda, glycosidic, ester


def _route_formulas(cuts, ids, formulas, ring, rda, glycosidic, ester) -> tuple[np.ndarray, ...]:
    if not len(ring) or not len(cuts):
        return (EMPTY,) * 4
    active = cuts >= 0
    cut = np.maximum(cuts, 0)
    from_ring = np.count_nonzero(ring[cut] & active, axis=1) >= 2
    from_rda = np.zeros(len(cuts), dtype=bool)
    if rda and from_ring.any():
        # Cut bonds are ascending in every native and exact suffix row.
        rd = np.flatnonzero(from_ring)
        local = cuts[rd]
        pair_codes = np.asarray([a * len(ring) + b for a, b in rda], dtype=np.int64)
        for left, right in ((0, 1), (0, 2), (1, 2)):
            a, b = local[:, left].astype(np.int64), local[:, right].astype(np.int64)
            from_rda[rd] |= (b >= 0) & np.isin(a * len(ring) + b, pair_codes)
    masks = (from_ring, from_rda, (glycosidic[cut] & active).any(axis=1), (ester[cut] & active).any(axis=1))
    return tuple(formulas[np.unique(ids[mask])] for mask in masks)


def topology(record: MolRecord, *, overflow: DepthThree | None = None,
             exact_atoms: np.ndarray | None = None, include_fallback: bool = True) -> dict[str, np.ndarray]:
    """Return novel depth-three rows and independently witnessed topology arms.

    The ring, RDA, glycosidic and ester lanes preserve drawn-H stoichiometry.
    They may overlap each other and native rows. A precise formula match is
    consistent with the topology arm without assigning the observed mechanism.
    """
    if record.status == 2:
        return dict.fromkeys(ARMS, EMPTY)
    if record.status not in (0, 1) or (record.status == 1 and (record.frag_cuts > 2).any()):
        raise ValueError("invalid status and native cut depth")
    if overflow is not None and record.status != 1:
        raise ValueError("registered three-cut suffix requires a two-cut fallback row")
    if include_fallback and record.status == 1 and overflow is None:
        overflow = _depth_three(record, exact_atoms)
    motifs = _motifs(record)
    native = _route_formulas(record.frag_cut_bonds, record.frag_formula, record.formulas, *motifs)
    if overflow is None:
        return dict(zip(ARMS, (EMPTY, *native), strict=True))
    suffix = _route_formulas(overflow.cuts, overflow.formula_ids, overflow.formulas, *motifs)
    union, index = unique_formulas(np.concatenate((record.formulas, overflow.formulas)))
    novel = np.ones(len(union), dtype=bool)
    novel[index[:len(record.formulas)]] = False
    related = [unique_formulas(np.concatenate((a, b)))[0] if len(a) and len(b) else a if len(a) else b
               for a, b in zip(native, suffix, strict=True)]
    return dict(zip(ARMS, (union[novel], *related), strict=True))
