"""Exact depth-three append for capped records under the shared molstore root.

The main store remains the frozen capped layout. This sparse extension adds
only three-cut records and their formula table for the capped base-row IDs.
"""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from casmi.cache import CSRCache, locked
from casmi.chem import ELEMENTS, ELEMENT_INDEX, ELEMENT_MASSES
from casmi.fragments import enumerate_fragments, fragment_formulas
from casmi.molstore import GROUPS, MolStore, unique_formulas

OVERFLOW_GROUPS = {None: {"base_row": (np.int64, ())},
                   "frag_off": GROUPS["frag_off"], "formula_off": GROUPS["formula_off"]}


def overflow_cache(base):
    return CSRCache(base.root / "overflow_k3_v1", None, OVERFLOW_GROUPS)


def bind_overflow(base, generation):
    """Bind the sparse base row IDs to the snapshot that produced the recovery inventory."""
    if generation is None or base.generation() != generation:
        raise ValueError("The shared molecule store changed generation during recovery")
    root = overflow_cache(base).root
    root.mkdir(parents=True, exist_ok=True)
    path = root / "base_generation"
    with locked(root / "binding_lock"):
        if path.exists():
            if path.read_text().strip() != generation:
                raise ValueError("The depth-three extension is bound to another base generation")
        else:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(generation + "\n")
            tmp.replace(path)


def missing_depth_three(atoms, bonds):
    """Enumerate the complete cut set once, retaining only the portion absent from depth two."""
    lo, hi, cuts, cut_bonds, capped = enumerate_fragments(
        len(atoms), bonds[:, 0].astype(np.int64), bonds[:, 1].astype(np.int64), 3, np.iinfo(np.int32).max)
    if capped:
        raise ValueError("Depth-three enumeration exceeded its theoretical integer capacity")
    start = np.searchsorted(cuts, 3)
    lo, hi, cuts, cut_bonds = lo[start:], hi[start:], cuts[start:], cut_bonds[start:]
    elements, hydrogens = atoms[:, 0].astype(np.int64), atoms[:, 2].astype(np.int64)
    formula = fragment_formulas(lo, hi, elements, hydrogens, len(ELEMENTS), ELEMENT_INDEX["H"])
    unique, index = unique_formulas(formula)
    return {"frag_lo": lo, "frag_hi": hi, "frag_cuts": cuts, "frag_cut_bonds": cut_bonds,
            "frag_formula": index.astype(np.int32), "formulas": unique, "formula_mass": unique.astype(np.float64) @ ELEMENT_MASSES}


_GRAPH = None


def compute(task):
    """A small bounded shared-store task; graph arrays stay memory-mapped in each worker."""
    global _GRAPH
    from casmi.structure.graph import graph_cache

    base, sid, log = task
    if _GRAPH is None or max(sid) >= len(_GRAPH["status"]):
        _GRAPH = graph_cache().columns()
    cols = _GRAPH
    data = []
    for r in sid:
        if cols["status"][r] != 0:
            raise ValueError("An upgrade row lost its registered physical graph")
        a = slice(cols["atom_off"][r], cols["atom_off"][r + 1])
        b = slice(cols["bond_off"][r], cols["bond_off"][r + 1])
        data.append(missing_depth_three(cols["atom"][a], cols["bond"][b]))
    values = {name: np.concatenate([row[name] for row in data]) for name in data[0]}
    values["base_row"] = np.asarray(base, dtype=np.int64)
    lengths = {"frag_off": np.array([len(row["frag_lo"]) for row in data]),
               "formula_off": np.array([len(row["formulas"]) for row in data])}
    with open(log, "ab", buffering=0) as output:
        output.write((json.dumps(usage.process()) + "\n").encode())
    return values, lengths


class ExactFragmentStore(MolStore):
    """Opt-in depth-three read retaining all frozen graph rows and their numbering."""

    def __init__(self, base):
        super().__init__(base)
        self.overflow = overflow_cache(base)
        self.extra = {}
        self.columns = None
        if len(self.overflow):
            path = self.overflow.root / "base_generation"
            if not path.exists() or path.read_text().strip() != base.generation():
                raise ValueError("The depth-three extension must match the capped base generation")
            self.columns = self.overflow.columns()
            rows = self.columns["base_row"]
            if len(np.unique(rows)) != len(rows) or (self.status[rows] != 1).any():
                raise ValueError("Overflow mapping disagrees with the capped base rows")
            self.extra = {int(r): i for i, r in enumerate(rows)}

    def _slice(self, row, names, offset):
        r = self.extra[row]
        off = self.columns[offset]
        return tuple(self.columns[name][off[r]:off[r + 1]] for name in names)

    def fragments(self, row):
        base = super().fragments(row)
        if row not in self.extra:
            return base
        names = tuple(GROUPS["frag_off"])
        extra = self._slice(row, names, "frag_off")
        count = self.formula_off[row + 1] - self.formula_off[row]
        extra = (*extra[:-1], extra[-1] + count)
        return tuple(np.concatenate([a, b]) for a, b in zip(base, extra, strict=True))

    def formula_table(self, row):
        base = super().formula_table(row)
        if row not in self.extra:
            return base
        extra = self._slice(row, tuple(GROUPS["formula_off"]), "formula_off")
        return tuple(np.concatenate([a, b]) for a, b in zip(base, extra, strict=True))
