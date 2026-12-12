"""Read-only chemistry for a pair of archived drawings and one measured bag.

Keep canonical identity in the external judge. These graph signatures describe
the drawings, without stereo, and never override the competition metric key.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import random_access
from casmi.chem import ELEMENTS, adduct_carrier, formula_mass, morgan_cache, pack_morgan, parse_adduct
from casmi.eval.replay import require
from casmi.molstore import mol_cache
from casmi.structure.graph import graph_cache
from scripts.discovery.frontier_ions import _rooted, stored_graph
from scripts.discovery.np_structures_chem import composition
from scripts.v33.ion_teacher_features import EVIDENCE, _match, _paths

ISOMERS = Path("data/e2s/isomers")
Graph = tuple[np.ndarray, np.ndarray, np.ndarray]


def _found(store, names):
    # Never extend a store for this audit. The key index is mapped sparsely.
    frame = store.found(pl.Series("smiles", sorted(names), dtype=pl.String))
    require(frame["smiles"].n_unique() == frame.height, "duplicate drawing in shared store")
    return dict(frame.select("smiles", "row").iter_rows())


def _columns(store):
    columns = store.columns()
    for array in columns.values():
        random_access(array)
    return {key: np.asarray(array) for key, array in columns.items()}


def load_drawings(names):
    """Sparse graph and Morgan lookup. Database graph rows coincide with the pinned isomer rows."""
    store = graph_cache()
    manifest = json.loads((store.root / "database.json").read_bytes())
    meta = json.loads((ISOMERS / "meta.json").read_bytes())
    require(manifest["store_build"] == meta["build"] and manifest["rows"] == meta["rows"], "isomer order")
    fp = np.load(ISOMERS / "fp.npy", mmap_mode="r")
    require(fp.shape[0] == meta["rows"] and fp[0].nbytes == 256, "Morgan layout")
    random_access(fp)
    rows = _found(store, names)
    col = _columns(store)
    graphs, bits = {}, {}
    for name, r in rows.items():
        if col["status"][r] == 0:
            a = slice(*col["atom_off"][r : r + 2])
            b = slice(*col["bond_off"][r : r + 2])
            graphs[name] = col["atom"][a], col["bond"][b], col["bond_feat"][b]
        if r < len(fp):
            bits[name] = int.from_bytes(fp[r].tobytes(), "little")
    other = morgan_cache()
    idx, _, off = other.arrays()
    random_access(idx)
    random_access(off)
    sparse = _found(other, names)
    packed = pack_morgan(idx, off, np.asarray(list(sparse.values()), dtype=np.int64))
    merge_morgan(bits, sparse, packed)
    return graphs, {name: b for name, b in bits.items() if b}


def merge_morgan(bits, names, packed):
    """Both readers must agree on packbits' MSB-first order within each byte."""
    for name, row in zip(names, packed, strict=True):
        b = int.from_bytes(row.tobytes(), "little")
        require(bits.setdefault(name, b) == b, "Morgan stores disagree")


def neighbourhoods(graph: Graph):
    """Three successive multisets retaining multiplicity. No fingerprint folding."""
    atoms, ends, features = graph
    neighbours = [[] for _ in atoms]
    for (u, v), (kind, _, _) in zip(ends.tolist(), features.tolist(), strict=True):
        neighbours[u].append((kind, v))
        neighbours[v].append((kind, u))
    labels = [tuple(a[:5]) for a in atoms.tolist()]
    result = [Counter(labels)]
    for _ in range(2):
        labels = [
            (label, tuple(sorted((kind, labels[v]) for kind, v in ns)))
            for label, ns in zip(labels, neighbours, strict=True)
        ]
        result.append(Counter(labels))
    return result


def _moves(graph: Graph):
    """Index the exact marked-component certificates by the original oriented edge."""
    _, edges, features = graph
    eligible = (features[:, 0] == 1) & (features[:, 2] == 0)
    roots = [(u, v) for a, b in edges[eligible].tolist() for u, v in ((a, b), (b, a))]
    return {k.tobytes(): edge for k, edge in zip(_rooted(*graph), roots, strict=True)}


def _fragment(graph: Graph, cut):
    """Formula of the marked component as attached, without an added capping H."""
    atoms, edges, _ = graph
    root, stop = cut
    group = {root}
    stack = [root]
    neighbours = [[] for _ in atoms]
    for u, v in edges.tolist():
        neighbours[u].append(v)
        neighbours[v].append(u)
    while stack:
        for v in neighbours[stack.pop()]:
            if v != stop and v not in group:
                group.add(v)
                stack.append(v)
    return len(group), composition(atoms[list(group)]), ELEMENTS[atoms[stop, 0]], bool(atoms[stop, 4])


def relocation(x: Graph, y: Graph):
    """Pick the smallest moved group among exact one-end witnesses, independent of atom order."""
    a, b = _moves(x), _moves(y)
    options = []
    for code in a.keys() & b.keys():
        size, formula, start, aromatic = _fragment(x, a[code])
        size2, formula2, end, aromatic2 = _fragment(y, b[code])
        require((size, formula) == (size2, formula2), "inconsistent marked fragment")
        options.append((size, formula, start, end, aromatic and aromatic2))
    if not options:
        return {}
    size, formula, start, end, aryl = min(options)
    return dict(moved_size=size, moved_group=formula, moved_sites=f"{start}-{end}", both_aromatic=aryl)


def describe(x: Graph, y: Graph, equal_graph: bool, same_skeleton: bool):
    labels = {
        f"local{i}": a == b for i, (a, b) in enumerate(zip(neighbourhoods(x), neighbourhoods(y), strict=True))
    }
    labels["same_charge"] = int(x[0][:, 3].sum()) == int(y[0][:, 3].sum())
    if equal_graph:
        kind = "same_drawn_graph"
    elif same_skeleton:
        kind = "same_skeleton"
    elif move := relocation(x, y):
        kind = "one_end"
        labels.update(move)
    elif len(x[1]) - len(x[0]) != len(y[1]) - len(y[0]):
        kind = "cycle_count"
    else:
        kind = "other_connectivity"
    return dict(change=kind, **labels)


@dataclass
class Fragments:
    formulas: np.ndarray
    mass: np.ndarray
    paths: np.ndarray
    max_cuts: int


def load_fragments(names):
    store = mol_cache()
    require(not store.computed, "requires stored fragments")
    rows = _found(store, names)
    col = _columns(store)
    out = {}
    for name, r in rows.items():
        if col["status"][r] not in (0, 1):
            continue
        sl = slice(*col["formula_off"][r : r + 2])
        f = slice(*col["frag_off"][r : r + 2])
        formulas = col["formulas"][sl]
        paths = _paths(
            len(formulas),
            *stored_graph(col, r),
            col["frag_cuts"][f],
            col["frag_cut_bonds"][f],
            col["frag_formula"][f],
        )
        # Formula numbers are local to each candidate. Sort by mass with
        # composition as tiebreak so both support and counts can be compared.
        mass = col["formula_mass"][sl]
        order = np.lexsort((formulas.view(f"V{formulas.strides[0]}").ravel(), mass))
        out[name] = Fragments(formulas[order], mass[order], paths[order], 3 - int(col["status"][r]))
    return out


def collisions(a: Fragments, b: Fragments):
    """Separate formula presence, path multiplicity and the complete teacher path vector."""
    result = {}
    limit = min(a.max_cuts, b.max_cuts)
    for k in range(1, limit + 1):

        def summary(f, k=k):
            count = f.paths[:, 1 : k + 2].sum(axis=1)
            keep = count > 0
            return f.formulas[keep].tobytes(), count[keep].tobytes()

        x, y = summary(a), summary(b)
        result[f"set{k}"] = x[0] == y[0]
        result[f"counts{k}"] = x == y
    if limit == 3:
        result["paths3"] = result["set3"] and np.array_equal(a.paths, b.paths)
    return result


def _support(f: Fragments, mz, adduct):
    carrier = adduct_carrier(adduct.name)[1]
    mass = formula_mass(carrier) if carrier is not None else np.nan
    h = carrier.get("H", 0) if carrier else 0
    result = np.zeros((len(mz), len(EVIDENCE)), np.float32)
    _match(mz, adduct.charge, mass, h, f.mass, f.formulas, np.arange(len(f.mass)), f.paths, result)
    return result


def observed(a: Fragments, b: Fragments, scans):
    """Pool evidence by any qualifying observed peak per owner, never counting scans as owners."""
    if min(a.max_cuts, b.max_cuts) < 3:
        return {}
    totals = Counter()
    best = {}
    for scan in scans:
        ion = parse_adduct(scan.adduct)
        if not scan.precursor_mz or not ion or abs(ion.charge) != 1 or ion.n_mol != 1:
            continue
        keep = (scan.raw_mzs < scan.precursor_mz - 1.5) & (scan.raw_ints >= 0.002)
        mz = scan.raw_mzs[keep].astype(np.float64)
        if not len(mz):
            continue
        require(np.all(np.diff(mz) >= 0), "unsorted query peaks")
        strong = scan.raw_ints[keep] >= 0.02
        totals["n_peaks"] += int(strong.sum())
        totals["weak_peaks"] += int((~strong).sum())
        for prefix, shift in (("", 0.0), ("shift_", 1.37)):
            x, y = _support(a, mz + shift, ion), _support(b, mz + shift, ion)
            left, right = x[:, 0] > 0, y[:, 0] > 0
            for side, only in (("truth", left & ~right), ("rival", right & ~left)):
                totals[prefix + "weak_" + side] += int((only & ~strong).sum())
                only &= strong
                totals[prefix + side] += int(only.sum())
                if not prefix and only.any():
                    intensity = np.where(only, scan.raw_ints[keep], 0)
                    j = int(intensity.argmax())
                    best[side] = max(best.get(side, (0, 0)), (float(intensity[j]), float(mz[j])))
            if not prefix:
                both = left & right & strong
                totals["shared"] += int(both.sum())
                # Exclude the candidate-wide opportunity count. Differences
                # in graph path evidence matter even on a common peak.
                totals["different_paths"] += int((both & np.any(x[:, 5:] != y[:, 5:], axis=1)).sum())
    for side, (weight, mz) in best.items():
        totals[f"{side}_intensity"], totals[f"{side}_mz"] = weight, mz
    return dict(totals)
