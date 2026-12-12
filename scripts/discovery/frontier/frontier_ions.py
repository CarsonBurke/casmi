"""Measure fragment-formula identifiability of frozen one-end graph edits.

No spectra enter this diagnostic. The observed teacher comparison has its own
registered training and readout. Here we compare only its structural inputs.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi.cache import random_access
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import MAX_K, mol_cache
from casmi.structure.certify import certificate, csr_of
from casmi.usage import process
from scripts.discovery.frontier_repair import _atom_label, census, graph_arrays
from scripts.v33.ion_teacher_features import _paths

NEAR = Path("data/tmp/v33_ion_pairs_20261211/pairs.parquet")
PAIR_SHA = "d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb"


@njit(cache=True)
def _rooted(atoms, ends, feats):
    """Erase a single bridge, cap both ends with H and mark one attachment site.

    Two such marked disconnected graphs agree exactly when the marked side
    can be moved along the opposite component to produce the other drawing.
    """
    n, m = len(atoms), len(ends)
    label = np.empty(n, np.int64)
    for i in range(n):
        label[i] = _atom_label(atoms[i], int(atoms[i, 2]))
    edges = ends.astype(np.int64)
    orders = feats[:, 0].astype(np.int64)
    roots = []
    h, marker = 1 << 16, 1 << 26
    for k in range(m):
        if orders[k] != 1 or feats[k, 2]:
            continue
        u, v = ends[k]
        edges[k] = ends[-1]
        orders[k] = feats[-1, 0]
        off, nbr, bond = csr_of(n, edges[:-1], orders[:-1])
        label[u] += h
        label[v] += h
        for root in (u, v):
            label[root] += marker
            code = certificate(label, off, nbr, bond)
            if not len(code):
                raise ValueError("refused marked graph")
            roots.append(code.astype(np.int32))
            label[root] -= marker
        label[u] -= h
        label[v] -= h
        edges[k] = ends[k]
        orders[k] = 1
    return roots


def rooted(graph):
    return {code.tobytes() for code in _rooted(*graph)}


def matched_parents():
    """Retrospective exact witnesses among fixed starts. No selection affects the original writer."""
    panel, slates, _ = census()
    all_smiles = [s.smiles for _, starts in slates.values() for rows in starts.values() for s in rows[:4]]
    graphs = graph_arrays(all_smiles + panel["smiles"].to_list())
    signatures = {smiles: rooted(graph) for smiles, graph in graphs.items()}
    eligible = []
    for uid, key, target in panel.select("uid", "truth_key", "smiles").iter_rows():
        hit = any(key in keys[uid] for keys, _ in slates.values())
        k = 1 if hit else 4
        starts = sorted(
            (s.rank, arm, s.key, s.smiles) for arm, (_, starts) in slates.items() for s in starts[uid][:k]
        )
        if any(parent_key == key for _, _, parent_key, _ in starts):
            continue
        parents = dict.fromkeys(s for _, _, _, s in starts if signatures[s] & signatures[target])
        for i, parent in enumerate(parents):
            eligible.append(("rank" if hit else "absent", i == 0, parent, target))
    require(
        Counter(arm for arm, first, *_ in eligible if first) == {"rank": 45, "absent": 5}, "witness mismatch"
    )
    return eligible


def stored_graph(col, row):
    a = slice(*col["atom_off"][row : row + 2])
    b = slice(*col["bond_off"][row : row + 2])
    return col["atom_feat"][a], col["bonds"][b], col["bond_feat"][b]


def teacher_roots(graph):
    """Clipped molstore labels are suitable only when their boundaries are not reached."""
    atoms, ends, feats = graph
    clipped = np.any((atoms[:, 2] >= 4) | (atoms[:, 3] == 0) | (atoms[:, 3] == 4))
    return rooted((atoms, ends, feats)), bool(clipped)


def profile(col, row):
    require(col["status"][row] in (0, 1), "invalid fragment record")
    f = slice(*col["frag_off"][row : row + 2])
    u = slice(*col["formula_off"][row : row + 2])
    formulas = col["formulas"][u]
    paths = _paths(
        len(formulas),
        *stored_graph(col, row),
        col["frag_cuts"][f],
        col["frag_cut_bonds"][f],
        col["frag_formula"][f],
    )
    # molstore need not assign formula IDs in the same order for equal supports.
    order = np.argsort(formulas.view(f"V{formulas.strides[0]}").ravel())
    return formulas[order], paths[order], int(col["status"][row])


def compare(x, y):
    max_k = MAX_K - max(x[2], y[2])
    out = {"n": 1, "complete": int(max_k == 3)}
    for k in range(1, max_k + 1):

        def signature(profile, k=k):
            formulas, paths, _ = profile
            count = paths[:, 1 : k + 2].sum(axis=1)
            present = count > 0
            return formulas[present].tobytes(), count[present].tobytes()

        a, b = signature(x), signature(y)
        out[f"set{k}"] = int(a[0] == b[0])
        out[f"multi{k}"] = int(a == b)
    if max_k == 3:
        out["teacher"] = int(out["set3"] and np.array_equal(x[1], y[1]))
    return out


def main():
    witnesses = matched_parents()
    store = mol_cache()
    require(MAX_K == 3 and not store.computed, "expected the registered fragment store")
    unique = sorted({s for _, _, a, b in witnesses for s in (a, b)})
    inputs = pl.Series(unique, dtype=pl.String)
    found = store.found(inputs)
    rows = store.rows(inputs, workers=1)
    require(min(rows) >= 0, "missing fragment rows")
    print(
        "matched drawings",
        len(unique),
        "missing before lookup",
        len(unique) - len(found),
        process(),
        flush=True,
    )
    col = store.columns()
    for array in col.values():
        random_access(array)
    profiles = {s: profile(col, r) for s, r in zip(unique, rows, strict=True)}
    counts = defaultdict(Counter)
    for arm, first, a, b in witnesses:
        values = compare(profiles[a], profiles[b])
        counts[arm + "_all"].update(values)
        if first:
            counts[arm].update(values)
    pairs = pl.read_parquet(checked(NEAR, PAIR_SHA)).filter(pl.col("similarity") >= 0.5)
    require((len(pairs), sum(pairs["fold"] == 0)) == (1460, 261), "teacher near split changed")
    for fold, a, b in pairs.select("fold", "row_x", "row_y").iter_rows():
        arm = "train" if fold else "held"
        ra, ca = teacher_roots(stored_graph(col, a))
        rb, cb = teacher_roots(stored_graph(col, b))
        values = compare(profile(col, a), profile(col, b))
        counts[arm].update(values)
        if ca or cb:
            counts[arm]["possibly_clipped"] += 1
        elif ra & rb:
            counts[arm + "_one_end"].update(values)
    for cell, values in sorted(counts.items()):
        print(cell, json.dumps(values))
    print(process())


if __name__ == "__main__":
    main()
