"""Locate exact shifted attachments by marked, hydrogen-capped bridge deletion."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from casmi.cache import random_access
from casmi.eval.replay import require
from scripts.discovery import frontier_ions as source
from scripts.v33.ion_teacher_features import COLUMNS, EVIDENCE, _match

EXACT = ("one_keeps_group", "one_keeps_core", "multi_keeps_group", "multi_keeps_core", "required")


def marked(graph):
    """Each root denotes the component fixed at its cut atom, movable on the other side."""
    atoms, ends, types = graph
    if np.any((atoms[:, 2] >= 4) | (atoms[:, 3] == 0) | (atoms[:, 3] == 4)):
        return None
    rows = np.flatnonzero((types[:, 0] == 1) & (types[:, 2] == 0))
    roots = ((int(i), int(root)) for i in rows for root in ends[i])
    classes = defaultdict(list)
    for code, tag in zip(source._rooted(*graph), roots, strict=True):
        classes[code.tobytes()].append(tag)
    return classes


def common(left, right):
    if left is None or right is None:
        return None
    shared = left.keys() & right.keys()
    return tuple({tag for code in shared for tag in side[code]} for side in (left, right))


def path_types(cuts, indices, formula, lo, hi, n_formula, tags):
    """Encode possible moved-bond roles per formula, accounting for symmetric assignments.

    _match transfers columns 1:5 and 6:10 of its formula table independently.
    Only their support is used here. Column 6 catches any competing path.
    """
    witnessed = np.zeros((len(cuts), 4), bool)
    for bond, root in tags:
        touched = ((indices == bond) & (np.arange(indices.shape[1]) < cuts[:, None])).any(axis=1)
        word = lo if root < 64 else hi
        keep = ((word >> np.uint64(root % 64)) & np.uint64(1)).astype(bool)
        category = (cuts > 1).astype(np.int32) * 2 + ~keep
        witnessed[np.flatnonzero(touched), category[touched]] = True
    table = np.zeros((n_formula, 10), np.float32)
    # Keep all alternate assignments, including multiple fragments of the same formula.
    np.add.at(table[:, 0], formula, 1)
    np.add.at(table[:, 1:5], formula, witnessed)
    np.add.at(table[:, 6], formula, ~witnessed.any(axis=1))
    return table


def _project(store, row, tags, sp, ids, scans, peaks, out):
    f = slice(*store.frag_off[row : row + 2])
    u = slice(*store.formula_off[row : row + 2])
    masses = store.formula_mass[u]
    paths = path_types(
        store.frag_cuts[f],
        store.frag_cut_bonds[f],
        store.frag_formula[f],
        store.frag_lo[f],
        store.frag_hi[f],
        len(masses),
        tags,
    )
    order = np.argsort(masses)
    for j in scans:
        scan = ids[j]
        sl = slice(*peaks.off[j : j + 2])
        values = np.zeros((len(peaks.mz[sl]), len(EVIDENCE)), np.float32)
        _match(
            peaks.mz[sl],
            sp.charge[scan],
            sp.carrier_mass[scan],
            sp.carrier_h[scan],
            masses,
            store.formulas[u],
            order,
            paths,
            values,
        )
        out[sl, :4] = values[:, 5:9] > 0
        out[sl, 4] = out[sl, :4].any(axis=1) & (values[:, 10] == 0)


def witnesses(store, data, sp, peaks, eligible):
    """No labels. Compute graph certificates once per distinct molecular row."""
    require(not store.has_overlay and not store.computed, "use the signed base fragment store")
    for name in (*COLUMNS, "frag_lo", "frag_hi"):
        random_access(store._mapped[name])
    rows, ids, duel_off = data["rows"], data["scan_ids"], data["duel_off"]
    pair_rows = rows[duel_off[:-1]]
    require(np.array_equal(np.repeat(pair_rows, np.diff(duel_off), axis=0), rows), "candidate order drift")
    marked_rows = {m: marked(source.stored_graph(store._mapped, m)) for m in np.unique(pair_rows[eligible])}
    out = np.zeros((len(peaks.mz), 2, len(EXACT)), bool)
    flags = {k: np.zeros(len(eligible), bool) for k in ("clipped", "one_end", "unambiguous")}
    for i in np.flatnonzero(eligible):
        ends = pair_rows[i]
        tags = common(*(marked_rows[m] for m in ends))
        if tags is None:
            flags["clipped"][i] = True
            continue
        if not tags[0]:
            continue
        flags["one_end"][i] = True
        flags["unambiguous"][i] = len(tags[0]) == len(tags[1]) == 1
        for side, m in enumerate(ends):
            _project(store, m, tags[side], sp, ids, range(*duel_off[i : i + 2]), peaks, out[:, side])
    return out, flags
