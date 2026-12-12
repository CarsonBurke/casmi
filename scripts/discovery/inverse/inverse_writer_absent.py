"""Index donor bridge halves without access to receiver graphs or catalogue slots."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.structure import pickled
from casmi.structure.certify import csr_of
from scripts.discovery import inverse_writer as grammar
from scripts.discovery.frontier_real import require
from scripts.discovery.frontier_repair import _component
from scripts.discovery.inverse_writer_absent_roster import ROOT
from scripts.discovery.inverse_writer_bound import marked_piece

ROLE = "97611d7ebc879e171bbf22f501e1f39ceb0b26e50b72e9d74f98154a9896b137"


def load():
    raw = (ROOT / "role.json").read_bytes()
    require(grammar.sha(raw) == ROLE, "unknown population")
    doc = json.loads(raw)
    require(
        doc["role"] == grammar.digest(ROOT / "role.npz")
        and doc["teacher"] == [0]
        and doc["allow_promotion"] is False,
        "changed inputs",
    )
    with np.load(ROOT / "role.npz", allow_pickle=False) as f:
        return dict(f)


@njit(cache=True)
def halves(atoms, ends, feat, minimum, maximum, cap):
    n = len(atoms)
    out = []
    if n <= minimum:
        return out
    labels = np.empty(n, np.int64)
    for v in range(n):
        if atoms[v, 0] == 1 or not -16 <= atoms[v, 3] < 16 or not 0 <= atoms[v, 2] < 32:
            return out
        z = pickled.ATOMIC_NUMBERS[atoms[v, 0]]
        labels[v] = (
            z
            + ((16 + int(atoms[v, 3])) << 8)
            + (int(atoms[v, 2]) << 13)
            + (atoms[v, 5] > 0) * grammar.RING
            + int(atoms[v, 4]) * grammar.AROMATIC
        )
    off, nbr, edge = csr_of(n, ends, np.arange(len(ends)))
    queue = np.empty(n, np.int64)
    seen = np.zeros(n, np.bool_)
    if _component(0, off, nbr, edge, -1, -1, seen, queue) != n:
        return out
    for cut in range(len(ends)):
        if feat[cut, 0] != 1 or feat[cut, 2]:
            continue
        u, v = ends[cut, 0], ends[cut, 1]
        seen[:] = False
        k = _component(u, off, nbr, edge, cut, cut, seen, queue)
        if seen[v] or _component(v, off, nbr, edge, cut, cut, seen, queue[k:]) != n - k:
            raise ValueError("invalid bridge")
        for side in range(2):
            root = u if side == 0 else v
            nodes = queue[:k] if side == 0 else queue[k:]
            if not minimum <= len(nodes) <= maximum:
                continue
            formula = np.zeros(16, np.int16)
            for node in nodes:
                formula[atoms[node, 0]] += 1
                formula[1] += atoms[node, 2]
            if np.any(formula > cap):
                continue
            out.append((marked_piece(labels, ends, feat, nodes, root), formula))
    return out


def lexicon(rows, formula):
    columns = grammar.model.store_columns()
    n = formula.sum(1) - formula[:, 1]
    minimum = max(int((n.min() + 2) // 3), 3)
    maximum = int(2 * n.max() // 3)
    cap = formula.max(0).astype(np.int32)
    lex = {}
    inventory = []
    first = []
    counts = []
    for i, row in enumerate(np.sort(rows)):
        require(0 <= row < len(columns["status"]) and columns["status"][row] == 0, "missing teacher")
        if i % 256 == 255:
            cache.release_random()
        items = halves(*grammar.graph_arrays(columns, row), minimum, maximum, cap)
        seen = set()
        for code, f in items:
            key = code.tobytes()
            if key in seen:
                continue
            seen.add(key)
            k = lex.get(key)
            if k is None:
                lex[key] = len(first)
                first.append(i)
                counts.append(1)
                inventory.append(f)
            else:
                counts[k] += 1
    cache.release_random()
    width = max(map(len, lex)) // 4
    keys = np.zeros((len(first), width), np.int32)
    length = np.empty(len(first), np.int32)
    for key, j in lex.items():
        length[j] = len(key) // 4
        keys[j, : length[j]] = np.frombuffer(key, np.int32)
    return dict(
        key=keys,
        length=length,
        inventory=np.stack(inventory),
        source=np.array(first, dtype=np.int32),
        freq=np.array(counts, dtype=np.int32),
    )


def shape_index(inventory):
    """Use fixed-width inventories. No hash controls the eligibility of a join."""
    unique, groups, counts = np.unique(inventory, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(groups.ravel(), kind="stable").astype(np.int32)
    return unique, np.r_[0, counts.cumsum()], order


def pairs(index, formula):
    f, off, order = index
    table = {row.tobytes(): i for i, row in enumerate(f)}
    sizes = f.sum(1) - f[:, 1]
    for vector in formula:
        n = vector.sum() - vector[1]
        need = vector.astype(np.int16) - f
        keep = (need >= 0).all(1) & (3 * sizes >= n) & (3 * sizes <= 2 * n) & (sizes >= 3) & (sizes <= n - 3)
        current = []
        for i in np.flatnonzero(keep):
            j = table.get(need[i].tobytes(), -1)
            if i <= j:
                current.append((int(i), int(j)))
        yield current


def census(lex, formula):
    index = shape_index(lex["inventory"])
    _, off, _ = index
    counts = np.diff(off)
    totals = []
    for options in pairs(index, formula):
        totals.append(
            sum(
                int(counts[x] * counts[y] if x != y else (counts[x] + 1) * counts[x] // 2) for x, y in options
            )
        )
    return np.array(totals), len(counts)


def run():
    before = perf_counter()
    rows = load()
    formula, group = np.unique(rows["formula"], axis=0, return_inverse=True)
    lex = lexicon(rows["rows"], formula)
    after = perf_counter()
    count, shapes = census(lex, formula)
    total = perf_counter()
    path = ROOT / "lex.npz"
    with path.open("xb") as f:
        np.savez(f, **lex, formula=formula, group=group.ravel(), count=count)
    return dict(
        role=ROLE,
        code=grammar.digest(__file__),
        pieces=grammar.digest(path),
        distinct=len(lex["key"]),
        sides=shapes,
        formula=len(formula),
        upper=int(count.sum()),
        queries=int(count[group].sum()),
        quantiles=np.quantile(count, [0, 0.1, 0.5, 0.9, 0.95, 1]).tolist(),
        empty=int((count[group] == 0).sum()),
        projection_s=after - before,
        census_s=total - after,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    print(doc)
    grammar.stamp(ROOT / "lex.json", doc)
