"""Count unresolved Forward graph symmetries on the signed development slots."""

import json
from pathlib import Path

import numpy as np

from casmi.cache import random_access, release_random
from casmi.molstore import mol_cache
from casmi.usage import Scope, process
from scripts.v34 import slate_inputs

PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
OUTPUT = Path("data/tmp/v34_degeneracy_count_20261211/report.json")


def inputs():
    root = slate_inputs.ROOT
    meta = json.loads(slate_inputs.checked(root / "receipt.json", PROJECTION).read_bytes())

    def read(key):
        name = key + ".npy"
        return np.load(slate_inputs.checked(root / name, meta["files"][name]), allow_pickle=False)

    owner, rows, formula = map(read, ("owner", "mol_rows", "formula_id"))
    scan_owner = read("scan_owner")
    if (
        meta["schema"] != slate_inputs.SCHEMA
        or len(rows) != 34615
        or len(scan_owner) != 2053
        or not np.array_equal(np.unique(owner), np.arange(845))
        or np.any(rows < 0)
        or len(np.unique(rows)) != 34387
    ):
        raise ValueError("unexpected development slate")
    schedule = slate_inputs.schedule(owner, rows, scan_owner, 845)
    for key, expected in schedule.items():
        if not np.array_equal(read(key), expected):
            raise ValueError(f"occurrence mismatch in {key}")
    store = mol_cache()
    if store.root.name != meta["store"]:
        raise ValueError("different MolStore")
    return owner.tolist(), formula.tolist(), rows.tolist(), store, len(schedule["slot_instance"])


def tally(groups):
    counts = [len(g) for g in groups]
    return dict(pairs=sum(n * (n - 1) // 2 for n in counts), slots=sum(counts))


def split(groups, signature):
    """Partition by exact equality, dropping singleton buckets permanently."""
    out = []
    for group in groups:
        buckets = {}
        for slot in group:
            buckets.setdefault(signature[slot], []).append(slot)
        out.extend(g for g in buckets.values() if len(g) > 1)
    return out


def graph_edges(col, row, n):
    lo, hi = col["bond_off"][row : row + 2]
    edges = [[] for _ in range(n)]
    for (u, v), kind in zip(col["bonds"][lo:hi].tolist(), col["bond_feat"][lo:hi, 0].tolist(), strict=True):
        edges[u].append((kind, v))
        edges[v].append((kind, u))
    return edges


def distance_edges(edges):
    """Only for stable ties. Forward caps distances above 16 at unreachable."""
    result = []
    for src in range(len(edges)):
        dist = [17] * len(edges)
        dist[src] = 0
        queue = [src]
        for u in queue:
            for _, v in edges[u]:
                if dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        result.append([(d, i) for i, d in enumerate(dist)])
    return result


def census(owner, formula, rows, col):
    report = {}
    groups = split([range(len(rows))], owner)

    def measure(name, current):
        same = split(current, formula)
        report[name] = {}
        for key, subset in (("all", current), ("same_formula", same)):
            report[name][key] = dict(**tally(subset), owners=len({owner[g[0]] for g in subset}))

    def narrow(name, keys):
        nonlocal groups
        signatures = {i: keys[rows[i]] for g in groups for i in g}
        groups = split(groups, signatures)
        measure(name, groups)

    def active():
        return sorted({rows[i] for g in groups for i in g})

    measure("base", groups)
    degrees, colors, vocab = {}, {}, {}
    for i, r in enumerate(sorted(set(rows))):
        if i % 1024 == 0:
            release_random()
        if col["status"][r] >= 2:
            raise ValueError("unusable graph")
        lo, hi = col["atom_off"][r : r + 2]
        atoms = col["atom_feat"][lo:hi]
        degrees[r] = np.sort(atoms[:, 1]).tobytes()
        colors[r] = [vocab.setdefault(a.tobytes(), len(vocab)) for a in atoms]
    release_random()
    narrow("degree", degrees)
    measure("uniform_degree", [g for g in groups if len(set(degrees[rows[g[0]]])) == 1])
    narrow("atom", {r: tuple(sorted(colors[r])) for r in active()})
    measure("uniform_atom", [g for g in groups if len(set(colors[rows[g[0]]])) == 1])

    edges = {}
    for i, r in enumerate(active()):
        if i % 1024 == 0:
            release_random()
        edges[r] = graph_edges(col, r, len(colors[r]))
    release_random()
    for mode in ("bond", "distance"):
        if mode == "distance":
            edges = {r: distance_edges(edges[r]) for r in active()}
        step = 0
        while groups:
            step += 1
            # Global interning keeps colors comparable across graphs. Retaining
            # the old color means no merge, so equal cardinality proves stability.
            before, vocab = set(), {}
            keys = {}
            for r in active():
                old = colors[r]
                before.update(old)
                new = []
                for c, neighbors in zip(old, edges[r], strict=True):
                    key = c, tuple(sorted((kind, old[v]) for kind, v in neighbors))
                    new.append(vocab.setdefault(key, len(vocab)))
                colors[r] = new
                keys[r] = tuple(sorted(new))
            narrow(f"{mode}_{step}", keys)
            if len(before) == len(vocab):
                break
    narrow(
        "count",
        {r: tuple(int(col[k][r + 1] - col[k][r]) for k in ("frag_off", "formula_off")) for r in active()},
    )
    return report


def run():
    owner, formula, rows, store, occurrences = inputs()
    columns = store.columns()
    for a in columns.values():
        random_access(a)
    result = census(owner, formula, rows, {k: np.asarray(a) for k, a in columns.items()})
    return dict(
        projection=PROJECTION,
        store=store.root.name,
        slots=len(rows),
        drawings=len(set(rows)),
        occurrences=occurrences,
        counts=result,
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    report.update(code=slate_inputs.sha(__file__), usage=process(), scope=scope.report())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print(OUTPUT, OUTPUT.stat().st_size, slate_inputs.sha(OUTPUT))
    print(report)
