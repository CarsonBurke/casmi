"""Evaluate every edge-pair deletion directly on selected native graphs and fixtures."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_two_build as make
from scripts.discovery import atom_two_store as store
from scripts.discovery.refit_model_data import require

build = make.build


def delete(masses, edges):
    """Reference products keyed by the directed cut bonds, retained endpoint first."""
    graph = [set() for _ in masses]
    for a, b in edges:
        graph[a].add(b)
        graph[b].add(a)
    result = {}
    for cuts in combinations(edges, 2):
        for a, b in cuts:
            graph[a].remove(b)
            graph[b].remove(a)
        unseen = set(range(len(graph)))
        while unseen:
            stack = [unseen.pop()]
            component = set(stack)
            while stack:
                for b in graph[stack.pop()]:
                    if b in unseen:
                        component.add(b)
                        stack.append(b)
                        unseen.remove(b)
            if all((x in component) != (y in component) for x, y in cuts):
                key = tuple(sorted((x, y) if x in component else (y, x) for x, y in cuts))
                result[key] = sum(masses[i] for i in component)
        for a, b in cuts:
            graph[a].add(b)
            graph[b].add(a)
    return result


def compare(graph, first, second, d):
    ao, bo, atoms, bonds = graph
    weights = build.MASSES
    masses = [weights[w & 15] + weights[1] * ((w >> 7) & 15) for w in atoms[ao[d] : ao[d + 1]]]
    edges = [(int(w) & 255, (int(w) >> 8) & 255) for w in bonds[bo[d] : bo[d + 1]]]
    ref = delete(masses, edges)
    worst = 0.0

    def consume(a, b, mass):
        nonlocal worst
        exact = ref.pop(tuple(sorted((a, b))))
        worst = max(worst, abs(float(mass) - exact))

    def bridge(i, j):
        s = int(second.span[i])
        inside = s & 127 <= int(second.span[j]) & 127 <= (s >> 7) & 127
        keep_v = bool(s & 16384) == inside
        edge = (first.u[i], first.v[i])
        return edge[::-1] if keep_v else edge, first.mass[i, int(not keep_v)]

    total = first.total[d]
    nb = 0
    for i, j in combinations(range(first.offsets[d], first.offsets[d + 1]), 2):
        a, x = bridge(i, j)
        b, y = bridge(j, i)
        consume(a, b, total - x - y)
        nb += 1
    start, count = second.layout[d]
    for word in second.pairs[start : start + count]:
        i = second.offsets[d] + (int(word) & 255)
        j = second.offsets[d] + ((int(word) >> 8) & 255)
        a = (second.u[i], second.v[i])
        b = (second.v[j], second.u[j])
        mass = second.prefix[i] - second.prefix[j]
        consume(a, b, mass)
        consume(a[::-1], b[::-1], total - mass)
    require(not ref and worst < 0.0005, "missing or incorrect two-boundary product")
    return nb, 2 * int(count), worst


def fixture(pool):
    # Branched tree, fused triangles, direct fused-ring bond alone unable to pair,
    # macrocycle with pendant edges, and repeated signatures with reversed orientation.
    fused = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 2)]
    ring = [(i, (i + 1) % 67) for i in range(67)] + [(67, 10), (68, 67), (12, 69)]
    rows = [[(1, 0), (1, 2), (3, 1), (3, 4), (2, 5)], fused, ring, fused[::-1]]
    ao, bo = [0], [0]
    atoms, bonds = [], []
    for edges in rows:
        n = 1 + max(max(e) for e in edges)
        atoms.extend((i % 3) + ((i % 4) << 7) + (16 << 11) for i in range(n))
        bonds.extend(x + (y << 8) + (1 << 16) for x, y in edges)
        ao.append(len(atoms))
        bo.append(len(bonds))
    graph = tuple(np.asarray(x, np.int32) for x in (ao, bo, atoms, bonds))
    lookup = np.full(len(rows), -1, np.int32)
    first = build.generate(pool, graph, build.empty(), lookup)
    bridge = tuple(first[k] for k in ("offsets", "u", "v"))
    prior = tuple(np.empty(s, t) for s, t in [(0, "i4"), ((0, 24), "u1"), (0, "u1"), ((0, 2), "i4")])
    for x in graph + bridge + prior:
        x.setflags(write=False)
    second, _ = make.generate(pool, graph, bridge, prior, lookup)
    require(second["layout"][1, 0] == second["layout"][3, 0], "duplicate layout")
    for d in range(len(rows)):
        print("fixture", d, compare(graph, SimpleNamespace(**first), SimpleNamespace(**second), d))


def audit(pool, role):
    tail = role == "deployment"
    if tail:
        from scripts.discovery import atom_bridge_deployment as dep

        gpath, gpin = dep.graphs.inputs.ROOT, dep.extra.PIN
        bpin, pin = store.k1.DEPLOYMENT, store.DEPLOYMENT
    else:
        gpath, gpin = build.graphs.ROOT / role, build.graphs.PINS[role]
        bpin, pin = store.k1.PINS[role], store.PINS[role]
    graph = build.native(pool, gpath, build.read_receipt(gpath / "receipt.json", gpin), tail=tail)
    proof = store._proof(role, pin, gpin, bpin)
    n, c, r, p = (proof[k] for k in ("drawings", "bridges", "rows", "addresses"))

    def load(root, doc, items):
        def read(item):
            name, dt, s = item
            return name, build.read(root / role, doc, name, dt, s)

        return SimpleNamespace(**dict(pool.map(read, items)))

    first = load(
        store.k1.ROOT,
        store.k1._read(role, bpin, gpin),
        [
            ("offsets", "i4", n + 1),
            ("u", "u1", c),
            ("v", "u1", c),
            ("mass", "f4", (c, 2)),
            ("total", "f4", n),
        ],
    )
    second = load(
        store.ROOT,
        proof,
        [
            ("offsets", "i4", n + 1),
            ("u", "u1", r),
            ("v", "u1", r),
            ("prefix", "f4", r),
            ("layout", "i4", (n, 2)),
            ("pairs", "i2", p),
            ("span", "i2", c),
        ],
    )
    ids = set(np.linspace(int(not tail), n - 1, 24, dtype=np.int64))
    ids.update(
        [np.diff(first.offsets).argmax(), np.diff(second.offsets).argmax(), second.layout[:, 1].argmax()]
    )
    if role == "w1":
        ids.add(56005)
    checks = [compare(graph, first, second, d) for d in sorted(ids)]
    a, b, e = zip(*checks, strict=True)
    print(role, len(ids), sum(a), sum(b), max(e), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(grant(), 3)) as pool:
        fixture(pool)
        for role in (*store.PINS, "deployment"):
            audit(pool, role)
    print(usage.process(), scope.report())
