"""Independent physical deletion fixtures for the K3 adapter."""

from itertools import combinations

import numpy as np

from scripts.discovery import atom_three_graph as core


def _oracle(n, edges):
    for cut in combinations(range(len(edges)), 3):
        adj = [set() for _ in range(n)]
        for i, (a, b) in enumerate(edges):
            if i not in cut:
                adj[a].add(b)
                adj[b].add(a)
        remain = set(range(n))
        components = []
        while remain:
            found = {remain.pop()}
            q = list(found)
            for a in q:
                for b in adj[a] - found:
                    found.add(b)
                    q.append(b)
            remain -= found
            components.append(found)
        for c in components:
            if all((edges[i][0] in c) != (edges[i][1] in c) for i in cut):
                w = (len(components) - 1) << 27
                for j, i in enumerate(cut):
                    w |= (i | ((edges[i][1] in c) << 8)) << (9 * j)
                yield w, c


def check(edges, n, atoms):
    oracle = dict(_oracle(n, edges))
    part = np.zeros((1, 4), np.int32)
    w = core.MASSES[atoms & 15] + core.MASSES[1] * ((atoms >> 7) & 15)
    for key in oracle:
        part[0, key >> 27] += 1
    g = (
        np.array([0, n], np.int32),
        np.array([0, len(edges)], np.int32),
        atoms,
        np.asarray([i | j << 8 for i, j in edges], np.int32),
    )
    size = len(oracle)
    for s in [0, size // 2, size]:
        masks = [sum(1 << i for i in c) for c in list(oracle.values())[:s]]
        low = np.array([m & ((1 << 64) - 1) for m in masks], np.uint64)
        high = np.array([m >> 64 for m in masks], np.uint64)
        path = np.empty(size, np.int32)
        mass = np.empty(size, np.float32)
        core.issue(
            np.array([0], np.int32),
            g,
            part,
            np.array([0, size], np.int32),
            path,
            mass,
            low,
            high,
            np.array([0, s], np.int64),
            s < size,
        )
        assert set(path) == set(oracle)
        assert all(np.float32(sum(w[i] for i in oracle[k])) == z for k, z in zip(path, mass, strict=True))
        assert np.all(np.diff(mass) >= 0)


def test_switches():
    rng = np.random.default_rng(383)
    for n in range(4, 15):
        for excess in (0, 1, 3, 6):
            tree = [(int(rng.integers(i)), i) for i in range(1, n)]
            more = list(set(combinations(range(n), 2)) - set(tree))
            rng.shuffle(more)
            edges = tree + more[:excess]
            rng.shuffle(edges)
            check([x if rng.integers(2) else x[::-1] for x in edges], n, np.arange(n, dtype=np.int32) % 5 + 1)
    check(
        [(i, i + 1) for i in range(65)] + [(64, 61), (65, 60), (20, 25)], 66, np.full(66, 128 + 2, np.int32)
    )
