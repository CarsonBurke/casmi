from itertools import combinations, permutations

import numpy as np
import pytest

from scripts.discovery import cluster_order as reader
from scripts.discovery import cluster_order_native as native


def replay(n, edges, order):
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    left = set(range(n))
    widths = []
    waiting = []
    peak = 0
    for u in order:
        left.remove(u)
        bag = adj[u] & left
        widths.append(len(bag))
        for a, b in combinations(bag, 2):
            adj[a].add(b)
            adj[b].add(a)
        peak = max(peak, sum(native.STATES[len(w)] for w in waiting) + native.STATES[len(bag)])
        while waiting and u in waiting[-1]:
            child = waiting.pop()
            assert child - {u} <= bag
        assert not any(u in w for w in waiting)
        waiting.append(bag)
    assert waiting == [set()]
    return [max(widths), sum(native.STATES[widths]), sum(widths), peak]


def run(n, edges):
    words = np.array([a + (b << 8) + ((i % 16 + 1) << 16) for i, (a, b) in enumerate(edges)], np.int32)
    ao = np.array([0, n], np.int32)
    bo = np.array([0, len(words)], np.int32)
    order = np.empty(n, np.uint8)
    stats = np.empty((1, 11), np.int64)
    native.project(0, 1, np.array([0], np.int32), ao, bo, words, ao, order, stats)
    return order, stats[0]


def test_known_widths_and_postorder():
    for n, edges, width in [
        (1, [], 0),
        (7, [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)], 1),
        (7, [(i, (i + 1) % 7) for i in range(7)], 2),
        (8, [(i, (i + 1) % 7) for i in range(7)] + [(i, 7) for i in range(7)], 3),
        (5, list(combinations(range(5), 2)), 4),
        (8, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 5)], 2),
    ]:
        order, stats = run(n, edges)
        assert replay(n, edges, order) == stats[:4].tolist()
        assert stats[0] == stats[4] == width
        assert stats[3] <= stats[9]
        if n == 8 and width == 2:
            assert stats[2] == len(edges)


def test_width_bound_against_exhaustive_orders():
    n = 5
    base = list(combinations(range(n), 2))
    for code in (0b0101111101, 0b1010111001, 0b1111111100, 0b1100111111):
        edges = [e for i, e in enumerate(base) if (code >> i) & 1]
        _, stats = run(n, edges)

        def width(order, edges=edges):
            live = set(range(n))
            links = {frozenset(e) for e in edges}
            best = 0
            for u in order:
                live.remove(u)
                neighbors = [v for v in live if frozenset((u, v)) in links]
                best = max(best, len(neighbors))
                links.update(frozenset(e) for e in combinations(neighbors, 2))
            return best

        exact = min(map(width, permutations(range(n))))
        assert stats[4] <= exact <= stats[0]


def test_invalid_input():
    with pytest.raises(ValueError):
        run(4, [(0, 1), (2, 3)])
    with pytest.raises(ValueError):
        run(2, [(0, 1), (1, 0)])
    payload = np.array([1, 2, 1, 17, 0, 2, 0, 1], "<i4").tobytes() + bytes([1, 0, 0, 1, 1])
    x = reader.decode(payload)
    assert x.position.tolist() == [17] and x.order.tolist() == [0, 1]
    assert x.src.tolist() == [1] and x.dst.tolist() == [0]
    with pytest.raises(ValueError):
        reader.decode(payload[:-1])


def test_residual_certificates():
    from scripts.discovery.cluster_order_tail import arrange, exact

    cycle = [0b1010, 0b0101, 0b1010, 0b0101]
    assert exact(cycle, 1)[0] == "excluded"
    status, order, _ = exact(cycle, 2)
    assert status == "feasible" and arrange(cycle, order)["upper"] == 2
    assert exact(cycle, 2, limit=0)[0] == "limit"
