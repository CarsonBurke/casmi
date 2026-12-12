from concurrent.futures import ThreadPoolExecutor
from itertools import permutations

import numpy as np
import pytest
import torch

from scripts.discovery import poly_tree as table
from scripts.discovery import poly_tree_build as build


def project(examples):
    ao = [0, 0]
    bo = [0, 0]
    words = []
    for n, edges in examples:
        ao.append(ao[-1] + n)
        words.extend(a + (b << 8) + (c << 16) for a, b, c in edges)
        bo.append(len(words))
    graph = tuple(np.array(x, np.int32) for x in (ao, bo, words))
    source = np.r_[np.arange(1, len(examples) + 1), 1].astype(np.int32)
    pos = np.arange(len(source)) * 137 + 5
    with ThreadPoolExecutor(1) as pool:
        x, summary = build.schedules(pool, pos[::-1], source[::-1], graph)
    return table.Trees(**x, device="cpu"), torch.tensor(pos), summary


def validate(values, n, edges, row):
    atom, parent, code, children = [t[row].tolist() for t in values]
    assert sorted(atom[:n]) == list(range(n))
    assert parent[n - 1 :] == [-1] * (len(atom) - n + 1)
    assert not any(atom[n:] + code[n - 1 :] + children[n:])
    allowed = {tuple(sorted((u, v))): k for u, v, k in edges}
    stack = []
    picked = set()
    peak = 0
    for i in range(n):
        for _ in range(children[i]):
            assert stack.pop() == i
        if i < n - 1:
            assert i < parent[i] < n
            pair = tuple(sorted((atom[i], atom[parent[i]])))
            assert allowed[pair] == code[i]
            picked.add(pair)
        stack.append(parent[i])
        peak = max(peak, len(stack))
    assert stack == [-1]
    return frozenset(picked), peak


def minimum(n, edges):
    # Independent enumeration of all roots and all local child permutations.
    adj = [[] for _ in range(n)]
    for u, v, _ in edges:
        adj[u].append(v)
        adj[v].append(u)

    def rank(u, p):
        costs = [rank(v, u) for v in adj[u] if v != p]
        return min(max((i + t for i, t in enumerate(order)), default=1) for order in permutations(costs))

    return min(rank(u, -1) for u in range(n))


def test_exact_stack_and_local_graph_addresses():
    examples = [
        (7, [(0, 1, 1), (1, 2, 8), (1, 3, 16), (3, 4, 3), (0, 5, 9), (0, 6, 2)]),
        (1, []),
        (6, [(0, i, i) for i in range(1, 6)]),
        (128, [(i, i + 1, 16) for i in range(127)]),
    ]
    t, p, stats = project(examples)
    assert stats["words"] == 1 + sum(n for n, _ in examples)
    assert t.start[1] == t.start[-1]
    rows = torch.cat((p, torch.tensor([-1])))
    assert t.lengths(rows.int()).tolist() == [7, 1, 6, 128, 7, 0]
    out = t.gather(rows, 128, torch.arange(len(rows)) % 4)
    for x in out:
        assert x.is_contiguous() and x.dtype == torch.int32 and torch.equal(x[0], x[-2])
    assert (out.parent[-1] == -1).all()
    assert not (out.atom[-1] | out.bond[-1] | out.children[-1]).any()
    for row, (n, edges) in enumerate(examples):
        _, stack = validate(out, n, edges, row)
        assert stack == (minimum(n, edges) if n < 128 else 1)
    for k in range(4):
        assert all(torch.equal(x, y) for x, y in zip(out, t.gather(rows, 128, k), strict=True))


def test_diversity_bridge_misflags_and_padding():
    # Non-ring codes on cycle edges, ring code on the only true bridge.
    edges = [(0, 1, 1), (1, 2, 1), (2, 3, 2), (3, 0, 3), (1, 4, 9)]
    t, pos, s = project([(5, edges)])
    assert s["distinct"] == [0, 0, 0, 0, 1]
    trees = set()
    for k in range(4):
        chosen, _ = validate(t.gather(pos, 8, k), 5, edges, 0)
        assert (1, 4) in chosen
        trees.add(chosen)
    assert len(trees) == 4
    selected = t.gather(pos, 8, torch.tensor([0, 3]))
    for j, k in enumerate([0, 3]):
        assert torch.equal(selected.atom[j], t.gather(pos, 8, k).atom[j])
    with pytest.raises(RuntimeError, match="outside projected"):
        t.gather(torch.tensor([6]), 8)
    with pytest.raises(RuntimeError, match="overflow"):
        t.gather(pos, 4)
    with pytest.raises(ValueError, match="variant"):
        t.gather(pos, 8, 4)


def test_refuse_non_native_graph():
    with pytest.raises(ValueError, match="disconnected"):
        project([(4, [(0, 1, 1), (1, 2, 1), (0, 2, 1)])])
    with pytest.raises(ValueError, match="invalid native bond"):
        project([(3, [(1, 2, 1), (2, 1, 1)])])
