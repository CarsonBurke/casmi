from itertools import combinations_with_replacement

import numpy as np

from scripts.discovery import valence_assembly_search as search


def test_packed_borrow():
    rng = np.random.default_rng(21)
    pieces = np.zeros((70, 16), np.int64)
    pieces[:, :5] = rng.integers(0, [3, 10, 3, 2, 2], (70, 5))
    keys = search.caps.formula(pieces)
    assert np.array_equal(
        search.caps.subset(keys[:, None], keys), (pieces[:, None, :] >= pieces[None, :, :]).all(-1)
    )


def test_exact_three_way_against_cartesian_oracle():
    n = 25
    count = np.array([1, 2, 1, 3, 4, 1, 2, 3, 2, 4] * 2 + [7, 8, 9, 2, 1], np.int16)
    arity = np.array([1, 1, 2, 1, 3, 1, 2, 2, 3, 1] * 2 + [1, 1, 1, 2, 3], np.int16)
    vector = np.zeros((n, 16), np.int16)
    vector[:, 0] = count
    vector[:, 1] = 2 * count + 2 - arity
    first = search.caps.formula(vector)
    target = np.zeros((1, 16), np.int16)
    target[0, :2] = [10, 22]
    goal = search.caps.formula(target)[0]
    slots = search.index(first)
    order = np.arange(n, dtype=np.int32)
    energy = np.sort(np.random.default_rng(11).normal(size=n).astype(np.float32))[::-1].copy()
    for limits in [(20, 20, 20, 20), (3, 3, 2, 2)]:
        plans = search.scan(goal, slots, order, arity, first, count, energy, (12, 14, 15), limits)
        ends = np.flatnonzero(arity == 1)
        rank = {i: j for j, i in enumerate(ends)}
        for k, result in enumerate(plans, 1):
            choices = []
            hubs = [-1] if k == 1 else np.flatnonzero(arity == k)
            if k == 3:
                hubs = hubs[: limits[3]]
            for center in hubs:
                for term in combinations_with_replacement(ends, max(k, 2)):
                    if k == 1 and min(count[t] for t in term) < 3:
                        continue
                    if k == 2 and rank[term[0]] >= limits[0]:
                        continue
                    if k == 3 and (
                        rank[term[0]] >= limits[1]
                        or not any(rank[t] < limits[2] or count[t] <= 2 for t in term[1:])
                    ):
                        continue
                    parts = list(term) + ([center] if k > 1 else [])
                    if first[parts].sum() == goal:
                        choices.append((float(energy[parts].astype(float).sum()), (center, *term)))
            expected = [x[1] for x in sorted(choices, reverse=True)[: len(result)]]
            actual = [(a, *sorted([i for i in row if i >= 0])) for a, *row in result if row[0] >= 0]
            assert actual == expected
