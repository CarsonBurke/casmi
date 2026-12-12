from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import observed_search_crossfit as cf


def test_fold_holds_whole_ragged_owners():
    fold = np.array([1, 3, 4, 3, 2, 1, 4, 2])
    count = np.array([1, 2, 5, 3, 4, 3, 1, 1])
    order, slots, groups, cells = cf.reorder(fold, count)
    original = np.repeat(np.arange(len(count)), count)
    assert np.array_equal(original[slots], np.repeat(order, count[order]))
    assert np.array_equal(np.sort(slots), np.arange(count.sum()))
    for j in range(4):
        assert (fold[order[slice(*groups[j : j + 2])]] == j + 1).all()
        assert (fold[original[slots[slice(*cells[j : j + 2])]]] == j + 1).all()
    with pytest.raises(ValueError):
        cf.reorder(fold, count * 0)


def test_held_answers_immutable_under_entire_fold_replacement():
    fold = np.array([2, 1, 4, 1, 2, 3, 3, 4])
    count = np.array([2, 3, 2, 3, 3, 2, 2, 2])
    target = np.array([0, 1, -1, 2, 0, 0, 1, 1])
    x = SimpleNamespace(counts=count, target=target.copy())
    base = torch.arange(count.sum(), dtype=torch.float64)
    u = torch.stack((base.sin(), base.cos()), dim=1)
    offset = base * 0.03
    p, table = cf.crossfit(x, fold, u, offset)
    x.target[fold == 1] = 0
    x.target[1] = -1
    q, revised = cf.crossfit(x, fold, u, offset)
    hit = np.repeat(fold == 1, count)
    assert torch.equal(p[hit], q[hit]) and table["1"] == revised["1"]
    assert not torch.equal(p[~hit], q[~hit])


def test_extension_matches_declared_and_prior_positions_only():
    from scripts.discovery import observed_search_crossfit_routes as routes

    def sample(rows):
        owner = np.repeat(np.arange(len(rows)), 3)
        g = (np.repeat(rows, 3) * 10 + np.tile([1, 2, 3], len(rows))).astype(np.int32)
        r = SimpleNamespace(
            owner=owner, group=g, visible=g + 1, channels=g, declared=g % 10 != 2, evidence=g * 0.1
        )
        return SimpleNamespace(rows=np.array(rows), owners=np.array(rows) + 51, routes=r, banned=np.array([]))

    full = sample([0, 1, 2, 3])
    r = full.routes
    subset = sample([0, 2, 3])
    prior = sample([2])
    public = SimpleNamespace(
        counts=np.full(4, 2),
        group=r.group[r.declared],
        visible=r.visible[r.declared],
        evidence=r.evidence[r.declared].astype(np.float32),
    )
    covered = routes.subset(subset, prior)
    current, cache, new = routes.known(subset, covered, public)
    assert current.tolist() == [0, 2, 6, 8] and cache.tolist() == [0, 1, 6, 7]
    assert new.tolist() == [1, 7]
    subset.routes.group[4] += 1
    with pytest.raises(ValueError, match="older"):
        routes.subset(subset, prior)
    subset.routes.group[0] += 1
    with pytest.raises(ValueError, match="declared"):
        routes.known(subset, covered, public)
