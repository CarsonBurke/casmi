"""Exact small competitions verify the grouped triple moments, masks and score ties."""

from itertools import combinations

import numpy as np
import pytest

from scripts.v35.rival_geometry import (
    PATTERNS,
    T_BOUNDS,
    anchor_top3,
    grouped,
    process_choice,
    selections,
    standardize,
)
from scripts.v35.rival_geometry_inputs import Menu


def sample():
    x = np.array([[1, 0.8, 0.77, 0.41, 0.47, 0.3, 0.2, 0.19]])
    t = np.minimum(x, x.T)
    np.fill_diagonal(t, 1)
    score = np.array([[0, 0, -1, -2, -3, -4, -5, -6]], float)
    menu = Menu(score, np.array([0]), t[None], np.array([1]), np.array([1]), {})
    menu.check()
    return menu


def test_grouped_probabilities_and_tanimoto_gram_match_all_triples():
    menu = sample()
    t = menu.t[0]
    mask = np.arange(len(t))[None, :] > 0
    safe = menu.score < -1
    mass, amb, size = grouped(t[[0]], mask, safe, t[None] ** 2)
    counts = np.zeros(len(PATTERNS))
    close = counts.copy()
    norms = counts.copy()
    for a in combinations(range(1, len(t)), 3):
        bins = np.sort(np.searchsorted(T_BOUNDS, t[0, list(a)], side="right"))
        key = np.flatnonzero(np.all(bins == PATTERNS, axis=1))[0]
        counts[key] += 1
        close[key] += not safe[0, list(a)].all()
        subset = [0, *a]
        norms[key] += (t[np.ix_(subset, subset)] ** 2).sum()
    positive = counts > 0
    np.testing.assert_allclose(mass[0], counts / counts.sum())
    np.testing.assert_allclose(amb[0], close / counts.sum())
    np.testing.assert_allclose(size[0, positive], 16 * counts[positive] / norms[positive])
    with pytest.raises(ValueError):
        grouped(t[[0]], mask & False, safe, t[None] ** 2)


def test_permutation_invariance_and_exact_overlap():
    m = sample()

    def draw(menu):
        q, lead = np.where(menu.score == 0)
        mask = selections(menu, q, lead)["all"]
        return process_choice("test", menu, q, lead, np.full(2, 0.5), mask)

    a = draw(m)
    idx = np.arange(7, -1, -1)
    b = draw(Menu(m.score[:, idx], m.group, m.t[:, idx][:, :, idx], m.domain, m.charge, m.fields))
    for level in range(3):
        overlap, *_, d = standardize(a, b, level)
        assert overlap == 1 and d == 0


def test_ordered_threshold_ties_and_no_leader_or_wrong_channel():
    order = np.array([[10, 5, 4, 4, 4, 3, 2, 1]])
    permitted = order < 10
    safe = order != 10
    safe[0, 2] = False
    assert anchor_top3(order, permitted, safe)[0] == pytest.approx(2 / 3)
    menu = sample()
    menu.fields.update(
        formula=np.array([[2, 2, 2, 1, 1, 1, 1, 1]]),
        generated=(order <= 4),
        route=order,
        forward_endpoint=order < 10,
        forward_endpoint_formula=order < 10,
        response_endpoint_skeleton=order < 10,
    )
    out = selections(menu, np.array([0]), np.array([0]))
    assert out["same_channel"].sum() == 1 and out["other_channel"].sum() == 1
    assert not out["unseen"].any()


def test_nearest_size_averages_tied_competitors():
    from scripts.v35.rival_geometry import nearest_energy

    kernel = sample().t.copy()
    kernel[0, 0, 3:7] = kernel[0, 3:7, 0] = 0.35
    profile = nearest_energy(kernel[:, 0], np.arange(8)[None, :] > 0, kernel**2)[0]
    squares = []
    for i in range(3, 7):
        x = [0, 1, 2, i]
        squares.append((kernel[0][np.ix_(x, x)] ** 2).sum())
    assert profile[3] == pytest.approx(16 / np.mean(squares))
    assert np.exp(profile[4]) == pytest.approx(64 / (kernel**2).sum())


def test_assignment_uses_each_component_and_owner_once_before_minimizing_distance():
    from scripts.v35.rival_geometry import distinct_matches

    x = np.array([[0.0], [1.1], [1.2]])
    y = np.array([[0.2], [-0.8], [0.1]])
    ref, obs = distinct_matches(x, y, np.array([0, 1, 1]), np.array([0, 1, 0]))
    assert sorted(zip(ref, obs, strict=True)) == [(0, 1), (1, 0)]
