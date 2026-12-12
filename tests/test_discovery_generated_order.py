"""Generated-only position permutation contracts and independently brute-forced ceiling."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import softmax

from casmi import metric, usage
from scripts.discovery import generated_order, system_grade
from scripts.discovery import generated_order_grade as grade


def fixture(sizes):
    sizes = np.array(sizes)
    start = sizes.cumsum() - sizes
    owner = np.repeat(np.arange(len(sizes)), sizes)
    menu = SimpleNamespace(
        start=start,
        owner=owner,
        x={"direct": np.zeros((len(owner), 1))},
        outside={"direct": np.ones((len(sizes), 1))},
        fallback=np.full(len(owner), np.nan),
    )
    keys = np.array(
        ["A" * 12 + chr(65 + j // 26) + chr(65 + j % 26) for j in np.arange(len(owner)) - start[owner]]
    )
    return menu, keys


def test_tie_slot_order_survives_key_replacement():
    menu, keys = fixture([3])
    route = np.array([1, 0, 1], bool)
    z = np.array([1.0, 1.0, -1.0])
    new = np.array([0.0, np.nan, 3.0])
    a, issued, check = grade.positions(menu, keys, route, z, new, np.ones(1, bool))
    assert a.order.tolist() == [2, 1, 0]
    assert check["cross_source_tied_pairs"] == check["naive_sort_owners_different"] == 1
    assert issued[0, 1] == keys[1] and system_grade.order(menu.start, keys, a.logits)[0, 0] == keys[1]
    truth = np.array([0, 1, 0], bool)
    for score in (z, a.logits):
        assert metric.grouped_rr(menu.start, truth, score)[0] == pytest.approx(0.75)
    upper, rank = grade.ceiling(menu, truth, route, z, a.direct)
    assert upper[0] == 0.75 and rank[0] == 2


def test_tail_competitors_remain_eligible_and_sources_stay_exact():
    menu, keys = fixture([27, 3, 2])
    z = -np.arange(len(keys), dtype=float)
    route = np.zeros(len(keys), bool)
    route[[0, 24, 26, 30, 31]] = True
    score = z.copy()
    score[26] = 100.0
    score[30] = score[31] = -1.0
    a, issued, _ = grade.positions(menu, keys, route, z, score, np.ones(3, bool))
    assert issued[0, 0] == keys[26]
    assert issued[0, 24] == keys[0]
    np.testing.assert_array_equal(a.order[27:], np.arange(27, len(keys)))
    np.testing.assert_array_equal(route[a.order], route)
    np.testing.assert_array_equal(a.logits[a.order], z)
    neutral = generated_order.assign(menu.start, keys, route, z, z)
    np.testing.assert_array_equal(neutral.order, neutral.direct)
    np.testing.assert_array_equal(neutral.logits, z)


def test_upper_matches_exhaustive_generated_assignments_with_tolerance_and_missing():
    menu, keys = fixture([27, 4, 3])
    route = np.zeros(len(keys), bool)
    route[[22, 24, 25, 26, 27, 29, 30]] = True
    z = -np.arange(len(keys), dtype=float)
    z[24:27] = [-24.0, -24.0, -24.0001]
    z[27:31] = [1.0, 1.0, 1.0 - 3e-6, 1.0 - 8e-6]
    truth = np.zeros(len(keys), bool)
    truth[[26, 29]] = True
    order = generated_order.assign(menu.start, keys, route, z, z)
    bound, rank = grade.ceiling(menu, truth, route, z, order.direct)
    np.testing.assert_array_equal(rank, [23, 1, 0])
    brute = np.zeros(3)
    for q in range(3):
        moving = np.flatnonzero(route & (menu.owner == q))
        for perm in permutations(moving):
            new = z.copy()
            new[moving] = z[list(perm)]
            rr = np.nan_to_num(metric.grouped_rr(menu.start, truth, new))
            brute[q] = max(brute[q], rr[q])
    np.testing.assert_allclose(bound, brute, rtol=0, atol=1e-14)


def test_probability_preservation_with_and_without_outside():
    menu, keys = fixture([3, 2, 2])
    axis = np.array([0, 1, 0])
    route = np.array([0, 1, 1, 0, 0, 1, 1], bool)
    z = np.array([2.0, 3.0, -1.0, 0.0, 1.0, 1.0, 2.0])
    updated = generated_order.assign(menu.start, keys, route, z, -z)
    weights = {str(fold): {"weights": {"direct": [0.0, 0.5 + fold]}} for fold in range(2)}
    before = grade.probabilities(menu, route, z, axis, weights)
    post = grade.probabilities(menu, route, updated.logits, axis, weights)
    for name in before:
        np.testing.assert_allclose(before[name], post[name], rtol=0, atol=1e-14)
    for q in range(3):
        keep = menu.owner == q
        posterior = softmax(np.r_[z[keep], axis[q] + 0.5])
        assert before["given_menu"][q] == pytest.approx(softmax(z[keep])[route[keep]].sum())
        assert before["generated"][q] == pytest.approx(posterior[:-1][route[keep]].sum())
        assert before["outside"][q] == pytest.approx(posterior[-1])


def test_refuses_duplicate_or_unsupported_input():
    menu, keys = fixture([2])
    z = np.array([0.0, 1.0])
    gen = np.ones(2, bool)
    for cols in ((keys[[0, 0]], gen, z, z), (keys, gen, z, z * np.nan), (keys, gen.astype(int), z, z)):
        with pytest.raises(ValueError):
            generated_order.assign(menu.start, *cols)
    print("fixture usage", usage.process())
