"""Mass conservation and graph-identity controls on tiny lists."""

import numpy as np

from scripts.discovery.complement_allocation import normalization, unique_classes
from scripts.discovery.complement_search import Groups, ordered_triples


def test_normalizer_conserves_each_class_weight():
    left = Groups(np.array([10.0, 10.0, 11.0]), np.zeros(3, np.int64)).rank(np.array([0.1, 0.4, 0.4]))
    right = Groups(np.array([23.0, 23.0, 23.0, 24.0]), np.zeros(4, np.int64)).rank(
        np.array([0.3, 0.3, 0.4, 0.5])
    )
    triples = np.array([[0, 0, 0], [1, 1, 0], [0, 2, 1], [1, 3, 1]])
    e = np.array([2.0, 1.0, 4.0, -2.0])
    z = normalization(left)[triples[:, 0]] + normalization(right)[triples[:, 2]]
    offers = list(ordered_triples(triples, e - z, left, right))
    for i, w in enumerate(e):
        assert np.isclose(sum(np.exp(score) for score, a, k, b in offers if k == i), np.exp(w))
    assert z[-1] == 0


def test_one_per_class_skips_duplicate_first_choice():
    axis = Groups(np.array([2.0, 2.0]), np.zeros(2, np.int64)).rank(np.array([0.1, 0.9]))
    choices = np.array([[0, i, 0] for i in range(180)])
    cache = {(1, i, 1): (i // 18, str(i)) for i in range(180)}
    selected = unique_classes(None, None, choices, -np.arange(180.0), axis, axis, cache)
    assert selected == list(map(str, range(0, 180, 18)))


def test_guard_requires_hits_canonical_rr_and_paired_lower_bound():
    from scripts.discovery.complement_allocation_judge import compare, guard

    scores = {"full_normalized": np.ones(15), "full_native": np.zeros(15), "fixed_native": np.full(15, 0.5)}
    metrics = compare(scores["full_normalized"], scores["full_native"], np.arange(15) % 3)
    assert metrics["clusters"] == 3 and guard(scores, metrics)
    assert not guard(scores, dict(metrics, interval=[0.0, 1.0]))
    scores["full_native"][:11] = 0.2
    assert not guard(scores, metrics)
