import numpy as np
import pytest

from casmi.inverse import completion as c
from casmi.inverse import completion_density as d
from casmi.structure.certify import certificate, csr_of
from scripts.discovery import inverse_writer_absent_issue as search


def part(elements, hs):
    labels = np.array(elements) + 4096 + np.array(hs) * c.H
    labels[0] += c.PORT
    ends = np.array([[0, 1], [1, 2]])
    return certificate(labels, *csr_of(3, ends, np.ones(2, np.int64))).astype(np.int32)


def test_observation_weighting_and_orientation():
    # Two distinct cuts on owner 1 together have the same mass as owner 0.
    rows = np.array([[0, 0, 1], [1, 1, 2], [1, 1, 3]])
    marginal, pair, count = d.joint(np.arange(4), rows)
    assert np.isclose(count.sum(), 2)
    assert np.allclose(marginal * np.sqrt(2), [0.5, 1.0, 0.25, 0.25])
    occurrences = dict(zip(pair.tolist(), count.tolist(), strict=True))
    assert occurrences[1] == occurrences[4] == 0.5
    assert occurrences[6] == occurrences[9] == 0.25
    with pytest.raises(ValueError):
        d.joint(np.arange(3), rows)


def test_exact_root_context_is_recovered_on_an_assembled_graph():
    keys = np.stack([part([6, 6, 6], [2, 2, 3]), part([8, 6, 6], [0, 2, 3])])
    lengths = np.full(2, 6)
    contexts = d.classes(keys, lengths)
    fits = np.column_stack((np.arange(8), np.zeros(8, np.int64), np.ones(8, np.int64)))
    coarse, rich = d.fit(contexts, fits)
    contact = d.ratio(contexts[0], contexts[1], coarse, rich)
    assert contact > 1
    assert d.ratio(contexts[1], contexts[0], coarse, rich) == contact
    assert d.ratio(contexts[1], contexts[1], coarse, rich) < 1
    exact = search.certify(keys, lengths, np.array([0, 1, 1]), np.array([1, 0, 1]))
    weights = d.log_density(exact, coarse, rich)
    assert np.allclose(weights[:2], np.log(contact))
    assert (weights[2] < 0).all()
    # An unseen coarse context has no evidence either way.
    assert d.ratio(contexts[1], -contexts[0], coarse, rich) == 1


def test_low_link_and_balance_agree_with_explicit_deletion():
    # Two rings linked by a single, followed by one terminal chain.
    edges = np.asarray([[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 5], [5, 3], [5, 6], [6, 7]])
    bonds = np.ones(len(edges), np.int64)
    off, nbr, index = csr_of(8, edges, np.arange(len(edges)))
    queue = np.empty(8, np.int64)
    seen = np.empty(8, bool)
    for seed in range(8):
        numbers = np.random.default_rng(seed).permutation(8)
        expected = set()
        for i, (u, v) in enumerate(edges):
            c._connected(u, off, nbr, index, i, seen, queue)
            if 3 <= seen.sum() <= 5 and not seen[v]:
                expected.add(tuple(sorted((numbers[u], numbers[v]))))
        assert len(expected) == 1
        got = d.bridges(*csr_of(8, numbers[edges], bonds))
        assert {tuple(sorted(x)) for x in got} == expected
    bonds[3] = 2
    assert not d.bridges(*csr_of(8, edges, bonds))
    with pytest.raises(ValueError):
        d.bridges(*csr_of(9, edges, bonds))


def test_splice_correction_changes_only_fresh_order_and_preserves_total():
    from scripts.discovery import rel_completion_density as issue

    costs = np.array([-12.0, -13.0, 40.0, 39.0])
    change = np.array([[4, -10], [1, -10], [0, -1], [5, -1]])
    fresh = np.array([False, False, True, True])
    result = issue.correction(costs, change, fresh)
    assert np.array_equal(result[~fresh], np.repeat(costs[:2, None], 2, axis=1))
    assert np.allclose(np.exp(result[fresh]).sum(axis=0), np.exp(costs[fresh]).sum())
    assert result[3, 0] > result[2, 0]
    assert np.allclose(result[:, 1], costs)
    assert not issue.correction(costs[:0], change[:0], fresh[:0]).size


def test_grade_factor_order():
    from scripts.discovery import rel_completion_density_grade as judge

    missing = (np.arange(10) % 2) == 1
    counts = np.zeros((10, 2, 3, 5, 2), np.int32)
    counts[:, :, :, 2, 0] = np.array([[1, 0, 2], [25, 3, 4]])
    summary = judge.summarize(
        dict(
            counts=counts,
            missing=missing,
            family=np.arange(10) // 2,
            density=np.zeros((10, 2, 4)),
        )
    )
    assert np.allclose(summary["raw"]["point"], [[0.5, 2 / 3, 0.25, 0.05]] * 4)
