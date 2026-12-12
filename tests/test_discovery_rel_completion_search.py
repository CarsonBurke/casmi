from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rel_completion_search as search


def test_formula_embargo_all_siblings_and_reproducibility():
    bank = SimpleNamespace(
        owners=np.arange(11, dtype=np.int32), group=np.array([1, 2, 1, 0, 4, 3, 0, 1, 1, 3, 2])
    )
    ix, eligible = search.select(bank, np.array([2, 3]), 3)
    keep, _ = search.select(bank, np.array([3, 2]), 3)
    assert np.array_equal(ix, keep) and eligible == 5
    assert not np.isin(bank.group[ix], [0, 1]).any()
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        search.select(bank, np.array([2, 3]), 6)


def test_pair_law_matches_literal_unordered_actions():
    from casmi.inverse.completion_search import partition
    from scripts.discovery.inverse_writer_absent_issue import BASE, best

    off = np.array([0, 4, 7, 11, 12, 13])
    order = np.array([0, 12, 1, 3, 2, 4, 5, 6, 11, 7, 8, 9, 10])
    source = np.array([2, 2, 2, 0, 2, 2, 1, 0, 1, 3, 3, 0, 1])
    freq = np.array([1, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 2, 3])
    prices = np.array([1, 0.5, 0.5, 0, 0.1, 0.2, 0.5, -0.5, 0, 0, 0, 0.5, 0.2], np.float32)
    for pairs in ([(0, 1), (2, 2), (3, 4)], [(0, 0)], [(3, 3)], [(3, 4)], []):
        weights = {}
        for x, y in pairs:
            for a in order[off[x] : off[x + 1]]:
                for b in order[off[y] : off[y + 1]]:
                    if source[a] != source[b] or freq[a] > 1 or freq[b] > 1:
                        weights[int(min(a, b)) * BASE + int(max(a, b))] = np.exp(
                            float(prices[a]) + float(prices[b])
                        )
        args = np.array(pairs, np.int64).reshape(-1, 2), off, order, source, freq, prices
        z, count = partition(*args, 4)
        assert count == len(weights)
        assert z == pytest.approx(sum(weights.values()), abs=1e-13)
        assert best(*args, False, 5).tolist() == sorted(weights, key=lambda k: (-weights[k], k))[:5]


def test_unique_retained_routes_and_duplicate_invariance():
    from casmi.inverse.completion_search import consolidate

    args = np.array([1, 2, 3]), np.array([7, 7, 2]), np.array([0.2, 0.4, 0.3])
    slots, mass = consolidate(*args)
    assert slots.tolist() == [2, 7]
    np.testing.assert_allclose(mass, [[0.3, 0.3, 1], [0.4, 0.6, 2]])
    slots2, mass2 = consolidate(*(v[[2, 0, 1, 2, 1, 1]] for v in args))
    np.testing.assert_array_equal(slots2, slots)
    np.testing.assert_array_equal(mass2, mass)
    with pytest.raises(ValueError):
        consolidate(np.array([0, 0]), np.array([0, 1]), np.array([0.1, 0.1]))
    with pytest.raises(ValueError):
        consolidate(np.array([0, 1]), np.array([0, 1]), np.array([0.7, 0.8]))


def test_preserve_unexposed_probability():
    from casmi.inverse.completion_trace import allocate

    known = np.log([0.25, 0.75])
    unseen = np.log([0.4, 0.6])
    a = allocate(known, unseen, 0.2, 0.25)
    np.testing.assert_allclose(np.exp(a), [0.2, 0.6, 0.02, 0.03])
    np.testing.assert_allclose(np.exp(allocate(known, np.empty(0), 0.2, 0)), [0.2, 0.6])
    with pytest.raises(ValueError):
        allocate(known, unseen, 0.2, 0)


def test_bridge_h_exchange_exact_and_no_mutation():
    from casmi.inverse.completion_trace import related
    from casmi.structure.certify import atom_label, certificate, csr_of

    # n-butane to isobutane. Atom 3 attaches to 1, atom 2 gains H.
    z = np.zeros(4, np.int64)
    labels = atom_label(z + 6, z, np.array([3, 2, 2, 3]), z, z)
    edges = np.array([[0, 1], [1, 2], [2, 3]], np.int64)
    bonds = np.ones(3, np.int64)

    def row(a, b):
        code = certificate(a, *csr_of(4, b, bonds))
        return np.r_[code, len(code)].astype(np.int32)

    branched = np.array([[0, 1], [1, 2], [1, 3]], np.int64)
    original = row(labels, edges)
    shifted = atom_label(z + 6, z, np.array([3, 1, 3, 3]), z, z)
    assert related(labels, edges, bonds, row(shifted, branched)) == (False, True)
    assert related(labels, edges, bonds, row(labels, branched)) == (False, False)
    assert related(labels, edges, bonds, original)[0]
    np.testing.assert_array_equal(row(labels, edges), original)
