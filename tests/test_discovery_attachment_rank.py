import numpy as np

from casmi.structure.certify import certificate, csr_of
from scripts.discovery import attachment_rank_evidence as ions
from scripts.discovery import attachment_rank_graph as graph
from scripts.discovery import attachment_rank_split as split
from scripts.discovery.far_proposer_grammar import SITE


def rooted(labels, ends, idx):
    label = np.array([(16 << 8) | (h << 4) for h in labels])
    label[idx] = (label[idx] - 16) | SITE
    bond = np.ones(len(ends), np.int64)
    return certificate(label, *csr_of(len(labels), np.array(ends), bond)).astype(np.uint32).tobytes()


def test_site_positions_invariant_under_original_root():
    raw = [rooted([3, 2, 2, 3], [(0, 1), (1, 2), (2, 3)], i) for i in range(4)]
    cap = graph.unmark(raw[0])
    assert all(graph.unmark(r) == cap for r in raw)
    keys, roots, labels, ends, kind = graph.sites(*cap)
    assert len(keys) == 2 and set(raw) == set(keys)
    prior = graph.topology(labels, ends, kind, roots, 16 << 8)
    assert len(np.unique(prior, axis=0)) == 2
    shift = graph.formula(np.array([(16 << 8) | (3 << 4)]), True)
    masses, masks, equal = graph.options(labels, ends, kind, roots, shift)
    assert equal and len(masses) == len(masks)  # Pentane isomers both admit C1..C4.
    oxygen = graph.formula(np.array([(16 << 8) | (1 << 4) | 3]), True)
    assert not graph.options(labels, ends, kind, roots, oxygen)[2]


def test_fragments_include_internal_and_ring_pieces_only_at_two():
    raw = rooted([3, 2, 2, 3], [(0, 1), (1, 2), (2, 3)], 0)
    _, _, labels, ends, kind = graph.sites(*graph.unmark(raw))
    rows = graph.pieces(labels, ends, kind)
    assert np.bincount(rows[:, 1]).tolist() == [6, 3]
    ring = np.array([(0, 1), (1, 2), (2, 3), (3, 0)])
    parts = graph.pieces(labels, ring, np.ones(4, np.int64))
    assert np.bincount(parts[:, 1]).tolist() == [0, 12]
    assert len(set(parts[:, 0])) == 12


def test_witnesses_union_ambiguities_before_voting():
    mz = np.array([100.0, 100.0 + ions.OFF_MASS])
    off = np.searchsorted(mz, np.arange(2015) / 20.0)
    obs = mz, np.array([[1.0, 0.5], [0.1, 0.2]]), np.zeros(2, np.int64), off
    mask = np.array([[1, 0, 1, 1], [1, 0, 1, 1], [2, 0, 0, 0]])
    a = ions.evidence(2, np.full(3, 100.0), mask, obs)
    assert a[0, 0, 0] == a[1, 0, 0]
    assert a[0, 0, 1] > a[0, 1, 1] > a[0, 2, 1]
    assert a[0, 0, 4] > a[1, 0, 4] and a[0, 0, 7] == 0


def test_family_links_transitive_and_indivisible():
    f = split.Components(7)
    f.common([["a"], ["b"], ["b", "a"], [""], [""], ["c"], ["d"]])
    group = f.ids()
    assert group.tolist() == [0, 0, 0, 3, 4, 5, 6]
    fold = split.balance(group, list("abcdefg"))
    assert len(set(fold[:3])) == 1 and len(set(fold)) == 4


def test_choice_probabilities_and_owner_balancing():
    from scripts.discovery import attachment_rank_fit as fit

    counts = np.array([2, 3, 2])
    owner = np.array([0, 0, 1])
    target = np.array([1, 0, 0])
    x = np.array([[0.0], [1.0], [2.0], [0.0], [-1.0], [3.0], [2.0]])
    beta, _ = fit.train(x, counts, owner, target)
    assert beta[0] > 0
    assert fit.owner_weights(owner).tolist() == [0.5, 0.5, 1.0]
    first = fit.score(x, counts, beta)
    second = fit.score(x + np.repeat([1e4, 5.0, -2.0], counts)[:, None], counts, beta)
    np.testing.assert_allclose(first, second, atol=1e-10)
    labels = fit.labels(first, counts, target)
    assert labels["top1"].tolist() == [1.0, 1.0, 1.0]
    null = fit.labels(np.zeros_like(first), counts, target)
    np.testing.assert_allclose(null["rr"], [0.75, (1 + 0.5 + 1 / 3) / 3, 0.75])


def test_listwise_direction_does_not_depend_on_presentation():
    from scripts.discovery import attachment_rank_fit as fit

    counts = np.array([3, 2])
    owner = np.arange(2)
    x = np.array([[0.0, 1.0], [1.0, 2.0], [-1.0, 3.0], [3.0, 2.0], [1.0, 1.0]])
    beta, _ = fit.train(x, counts, owner, np.array([2, 0]))
    flipped, _ = fit.train(x[[2, 1, 0, 4, 3]], counts, owner, np.array([0, 1]))
    np.testing.assert_allclose(beta, flipped, atol=1e-7)


def test_suggestions_refuse_singletons_mixed_groups_and_confident_overrides():
    import pytest

    from scripts.discovery.attachment_rank_score import Choice

    cell = (b"a", b"b", b"c")
    scores = np.array([0.0, 1.0, 2.0])
    votes = Choice(cell, np.zeros(3), scores, False)
    assert votes.suggestion(cell[:2]) == b"b"
    assert votes.suggestion(cell[:1]) is None
    assert Choice(cell, np.zeros(3), scores, True).suggestion(cell) is None
    assert Choice(cell, -10 * scores, scores, False).suggestion(cell) is None
    with pytest.raises(ValueError, match="mixed attachment classes"):
        votes.suggestion([b"c", b"x"])
