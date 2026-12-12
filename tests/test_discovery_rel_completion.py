"""Port, atom conservation and intervention tests for conditional completion."""

import numpy as np
import pytest

from casmi.inverse import completion as c
from casmi.structure.certify import BOND_LABELS, certificate, csr_of
from scripts.discovery import inverse_writer_absent_issue as issue
from scripts.discovery import inverse_writer_bits as bits


def fragment(elements, hydrogen, port, edges, *, ring=False):
    labels = np.asarray(elements) + 4096 + np.array(hydrogen) * c.H
    labels[port] += c.PORT
    if ring:
        labels += c.RING
    return certificate(labels, *csr_of(len(labels), np.asarray(edges), np.ones(len(edges), np.int64))).astype(
        np.int32
    )


def examples():
    return (
        fragment([6, 6, 8], [3, 2, 0], 2, [(0, 1), (1, 2)]),
        fragment([6, 6, 6], [2, 2, 3], 0, [(0, 1), (1, 2)]),
        fragment([6, 6, 6], [3, 1, 3], 1, [(0, 1), (1, 2)]),
    )


def test_open_port_exchange_preserves_inventory_valence_and_retained_half():
    a, b, d = examples()
    labels, edges, order, port = c.graph(b)
    choices = c.repairs(labels, edges, order, port, True)
    assert len(choices) > 2
    codes = [c.trial(labels, edges, order, port, m) for m in choices]
    table = np.stack([a, b, d, *codes])
    exact = issue.certify(
        table,
        np.full(len(table), len(a)),
        np.zeros(len(table) - 1, np.int32),
        np.arange(1, len(table), dtype=np.int32),
    )
    assert not np.array_equal(exact[0], exact[1])
    assert np.any((exact[2:] == exact[1]).all(axis=1))
    for code in codes:
        lab, e, order, root = c.graph(code)
        assert np.sum((lab >> 13) & 31) == 7
        assert (np.bincount(e.ravel(), minlength=3) + (np.arange(3) == root) + ((lab >> 13) & 31) == 4).all()
        assert (order == 1).all()
        assert np.array_equal(bits.stitch(a, code)[0][:3], bits.stitch(a, b)[0][:3])


def test_blind_scores_ignore_root_but_conditioning_reverses_preference():
    a, b, d = examples()
    query = np.random.default_rng(3).standard_normal(2048).astype(np.float32)
    residual = np.stack((b, d))
    lengths = np.array([len(b), len(d)], np.int32)
    names, sizes, x = c.rank_residuals(a, residual, lengths, 1, query)
    labels, _, y = c.rank_residuals(b, residual, lengths, 1, query)
    _, _, z = c.rank_residuals(c.METHYL.copy(), residual, lengths, 1, query)
    assert np.array_equal(names, labels) and np.all(sizes == len(b))
    assert np.array_equal(y[:, 1], x[:, 1]) and np.array_equal(x[:, 1], z[:, 0])
    assert np.any(y[:, 0] != x[:, 0])
    assert np.isfinite(x).all()
    # Construct evidence that rewards exactly the crossing environment of A–B.
    # A change of root should reverse preference for some shared observation.
    witnesses = np.random.default_rng(7).standard_normal((36, 2048)).astype(np.float32)
    assert any(
        (
            np.diff(c.rank_residuals(a, residual, lengths, 0, q)[-1][:, 0])
            * np.diff(c.rank_residuals(b, residual, lengths, 0, q)[-1][:, 0])
        )[0]
        < 0
        for q in witnesses
    )


def test_ring_bonds_stay_intact_and_missing_attachment_rejected():
    ring = fragment([6, 6, 6], [1, 2, 2], 0, [(0, 1), (1, 2), (0, 2)], ring=True)
    assert all(m[0] < 0 for m in c.repairs(*c.graph(ring), True))
    assert ((ring[4:] % BOND_LABELS) == 1).all()
    with pytest.raises(ValueError):
        c.graph(ring & ~c.PORT)


def test_budget_keeps_one_slot_per_graph_and_skips_unspent():
    from scripts.discovery import rel_completion as api

    a, b, d = examples()
    key = np.stack([a, b, d])
    lengths = np.full(len(key), len(a))
    baseline = issue.certify(key, lengths, np.array([0, 1, 2, 0]), np.array([0, 1, 2, 1]))
    order = np.array([0, 1, 3, 2])
    # First unspent graph repeats a prefix. Unequal orders can spend the remaining slot differently.
    tables = [(key, lengths, np.array([[0, 1], [-1, -1], [1, 0]]))]
    arms, new, probes, fill = api.complete(baseline, order, tables)
    assert arms.tolist() == [[0, 1, 3, -1], [0, 1, 3, 2], [0, 1, 3, -1]]
    assert probes == 2 and len(new) == 1 and fill == [0, 1, 0]
    expected = issue.certify(key, lengths, np.array([0]), np.array([2]))
    assert expected[0].tobytes() == new[0][0]
    zero, new, n, _ = api.complete(baseline[:0], order[:0], [])
    assert zero.shape == (3, 0) and not n and not new


def test_different_donor_witness_and_inventory():
    from scripts.discovery import inverse_writer_absent as wide
    from scripts.discovery import rel_completion as api

    a, b, d = examples()
    keys = np.stack([a, b, d])
    lex = dict(
        key=keys,
        length=np.full(3, len(a)),
        freq=np.array([1, 1, 2]),
        inventory=np.stack([api.inventory(k) for k in keys]),
        source=np.array([0, 0, 0]),
    )
    post = api.Postings.build(lex, wide.shape_index(lex["inventory"]))
    assert post.donors(lex, a, api.inventory(b), np.ones(3)).tolist() == [2]
    selected = api.roots(lex, np.array([[0, 1]]), np.array([1.0]))
    assert {first.tobytes() for first, _ in selected} == {a.tobytes(), b.tobytes()}
    assert len(selected) == 2


def test_query_evidence_is_read_only_for_the_paid_prefix():
    from scripts.discovery import inverse_writer_absent as wide
    from scripts.discovery import rel_completion as api

    a, b, d = examples()
    keys = np.stack([a, b, d])
    lex = dict(
        key=keys,
        length=np.full(3, len(a)),
        freq=np.full(3, 2),
        inventory=np.stack([api.inventory(k) for k in keys]),
        source=np.arange(3),
    )
    index = wide.shape_index(lex["inventory"])
    post = api.Postings.build(lex, index)
    cap = np.array([0.0, 1.0, 2.0])
    observed = []
    formula = api.inventory(b) * 2
    pairs = np.asarray(next(wide.pairs(index, [formula])), np.int64)
    exact = issue.certify(keys, lex["length"], np.array([1, 1, 2]), np.array([1, 2, 2]))
    original = exact[np.argsort(api.keyview(exact))]

    def read_prefix(ids):
        observed.append(ids)
        return np.arange(len(ids), dtype=np.float32)

    result, _, stats = api.search_owner(
        lex, index, post, pairs, original, formula, cap, read_prefix, np.zeros(2048)
    )
    assert result.shape == (3, 3)
    assert len(observed) == 1 and len(observed[0]) == stats[0] == 3


def test_signed_extra_slots_remain_owner_private_and_disjoint():
    from scripts.discovery import rel_completion_issue as issue
    from scripts.discovery import rel_completion_prices as scorer

    ptr = np.array([0, 2, 4])
    extra = np.array([0, 1, 2])
    slots = np.array([[1, -1, 2, -2], [1, 0, 3, 2], [0, -1, 2, -2]])
    issue.check(slots, ptr, extra)
    out = scorer.materialize(slots, np.array([1.0, 2.0, 3.0, 4.0]), np.array([8.0, 9.0]))
    assert out.tolist() == [[2, 8, 3, 9], [2, 1, 4, 3], [1, 8, 3, 9]]
    for bad in (1, -2, 2, -3):
        changed = slots.copy()
        changed[0, 1] = bad
        with pytest.raises((ValueError, RuntimeError, AssertionError)):
            issue.check(changed, ptr, extra)


def test_joint_intervals_use_all_arms_and_whole_families():
    from scripts.discovery import rel_completion_grade as judge

    # Every family has one indexed and one missing outcome, so a paired
    # resample retains the entire support of both strata.
    missing = np.arange(10) % 2 == 1
    counts = np.zeros((10, 4, 5, 2), np.int32)
    counts[:, :, 2, 0] = 25
    counts[missing, 1, 2, 0] = 0
    counts[~missing, 0, 2, 0] = 1
    audit = np.zeros((10, 4, 5))
    audit[missing, 1, 2] = 1
    out = judge.compare(
        dict(
            counts=counts,
            missing=missing,
            family=np.arange(10) // 2,
            feasible=missing,
            audit=audit,
            owners=np.arange(10),
        )
    )
    assert np.allclose(out["rr"]["point"][:2], [[-0.5, 0, 0], [1, 1, 1]])
    assert np.allclose(out["rr"]["point"][3], [-0.275, 0.15, 0.15])
    assert out["reach"]["point"] == [1, 1, 1]
    assert out["cases"]["conditioned"]["gains"] == 5
