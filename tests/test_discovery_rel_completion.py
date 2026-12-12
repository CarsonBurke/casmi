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
        l, e, order, root = c.graph(code)
        assert np.sum((l >> 13) & 31) == 7
        assert (np.bincount(e.ravel(), minlength=3) + (np.arange(3) == root) + ((l >> 13) & 31) == 4).all()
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
