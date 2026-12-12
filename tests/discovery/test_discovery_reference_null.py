from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.discovery import reference_null_event as event
from scripts.discovery import reference_null_expand as geometry
from scripts.discovery import reference_null_fit as fit
from scripts.discovery import reference_null_issue as issue


def menu(pos, energy):
    p = np.asarray(pos, dtype=np.int64)
    return SimpleNamespace(positions=p, scores=np.asarray(energy, dtype=float), sid=p + 100, groups=p % 3)


def test_source_reversal_does_not_reuse_singletons_or_acquisitions():
    who = np.array([0, 0, 0, 1, 1, 1, 2, 3])
    src = np.array([4, 4, 1, 2, 0, 2, 3, 3])
    held, chosen, selected, many = fit.reverse(who, src, False)
    np.testing.assert_array_equal(chosen, [0, 1])
    np.testing.assert_array_equal(held, [4, 2, 3, 3])
    np.testing.assert_array_equal(selected, [0, 1, 3, 5])
    np.testing.assert_array_equal(many, [True, True, False, False])


def test_physical_priority_product_then_full_then_late():
    old = {
        k: SimpleNamespace(positions=np.array([p]), sid=np.asarray([p]) + 100)
        for k, p in zip(geometry.POLICIES, ([8, 10], [9, 8], [4, 9]), strict=True)
    }
    pos = np.array([4, 7, 8, 9])
    spans = SimpleNamespace(position=pos, sid=pos + 100)
    np.testing.assert_array_equal(geometry.recover(old, spans), [4, -1, 0, 2])
    with pytest.raises(ValueError, match="representatives"):
        geometry.recover(old, SimpleNamespace(position=pos, sid=pos + 101))


def test_tile_reassembly_reuses_all_shared_positions():
    q = np.array([0, 0, 0, 0, 2, 2])
    s = SimpleNamespace(query=q, sid=np.array([1, 2, 3, 4, 5, 6]), prior=np.array([-1, 1, -1, -1, -1, 5]))
    ctrl = np.array([[100, 0, 0], [200, 0, 0], [300, 0, 0]])
    tile, requested = geometry.tiles(s, s.prior, ctrl)
    s.tile = tile
    np.testing.assert_array_equal(tile, [0, 0, 2])
    np.testing.assert_array_equal(requested, [[100, 1, 3], [100, 4, -1], [300, 5, -1]])
    sid, invert = np.unique(requested, return_inverse=True)
    v = SimpleNamespace(sid=sid, source=SimpleNamespace(index=invert.reshape(requested.shape)))
    old = {k: ctrl.astype(float) for k in geometry.POLICIES}
    values = np.where(requested >= 0, requested, 0).astype(np.float32)
    z, check = event.splice(s, v, old, values)
    np.testing.assert_array_equal(z, [1, 0, 3, 4, 5, 0])
    assert check["control"] == 3 and check["reused"] == 2
    values[2, 0] += 1.0
    with pytest.raises(ValueError, match="anchor"):
        event.splice(s, v, old, values)


def test_conditional_distribution_keeps_unrepresented_identity_mass():
    w = np.log(np.ones(4) / 4)
    observed = np.log([0.9, 0.1, 0.4])
    prior = issue.normalized(w, observed, np.array([1, 2, 1]))
    np.testing.assert_allclose(np.exp(prior), [0.25, 0.45, 0.05, 0.25])


def test_no_reference_is_the_signed_baseline():
    m = menu([8, 4], [3.0, 1.0])
    unmeasured = menu([], [])
    out = issue.decision(m, m, unmeasured, np.empty(0, int), np.empty((0, 3)))
    assert tuple(out) == issue.ARMS
    for menu_, z in out.values():
        np.testing.assert_array_equal(z, m.scores)
        np.testing.assert_array_equal(menu_.positions, m.positions)


def test_disjoint_pre_cut_insertion_and_synchronized_late():
    a = menu([5, 8], [1, 2])
    b = menu([5, 9], [3, 0])
    x = menu([5, 12, 14], [1, 4, 3])
    mapping = np.array([1, 0, 0])
    lr = np.log(np.array([[50, 1, 1], [20, 1, 1]]))
    out = issue.decision(a, b, x, mapping, lr)
    union, score = out["all"]
    np.testing.assert_array_equal(union.positions, [8, 12, 5])
    z = logsumexp(union.scores)
    expected = np.exp(union.scores - z) + np.array([0.0, 25.0, 10.0]) / 24
    np.testing.assert_allclose(np.exp(score - z), expected)
    late, late_values = out["late"]
    np.testing.assert_array_equal(late.positions, [5, 8])
    assert late_values[0] == score[-1]
    assert late_values[1] == score[0]
    x.scores[0] += 1
    with pytest.raises(ValueError, match="mismatched"):
        issue.decision(a, b, x, mapping, lr)
