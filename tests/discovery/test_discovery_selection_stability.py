from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse.path_marginal import prices
from scripts.discovery import observed_transfer_grade as grade
from scripts.discovery import selection_stability as study


def test_sparse_preserves_reference_and_rejects_another_audit():
    sid = np.array([[10, 20, 30, 40], [9, 8, -1, -1]])
    take = np.array([[-1, 2, -1, -1], [1, 0, -1, -1]])
    owner, slot = study.inputs.selected(sid, take, width=2)
    old = np.arange(16, dtype=np.float32).reshape(2, *sid.shape)
    additional = np.full((2, *slot.shape), -1, np.float32)
    additional[:, 0, 1] = old[:, 0, 2] + 1e-5
    proof = dict(stable=study.sha(old[:, [0], [2]]), projected=study.sha(additional[:, [0], [1]]))
    z = study.splice(old, take, owner, slot, additional, sid, proof)
    assert np.array_equal(z[:, 0, 1], old[:, 0, 2])
    assert np.array_equal(z[:, 1, :2], old[:, 1, [1, 0]])
    assert not z[:, sid < 0].any()
    assert (z[:, (take < 0) & (sid >= 0)] == -1).all()
    additional[:, 0, 1] -= 1e-5
    with pytest.raises(ValueError, match="control audit"):
        study.splice(old, take, owner, slot, additional, sid, proof)


def fixture():
    groups = np.array([[5, 8, 5, 4], [5, 8, 2, -1], [-1, -1, -1, -1], [2, 2, 5, 6]])
    scores = np.array(
        [[5.0, 5.00005, 4.999, 5.005], [2.0, 2.0, 2.0, 0.0], [0.0] * 4, [0.0, 0.001, 0.002, 0.001]]
    )
    fresh = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], bool)
    target = np.array([1, 0, 4, 0])
    mix = np.zeros_like(scores)
    mix[3] = [0.001, -0.001, 0, 0]
    return groups, scores, fresh, target, mix


def credits(groups, scores, target):
    menu = SimpleNamespace(sid=groups, groups=groups)
    y = grade.outcome(menu, target, scores)
    return np.column_stack([y[k] for k in ("rr", "first", "paid")])


def test_null_radius_is_exact_with_ties_and_missing():
    groups, scores, fresh, target, mix = fixture()
    base = prices(groups, scores, np.stack((np.zeros_like(mix), mix)))
    lo, hi = study.bounds(groups, base, target, fresh, 0, nominal=scores, mix=mix)
    np.testing.assert_array_equal(lo, hi)
    np.testing.assert_array_equal(lo, credits(groups, base, target))


def test_uniform_box_contains_all_adversarial_corners():
    groups, scores, fresh, target, mix = fixture()
    width = 0.001
    base = prices(groups, scores, np.stack((np.zeros_like(mix), mix)))
    a, b = study.bounds(groups, base, target, fresh, width, nominal=scores, mix=mix)
    u, v = study.bounds(groups, scores, target, fresh, width)
    for xyz in product((-width, width), repeat=2 * fresh.sum()):
        changes = np.zeros((2, *groups.shape))
        changes[:, fresh] = np.reshape(xyz, (2, -1))
        changes[1] += mix
        z = credits(groups, prices(groups, scores, changes), target)
        y = credits(groups, scores + changes[0], target)
        assert (a <= z).all() and (z <= b).all()
        assert (u <= y).all() and (y <= v).all()
