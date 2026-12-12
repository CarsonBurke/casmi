"""Independent checks for the overlap-restricted pairwise generated ranker."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import log_softmax

from casmi import usage
from scripts.discovery import rival_order as policy


def evidence(n):
    return dict(length=np.full(n, 20), **{k: -np.arange(n, dtype=float) for k in policy.CANONICAL})


def test_edges_are_ragged_antisymmetric_and_use_only_joint_support():
    route = np.array([0, 0, 1, 0, 1, 1, 1, 1], bool)
    start = np.array([0, 2, 4, 7])
    x = np.zeros((8, 16))
    # V5-only, search-only, shared. All see different inverse features.
    x[4, 2:4] = [1, -2]
    x[5, :2] = [-3, -1]
    x[5, 10:13] = [-4, -3, -2]
    x[6, 4] = 1
    x[:, 6] = -np.arange(8)
    tape = evidence(8)
    tape["length"][5] = 0
    for k in policy.CANONICAL:
        tape[k][5] = np.nan
    d = policy.design(start, route, x, tape)
    np.testing.assert_array_equal(d.left, [4, 4, 5])
    np.testing.assert_array_equal(d.right, [5, 6, 6])
    np.testing.assert_array_equal(d.x[:, 22], [1, 2, 1])
    np.testing.assert_array_equal(d.x[:, -1], [0, -2, 0])
    np.testing.assert_array_equal(d.x[:, 26:31], [[0] * 5, [0] * 5, [-3, -1, -4, -3, -2]])
    np.testing.assert_array_equal(d.x[[0, 2], 16:22], 0)
    np.testing.assert_allclose(d.x[1, 16:22], 0.5 * np.arcsinh(2))
    ix = np.array([0, 1, 2, 3, 6, 5, 4, 7])
    rev = policy.design(start, route, x[ix], {k: v[ix] for k, v in tape.items()})
    np.testing.assert_array_equal(rev.x, -d.x[::-1])


def test_normalization_equals_logit_when_consistent_and_reserves_cycles():
    left, right = np.triu_indices(4, 1)
    values = np.array([500.0, 0, 1000, -1.0])
    log_p = policy.log_strength(4, left, right, values[left] - values[right])
    np.testing.assert_allclose(log_p, log_softmax(values), atol=1.0e-12)
    margin = np.array([-1.0, 0.7, 2.0, -3.0, -2.0, 2.0])
    p = np.exp(policy.log_strength(4, left, right, margin))
    root = np.exp(0.5 * margin)
    assert p.sum() < 0.9
    assert p.sum() - p.sum() ** 2 == pytest.approx(np.sum((p[left] / root - p[right] * root) ** 2))


def test_self_edge_and_orientation_in_loss_gradient():
    first = np.array([0, 1, 3])
    index = np.array([0, 1, 1, 2, 2, 2])
    x = np.arange(18).reshape(6, 3) / 3 - 4.0
    beta = np.array([-1.0, 0.7, 0.3])

    def value(b):
        return policy.objective(b, x, first, index)[0]

    expected = sum(np.log1p(np.exp(-x[index == i] @ beta).sum()) for i in range(3))
    loss, grad = policy.objective(beta, x, first, index)
    assert loss == pytest.approx(expected + 0.5 * beta @ beta)
    np.testing.assert_allclose(grad, approx_fprime(beta, value, 1.0e-7), atol=1.0e-6)


def test_training_purges_receiving_families_and_inactive_rows_and_preserves_absences():
    start = np.arange(0, 24, 3)
    route = np.tile(np.array([0, 1, 1], bool), 8)
    x = np.zeros((24, 16))
    x[:, 6] = np.tile([0, -2, -1], 8)
    truth = np.zeros(24, bool)
    truth[[1, 4, 7, 11, 14, 15, 19]] = True
    family = np.array([0, 1, 0, 3, 4, 5, 6, 7])
    axis = np.array([0, 0, 1, 1, 1, 1, 1, 1])
    active = np.arange(8) != 6
    tape = evidence(24)
    fallback = np.arange(24, dtype=float)
    d = policy.design(start, route, x, tape)
    out, fit = policy.crossfit(d, truth, family, axis, active, fallback)
    assert fit["0"]["purged"] == 1 and fit["0"]["fitted"] == 2
    assert fit["0"]["comparisons"] == 2
    assert fit["0"]["weights"]["rival"]["retrieval"] > 0
    assert out["rival"][1] < out["rival"][2]
    # q2 is a cross-fold sibling, q6 explicitly excluded. Poison both,
    # both receiving labels and the Direct fallback scores as well.
    poison = np.isin(d.owner, [2, 6])
    x[poison, 6] = 500.0
    tape["native"][poison] = -800.0
    truth[[1, 4, 7, 19]] = False
    changed = policy.design(start, route, x, tape)
    updated, fresh = policy.crossfit(changed, truth, family, axis, active, -fallback)
    np.testing.assert_array_equal(out["rival"][[1, 2, 4, 5]], updated["rival"][[1, 2, 4, 5]])
    assert fit["0"] == fresh["0"]
    assert fresh["1"]["fitted"] == 0
    for key in out:
        np.testing.assert_array_equal(updated[key][6:], -fallback[6:])


def test_synthetic_nomination_reversal_and_zero_donor_effect():
    # Training and receiving winners switch nomination. The only pair-common
    # measurement is N, and it favors the winner in every competition.
    n = 32
    start = np.arange(0, n, 2)
    family = np.arange(n // 2)
    folds = family >= 8
    x = np.zeros((n, 16))
    x[::2, 2] = 1
    truth = np.arange(n) % 2 == np.repeat(folds, 2)
    tape = evidence(n)
    tape["native"] = np.where(truth, -5.0, -6.0)
    tape["free"][:] = tape["prior"][:] = -20.0
    d = policy.design(start, np.ones(n, bool), x, tape)
    out, _ = policy.crossfit(d, truth, family, folds, np.ones_like(folds), np.zeros(n))
    assert (out["rival"][truth] > out["rival"][~truth]).all()
    assert (out["raw"][truth] < out["raw"][~truth]).all()
    assert (out["shared"][truth] == out["shared"][~truth]).all()


def test_invalid_support_flags_and_missing_values_rejected():
    route = np.ones(3, bool)
    x = np.zeros((3, 16))
    x[0, [2, 4]] = 1
    with pytest.raises(ValueError, match="nomination"):
        policy.design([0], route, x, evidence(3))
    x[0, 4] = 0
    tape = evidence(3)
    tape["length"][0] = 0
    with pytest.raises(ValueError, match="likelihood"):
        policy.design([0], route, x, tape)
    print(usage.process())


def test_unsupported_native_never_gets_credit_via_padding():
    from types import SimpleNamespace

    from scripts.discovery.rival_order_grade import paid_rank, ranked_native

    menu = SimpleNamespace(start=np.array([0, 3]))
    keys = np.array([char * 14 for char in "ABCAB"])
    native = np.array([-8.0, np.nan, -8.0, np.nan, np.nan])
    nslot, issued = ranked_native(menu, keys, native)
    assert nslot[1] < nslot[0] and np.isfinite(nslot).all()
    assert issued[0, :3].tolist() == ["A" * 14, "C" * 14, ""]
    assert (issued[1] == "").all()
    assert paid_rank(issued, keys[[2, 4]]).tolist() == [2, 0]
    print(usage.process())
