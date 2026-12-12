"""Fixed-coefficient accounting, intervention invariants and before/after ordering."""

from itertools import permutations

import numpy as np
import pytest

from casmi.metric import grouped_rr
from scripts.discovery import inverse_mechanism as inv
from scripts.discovery import inverse_mechanism_crossings as cross
from scripts.discovery.choice_model import Menu


def test_rank_allocation_matches_all_orders_including_missing_and_cutoff_ties():
    starts = np.array([0, 3, 5])
    y = np.zeros(32, bool)
    y[[0, 5]] = True
    base = np.r_[1.0, 1.0, 2.0, 0.0, 3.0, 0.0, np.ones(24), 0.0, -0.5]
    changes = np.zeros((32, 4))
    changes[0] = [2, -1, 2, -2]
    changes[5] = [-2, 2, -0.2, 0.1]
    changes[3] = 10
    v, effect = inv.rank_accounting(starts, y, base, changes)
    assert v[2, 0] == pytest.approx(0.5 / 25)
    np.testing.assert_allclose(v[1], 0)
    expected = np.zeros_like(effect)
    for order in permutations(range(4)):
        s = base.copy()
        before = np.nan_to_num(grouped_rr(starts, y, s))
        for k in order:
            s += changes[:, k]
            after = np.nan_to_num(grouped_rr(starts, y, s))
            expected[:, k] += (after - before) / 24
            before = after
    np.testing.assert_allclose(effect, expected, atol=1e-12)


def test_channel_substitution_preserves_donor_mass_and_receiver_order_even_for_pure_groups():
    start = np.array([0, 5, 7])
    generated = np.array([True, False, False, True, False, True, True, False])
    base = np.array([2001.0, 1998, 2003, 2000, 2002, 3, 1, 0])
    direct = np.array([-1.0, -2, 2, 3, 0, -1, 1, 9])
    shift = inv.channel_shift(start, generated, base, direct)
    for i, j in zip(start, [5, 7, 8], strict=True):
        for flag in [True, False]:
            idx = np.flatnonzero(generated[i:j] == flag) + i
            if not idx.size:
                continue
            assert np.ptp(shift[idx]) == 0
            assert np.logaddexp.reduce((direct - shift)[idx]) == pytest.approx(np.logaddexp.reduce(base[idx]))
            assert np.logaddexp.reduce((base + shift)[idx]) == pytest.approx(np.logaddexp.reduce(direct[idx]))


def test_held_coefficients_and_fallback_clamp_only_effective_negative_shared_weight():
    x = np.zeros((5, 16))
    x[:, 6] = -1.5
    x[[1, 2], 4] = 1
    x[[1, 2], 14] = -1.5
    owner = np.array([0, 0, 1, 1, 2])
    menu = Menu(owner, np.array([0, 2, 4]), {"global": x[:, :6], "direct": x}, {}, np.r_[[np.nan] * 4, 100])
    fits = {}
    for i, modifier in enumerate([-2.0, -0.4]):
        b = np.zeros(19)
        b[6], b[14], b[-1] = 0.5, modifier, 11222
        fits[str(i)] = {"weights": {"global": [0] * 9, "direct": b.tolist()}}
    base, direct, change, clamp, _ = inv.terms(menu, np.array([0, 1, 0]), fits)
    np.testing.assert_allclose(base, [0, 0, 0, 0, 100])
    np.testing.assert_allclose(clamp, [0, -2.25, 0, 0, 0])
    np.testing.assert_allclose(direct + clamp, [-0.75, 0, -0.15, -0.75, 100])
    assert not change[-1].any()


def test_imputation_uses_search_conditioning_only_and_rejects_empty_search():
    x = np.zeros((3, 6))
    x[2, 2] = 1
    menu = Menu(np.zeros(3, int), np.array([0]), {"global": x}, {}, np.full(3, np.nan))
    changes = np.zeros((3, 16))
    changes[0, 10] = -4
    changes[1, 11] = -1
    changes[1, 15] = -100
    base = np.array([0.0, np.log(2.0), 1e3])
    generated = np.array([False, True, True])
    direct = base + changes.sum(axis=1)
    treatment = inv.policies(menu, generated, base, direct, changes, np.zeros(3))
    np.testing.assert_allclose(treatment["imputed"] - direct, [0, 0, -2])
    x[:, 2] = 1
    with pytest.raises(ValueError, match="search"):
        inv.policies(menu, generated, base, direct, changes, np.zeros(3))


def test_rival_crossings_use_metric_tolerance_and_skip_absent_answers():
    s = np.array([0, 5])
    owner = np.array([0, 0, 0, 0, 0, 1, 1])
    y = np.array([False, False, True, False, False, False, False])
    before = np.array([3.0, 1, 2, 2, 1.999999, 10, -100])
    after = np.array([0.0, 3, 2, 3, 0, -100, 10])
    winners = inv.strongest_wrong(s, owner, y, after)
    assert winners.tolist() == [1, 6]
    answer, distance = cross.crossings(s, owner, y, before, after)
    assert answer.tolist() == [2, 2, 2, 2, 2, -1, -1]
    assert distance.tolist() == [1, -1, 0, -0.5, 0.5, 0, 0]
    y[1] = True
    with pytest.raises(ValueError, match="duplicate"):
        cross.crossings(s, owner, y, before, after)


def test_shared_evidence_interaction_moves_to_physical_for_crossing_sign():
    answer = np.array([0, 0])
    change = np.zeros((2, 16))
    change[0, [1, 6, 10, 14, 15]] = [-1, 2, 0.5, 1.5, -2]
    f = {"global": np.array([0, 0.5]), "direct": np.array([1, 0.5])}
    e = cross.evidence(np.array([1]), answer, f, change)
    np.testing.assert_allclose(e, [[-1, 2, 1.5, -1.5, 3.5, -0.5, 0.5]])
