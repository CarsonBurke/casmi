"""Whole-bag assignment and fixed-energy placebo controls."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rel_switch as switch


def test_scan_multiplicity_does_not_mean_peak_multiplicity():
    x = np.zeros((5, 4, 16), np.float32)
    x[:, :, 0] = np.arange(20).reshape(5, 4) + 1
    x[:, :, 9] = 2
    x[3, :, 9] = 3
    x[:, :, 5] = [[0, 1, 0, 1], [1, 0, 1, 1], [0, 0, 0, 1], [1, 2, 1, 1], [0, 1, 1, 0]]
    x[:, :, 6] = np.where(x[:, :, 5] == 0, 2, 4)
    x[:, :, 7] = 1
    x[:, :, 8] = 1
    x[:, :, 10] = np.where(x[:, :, 5] == 0, 20, 30)
    x[2, -1, 10] = 50
    x[4, x[4, :, 5] == 1, 6] = 3
    code, adduct = switch.acquisition(SimpleNamespace(values=x, valid=x[..., 0] > 0))
    assert code[0] == code[1]
    assert np.unique(code).size == 4
    np.testing.assert_array_equal(adduct, [20, 20, 20, 16, 12])


@pytest.mark.parametrize(
    "types", [[0, 1], [1, 1, 2], [1, 2, 2, 1], [0, 1, 2, 2, 2], [1, 2, 3, 1, 2, 3, 4], [0, 0, 0]]
)
def test_correct_maximum_including_single_leftover(types):
    group = np.ones(len(types), int)
    ids = np.arange(len(types))
    code = np.array(types)
    assigned = switch.rotate(group, code, code % 2)
    best = max(np.sum(code == code[list(p)]) for p in permutations(ids) if (np.array(p) != ids).all())
    assert assigned.matched.sum() == best
    np.testing.assert_array_equal(np.sort(assigned.source), ids)
    assert assigned.exchanged.all()


def test_nonadjacent_groups_do_not_exchange_and_identity_is_exact():
    group = np.array([2, 1, 3, 1, 1, 4, 4])
    code = np.array([2, 2, 2, 2, 1, 1, 0])
    assigned = switch.rotate(group, code, code)
    np.testing.assert_array_equal(assigned.exchanged, [False, True, False, True, True, True, True])
    np.testing.assert_array_equal(group[assigned.source], group)
    menu = SimpleNamespace(sid=np.ones((len(group), 2)), valid=np.ones((len(group), 2), bool))
    base = SimpleNamespace(
        arms=("sites", "joint"), logits=np.arange(28).reshape(2, 7, 2), miss=np.arange(14).reshape(2, 7)
    )
    logits = np.zeros((3, 7, 2), np.float32)
    null = np.zeros((3, 7), np.float32)
    mask = ~assigned.exchanged
    logits[:2, mask] = base.logits[::-1, mask]
    null[:2, mask] = base.miss[::-1, mask]
    switch.check(logits, null, menu, base, assigned)
    null[1, 0] += 1
    with pytest.raises(ValueError, match="single-owner"):
        switch.check(logits, null, menu, base, assigned)
    logits[2, 1, 0] = -np.inf
    with pytest.raises(ValueError, match="support"):
        switch.check(logits, null, menu, base, assigned)


def test_interaction_cancels_additive_ion_and_graph_priors():
    from scripts.discovery import rel_switch_grade as judge

    # Same +4 site prior at both ion observations, +1 in direct response.
    x = np.array([11, 10, 7, 6, 8, 4], float)[None, :, None]
    np.testing.assert_array_equal(judge.effects(x)[0, :, 0], [1, 1, 0, 4, 4, 4, 0, 3])
    x[0, 0] += 3
    np.testing.assert_array_equal(judge.effects(x)[0, :, 0], [4, 1, 3, 7, 4, 4, 3, 6])


def test_donor_key_may_be_reached_only_on_recipient_list():
    from scripts.discovery import rel_switch_grade as judge

    sid = np.array([[1, 2, -1], [1, 3, -1], [3, 4, -1], [4, 3, -1]])
    truth = np.array([1, 2, -1, 4])
    target = np.array([0, 3, 3, 0])
    source = np.array([1, 0, 3, 2])
    prices = np.array([[2, 1, -np.inf], [2, 3, -np.inf], [1, 3, -np.inf], [4, 5, -np.inf]])
    logits = {k: prices.copy() for k in judge.ARMS}
    logits["joint"][0, :2] += [8, 4]
    logits["sites"][0, :2] += [2, 3]
    keep, values = judge.paired_margin(sid, target, source, truth, logits)
    np.testing.assert_array_equal(keep, [True, False, False, False])
    np.testing.assert_array_equal(values[0, :, 0], [4, -1, 5])
    np.testing.assert_array_equal(values[0, :, 1], [1, 0, 1])
    with pytest.raises(ValueError, match="physical"):
        judge.paired_margin(sid, target, source, truth[::-1], logits)


def test_shared_offsets_have_no_centered_cost_and_duplicate_families_are_reduced():
    from scripts.discovery import rel_switch_grade as judge

    joint = np.array([[1.0, 3.0], [2.0, -np.inf]])
    swapped = joint + np.array([[1.0], [-2.0]])
    rms, change = judge.response({"joint": joint, "swap": swapped}, np.isfinite(joint))
    np.testing.assert_array_equal(rms, 0)
    assert not change.any()
    out = judge.estimate(
        np.array([1, 2, 1]), np.array([1.0, -1.0, 1.0])[:, None, None], ["a"], ["b"], draws=128
    )
    assert out["families"] == 2
    assert out["contrasts"]["a"]["b"]["delta"] == pytest.approx(1 / 3)
