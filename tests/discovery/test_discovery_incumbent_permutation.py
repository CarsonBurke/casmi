import numpy as np
import pytest

from scripts.discovery.incumbent_permutation import controls, response
from scripts.discovery.incumbent_terms import ARMS, reprice
from scripts.discovery.incumbent_transfer import rr25


@pytest.mark.parametrize("n", [3, 31, 72])
def test_cdf_matches_literal_replay_for_both_channels_absent_and_below_cutoff(n):
    keys = [f"c{i}" for i in range(n)]
    raw = np.linspace(2.0, -2.0, n)
    db = set(keys[::3])
    proposal = (keys, raw, db)
    distribution = np.array([-20.0, -0.6, -0.6, 1.9, 2.0, 10.0])
    literal = [reprice(proposal, dict.fromkeys(ARMS, p))["history"] for p in distribution]
    for truth in keys + ["absent"]:
        expected = np.mean([rr25(order, truth) for order in literal])
        assert response(proposal, truth).mean(distribution) == pytest.approx(expected, abs=1.0e-14)


def test_exact_ties_preserve_recipient_order():
    for db in [{"a"}, {"b"}]:
        proposal = (["a", "b"], np.zeros(2), db)
        assert response(proposal, "a").mean(np.array([0.0])) == 1.0
        assert response(proposal, "b").mean(np.array([0.0])) == 0.5


def test_controls_exclude_inactive_and_preserve_conditional_distribution():
    odds = [dict.fromkeys(ARMS, 0.0) for _ in range(3)]
    for i, item in enumerate(odds):
        item["lite"] = [2.0, 4.0, 3.0][i]
    pools = controls(odds + [None], np.array([True, False, True, True]))
    assert pools["lite_no_a"][None].tolist() == [2.0, 3.0, 4.0]
    assert pools["lite_no_a"][True].tolist() == [2.0, 3.0]
    assert pools["lite_no_a"][False].tolist() == [4.0]
