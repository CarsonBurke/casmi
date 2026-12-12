"""Synthetic scans only. Compare routing to literal replication of whole components."""

import json

import numpy as np
import pytest

from scripts.v35 import nested_route as route


def test_hidden_absent_and_empty_scans_are_misses_and_ties_cross_the_cutoff():
    start = np.array([0, 0, 2, 5, 7, 34])
    truth = np.array([-1, -1, 3, 5, 33])
    scores = np.r_[1.0, 2.0, 3.0, -np.inf, -np.inf, 1.0, 1.000001, np.arange(24, 0, -1), 0, 0, 0]
    np.testing.assert_allclose(route.rr25(start, truth, scores), [0, 0, 0, 0.75, 1 / 75])
    scores[:] = -np.inf
    np.testing.assert_array_equal(route.rr25(start, truth, scores), np.zeros(5))


def test_revealing_rivals_can_displace_a_visible_answer():
    start = np.array([0, 26, 30])
    truth = np.array([25, 26])
    full = np.r_[np.arange(26, 0, -1), 8, 5, 3, 2]
    seen = full.astype(float)
    seen[:13] = -np.inf
    seen[26:28] = -np.inf
    np.testing.assert_allclose(route.rr25(start, truth, full), [0, 1])
    np.testing.assert_allclose(route.rr25(start, truth, seen), [1 / 13, 0])


@pytest.mark.parametrize(
    "start,truth,scores",
    [
        ([0, 2, 4], [2, 3], [1, 2, 3, 4]),
        ([0, 2], [-2], [1, 2]),
        ([0, 2], [0], [np.nan, 1]),
        ([0, 2], [1], [np.inf, 1]),
        ([0, 3, 2], [-1, -1], [1, 2]),
        ([0, 2], [1], [0]),
    ],
)
def test_rr_refuses_cross_scan_truth_and_invalid_logits(start, truth, scores):
    with pytest.raises(ValueError):
        route.rr25(start, truth, scores)


def test_boundary_tie_gets_fractional_allocations_and_pays_for_damage():
    seen = np.array([0, 0.5, 1, 0, 0.5, 0.5])
    full = np.array([1, 0, 0.25, 0.5, 0.75, 0.25])
    risk = dict(nested=[3, 2, 2, 0, 1, 1], hard=-np.arange(6), summary=np.zeros(6))
    rr = route.contributions(seen, full, risk)
    np.testing.assert_allclose(rr["nested"], [1, 0.375, 0.8125, 0, 0.5, 0.5])
    np.testing.assert_allclose(rr["hard"], [1, 0.25, 1, 0, 0.5, 0.5])
    np.testing.assert_allclose(rr["oracle"], [1, 0.5, 1, 0.25, 0.5, 0.5])
    np.testing.assert_array_equal(rr["uniform"], rr["summary"])
    estimate = route.report(seen, full, risk, np.arange(6), draws=64)
    json.dumps(estimate, allow_nan=False)
    assert estimate["n"] == 6 and estimate["budget"] == 1.5
    for name, item in estimate["policies"].items():
        assert item["rr"] == pytest.approx(rr[name].mean())
        if name not in ("none", "full"):
            assert item["volume"] == pytest.approx(1.5)
            assert item["rr"] <= rr["oracle"].mean()
    nested = estimate["policies"]["nested"]
    assert nested["rescued"] == 1 and nested["harmed"] == 0.5
    assert nested["gross_gain"] == pytest.approx(1 / 6)
    assert nested["gross_loss"] == pytest.approx(0.3125 / 6)


def _literal(seen, full, risk):
    # Walk distinct priority levels until the draw's own quarter-budget is spent.
    result = dict(none=seen.mean(), full=full.mean(), uniform=(0.75 * seen + 0.25 * full).mean())
    for name, values in (risk | {"oracle": full - seen}).items():
        budget = len(seen) / 4
        score = seen.copy()
        for threshold in sorted(set(values), reverse=True):
            mask = values == threshold
            probability = min(1, budget / mask.sum())
            score[mask] += probability * (full[mask] - seen[mask])
            budget -= probability * mask.sum()
            if budget <= 0:
                break
        result[name] = score.mean()
    return result


def test_bootstrap_reallocates_after_replicating_unequal_families_in_each_draw():
    seen = np.array([0, 1, 0, 0.5, 1, 0, 0.5, 0.25, 0])
    full = np.array([1, 0.5, 0, 0.25, 0, 0.5, 0.5, 1, 0])
    family = np.array([19, 42, 19, 5, 42, 5, 71, 19, 19])
    risk = dict(
        nested=np.array([5, 5, 1, 2, 1, 2, 0, 5, 2]),
        hard=np.arange(9),
        summary=np.zeros(9),
    )
    draws = 137  # Includes a short final batch.
    result = route.report(seen, full, risk, family, draws=draws)
    assert result["components"] == 4
    members = [np.flatnonzero(family == x) for x in np.unique(family)]
    expected = _literal(seen, full, risk)
    sampled = []
    for draw in np.random.default_rng(412).integers(0, 4, size=(draws, 4)):
        idx = np.concatenate([members[i] for i in draw])
        sampled.append(_literal(seen[idx], full[idx], {k: x[idx] for k, x in risk.items()}))
    for name, point in expected.items():
        row = result["policies"][name]
        assert row["rr"] == pytest.approx(point)
        band = np.quantile([d[name] for d in sampled], [0.025, 0.975])
        np.testing.assert_allclose(row["ci95"], band, atol=1e-14)
        if name != "nested":
            pair = result["nested_minus"][name]
            assert pair["delta"] == pytest.approx(expected["nested"] - point)
            band = np.quantile([d["nested"] - d[name] for d in sampled], [0.025, 0.975])
            np.testing.assert_allclose(pair["ci95"], band, atol=1e-14)


def test_fixed_budget_also_applies_to_oracle_when_all_expansions_harm():
    risk = dict.fromkeys(("nested", "hard", "summary"), np.zeros(1))
    result = route.report([1], [0], risk, [8], draws=5)
    assert result["policies"]["oracle"]["rr"] == 0.75
    assert result["nested_minus"]["uniform"]["ci95"] == [0, 0]
    assert result["nested_minus"]["none"]["ci95"] == [-0.25, -0.25]


def test_malformed_policies_cannot_drop_scans():
    risks = dict.fromkeys(("nested", "hard", "summary"), np.zeros(2))
    for risk in ({"nested": [1, 2]}, risks | {"hard": [1]}, risks | {"summary": [1, np.nan]}):
        with pytest.raises(ValueError):
            route.report([0, 1], [0, 0], risk, [1, 2])
    with pytest.raises(ValueError):
        route.report([0, 1], [0, 0], risks, [1])
    with pytest.raises(ValueError):
        route.report([0, 1], [1.1, 0], risks, [1, 2])
