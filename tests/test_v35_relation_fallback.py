"""Check aggregate identification against per-owner counterfactuals on tiny fixtures."""

import numpy as np
import pytest

from scripts.v35 import relation_fallback as gate


def _fixture():
    ids = np.arange(10)
    member = ids < 6
    complete = np.isin(ids, [0, 1, 6, 7])
    partial = np.isin(ids, [2, 3, 8])
    cells = dict(zip(gate.CLASSES, (member, ~member), strict=True))
    cells.update({gate.COMPLETE: complete, gate.PARTIAL: partial})
    cells.update({gate.COMPLETE + "/" + k: complete & cells[k] for k in gate.CLASSES})
    weight = np.where(member, 0.85 / 6, 0.15 / 4)
    direct = np.full(10, 0.5)
    tech = np.array([0, 0.75, 0, 1, 0.75, 0, 0.25, 0.75, 1, 0])
    strict = np.array([0, 0.75, 0.5, 0.75, 0.5, 0.5, 0.25, 0.75, 0.25, 0.5])
    scores = {k: {"direct": 0.5} for k in (*cells, "exact")}
    paired = dict(
        counts={k: dict(n=int(mask.sum())) for k, mask in cells.items()},
        by_population={},
        gross={},
        scores=scores,
    )
    for scope, rr in (("technical", tech), ("strict", strict)):
        arm = scope + "/all/relation_domains/relation_recycled"
        key = arm + " - direct"
        change = rr - direct
        positive, negative = np.maximum(change, 0), np.maximum(-change, 0)
        scores["exact"][arm] = weight @ rr
        paired["gross"][key] = dict(gross_gain=weight @ positive, gross_loss=weight @ negative)
        groups = paired["by_population"][key] = {}
        for k, mask in cells.items():
            scores[k][arm] = rr[mask].mean()
            groups[k] = dict(
                net=change[mask].mean(),
                gross_gain=positive[mask].mean(),
                gross_loss=negative[mask].mean(),
            )
    return paired, direct, tech, strict, complete, partial, weight


def test_identified_fallback_and_owner_oracles_match_explicit_owners():
    paired, direct, tech, strict, complete, partial, w = _fixture()
    r = gate.fallback(paired, "recycled")
    assert r["best_strict_gate"] == pytest.approx(w @ np.maximum(strict, direct))
    assert r["best_technical_gate"] == pytest.approx(w @ np.maximum(tech, direct))
    assert r["fallback_ineligible_and_partial"] == pytest.approx(w @ np.where(complete, tech, direct))
    split = r["strict_split"]
    assert split["complete"] == pytest.approx(w @ (complete * (strict - direct)))
    assert split["partial"] == pytest.approx(w @ (partial * (strict - direct)))
    assert split["ineligible"] == 0


def test_unobserved_cross_tabs_are_bounded_in_the_correct_direction():
    paired, direct, tech, strict, complete, partial, w = _fixture()
    r = gate.fallback(paired, "recycled")
    eligible = complete | partial
    restore = np.where(eligible, tech, direct)
    cases = {
        "technical_ineligible_bounds": w @ (~eligible * (tech - direct)),
        "technical_partial_bounds": w @ (partial * (tech - direct)),
        "fallback_ineligible_only_bounds": w @ restore,
        "restrict_partial_slots_delta_bounds": w @ (strict - restore),
        "best_partial_gate_bounds": w @ np.where(partial, np.maximum(strict, direct), strict),
    }
    for name, exact in cases.items():
        lo, hi = r[name]
        assert lo - 1e-12 <= exact <= hi + 1e-12


def test_capacity_limits_and_unknown_aggregate_refused():
    np.testing.assert_allclose(gate.weighted_bounds(3, (0.2, 0.1), (1, 2)), [0.4, 0.4])
    np.testing.assert_allclose(gate.weighted_bounds(3, (0.2, 0.1), (3, 3), (1, 1)), [0.4, 0.5])
    with pytest.raises(ValueError, match="infeasible"):
        gate.weighted_bounds(4, (0.2, 0.1), (1, 2))
    with pytest.raises(ValueError, match="unregistered"):
        gate.analyze(b"{}")


def test_refuse_different_complete_orders_even_if_their_unweighted_net_matches():
    paired, *_ = _fixture()
    for key, change in zip(gate.CLASSES, [0.1, -0.1], strict=True):
        paired["scores"][gate.COMPLETE + "/" + key]["technical/all/relation_domains/relation_recycled"] += (
            change
        )
    with pytest.raises(ValueError, match="complete owners"):
        gate.fallback(paired, "recycled")
