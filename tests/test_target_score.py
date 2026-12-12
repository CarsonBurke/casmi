"""Aggregate-only target accounting. No access to the release archive or journal."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from casmi.eval.transfer import History
from scripts.discovery import target_score as target


def test_hurdles_bound_an_unknown_partition_instead_of_assuming_its_credit():
    row = target.public_hurdle(0.15, 0.70)
    assert row["net"] == pytest.approx(0.171)
    assert row["share_of_remaining_error"] == pytest.approx(0.171 / 0.471)
    assert row["required_average_lift_if_alone"]["C3"] == pytest.approx(1.14)
    assert row["required_average_lift_if_alone"]["members"] == pytest.approx(0.171 / 0.85)
    assert row["unrestricted"]["absent_credit"] == [0, 0.15]
    guarded = row["both_v7_credits_retained"]
    assert guarded["absent_credit"] == pytest.approx([0.074, 0.085])
    assert guarded["member_lift_if_absent_perfect"] == pytest.approx([0.095 / 0.85, 0.106 / 0.85])
    assert target.public_hurdle(0.07, 0.65)["both_v7_credits_retained"] is None
    assert target.public_hurdle(0.80, 0.65)["unrestricted"]["absent_credit"] == pytest.approx([0.329, 0.529])


def test_class_weighting_and_invalid_gaps():
    q = 0.3
    assert target.composition(q).sum() == pytest.approx(1)
    t = target.public_hurdle(q, 0.65)["required_average_lift_if_alone"]
    assert t["C2"] * 559 / 607 * 0.7 == pytest.approx(0.121)
    for q in (0, 1, np.nan):
        with pytest.raises(ValueError):
            target.public_hurdle(q, 0.65)
    with pytest.raises(ValueError):
        target.public_hurdle(0.3, 0.3)


def test_one_coordinate_shared_transfer_has_exact_algebraic_solution():
    # Repeated local lift has incompatible observed shifts. The minimax
    # slope is .5, with a .25 radius before accounting for display precision.
    fit = target.Compatible.fit([[1], [1]], [0.25, 0.75], [1])
    assert fit.radius == pytest.approx(0.251)
    assert fit.support([1]) == pytest.approx((0.499, 0.501))
    assert fit.support([-1]) == pytest.approx((-0.501, -0.499))
    assert fit.required_discrepancy(np.ones(1), 0.7) == pytest.approx(0.45)
    assert fit.required_discrepancy(np.array([0.1]), 0.7) is None


def test_joint_envelope_respects_class_caps_and_signed_directions():
    fit = target.Compatible.fit(np.eye(2), [0.2, 0.2], [0.4, 0.6])
    assert fit.support([-1, 1]) == pytest.approx((-0.002, 0.002))
    # A sum of .9 needs both .4 from the capped class and .5 from the other.
    assert fit.required_discrepancy(np.ones(2), 0.9) == pytest.approx(0.3)
    adverse = replace(fit, radius=1)
    assert adverse.support([1, -1]) == pytest.approx((-0.6, 0.4))
    with pytest.raises(ValueError):
        target.Compatible.fit([[0.1, 0.2]], [0.2], [0.9, 0.9])
    with pytest.raises(ValueError):
        fit.support([1, np.inf])


def test_perfect_local_can_fail_a_target_and_does_not_certify_a_positive_gain():
    fit = target.Compatible.fit(np.eye(4), np.zeros(4), target.composition(0.15))
    rows = target.frontier(0.5, np.array([1, 1, 1, 0.5]), fit, replace(fit, radius=0.2))
    assert rows["C1"]["required_fraction"]["0.65"]["unit"] is None
    assert rows["all"]["required_fraction"]["0.65"]["unit"] == pytest.approx(2)
    assert rows["all"]["required_fraction"]["0.65"]["adverse_held"] is None
    assert rows["all"]["perfect_local_public_under_stress"]["unit"] == pytest.approx(0.575)


def test_omitting_a_lineage_masks_every_related_pair():
    pairs = target.Pairs(
        names=[["a", "b"], ["a", "c"], ["d", "e"], ["f", "g"]],
        family=np.array(["A", "A", "D", "F"]),
        public=np.array([0.21, 0.11, 0.03, 0.06]),
        local=np.array([[0.4], [0.5], [0.1], [0.2]]),
        cells=[],
    )
    a = target.stress(pairs, [1])
    changed = replace(pairs, public=np.array([-0.7, -0.4, 0.03, 0.06]))
    b = target.stress(changed, [1])
    for before, after in zip(a[2][:2], b[2][:2], strict=True):
        assert before["structural"] == after["structural"]
        assert before["stress_range"] == after["stress_range"]
    assert a[1].radius < b[1].radius
    assert b[1].radius >= max(r["worst_structural_error"] for r in b[2])


def test_pair_selection_excludes_fitted_replay_and_mixed_conditions():
    names = ("a", "b", "c", "d", "v13_shipped")
    families = np.array(["F", "F", "F", "other", "F"])
    x = np.zeros((5, 4))
    x[1] = 0.1
    x[-1] = np.nan  # This fitted replay must never enter local arithmetic.
    h = History(names, families, np.array([0.4, 0.36, 0.3, 0.2, 0.529]), x, ("P", "P", "other", "P", "P"))
    source = [dict(pair=[a, b]) for a, b in combinations(names, 2)]
    source[0].update(
        block=["F", "F"],
        actual=0.04,
        cells={k: [-0.1, -0.25, -0.05] for k in (*target.CELLS, "v13_C2", "exact")},
    )
    tape = dict(pairs=source, n_by_cell=target.COUNTS)
    pairs = target.history_pairs(h, tape)
    assert pairs.names == [["a", "b"]]
    assert pairs.public.tolist() == pytest.approx([-0.04])
    assert pairs.cells[0]["exact"] == [0.1, 0.05, 0.25]
    summary = target.historical_summary(pairs)["all"]
    assert summary["opposite_despite_nominal_interval"] == 1 and summary["agree"] == 0
    with pytest.raises(ValueError, match="census"):
        target.history_pairs(h, dict(tape, pairs=source[:-1]))
    source[0]["actual"] = -0.04
    with pytest.raises(ValueError, match="contrast"):
        target.history_pairs(h, tape)
