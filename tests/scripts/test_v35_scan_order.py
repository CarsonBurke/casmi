"""Fixture checks for exact uniform-scan grades on the fixed Direct order."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v34 import slate_inputs
from scripts.v35 import scan_order as order


def fixture():
    d = dict(
        owner=np.array([0, 0, 1, 1, 1]),
        mol_rows=np.array([22, 11, 17, 14, 10]),
        scan_owner=np.array([0, 1, 0]),
    )
    d.update(slate_inputs.schedule(**d, n_owner=2))
    d["start"] = np.array([0, 2])
    c = SimpleNamespace(
        score=np.array([2.0, 1.0, 4.0, 2.0, 1.0]),
        key=np.array(["b", "a", "e", "f", "g"]),
        truth=np.array([True, False, False, False, False]),
    )
    return d, c


def test_mean_logits_vs_uniform_acquisition_and_misses():
    d, c = fixture()
    left, right = order.scan_pairs(d["scan_owner"], 2)
    # Physical order by scan then graph. The first owner's true row (22)
    # wins one scan for raw and both scans for conditional.
    values = np.array([[0, 0], [1, 1], [3, 3], [2, 2], [1, 1], [2, 2], [0, 3]], dtype=float)
    scan, single, pair, joint = order.acquisition_views(d, values, left, right)
    keep = np.ones(5, dtype=bool)
    rr = scan.rr(c, keep, None, single)
    np.testing.assert_array_equal(rr, [[1, 1], [0, 0], [0.5, 1]])
    uniform, support = order.owner_average(rr, d["scan_owner"], 2)
    assert support.all()
    np.testing.assert_array_equal(uniform, [[0.75, 1], [0, 0]])
    pooled = pair.rr(c, keep, None, joint)
    np.testing.assert_array_equal(pooled, [[0.5, 1]])
    effects = order.decompose(uniform[:1], pooled)
    np.testing.assert_array_equal(effects[0], [0.75, 1, 0.5, 1, 0.25, 0.25, -0.25, 0, 0.5])
    # If classes differ, a score is fixed or the challenger ties, Direct retains its first slot.
    for eligible, formula, proposal in [
        (keep, np.arange(5), joint),
        (~c.truth, None, joint),
        (keep, None, np.zeros_like(joint)),
    ]:
        np.testing.assert_array_equal(pair.rr(c, eligible, formula, proposal), [[1, 1]])


def test_alias_grid_and_detected_order_drift():
    d, _ = fixture()
    view = order.View.build(d, d["scan_owner"])
    np.testing.assert_array_equal(view.instances(d), [1, 0, 4, 3, 2, 6, 5])
    d["slot_instance"][[0, 2]] = d["slot_instance"][[2, 0]]
    with pytest.raises(ValueError, match="slot order"):
        view.instances(d)
    d["mol_rows"][1] = d["mol_rows"][0]
    d.update(slate_inputs.schedule(d["owner"], d["mol_rows"], d["scan_owner"], 2))
    np.testing.assert_array_equal(view.instances(d), [0, 0, 3, 2, 1, 4, 4])


def test_stepped_levels_near_repeats_strength_and_unknowns():
    owner = np.repeat(np.arange(6), [1, 2, 2, 2, 2, 2])
    channel = np.zeros((len(owner), 3), int)
    channel[-1, 1] = 1
    ce = np.array(
        [
            [20, 40],
            [20, 40],
            [40, 20],
            [20, 20],
            [21, 0],
            [30, 0],
            [10, 50],
            [0, np.nan],
            [0, 0],
            [np.nan, 0],
            [0, 0],
        ]
    )
    strength = np.array([1, 0, 0.10, 1, 0.89, 1, 0.96, 0, 1, 0, 0])
    left, right = order.scan_pairs(owner, 6)
    groups, pairs, stats = order.conditions(owner, 6, channel, ce, strength, strength == 0, left, right)
    np.testing.assert_array_equal(np.stack([groups[k] for k in order.KINDS]), np.eye(6, dtype=bool))
    np.testing.assert_array_equal(pairs["near_matched"], [True, False, False, False, False])
    assert groups["stepped_single"][0] and pairs["stepped_distinct_matched"][2]
    assert stats["missing_ce"] == 4 and stats["pairs"] == 5 and stats["stepped"] == 4
    np.testing.assert_allclose(
        order.fragment_share(
            np.array([0, 2, 4]),
            np.array([1.0, 5.0, 20.0, 28.5]),
            np.array([0.2, 0.8, 0.4, 0.6]),
            np.array([10.0, 30.0]),
        ),
        [16 / 17, 4 / 13],
    )


def test_average_within_owner_before_aggregating_pairs_and_skip_unsupported():
    blocks = order.FamilyBlocks(np.arange(3), draws=16)
    owner = np.array([0, 0, 0, 1, 1, 2])
    left, right = order.scan_pairs(owner, 3)
    masks = dict(
        all=np.ones(4, dtype=bool),
        near=np.array([1, 0, 0, 0], dtype=bool),
        distinct=np.array([0, 1, 1, 1], dtype=bool),
        near_matched=np.zeros(4, dtype=bool),
        distinct_matched=np.ones(4, dtype=bool),
    )
    pairs = np.zeros((4, 2))
    pairs[0, 1], pairs[3, 1] = 0.5, 1.0
    scores = order.pair_results(blocks, owner, np.zeros((6, 2)), pairs, left, right, masks, 3)
    assert scores["all"]["owners"] == 2 and "ci95" not in scores["all"]
    assert scores["all"]["mean"]["pool_conditional"] == (0.5 / 3 + 1) / 2
    assert scores["distinct_minus_near"]["mean"]["interaction"] == -0.5
    assert scores["distinct_minus_near_matched"] == dict(owners=0, families=0)


def test_mixed_bootstrap_matches_published_judge_and_zero_interaction():
    family = np.arange(88) // 2
    member = np.arange(88) % 2 == 1
    cells = {"v13_C1C2": member, "c3": ~member}
    weight = (0.85 * member + 0.15 * ~member) / 44
    scores = np.column_stack([member * 0.5, family / 44])
    c = SimpleNamespace(cells=cells, weight=weight)
    blocks = order.FamilyBlocks(family, draws=128)
    blocks.add("mock", order.decompose(scores, scores), c)
    result, meta = blocks.mixed()
    control = order.judge.intervals(
        family, cells, {"a": scores[:, 1], "b": scores[:, 0]}, [("a", "b")], draws=128
    )["contrasts"]["a - b"]["exact"]
    np.testing.assert_allclose(result["mock"]["ci95"]["pooled_gain"], control["ci95"], atol=1e-12)
    np.testing.assert_allclose(result["mock"]["simultaneous95"]["single_gain"], control["simultaneous95"])
    assert meta["families"] == 44 and result["mock"]["simultaneous95"]["interaction"] == [0.0, 0.0]
