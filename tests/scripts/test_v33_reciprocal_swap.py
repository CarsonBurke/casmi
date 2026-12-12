"""Falsify candidate and route effects in reciprocal development comparisons."""

from dataclasses import replace

import numpy as np
import pytest

from casmi.v33.joint_forward_pairformer import JointBagSpec
from scripts.v33.reciprocal_swap import Offers, _alignment, audit, common, contrast


def _rows():
    result = []
    for i, keys in enumerate(("CABD", "BECA")):
        mc = np.array([ord(k) for k in keys])
        ctx = np.zeros((4, 24), dtype=np.float32)
        ctx[:, 0] = i
        ctx[:, 7] = mc != ord("C")
        ctx[:, 12] = i
        ctx[:, 22] = mc == ord("AB"[i])
        result.append(
            Offers.blind(
                JointBagSpec(
                    owner_id=str(i),
                    bag_formula="C4H10O",
                    target=keys.index("AB"[i]),
                    cand_mc_rows=mc,
                    formula_ids=np.full(4, i),
                    scan_ids=np.array([i]),
                    templates=[object()],
                    scan_instrument_ids=np.array([i]),
                    scan_raw_mz=[np.array([i])],
                    scan_suppressed_mz=[np.array([i + 1])],
                    ctx_feat=ctx,
                    is_gen=ctx[:, 0].astype(bool),
                    cand_phys_extra=np.tile((100 * i + mc)[:, None], (1, 12)),
                ),
                keys,
                ["C4H10O"] * 4,
            )
        )
    return result


def _roster():
    left, right = _rows()
    bags = [
        replace(r.bag, owner_id=str(i), bag_formula="C4H10O", target=r.keys.index("AB"[i]))
        for i, r in enumerate((left, right))
    ]
    return bags, [dict(metric_keys=r.keys, formulas=r.formulas) for r in (left, right)]


def test_common_slate_preserves_acquisition_and_aligns_all_candidate_fields():
    left, right = _rows()
    keys, views = common(left, right)
    assert keys == ("A", "B", "C")
    for b, acquisition, route in zip(views, (0, 1, 1, 0), (0, 1, 0, 1), strict=True):
        src = (left, right)[acquisition].bag
        assert b.templates is src.templates and b.scan_raw_mz is src.scan_raw_mz
        assert (
            b.scan_instrument_ids is src.scan_instrument_ids
            and b.scan_suppressed_mz is src.scan_suppressed_mz
        )
        assert b.scan_ids.tolist() == [acquisition] and np.all(b.formula_ids == 0)
        assert np.all(b.ctx_feat[:, 12] == acquisition)
        assert np.all(b.ctx_feat[:, 0] == route) and np.all(b.is_gen == route)
        assert b.cand_mc_rows.tolist() == [65, 66, 67]
        assert np.array_equal(b.cand_phys_extra[:, 0], b.cand_mc_rows + 100 * acquisition)
        assert b.target == b.fold_id == -1 and not b.bag_formula and not b.owner_id


def test_reader_cannot_see_reassigned_answers_and_duplicate_swaps_collapse():
    bags, meta = _roster()
    received = []

    def reader(views):
        assert all(b.target == -1 and b.cand_ik14 is None for b in views)
        received.append(np.stack([b.ctx_feat for b in views]))
        return {"fake": np.stack([b.ctx_feat[:, 22] for b in views])}

    report = audit(bags, meta, reader)
    assert report["counts"]["directed"] == report["counts"]["both_directed"] == 6
    assert report["counts"]["owner_disjoint"] == 1
    assert report["counts"]["shared_keys"] == report["counts"]["shared_aligned"] == 3
    assert report["counts"]["answer_source_changed"] == 1
    assert not report["allow_promotion"]
    assert report["means"]["fake"]["correct_reversal"] == 1.0
    assert report["means"]["fake"]["acquisition"] == 0.0
    assert report["means"]["fake"]["route"] == 1.0
    flipped = [
        replace(b, target=m["metric_keys"].index("BA"[i]))
        for i, (b, m) in enumerate(zip(bags, meta, strict=True))
    ]
    assert audit(flipped, meta, reader)["means"]["fake"]["wrong_reversal"] == 1.0
    assert len(received) == 2 and np.array_equal(*received)


def test_frozen_candidate_preference_scores_high_on_swaps_without_reversal():
    bags, meta = _roster()
    m = audit(bags, meta)["means"]["fixed_literature"]
    assert m["original_auc"] == m["swapped_auc"] == 0.75
    assert m["correct_reversal"] == m["wrong_reversal"] == m["exchange"] == 0
    assert m["pair_tied"] == 1.0


def test_identical_exchange_with_intercept_can_have_only_one_winner():
    ids = np.array([5, 5, 5, 6])
    # A, B, B with route A, A with route B. Last key must be excluded.
    logits = np.array([[2, 0, 1, 9], [0, 2, 1, 9], [0, 2, 1, 9], [2, 0, 1, 9]])
    x = contrast(logits, ids, 0, 1)
    assert x["original_auc"] == 1 and x["swapped_auc"] == x["swapped_fixed_route_auc"] == 0
    assert x["acquisition"] == x["exchange"] == 2 and x["route"] == x["absolute_intercept"] == 0
    y = contrast(logits + [4, 0, 0, 0], ids, 0, 1)
    assert y["exchange"] == 2 and y["absolute_intercept"] == 4
    assert y["positive_assignment"] == 1 and y["correct_reversal"] == y["wrong_reversal"] == 0


def test_partial_intersection_cannot_synthesize_a_missing_target():
    bags, meta = _roster()
    # Same candidate string but different graph storage.
    bags[0].cand_mc_rows[bags[0].target] = 165
    with pytest.raises(ValueError, match="No comparable"):
        audit(bags, meta)
    left, right = _rows()
    right = replace(right, formulas=("different", *right.formulas[1:]))
    assert common(left, right)[0] == ("A", "C")
    with pytest.raises(ValueError, match="Reused scan"):
        common(left, left)
    with pytest.raises(ValueError, match="duplicated"):
        Offers.blind(left.bag, "CCAB", left.formulas)
    with pytest.raises(ValueError, match="finite"):
        contrast(np.ones((2, 4)), np.zeros(4), 0, 1)


def test_alignment_uses_key_positions_independently_of_each_roster_order():
    left, right = _rows()
    m, n = {"smiles": list(left.keys)}, {"smiles": list(right.keys)}
    assert not any(_alignment(left, right, "A", "B", m, n).values())
    n["smiles"][3] = "different"
    right.bag.cand_mc_rows[3] += 50
    assert _alignment(left, right, "A", "B", m, n) == {
        "answer_row_differs": 1,
        "answer_formula_differs": 0,
        "answer_formula_missing": 0,
        "different_answer_formulas": 0,
        "answer_drawing_differs": 1,
    }
