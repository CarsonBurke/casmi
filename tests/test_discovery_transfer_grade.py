"""Support, provenance permutations, paired family decisions and donor log odds."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import transfer_exchange as exchange
from scripts.discovery import transfer_grade as grade
from scripts.discovery import transfer_grade_metrics as stats


def fixture():
    native = np.array([[1.0, 0.0, -2], [1, 1, -np.inf], [1, -np.inf, -np.inf], [1, 1, 1]], np.float32)
    valid = np.isfinite(native)
    arms = ("other", "joint", "swap_ions", "swap_prior")
    logits = np.tile(native, (len(arms), 1, 1))
    logits[1, 0, 2] = 3
    logits[2, 1, 1] = 7
    miss = np.zeros(logits.shape[:2], np.float32)
    miss[1, 1] = 1000
    t = SimpleNamespace(
        sha256="p",
        menu="m",
        arms=arms,
        logits=logits,
        miss=miss,
        peer=np.array([1, 0, 2, 3]),
        reorder=exchange.provenance(valid),
    )
    return t, native, valid, np.array([2, 3, 0, 1])


def test_public_permutation_preserves_owner_formula_unknown_and_padding():
    valid = np.array([[True, True, False, True, True], [True, True, True, True, True]])
    f = np.array([["A", "B", "", "A", ""], ["A", "A", "C", "C", "C"]])
    order = exchange.provenance(valid, f)
    assert order.dtype == np.int64
    assert order[0].tolist() == [3, 1, -1, 0, 4]
    assert np.array_equal(order, exchange.provenance(valid, f))
    assert np.array_equal(np.sort(order[1]), np.arange(5))
    assert (order[1] != np.arange(5)).all()
    assert np.array_equal(np.take_along_axis(f, order, axis=1)[valid], f[valid])


def test_unknown_formulas_noop_cannot_select_fit_menu_or_empty_menu():
    x = np.array([[True, False]])
    assert exchange.provenance(x, np.array([["", ""]])).tolist() == [[0, -1]]
    with pytest.raises(ValueError):
        exchange.provenance(~np.ones((1, 2), bool))
    with pytest.raises(ValueError):
        exchange.exchange("fit")


@pytest.mark.parametrize("wrong", ["name", "reserved", "id", "pin", "type", "miss", "padding", "slot"])
def test_rejects_tape_corruption_before_evaluation(wrong):
    t, _, valid, _ = fixture()
    stats.verify_tape(t, "p", "m", valid)
    if wrong == "name":
        t.arms = ("other", *t.arms[:-1])
    if wrong == "reserved":
        t.arms = ("structure", *t.arms[1:])
    if wrong == "id":
        t.menu = "old"
    if wrong == "pin":
        t.sha256 = "old"
    if wrong == "type":
        t.logits = t.logits.astype(float)
    if wrong == "miss":
        t.miss[-1, -1] = -np.inf
    if wrong == "padding":
        t.logits[:, 2, 1] = np.nan
    if wrong == "slot":
        t.logits[1, 1, 0] = -np.inf
    with pytest.raises(ValueError):
        stats.verify_tape(t, "p", "m", valid)


@pytest.mark.parametrize("wrong", ["peer", "reorder", "identity", "null", "dtype"])
def test_intervention_witnesses_and_negative_controls(wrong):
    t, _, valid, _ = fixture()
    peer, reorder = t.peer.copy(), t.reorder.copy()
    result = stats.verify_swaps(t, valid, peer, reorder)
    assert result["swap_ions"].tolist() == [True, True, False, False]
    assert result["swap_prior"].tolist() == [True, True, False, True]
    if wrong == "peer":
        t.peer[3] = 2
    if wrong == "reorder":
        t.reorder[0, 0] = t.reorder[0, 1]
    if wrong == "identity":
        t.logits[2, 2, 0] = 3
    if wrong == "null":
        t.miss[3, 2] = 3
    if wrong == "dtype":
        t.peer = t.peer.astype(np.int32)
    with pytest.raises(ValueError):
        stats.verify_swaps(t, valid, peer, reorder)


def test_empty_answer_stays_in_denominator_and_expected_tie_credit_is_preserved():
    tape, native, valid, target = fixture()
    m = stats.evaluate(tape, target, native)
    assert m.names == (*tape.arms, "structure")
    assert m.rank[:, 1, 0].tolist() == [1, 0, 1, (1 + 0.5 + 1 / 3) / 3]
    assert m.rank[:, -1, 0] == pytest.approx([1 / 3, 0, 1, (1 + 0.5 + 1 / 3) / 3])
    assert m.probability[1, 1] == 1.0
    assert m.outside.tolist() == [False, True, False, False]
    assert np.array_equal(m.rank[1], np.zeros_like(m.rank[1]))
    bad = target.copy()
    bad[1] = 2
    with pytest.raises(ValueError):
        stats.evaluate(tape, bad, native)
    assert (m.count == [2, 0, 0, 2]).all()
    assert m.comparisons[:, 1].tolist() == [[1, 2], [0, 0], [0, 0], [0.5, 0]]
    summary = stats.summarize(m, np.array([7, 7, 7, 9]), valid.any(1), draws=256)
    assert summary["effective_families"] == pytest.approx(1.6)
    assert summary["miss_frequency"] == 0.25
    assert len(summary["matched"]) == 10
    assert "nll" not in summary["matched"]["joint - structure"]
    assert "nll" in summary["matched"]["other - joint"]
    assert "miss_auc" not in summary["scores"]["structure"]
    assert summary["scores"]["joint"]["miss_auc"] == 1
    assert json.dumps(summary, allow_nan=False)


def test_historical_ranks_come_from_signed_lexical_order_and_never_from_slot_order():
    tape, native, _, target = fixture()
    lexical = np.tile([1.0, 0.0, 1.0, 0.5], (5, 1))
    top = np.tile([2, 0, 0, 2], (5, 1))
    m = stats.evaluate(tape, target, native, lexical=lexical, order=top)
    np.testing.assert_array_equal(m.rank[:, :, 0], lexical.T)
    assert m.tied["structure"] == 1
    assert np.array_equal(m.first, top.T)


def test_auc_ties_missing_classes_and_single_family():
    outside = np.array([True, True, False, False])
    assert stats.miss_auc(np.array([0.1, 0.3, 0.1, 0.2]), outside) == 0.625
    assert stats.miss_auc(np.ones(4), outside) == 0.5
    assert stats.miss_auc(np.ones(4), ~np.ones(4, bool)) is None
    assert stats.paired(np.ones(2), ("a", "b"), np.ones((2, 2, 1)), ("rr",), draws=256) == {}


def test_direction_uses_the_same_physical_pair_and_handles_both_kinds_of_miss():
    tape, _, _, target = fixture()
    sid = np.array([[7, 8, 9], [10, 11, -1], [8, -1, -1], [7, 8, 9]])
    peer = np.array([7, 10, -1, 9])
    keep, values = grade.peer_direction(tape, sid, target, peer)
    assert keep.tolist() == [True, False, False, True]
    assert values[keep, 0].tolist() == [[5, 1], [0, 0.5]]
    # A fixed, molecule-specific intercept cancels in log odds differences.
    tape.logits += np.array([1, 2, 4], np.float32)
    np.testing.assert_array_equal(grade.peer_direction(tape, sid, target, peer)[1], values)


def test_source_counts_include_absent_queries_and_do_not_double_count_individual_positions():
    tape, native, valid, target = fixture()
    m = stats.evaluate(tape, target, native)
    c3 = np.array([True, True, False, False])
    generated = np.zeros_like(valid)
    generated[0, 2] = generated[3, 1] = True
    active = valid & ~generated
    table = grade.public_support(active, valid, generated, target, c3, m)
    assert table["c3/generated"]["truths"] == 1
    assert table["c3/generated"]["truths_with_prior"] == 0
    assert table["c3/catalogue"]["first"]["structure"]["owners"] == 2
    assert table["c3/generated"]["first"]["joint"]["correct"] == 1
    assert table["members/catalogue"]["truths_with_prior"] == 1


def test_bad_support_prevents_label_attachment(monkeypatch):
    tape, _, valid, _ = fixture()
    tape.logits[0, 2, 2] = 0
    monkeypatch.setattr(grade.rel_issue, "load_receiver", lambda: SimpleNamespace(valid=valid, sha256="m"))
    monkeypatch.setattr(grade.rel_issue_grade, "attach", lambda _: pytest.fail("opened answers"))
    with pytest.raises(ValueError, match="padding"):
        grade.receiver(tape, "p")
