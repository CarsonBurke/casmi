"""Challenge comparisons preserve the paired controls, paid rank and assignment semantics."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import challenge_grade as grade

ARMS = (grade.CONTROL, "new")


def test_only_one_source_per_challenge_row():
    previous = dict.fromkeys(grade.AXES, "axis") | dict(
        catalogue=grade.catalogue_replay.RECEIPT_SHA,
        rotation=grade.rotation_support.RECEIPT_SHA,
        fit=grade.FIT,
        allow_promotion=False,
        arms=["rot_catalogue", grade.CONTROL],
        shape=[2, 88171434],
    )
    fresh = dict(
        previous,
        fit="independent",
        rotation_fit=grade.FIT,
        rotation_issue=grade.ISSUE,
        shape=[5, 88171434],
        arms=list(grade.NEW),
    )
    grade.check_issue("independent", fresh, previous)
    for change in (
        dict(arms=list(reversed(grade.NEW))),
        dict(arms=[grade.CONTROL, *grade.NEW[:-1]]),
        dict(fit=grade.FIT),
        dict(owners="other role"),
        dict(allow_promotion=True),
        dict(rotation_issue="other control"),
        dict(shape=[4, 88171434]),
    ):
        with pytest.raises(ValueError, match="policy"):
            grade.check_issue("independent", fresh | change, previous)


def test_signed_earlier_control_counts_and_order_must_replay(tmp_path):
    old = dict(arms=("catalogue", "pair", "rot_catalogue", grade.CONTROL), payload_shapes={})
    order = np.arange(4 * 5 * 25, dtype=np.int32).reshape(4, 5, 25)
    counts = np.arange(2 * 5 * 4 * 2, dtype=np.int32).reshape(2, 5, 4, 2)
    for name, array in (("order", order), ("counts", counts)):
        array.tofile(tmp_path / (name + ".i32"))
        old[name] = grade.lab.data.sha(array)
        old["payload_shapes"][name] = list(array.shape)
    grade.check_payload(tmp_path, old, order[::-1], counts[:, :, ::-1])
    with pytest.raises(ValueError, match="drift"):
        grade.check_payload(tmp_path, old, order[::-1], counts)
    order[0, 0, 0] += 1
    order.tofile(tmp_path / "order.i32")
    with pytest.raises(ValueError, match="corrupt"):
        grade.check_payload(tmp_path, old, order[::-1], counts[:, :, ::-1])


def test_assignment_without_independent_wins_and_full_list_competition():
    # Four distinct failure modes. A tied assignment receives half credit.
    u = np.array([[2, 1], [1, 1], [1, 1], [1, 1]], np.float32)
    v = np.array([[-1, 1], [1, 1], [1, -2], [-1, 1]], np.float32)
    values = np.stack((u, np.zeros_like(u), v, np.zeros_like(v)))
    family = np.array([[10, 11], [11, 12], [13, 14], [20, 21]])
    owners = np.arange(8).reshape(4, 2)
    subsets = dict(close=np.ones(4, bool))
    credit = np.zeros((8, 2, 3))
    credit[4:6, 0, :] = 1
    credit[:4, 1, :] = 1
    cells, steps = grade.pair_grade(ARMS, values, family, owners, subsets, credit)
    assert cells["close"]["components"] == 3
    assert cells["close"]["scores"][grade.CONTROL]["assigned"] == 0.875
    assert cells["close"]["scores"][grade.CONTROL]["both"] == 0.5
    assert steps["close"]["scores"]["new"]["full_both"] == 0.5
    assert steps["close"]["scores"]["new"]["blocked"] == 0.25
    moves = steps["close"]["transitions"]["changes"]["new"]
    assert moves["count"][2][4] == moves["count"][1][3] == moves["count"][4][0] == 1
    assert np.sum(moves["contribution"]) == 0.25
    credit[:2, 0, 1] = 1
    with pytest.raises(ValueError, match="catalogue double"):
        grade.pair_grade(ARMS, values, family, owners, subsets, credit)


def test_rank_transitions_keep_missing_ties_and_unchanged_rows():
    credit = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[1.0, 1.0, 1.0], [0.75, 0.5, 1.0]],
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.5]],
            [[0.02, 0.0, 0.5], [1.0, 1.0, 1.0]],
        ]
    )
    result = grade.rank_transitions(ARMS, np.array([-1, 4, 8, 10]), credit)["changes"]["new"]
    assert (
        result["count"][0][0] == result["count"][3][2] == result["count"][1][2] == result["count"][2][3] == 1
    )
    assert np.isclose(np.sum(result["contribution"]), 0.75 / 4)


def test_relative_ties_and_nulls_on_two_distinct_score_tapes(tmp_path):
    lab = grade.lab
    bank = SimpleNamespace(group=np.array([0, 0, 1, 0, 1, 1]), rep_start=np.array([10, 20]))
    layout = lab.prior.stream.Layout(bank.group, np.array([0, 4, 8]))
    c = SimpleNamespace(
        bank=bank,
        layout=layout,
        answers=np.array([0, 1, 4, -1, 5, 6]),
        keys=np.array(list("abcdef")),
        family=np.arange(6),
    )
    support = np.flatnonzero(c.answers >= 0)
    local = c.answers[support] - layout.starts[support]
    best = np.array([0.9, 0.9, 0.9, -1, 0.7, 0.7])
    c.edges = lab.prior.Edges(best, support, layout.scores[support] + ((local + 1) % 4), best[support])
    values = np.tile(np.array([4.0, 4.0, 2.0, 1.0], np.float32), 6)
    prior = np.stack((-values, values))
    new = np.stack((-values, values))
    tapes = []
    for k, data in enumerate((prior, new)):
        path = tmp_path / f"tape{k}"
        data.tofile(path)
        tapes.append(np.memmap(path, dtype="<f4", mode="r", shape=data.shape))
    tape = grade.rotation_grade_issue.Rows(*tapes, (1,))
    arms = (*ARMS, "duplicate")
    order, counts, null, nearest, restricted, _ = lab.reduce_rows(c, arms, tape, np.arange(8).reshape(4, 2))
    cells, credit = grade.owner_grade(c, arms, counts, null, nearest, restricted)
    assert order[0, 0, 0] == 10
    np.testing.assert_array_equal(credit[0, 0], [0.75, 0.5, 1])
    assert not credit[3].any()
    assert cells["all"]["matched"]["duplicate - rot_pair"]["rr25"]["simultaneous95"] == [0.0, 0.0]
    for arm in arms:
        d = cells["close"]["scores"][arm]
        assert np.isclose(d["near_loss"] + d["far_loss"] + d["rr25"], 1.0)


def test_perfect_close_discrimination_still_loses_to_far_rivals():
    answers = np.array([-1, 0, 1, 2, 3])
    counts = np.array([[25, 0], [1, 0], [0, 1], [1, 1], [0, 0]])[:, None, :]
    near = np.array([[0, 0], [1, 0], [0, 0], [1, 0], [0, 0]])[:, None, :]
    credit = grade.lab.frozen.credit(*counts[:, 0].T)[:, None, :]
    out = grade.opportunity(answers, counts, near, credit)
    np.testing.assert_allclose(out["beat_near_rr25"].ravel(), [0, 0.5, 0, 0.75 - 5 / 12, 0])
    np.testing.assert_allclose(out["beat_far_rr25"].ravel(), [0, 0, 0.25, 0.5 - 5 / 12, 0])
    np.testing.assert_allclose(out["mixed"].ravel(), [0, 0, 0, 1 - 5 / 12, 0])
    assert out["absent"].sum() == 1
    near[0] = 1
    with pytest.raises(ValueError, match="wrong rivals"):
        grade.opportunity(answers, counts, near, credit)


def test_seen_inventory_counts_use_actual_chemistry_and_owner_multiplicity():
    fit = np.array([[1, 2, 3], [2, 2, 1]], np.int16)
    query = np.array([[2, 2, 1], [1, 2, 2], [1, 2, 3], [2, 2, 1]], np.int32)
    masks = grade.training_slices(query, fit, np.array([1, 7]), np.array([1, 2, 3, 1]))
    np.testing.assert_array_equal(masks["unseen"], [False, True, False, False])
    np.testing.assert_array_equal(masks["multiple_fit"], [True, False, False, True])
    np.testing.assert_array_equal(masks["one_fit"], [False, False, True, False])
    np.testing.assert_array_equal(masks["multi"], ~masks["singleton"])
    with pytest.raises(ValueError, match="duplicate"):
        grade.training_slices(query, fit[[0, 0]], np.array([1, 7]), np.array([1, 2, 3, 1]))
