"""A new control location, two physical projections, no dependence on unscored arms."""

import numpy as np
import pytest

from scripts.discovery import adaptive_grade as grade

OLD = grade.challenge_grade
ARMS = grade.ARMS


def test_refuse_changed_axes_and_inappropriate_projection():
    previous = dict.fromkeys(OLD.AXES, "axis") | dict(
        fit=grade.verify_pair_decisions.FIT,
        rotation_fit=OLD.FIT,
        rotation_issue=OLD.ISSUE,
        catalogue=grade.catalogue_replay.RECEIPT_SHA,
        support=grade.isomer_support.RECEIPT_SHA,
        rotation=grade.rotation_support.RECEIPT_SHA,
        shape=[5, 88171434],
        allow_promotion=False,
        arms=list(OLD.NEW),
        observations="original",
    )
    inputs = dict(fit="excluded", receiver="held")
    current = dict(
        previous,
        fit="current",
        challenge_fit=previous["fit"],
        challenge_issue=grade.verify_pair_decisions.ISSUE,
        arms=list(grade.NEW),
        observations=inputs,
        projections=grade.PROJECTIONS,
        latent=grade.LATENT,
    )
    grade.check_issue("current", current, previous, inputs)
    for change in (
        dict(arms=list(reversed(grade.NEW))),
        dict(latent=dict(grade.LATENT, structure=256)),
        dict(projections=dict(grade.PROJECTIONS, adaptive="original")),
        dict(challenge_fit=OLD.FIT),
        dict(candidates="new"),
        dict(observations="original"),
    ):
        with pytest.raises(ValueError, match="axes"):
            grade.check_issue("current", current | change, previous, inputs)


def test_control_slot_in_predecessor_grade_follows_an_extra_comparison_row(tmp_path):
    order = np.arange(6 * 7 * 25, dtype=np.int32).reshape(6, 7, 25)
    counts = np.arange(2 * 7 * 6 * 2, dtype=np.int32).reshape(2, 7, 6, 2)
    ref = dict(arms=OLD.ARMS, payload_shapes={})
    for key, value in (("order", order), ("counts", counts)):
        value.tofile(tmp_path / (key + ".i32"))
        ref[key] = grade.lab.data.sha(value)
        ref["payload_shapes"][key] = list(value.shape)
    old = OLD.ARMS.index("tower")
    grade.verify_control(tmp_path, ref, np.roll(order, -old, axis=0), np.roll(counts, -old, axis=2))
    wrong = OLD.NEW.index("tower")
    with pytest.raises(ValueError, match="changed tower"):
        grade.verify_control(tmp_path, ref, np.roll(order, -wrong, axis=0), np.roll(counts, -wrong, axis=2))
    counts[0, 0, 0, 0] += 1
    counts.tofile(tmp_path / "counts.i32")
    with pytest.raises(ValueError, match="parent payload"):
        grade.verify_control(tmp_path, ref, np.roll(order, -old, axis=0), np.roll(counts, -old, axis=2))


def test_tower_contrast_and_descriptive_rot_pair_are_distinct():
    info = dict(scores={"rot_pair": {"rr25": 0.50}, "tower": {"rr25": 0.75}})
    rr = np.tile([0.75, 0.875, 0.75, 0.75, 0.75, 0.75], (6, 1))
    row = grade.summarize(np.array([1, 1, 2, 3, 3, 4]), dict(rr25=rr), info)
    assert row["matched"]["recurrence - tower"]["rr25"]["delta"] == 0.125
    assert row["delta_vs_rot_pair"]["recurrence"]["rr25"] == 0.375
    assert row["matched"]["replay - tower"]["rr25"]["simultaneous95"] == [0, 0]
    rr[:, 0] = 0.50
    with pytest.raises(ValueError, match="tower outcome"):
        grade.summarize(np.arange(len(rr)), dict(rr25=rr), info)


def test_sole_first_requires_no_other_rival_at_target_tolerance():
    check = grade.verify_pair_decisions.endpoint
    for row, expected in (
        ([3, 2, 1], (1, True, False)),
        ([3, 2, 4], (1, False, True)),
        ([3, 2, 3 + 1e-6], (1, False, False)),
        ([3, 2], (1, True, False)),
    ):
        assert check(np.asarray(row, float), 0, 1) == expected
    with pytest.raises(ValueError, match="identities"):
        check(np.zeros(3), 0, 0)


def test_old_grade_replays_pair_support_and_full_list_attribution():
    shape = (4, 4, len(ARMS))
    paired = np.zeros(shape)
    paired[0] = 1.0
    paired[2, :, 0] = [1, 1, -2, -1]
    paired[2, :, -1] = [-2, 1, 1, 1]
    paired[2, :, 1:-1] = 1
    rows = np.arange(8).reshape(4, 2)
    families = np.array([[1, 2], [1, 3], [4, 5], [6, 7]])
    subsets = dict(close=np.ones(4, bool))
    credit = np.zeros((8, len(ARMS), 3))
    credit[:2, 0, :] = 1
    credit[2:, -1, :] = 1
    old_col = OLD.ARMS.index("tower")
    sent = np.arange(len(ARMS))
    sent[old_col], sent[0] = 0, old_col
    cells, stages = OLD.pair_grade(OLD.ARMS, paired[:, :, sent], families, rows, subsets, credit[:, sent])
    out = grade.reciprocal(paired, families, rows, subsets, credit, dict(cells=cells, stages=stages))
    assert out["cells"]["close"]["scores"]["tower"]["both"] == 0.5
    assert out["stages"]["close"]["scores"]["adaptive"]["full_both"] == 0.75
    assert out["stages"]["close"]["matched"]["adaptive - tower"]["blocked"]["delta"] == -0.25
