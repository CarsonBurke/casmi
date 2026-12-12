"""Verify fixed-capacity objective comparisons and inherited control identity."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.discovery import join_grade as grade


def test_no_observation_capacity_or_counterfactual_drift():
    prior = dict.fromkeys(grade.challenge_grade.AXES, "physical") | dict(
        fit=grade.issuer.ADAPTIVE_FIT,
        catalogue=grade.catalogue_replay.RECEIPT_SHA,
        contract="base",
        arms=list(grade.adaptive_grade.NEW),
        shape=[5, 88171434],
        allow_promotion=False,
        projections=grade.adaptive_grade.PROJECTIONS,
        latent=grade.adaptive_grade.LATENT,
    )
    now = dict(
        prior,
        fit="fresh",
        adaptive_fit=prior["fit"],
        adaptive_issue=grade.issuer.ADAPTIVE_ISSUE,
        adaptive_contract=prior["contract"],
        arms=list(grade.NEW),
        shape=[3, 88171434],
        projections=grade.issuer.PROJECTIONS,
        latent=grade.issuer.LATENT,
        observations="original",
        counterjoin="pairs",
    )
    grade.check_issue("fresh", now, prior, "pairs")
    for change in (
        dict(projections=dict(now["projections"], transfer="recurrence")),
        dict(latent=dict(now["latent"], both=256)),
        dict(arms=list(reversed(grade.NEW))),
        dict(rotation="other"),
        dict(candidates="new"),
        dict(counterjoin="other"),
        dict(adaptive_issue="other"),
        dict(adaptive_contract="other"),
        dict(allow_promotion=True),
    ):
        with pytest.raises(ValueError, match="axes"):
            grade.check_issue("fresh", now | change, prior, "pairs")


def test_structure_is_different_offset_in_issued_and_graded_scores(tmp_path):
    order = np.arange(6 * 7 * 25, dtype=np.int32).reshape(6, 7, 25)
    counts = np.arange(2 * 7 * 6 * 2, dtype=np.int32).reshape(2, 7, 6, 2)
    ref = dict(arms=list(grade.adaptive_grade.ARMS), payload_shapes={})
    for name, values in (("order", order), ("counts", counts)):
        values.tofile(tmp_path / f"{name}.i32")
        ref["payload_shapes"][name] = list(values.shape)
        ref[name] = grade.lab.data.sha(values)

    def check(slot):
        grade.verify_control(tmp_path, ref, order[[slot, 0, 1, 2]], counts[:, :, [slot, 0, 1, 2]])

    check(4)
    with pytest.raises(ValueError, match="changed Structure"):
        check(3)
    counts[1, 0, 0, 1] += 1
    counts.tofile(tmp_path / "counts.i32")
    with pytest.raises(ValueError, match="bad Structure"):
        check(4)


def test_positional_credit_deltas_are_against_structure_and_only_structure():
    values = np.tile([0.25, 0.375, 0.125, 0.25], (8, 1))
    row = grade.challenge_grade.summarize(grade.SLOTS, np.repeat(np.arange(4), 2), {"rr25": values})
    row["ties"] = dict(zip(grade.SLOTS, [0, 2, 1, 7], strict=True))
    ref = {"all": dict(owners=8, families=4, ties={"structure": 0}, scores={"structure": {"rr25": 0.25}})}
    received = grade.bind({"all": deepcopy(row)}, ref)
    assert grade.SLOTS[0] not in json.dumps(received)
    out = received["all"]
    assert tuple(out["scores"]) == grade.ARMS
    assert out["ties"]["both"] == 7
    assert out["matched"]["decoy - structure"]["rr25"]["delta"] == 0.125
    assert out["matched"]["transfer - structure"]["rr25"]["simultaneous95"] == [-0.125, -0.125]
    assert out["matched"]["both - structure"]["rr25"]["simultaneous95"] == [0, 0]
    drift = deepcopy(row)
    drift["scores"] = dict(reversed(drift["scores"].items()))
    with pytest.raises(ValueError, match="slot"):
        grade.bind({"all": drift}, ref)
    ref["all"]["scores"]["structure"]["rr25"] = 0.5
    with pytest.raises(ValueError, match="outcomes"):
        grade.bind({"all": row}, ref)


def test_pair_states_and_independent_third_alternative_verifier():
    family = np.array([[1, 2], [1, 3], [4, 5], [6, 7]])
    owners = np.arange(8).reshape(4, 2)
    subsets = dict(close_complete=np.ones(4, bool))
    measurements = np.zeros((4, 4, 4))
    measurements[0, :, :] = 1
    measurements[2, :, :] = np.array([[1, 1, 1, 1], [-2, 1, 1, 1], [1, 1, -1, 1], [-1, 1, -2, 1]])
    credit = np.zeros((8, 4, 3))
    credit[:2, :, :] = 1
    credit[2:, 1, :] = 1
    cells, stages = grade.challenge_grade.pair_grade(
        grade.SLOTS, measurements, family, owners, subsets, credit
    )
    for rows in (cells, stages):
        old = deepcopy(rows)
        for row in old.values():
            row["scores"] = {"structure": row["scores"][grade.SLOTS[0]]}
        grade.bind(rows, old)
        assert grade.SLOTS[0] not in json.dumps(rows)
    assert cells["close_complete"]["scores"]["structure"]["assigned"] == 0.625
    out = stages["close_complete"]
    assert out["scores"]["structure"]["blocked"] == 0.25
    assert out["scores"]["both"]["blocked"] == 0.75
    assert out["matched"]["decoy - structure"]["full_both"]["delta"] == 0.75
    changes = out["transitions"]["changes"]["decoy"]["count"]
    assert np.sum(changes, axis=0).tolist() == [0, 0, 0, 0, 4]
    assert grade.verify_pair_decisions.endpoint(np.array([2.0, 1.0, 4.0]), 0, 1) == (1.0, False, True)
