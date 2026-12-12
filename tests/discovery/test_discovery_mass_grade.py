"""Independent factorial arithmetic and fixed-catalogue control checks."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.discovery import mass_grade as grade


def test_grid_roles_projection_order_anchor_coefficient_and_inherited_axes_are_fixed():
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
    releases = ("fitting", "receiver", "grid")
    now = dict(
        prior,
        fit="fresh",
        adaptive_fit=prior["fit"],
        adaptive_issue=grade.issuer.ADAPTIVE_ISSUE,
        adaptive_contract=prior["contract"],
        arms=list(grade.issuer.NAMES),
        shape=[3, 88171434],
        projections=grade.issuer.PROJECTIONS,
        latent=grade.issuer.LATENT,
        observations="original+mass",
        mass_fit=releases[0],
        mass_receiver=releases[1],
        grid=releases[2],
        anchor_weight=grade.issuer.ANCHOR_WEIGHT,
    )
    grade.check_issue("fresh", now, prior, releases)
    assert 64 / 9216 + now["anchor_weight"] / 2048 == 64 / 2048
    for change in (
        dict(projections=dict(now["projections"], anchor="mass")),
        dict(latent=dict(now["latent"], joint=256)),
        dict(arms=["anchor", "mass", "joint"]),
        dict(grid="other"),
        dict(mass_receiver="fitting", mass_fit="receiver"),
        dict(observations="original"),
        dict(anchor_weight=64),
        dict(rotation="other"),
        dict(candidates="new"),
        dict(allow_promotion=True),
    ):
        with pytest.raises(ValueError, match="factorial"):
            grade.check_issue("fresh", now | change, prior, releases)


def test_family_bootstrap_and_six_effect_band_match_explicit_owner_multiplicities():
    family = np.array([0, 0, 1, 2, 2, 2, 3, 4, 4])
    scores = np.random.default_rng(42).random((len(family), 4))
    draws = 4096
    out = grade.factorial(family, dict(rr25=scores, first=1 - scores), draws=draws)
    base, mass, anchor, joint = scores.T
    independent = np.stack(
        [
            mass - base,
            anchor - base,
            joint - base,
            joint - anchor,
            joint - mass,
            (joint - anchor) - (mass - base),
        ],
        axis=1,
    )
    selected = np.random.default_rng(38015).integers(5, size=(draws, 5))
    owner_weight = (selected[:, :, None] == family).sum(1)
    means = (owner_weight @ independent) / owner_weight.sum(1, keepdims=True)
    effect = independent.mean(0)
    scale = means.std(0, ddof=1)
    critical = np.quantile((np.abs(means - effect) / scale).max(1), 0.95)
    assert tuple(out["rr25"]["scores"]) == grade.ARMS
    for i, label in enumerate(grade.EFFECTS):
        cell = out["rr25"]["effects"][label]
        assert cell["delta"] == pytest.approx(effect[i])
        assert out["first"]["effects"][label]["delta"] == pytest.approx(-effect[i])
        np.testing.assert_allclose(cell["bootstrap95"], np.quantile(means[:, i], [0.025, 0.975]))
        np.testing.assert_allclose(
            cell["simultaneous95"], effect[i] + np.array([-1, 1]) * scale[i] * critical
        )


def test_additive_signature_degenerate_bands_and_invalid_credits():
    family = np.arange(5)
    x = np.tile([0.25, 0.5, 0.375, 0.625], (5, 1))
    out = grade.factorial(family, dict(rr25=x))["rr25"]["effects"]
    assert out["interaction"]["simultaneous95"] == [0, 0]
    assert out["joint - anchor"]["delta"] == out["mass - structure"]["delta"] == 0.25
    assert out["joint - mass"]["delta"] == out["anchor - structure"]["delta"] == 0.125
    x[3, -1] = 1.01
    with pytest.raises(ValueError, match="credit"):
        grade.factorial(family, dict(rr25=x))


@pytest.mark.parametrize("slots", [grade.SLOTS, grade.join_grade.SLOTS])
def test_frozen_helpers_emit_current_arm_names_and_primary_family_is_expanded(slots):
    family = np.repeat(np.arange(4), 2)
    x = np.random.default_rng(4).random((len(family), 4))
    raw = grade.challenge_grade.summarize(slots, family, dict(rr25=x))
    ref = {"all": dict(owners=8, families=4, scores={"structure": {"rr25": float(x[:, 0].mean())}})}
    wrong = deepcopy(raw)
    wrong["scores"] = dict(reversed(wrong["scores"].items()))
    with pytest.raises(ValueError, match="columns"):
        grade.bind({"all": wrong}, ref, slots)
    row = grade.bind({"all": raw}, ref, slots)["all"]
    assert tuple(row["scores"]) == grade.ARMS
    assert not any(key in json.dumps(row) for key in ("decoy", "transfer", "rot_pair"))
    result = grade.factorial(family, dict(rr25=x))
    grade.expand_primary(row, result)
    for name, metrics in row["matched"].items():
        assert metrics["rr25"]["simultaneous95"] == result["rr25"]["effects"][name]["simultaneous95"]
    result["rr25"]["effects"]["mass - structure"]["delta"] += 0.1
    with pytest.raises(ValueError, match="paired"):
        grade.expand_primary(row, result)


def test_oracle_interaction_uses_credit_after_correcting_ties_and_missing_answers():
    answers = np.array([-1, 1, 2, 3])
    counts = np.zeros((4, 4, 2), dtype=np.int32)
    counts[0, :, 0] = 25
    counts[1, :, 1] = [1, 0, 1, 0]
    counts[2, :, 0] = [1, 1, 1, 0]
    near = np.zeros_like(counts)
    near[1] = counts[1]
    credit = grade.lab.frozen.credit(*counts.reshape(-1, 2).T).reshape(4, 4, 3)
    loss = grade.challenge_grade.opportunity(answers, counts, near, credit)
    corrected = {side: credit[..., 0] + loss[f"beat_{side}_rr25"] for side in ("near", "far")}
    np.testing.assert_array_equal(corrected["near"][0], 0)
    np.testing.assert_array_equal(corrected["far"][0], 0)
    np.testing.assert_array_equal(corrected["near"][1], 1)
    np.testing.assert_array_equal(corrected["far"][2], 1)
    out = grade.factorial(np.arange(4), corrected)
    assert out["near"]["effects"]["interaction"]["delta"] == 0.125
    assert out["far"]["effects"]["interaction"]["delta"] == 0
