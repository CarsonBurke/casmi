"""Exposure, identity, signed controls and joint contrasts for supplied formula rankings."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import crossfit_mass_grade as grade


def test_only_training_negative_support_can_differ():
    old = dict.fromkeys(grade.issue.AXES, "identity") | dict(
        fit=grade.join_issue.ADAPTIVE_FIT,
        contract="base",
        catalogue=grade.catalogue_replay.RECEIPT_SHA,
        projections=grade.adaptive_grade.PROJECTIONS,
        latent=grade.adaptive_grade.LATENT,
        arms=list(grade.adaptive_grade.NEW),
        shape=[5, 88171434],
        allow_promotion=False,
    )
    new = dict(
        old,
        fit="new",
        adaptive_fit=old["fit"],
        adaptive_issue=grade.join_issue.ADAPTIVE_ISSUE,
        adaptive_contract=old["contract"],
        bank=grade.issue.BANK,
        inherited=grade.issue.release.OOF,
        arms=list(grade.ARMS[1:]),
        shape=[len(grade.ARMS) - 1, 88171434],
        observations="original",
        projections=dict.fromkeys(grade.ARMS[1:], "original"),
        latent=dict.fromkeys(grade.ARMS[1:], 1024),
        allow_evaluation=False,
    )
    grade.check_issue("new", new, old)
    for change in (
        dict(arms=list(reversed(new["arms"]))),
        dict(inherited="other"),
        dict(bank=grade.issue.release.SUPPORT),
        dict(projections=dict(new["projections"], leaders="recurrence")),
        dict(candidates="reordered"),
        dict(latent=dict(new["latent"], uniform=256)),
        dict(owners="reassigned"),
        dict(allow_promotion=True),
    ):
        with pytest.raises(ValueError, match="axes"):
            grade.check_issue("new", new | change, old)


def test_label_translation_and_all_ten_effects_are_oriented():
    price = np.array([0.1, 0.3, 0.2, 0.7, 0.8])
    family = np.repeat([1, 2, 3, 4], 2)
    values = np.broadcast_to(price[None, :, None], (8, 5, 3))
    summary = grade.challenge_grade.summarize(grade.SLOTS, family, {"rr25": values[..., 0]})
    row = dict(owners=8, families=4, scores=dict(structure={"rr25": 0.1}))
    named = grade.named(dict(all=deepcopy(summary)), dict(all=row))["all"]
    assert tuple(named["scores"]) == grade.ARMS
    assert named["matched"]["leaders - structure"]["rr25"]["delta"] == pytest.approx(0.1)
    effect = grade.primary(family, values, draws=32)["rr25"]
    assert len(effect) == 10
    assert effect["leaders - uniform"]["simultaneous95"] == pytest.approx([-0.1, -0.1])
    assert effect["uncertainty - leaders"]["delta"] == pytest.approx(0.5)
    assert effect["stratified - structure"]["delta"] == pytest.approx(0.7)
    summary["scores"] = dict(reversed(summary["scores"].items()))
    with pytest.raises(ValueError, match="wrong diagnostic"):
        grade.named(dict(all=summary), dict(all=row))


def test_shared_family_contrasts_preserve_resampling_correlation():
    values = np.zeros((40, 5, 3))
    values[:20, 1] = 1
    values[20:, 2] = 1
    family = np.repeat([0, 1], 20)
    paired = grade.primary(family, values, draws=96)["rr25"]
    assert paired["leaders - uniform"]["bootstrap95"] == [-1, 1]
    assert paired["stratified - structure"]["simultaneous95"] == [0, 0]
    with pytest.raises(ValueError, match="invalid credit"):
        grade.primary(family, values[:, :-1])


def test_native_slots_omit_gaps_and_preserve_sentinel():
    native = SimpleNamespace(rep_start=np.array([10, 25, 33]), off=np.array([0, 4, 5, 8]))
    rows = np.array([-1, 0, 9, 10, 11, 13, 14, 24, 25, 26, 33, 35, 36, 222])
    answer = grade.compact(native, rows)
    np.testing.assert_array_equal(answer, [-1, -1, -1, 0, 1, 3, -1, -1, 4, -1, 5, 7, -1, -1])


def test_draws_prefix_and_padding_are_counted_separately():
    table = SimpleNamespace(
        slots=np.array([0, 2, 3, 6, 7]),
        maps=np.tile([0, 1, 4, 5], (24, 1)),
        prefix=np.full((2, 31), 5),
        groups=np.array([0, 0]),
        population=np.array([33]),
    )
    table.prefix[0, :2] = [1, 2]
    table.prefix[1, :9] = [2] * 8 + [3]
    query = np.array([-1, 0, 1, 2, 3, 4, 6, 7, 8])
    uniform, head, prefix = grade.proposal_contacts(table, query)
    np.testing.assert_array_equal(query[uniform], [0, 2, 7])
    np.testing.assert_array_equal(query[head], [2, 3])
    np.testing.assert_array_equal(query[prefix], [2, 3, 6])
    table.maps[0, -1] = -1
    with pytest.raises(ValueError, match="sentinel"):
        grade.proposal_contacts(table, query)
    table.maps[0, -1] = 5
    table.prefix[1, 8] = 5
    with pytest.raises(ValueError, match="undrawn"):
        grade.proposal_contacts(table, query)


def test_margin_uses_other_physical_row_even_on_tie_and_preserves_missing():
    c = SimpleNamespace(
        answers=np.array([1, 3, 6, -1]),
        bank=SimpleNamespace(group=np.arange(4), rep_start=np.array([7, 14, 28, 42])),
        layout=SimpleNamespace(starts=np.array([0, 3, 6, 7]), scores=np.array([0, 3, 6, 7, 9])),
    )
    prices = np.array([4, 5, 3, 5, 4, 5, 2, 2, 1])
    order = np.tile(np.array([[8, 7], [16, 14], [28, -1], [42, 43]]), (5, 1, 1))
    margin, active = grade.margins(c, [prices] * 5, order)
    np.testing.assert_array_equal(margin[:, 0], [1, 0, 0, 0])
    np.testing.assert_array_equal(active, [1, 1, 0, 0])
    order[1, 0, 1] = 8
    with pytest.raises(ValueError, match="invalid margin"):
        grade.margins(c, [prices] * 5, order)


def test_within_formula_effect_omits_unmatched_groups():
    group = np.array([0, 1, 1, 1, 2, 2, 2, 3])
    contact = np.array([0, 0, 0, 1, 1, 1, 0, 1], bool)
    delta = np.array([10, 1, 3, 1, 4, 6, 3, -10])
    result = grade.matched(group, contact, np.column_stack((delta, 2 * delta)))
    assert result == dict(owners=6, exposed=3, groups=2, rr25=1.0, margin=2.0)
    assert grade.matched(group, group == 1, np.zeros((8, 2)))["groups"] == 0


def test_exhaustive_groups_contribute_no_extra_head_exposure():
    table = SimpleNamespace(
        slots=np.array([0, 1]),
        maps=np.tile([0, 1, 2], (24, 1)),
        prefix=np.full((1, 31), 2),
        groups=np.array([0]),
        population=np.array([2]),
    )
    table.prefix[0, :2] = [1, 0]
    regular, head, prefix = grade.proposal_contacts(table, np.array([-1, 0, 1]))
    np.testing.assert_array_equal(regular, [0, 1, 1])
    assert not head.any() and not prefix.any()
