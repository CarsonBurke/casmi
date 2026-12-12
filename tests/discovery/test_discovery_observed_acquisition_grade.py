from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_acquisition_grade as grade


def test_acquisition_family_includes_both_policies_and_interventions():
    run = grade.event.trial(grade.TRIAL)
    keys = ("paired", "hazard", *grade.event.arms(run))
    pairs = grade.comparisons(keys)
    assert len(pairs) == len(set(pairs)) == 40
    for p in grade.direct.POLICIES:
        for arm in ("repeat", "bundle", "metadata", "public", "erased"):
            assert (f"{p}.scan", f"{p}.{arm}") in pairs
        assert (f"{p}.bundle", f"{p}.repeat") in pairs
    with pytest.raises(ValueError):
        grade.comparisons(keys[:-1])


def test_labels_unreachable_on_foreign_pin_role_or_repeat(monkeypatch):
    run = grade.event.trial(grade.TRIAL)

    def refuse(*args):
        raise ValueError("changed repeat")

    monkeypatch.setattr(grade.previous, "replay", refuse)
    monkeypatch.setattr(grade.judge, "closure", lambda: pytest.fail("requested labels"))
    with pytest.raises(ValueError, match="development"):
        grade.assess(run, grade.FIT, grade.PIN, "test")
    with pytest.raises(ValueError, match="development"):
        grade.assess(run, grade.FIT, "wrong", "history")
    with pytest.raises(ValueError, match="changed repeat"):
        grade.assess(run, grade.FIT, grade.PIN, "prospective")


def test_repeat_difference_of_one_bit_blocks_every_role():
    shape = (1, 1, 1)
    effects = {r: {p: np.zeros(shape, np.float32) for p in grade.direct.POLICIES} for r in grade.event.ROLES}
    old = {r: {p: x.copy() for p, x in row.items()} for r, row in effects.items()}
    binding = {r: dict(owners="owner", rows="rows") for r in effects}
    grade.previous.prior.references(effects, 0, old, 0, binding, binding)
    effects["history"]["products"][0, 0, 0] = -0.0
    with pytest.raises(ValueError, match="misaligned"):
        grade.previous.prior.references(effects, 0, old, 0, binding, binding)


def test_margin_accounting_distinguishes_within_and_cross_formula_changes():
    menu = SimpleNamespace(sid=np.array([[5, 7, 9]] * 3), groups=np.array([[2, 3, 2]] * 3))
    bundle = np.array([[0.0, 10.0, 0.0], [10.0, 0.0, 0.0], [0.0, 8.0, 0.0]])
    scan = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])
    scores = dict(paired=scan, repeat=scan, scan=scan, bundle=bundle)
    slot = np.array([0, 0, 3])
    rows = grade.common.outcomes(scores, menu, slot)
    loss = grade.audit.costs(menu, scores, slot, rows)
    result = grade.describe(np.ones(3, bool), rows, loss)
    assert result["retained"] == 2
    control = result["scores"]["scan"]
    assert control["vs_repeat"]["first_rescues"] == 0
    assert control["vs_bundle"] == dict(
        first_rescues=1, first_losses=1, cross_rescues=1, cross_losses=0, changed=3
    )
    assert control["nll"] == pytest.approx(control["formula_nll"] + control["structure_nll"])
