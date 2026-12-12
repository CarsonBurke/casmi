from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_yield_grade as grade


def fixture():
    original = {
        r: {p: np.ones((2, 3, 5), np.float32) for p in grade.direct.POLICIES} for r in grade.event.ROLES
    }
    projected = {
        r: {p: np.ones((3, 3, 5), np.float32) for p in grade.direct.POLICIES} for r in grade.event.ROLES
    }
    current = {r: dict(owners=r, rows="abc") for r in original}
    return original, projected, current


def test_compare_entire_control_including_sign_bit_of_zero():
    old, new, proof = fixture()
    old["prospective"]["products"][1, 0, 4] = 0
    new["prospective"]["products"][2, 0, 4] = 0
    grade.references(new, 2, old, 1, proof, proof)
    new["prospective"]["products"][2, 0, 4] = -0.0
    with pytest.raises(ValueError, match="misaligned"):
        grade.references(new, 2, old, 1, proof, proof)


def test_require_all_roles_and_policies_before_grading():
    old, new, proof = fixture()
    new["history"].pop("full")
    with pytest.raises(ValueError, match="population"):
        grade.references(new, 2, old, 1, proof, proof)
    new.pop("history")
    with pytest.raises(ValueError, match="role"):
        grade.references(new, 2, old, 1, proof, proof)
    with pytest.raises(ValueError, match="development"):
        grade.assess(None, None, None, "test")


def test_reader_primary_and_family_contrasts():
    run = grade.event.trial("yield_reader_issue")
    arms = ("paired", "hazard", *grade.event.arms(run))
    pairs = grade.grade.comparisons(run.PRIMARY[0], arms, grade.direct.POLICIES)
    assert run.PRIMARY == ("combined", "independent")
    assert len(pairs) == len(set(pairs)) == 34
    assert ("products.combined", "products.independent") in pairs


def test_attribution_keeps_paired_and_independent_comparators_separate():
    menu = SimpleNamespace(sid=np.array([[5, 7, 9], [8, 4, 1]]), groups=np.array([[2, 3, 2], [4, 4, 9]]))
    paired = np.array([[0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    independent = np.array([[0.0, 10.0, 0.0], [0.0, 8.0, 0.0]])
    combined = np.array([[10.0, 0.0, 2.0], [0.0, 10.0, 0.0]])
    prices = dict(paired=paired, independent=independent, combined=combined)
    slot = np.array([0, 1])
    rows = grade.common.outcomes(prices, menu, slot)
    losses = grade.audit.costs(menu, prices, slot, rows)
    d = grade.describe(np.ones(2, bool), rows, losses)["scores"]["combined"]
    assert d["rescued"] == 2
    assert d["vs_independent"]["first_rescues"] == d["vs_independent"]["cross_rescues"] == 1
    assert d["vs_independent"]["formula_better_5"] == 1
    assert d["nll"] == pytest.approx(d["formula_nll"] + d["structure_nll"])
