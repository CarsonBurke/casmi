"""Synthetic role and ranking fixtures. No archive or benchmark access."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import atom_menu_grade as grade
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery import atom_menu_issue as issue


def test_stable_archive_addresses_keep_missing_queries():
    owner = np.array([1, 3, 1, 3, 3, 0])
    col, shape = inputs.addresses(owner, 5)
    assert shape == (5, 3)
    np.testing.assert_array_equal(col, [0, 0, 1, 1, 2, 0])


def test_family_split_keeps_missing_and_rejects_padding():
    data = SimpleNamespace(
        target=np.array([1, 2, 0, 0], np.uint8),
        family=np.array([0, 0, 1, 1]),
        folds=np.array([1, 1, 4, 4]),
    )
    mask = np.array([[1, 1], [1, 0], [1, 1], [1, 0]], bool)
    labels = inputs.partition(data, mask)
    np.testing.assert_array_equal(labels.target, [1, -1, 0, 0])
    np.testing.assert_array_equal(labels.validation, [1, 0, 0, 0])
    np.testing.assert_array_equal(labels.train, [0, 0, 1, 1])
    np.testing.assert_array_equal(labels.held, [1, 1, 0, 0])
    data.target[1] = 1
    with pytest.raises(ValueError, match="padding"):
        inputs.partition(data, mask)


def test_conserve_source_mass_at_noncontiguous_eligible_addresses():
    # Source, formula and owner all change over the same numeric score support.
    group = np.array([[2, 3, 2, 4, 3, 3], [2, 2, 3, 3, -1, -1]])
    base = np.array([[1000.0, 1.0, 999.0, 5.0, 2.0, -1.0], [0.0, -1.0, -1000.0, -999.0, 0.0, 0.0]])
    active = group >= 0
    active[0, 4] = False
    out = grade.reprice(group, base, np.arange(12).reshape(group.shape), active)
    np.testing.assert_array_equal(out[~active], base[~active])
    assert out[0, 3] == base[0, 3] and out[0, 0] < out[0, 2]
    for i in range(2):
        for code in np.unique(group[i, active[i]]):
            select = group[i] == code
            np.testing.assert_allclose(
                np.logaddexp.reduce(base[i, select]), np.logaddexp.reduce(out[i, select]), atol=1e-10
            )


def test_literal_and_fractional_ties_with_empty_and_ineligible_answers():
    score = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    support = np.array([[1, 1, 1], [0, 0, 0], [0, 1, 1]], bool)
    groups = np.array([[3, 3, 4], [-1, -1, -1], [1, 1, 2]])
    hit = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 0]], bool)
    ref = SimpleNamespace(hit=hit, tie=None)
    stats = grade.outcomes(ref, groups, score, support)
    np.testing.assert_allclose(stats["rr"], [(0.5 + 1 / 3) / 2, 0, 0])
    np.testing.assert_allclose(stats["within"], [0.75, 0, 0])
    assert stats["retained"] == 1
    ref.tie = np.array([[2, 1, 3], [0, 0, 0], [1, 2, 3]])
    stats = grade.outcomes(ref, groups, score, support)
    np.testing.assert_allclose(stats["rr"], [1 / 3, 0, 0])
    np.testing.assert_allclose(stats["within"], [0.5, 0, 0])


def test_signed_release_checks_every_axis(tmp_path, monkeypatch):
    monkeypatch.setattr(inputs, "ROOT", tmp_path)

    def menu(role):
        sid = np.array([[0, -1], [1, 2]], np.int32)
        price = np.zeros((2, 2), np.float32) if role != "w1" else None
        return inputs.Menu(role, np.array([5, 6]), sid, sid.copy(), sid >= 0, price, price)

    menus = {role: menu(role) for role in inputs.ROLES}
    z = {r: {arm: m.valid.astype(np.float32) for arm in issue.ARMS} for r, m in menus.items()}
    monkeypatch.setattr(inputs, "products", lambda: {k: v for k, v in menus.items() if k != "w1"})
    monkeypatch.setattr(inputs, "w1", lambda: menus["w1"])
    pin = issue.publish("example", menus, z, {"fit": "fixture"})
    assert set(issue.load("example", pin)) == set(inputs.ROLES)
    with pytest.raises(ValueError, match="occupied"):
        issue.publish("example", menus, z, {"fit": "fixture"})
    menus["w1"].sid[0, 0] = 42
    with pytest.raises(ValueError, match="wrong axes"):
        issue.load("example", pin)
    with pytest.raises(ValueError, match="support"):
        issue.validate(menus["w1"], z["w1"], np.ones((2, 2), bool))
    z["w1"]["atom"][0, 1] = np.nan
    with pytest.raises(ValueError, match="padding"):
        issue.validate(menus["w1"], z["w1"], menus["w1"].valid)


def test_paired_source_grade_keeps_historical_denominator(monkeypatch):
    from scripts.discovery import observed_context_grade

    def points(role, family, cells, rr, contrasts):
        assert role == "history" and ("all.joint", "all.ion") in contrasts
        assert ("generated.ion.1", "base") in contrasts
        assert len(set(contrasts)) == len(contrasts)
        return {name: value[:607].mean() * 0.85 + value[607:].mean() * 0.15 for name, value in rr.items()}, {}

    monkeypatch.setattr(observed_context_grade, "intervals", points)
    n = 845
    c3 = np.arange(n) >= 607
    sid = np.tile(np.arange(4), (n, 1))
    score = np.tile([4.0, 3.0, 2.0, 1.0], (n, 1))
    hit = np.where(c3[:, None], sid == 3, sid == 1)
    eligible = sid != 2
    eligible[0] = False
    ref = grade.Reference(
        score, hit, np.arange(n), {"c3": c3, "v13_C1C2": ~c3}, 0.85 * 0.5 + 0.15 * 0.25, sid, sid < 2
    )
    menu = inputs.Menu("w1", np.arange(n), sid, sid * 0, sid >= 0, None, None)
    predictions = {key: np.where(eligible, -2 * score, 0.0) for key in issue.ARMS}
    report = grade.compare(menu, predictions, eligible, ref)
    assert report["support"]["member"]["hits"] == 606
    assert report["support"]["generated"]["hits"] == 238
    assert report["points"]["generated.joint.1"] == pytest.approx(ref.expected)
    assert report["points"]["member.joint.1"] == pytest.approx(0.85 * 606.5 / 607 + 0.15 * 0.25)
    assert report["cells"]["generated_answer_eligible"]["rr"]["generated.ion"] == pytest.approx(1.0)
