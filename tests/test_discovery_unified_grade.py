import numpy as np
import pytest

from scripts.discovery import unified_grade as grade


def test_sample_preserves_all_misses_and_is_independent_of_row_order():
    ids = np.arange(100, dtype="<u4")
    absent = ids % 13 == 0
    kept = grade.sample(ids, absent, 35)
    assert len(kept) == 35 + absent.sum()
    assert absent[kept].sum() == absent.sum()
    order = np.roll(np.arange(len(ids)), 29)
    again = grade.sample(ids[order], absent[order], 35)
    np.testing.assert_array_equal(kept, np.sort(order[again]))


def test_empty_abstains_and_identical_drawing_cannot_displace():
    db = np.array([2, 1, 3.0])
    empty = np.zeros(0, bool)
    assert grade.compare(db, 0, db[:0], empty, empty) == [(1, 0), (25, 0), (1, 0)]
    assert grade.compare(db, 0, np.array([20.0]), np.array([True]), np.array([True]))[-1] == (1, 0)
    with pytest.raises(ValueError, match="absent"):
        grade.compare(db, -1, np.array([20.0]), np.array([True]), np.array([True]))


def test_relative_tie_straddles_last_paid_position():
    db = np.r_[np.ones(24) * 10, 1.000009]
    result = grade.compare(db, -1, np.array([1.0]), np.array([True]), np.array([False]))
    assert result == [(25, 0), (0, 0), (24, 1)]
    np.testing.assert_allclose(grade.credit(np.asarray(result)), [[0, 0, 0], [1, 1, 1], [0.02, 0, 0.5]])


def test_top_order_matches_physical_tie_order_and_preserves_padding():
    np.testing.assert_array_equal(grade.leaders(np.ones(27), 34), np.arange(34, 59))
    np.testing.assert_array_equal(grade.leaders(np.array([1.0, 2.0, 1.0]), 4)[:4], [5, 4, 6, -1])


def test_displacement_and_alternate_drawing():
    db = np.array([3.0, 2.0])
    z = np.array([4.0, 3.0])
    arr = np.zeros(2, bool)
    assert grade.compare(db, 0, z, arr, arr)[-1] == (1, 1)
    assert grade.compare(db, 1, z, np.array([True, False]), arr)[-1] == (0, 0)
    assert grade.compare(db, 0, z, np.array([False, True]), arr)[-1] == (1, 0)


def test_joint_resampling_accounts_for_shared_families():
    family = np.tile(np.arange(7), 2)
    mask = np.repeat([False, True], 7)
    delta = np.r_[np.arange(7), -np.arange(7)][:, None]
    draws = grade.resample(delta, mask, family, draws=67)
    assert draws.std() > 0
    np.testing.assert_allclose(draws.sum(1), 0)


def test_fixed_prevalence_uses_conditional_changes_and_known_full_baseline():
    db = np.array([[25, 0], [3, 0], [0, 0], [25, 0], [25, 0], [25, 0]])
    generate = np.array([[25, 0], [25, 0], [25, 0], [1, 0], [1, 0], [1, 0]])
    union = np.array([[25, 0], [3, 0], [1, 0], [2, 0], [2, 0], [2, 0]])
    missing = np.repeat([False, True], 3)
    family = np.tile(np.arange(3), 2)
    baseline = grade.credit(np.vstack([db[:3], db]))
    data = dict(
        counts=np.stack([db, generate, union], axis=1),
        missing=missing,
        family=family,
        audit=np.ones((6, 7)),
        outside=np.zeros((6, 4), bool),
    )
    result = grade.economics(data, baseline, np.arange(9) >= 6)
    assert result["rates"]["population"]["delta"][0] == pytest.approx(0)
    assert result["break_even"] == pytest.approx(1 / 3)
    assert result["rates"]["sample"]["delta"][0] == pytest.approx(1 / 12)
    assert result["rates"]["example"]["delta"][0] == pytest.approx(0.15 / 3 - 0.85 / 6)


def fixture():
    return dict(
        ptr=np.array([0, 2, 3, 3]),
        slots=np.array([0, 1, 2]),
        owners=np.arange(3),
        formula=np.array([[1], [2], [2]]),
        group=np.array([0, 1, 1]),
        off=np.array([0, 2, 3]),
        exact=np.array([[1, 2, 2], [2, 3, 2], [1, 2, 2]], dtype=np.int32),
    )


def test_inventory_cap_distinguishes_extrapolation_from_impossibility():
    formula = np.array([[11, 8, 0], [40, 12, 0], [11, 14, 0], [10, 8, 1], [7, 8, 0], [42, 8, 0]])
    states = grade.outside_envelope(formula, np.arange(len(formula)) < 2)
    np.testing.assert_array_equal(
        states[2:],
        [
            [1, 0, 0, 0],
            [1, 0, 0, 1],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
    )


def test_bad_routing_and_duplicated_graphs_are_rejected():
    menu = fixture()

    def verify():
        grade.check_menu(menu, np.arange(3), menu["formula"], np.ones(3, np.float32))

    verify()
    menu["slots"][1] = 2
    with pytest.raises(ValueError, match="foreign"):
        verify()
    menu["slots"][1] = 1
    menu["exact"][1] = menu["exact"][0]
    with pytest.raises(ValueError, match="duplicate graph"):
        verify()


def test_comparison_separates_arrivals_and_displacement(monkeypatch, tmp_path):
    # A new first, a lost first and a hit retained at half credit.
    import json

    mono = np.arange(3)
    path = tmp_path / "competition.npz"
    previous = np.zeros((3, 3, 8))
    previous[1:, 2, :] = 1
    audit = np.zeros((3, 7))
    audit[1:, 5] = 1
    np.savez(path, owners=mono, family=mono, audit=audit, outcome=previous)
    receipt = tmp_path / "competition.json"
    receipt.write_text(json.dumps(dict(outputs=grade.grammar.digest(path))))
    monkeypatch.setattr(grade.database, "ROOT", tmp_path)
    monkeypatch.setattr(grade, "DEDUP", grade.grammar.digest(receipt))
    current = np.zeros((3, 3, 2), np.int32)
    current[:, 2, 0] = [0, 25, 1]
    audit[[0, 2], 3] = 1
    data = dict(owners=mono, family=mono, missing=np.ones(3, bool), counts=current, audit=audit)
    result = grade.comparison(data)
    assert result["delta"][0] == pytest.approx(-1 / 6)
    assert result["support"]["new"]["contribution"][0] == pytest.approx(1 / 3)
    assert result["support"]["lost"]["contribution"][0] == pytest.approx(-1 / 3)
    data["owners"] = mono[::-1]
    with pytest.raises(ValueError, match="unmatched"):
        grade.comparison(data)
