"""Acquisition expansion safeguards for both original anchors and new conditions."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.retrieval import reflib_v2 as lib
from scripts.v33 import energy_roles as roles
from scripts.v33 import energy_roles_guard as guard


def candidates():
    pair = pl.DataFrame(
        {
            "s": [0],
            "t": [1],
            "row_x": [9],
            "row_y": [4],
            "owner_x": [42],
            "owner_y": [99],
            "formula": ["A"],
            "component": ["test"],
            "fold": [0],
            "similarity": [0.6],
            "lib": ["source"],
            "domain": ["domain"],
        }
    )
    scans = pl.DataFrame(
        {
            "pair": pl.Series([0] * 10, dtype=pl.UInt32),
            "scan_id": np.arange(10),
            "side": np.arange(10) % 2,
            "lib": ["source"] * 6 + ["second"] * 4,
            "domain": ["domain"] * 10,
            "adduct": ["ion"] * 10,
        }
    )
    ce = np.zeros((10, 6), np.float32)
    ce[:, 0] = [20, 20, 20, 20, 10, 10, 30, 30, 40, 50]
    ce[4:6, 1] = 30
    sp = SimpleNamespace(
        kept=np.ones(10, bool),
        charge=np.ones(10, int),
        ce=ce,
        domain_id=np.zeros(10, int),
        adduct_id=np.zeros(10, int),
        lib_id=np.arange(10) // 6,
    )
    return pair, scans, sp


def test_conserve_full_vector_and_channel_before_matching():
    pair, scans, sp = candidates()
    options = roles.nominate(pair, roles.conditions(scans.reverse(), sp))
    assert options["s"].to_list() == [0, 4, 6]
    assert options["selected"].to_list() == [True, False, False]
    assert options["same_channel"].to_list() == [True, True, False]
    assert options["stepped"].to_list() == [False, True, False]
    assert options["distinct_mean"].to_list() == [False, False, True]
    assert options["different_energy"].to_list() == [False, True, True]
    assert options["energy"].to_list() == [20, 20, 30]
    assert options.equals(guard.project(options, "held"))
    assert guard.project(options, "fit").is_empty()


def test_missing_anchor_or_cross_charge_fails():
    pair, scans, sp = candidates()
    sp.charge[0] = -1
    with pytest.raises(ValueError, match="anchor"):
        roles.nominate(pair, roles.conditions(scans, sp))
    sp.kept[9] = False
    with pytest.raises(ValueError, match="bad acquisition"):
        roles.conditions(scans, sp)


def synthetic(shifts):
    count = len(shifts)
    mz = np.concatenate([np.arange(50.0, 80.0, 5.0) + x for x in shifts])
    bank = SimpleNamespace(
        precursor_mz=np.full(count, 150.0),
        is_neg=np.zeros(count, bool),
        peak_off=np.arange(count + 1) * 6,
        peak_mz=mz,
        peak_in=np.ones(len(mz)),
    )
    bank._sims = lib.Reflib._sims.__get__(bank)
    return bank


def test_priority_is_by_role_and_fold_then_by_acquisition_order():
    bank = synthetic([0, 1, 2, 3, 0, 1, 3, 4, 4, 0])
    rows = pl.DataFrame(
        {"pair": [0, 0, 1, 2, 3], "selected": [True, False, True, True, True], "fold": [1, 1, 0, 4, 2]}
    )
    out, stats = guard.guard(rows, bank, np.zeros(10, bool))
    assert stats["bound_pass"] <= stats["indexed"]
    assert out["cross_role_copy"].to_list() == [True, True, False, False, True]
    assert out["eligible"].to_list() == [False, False, True, True, False]
    # The first fit acquisition is also a higher-priority reference for fold 2.
    assert out["guard_target"].to_list() == [True, False, True, True, False]


def test_role_copy_checks_match_canonical_adduct_shift_predicate():
    bank = synthetic([0, 1, 0, 4])
    bank.precursor_mz[2] += lib.COPY_ADDUCT_DELTAS_POS[0]
    flags, _ = guard.copy_edges(bank, np.array([0, 0, 1, 1]), np.array([0, 0, 2, 2]))
    assert flags["cross_role_copy"].tolist() == [False, False, True, False]
    bank.is_neg[2] = True
    flags, _ = guard.copy_edges(bank, np.array([0, 0, 1, 1]), np.array([0, 0, 2, 2]))
    assert not flags["cross_role_copy"].any()


def test_repeated_settings_and_duplicate_partner_are_not_new_information():
    rows = pl.DataFrame({"pair": [0, 0, 0], "selected": [True, False, False], "fold": [0, 0, 0]})
    guarded, _ = guard.guard(rows, synthetic([0, 1, 1, 2, 3, 3]), np.zeros(6, bool))
    assert guarded["repeat_copy"].to_list() == [False, True, False]
    assert guarded["partner_copy"].to_list() == [False, False, True]
    assert guarded["eligible"].to_list() == [True, False, False]


def test_empty_uses_visible_window_and_strict_positivity():
    assert guard.empty(
        np.array([0, 1, 2]),
        np.full(3, 100.0),
        np.arange(4) * 2,
        np.array([1.0, 98.5, 3.0, 7.0, 3.0, 4.0]),
        np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
    ).tolist() == [True, True, False]


def test_bin_bound_is_a_superset_even_at_boundary_and_modulus():
    mz = np.array([90.000, 180.001, 204.799, 204.801, 300.001, 1600.01])
    raw = np.stack([mz + d for d in [-0.1, -0.01, -0.009, 0.0, 0.009, 0.01, 0.07, 0.09]]).ravel()
    idx = np.arange(0, len(raw) + 1, len(mz))
    bits = guard.occupancy(idx, raw)
    weights = np.full(len(mz), 1 / len(mz))
    refs = np.arange(len(idx) - 1)
    safe = guard.possible_bins(bits, refs, mz, weights, mz, weights)
    required = lib._possible_copies(refs, idx, raw, mz, weights, mz, weights, lib.COPY_SIM)
    assert required.sum() >= 3
    assert np.all(~required | safe)
    assert not safe.all()


def test_accuracy_of_average_differs_from_average_accuracy_and_keeps_singletons():
    from scripts.v33.energy_roles_eval import evaluate, group_scores

    table = pl.DataFrame(
        {
            "pair": [1, 1, 1, 1, 3],
            "selected": [True, False, False, False, True],
            "same_channel": [True, True, True, False, True],
            "stepped": [False, False, False, False, True],
            "energy": [20, 10, 30, 20, 20],
            "guard_target": [False] * 5,
            "distinct_mean": [False, True, True, False, False],
        }
    )
    scores = np.array([[-1.0, -1.0], [1.0, -1.0], [3.0, -1.0], [-5.0, -1.0], [1.0, 1.0]])
    signals, points, limits = group_scores(table, scores)
    assert limits["oracle"].tolist() == [1.0, 0.5]
    assert limits["same_n"].tolist() == [3, 1]
    assert signals["low"].tolist() == [[1.0, -1.0], [1.0, 1.0]]
    assert signals["high"].tolist() == [[3.0, -1.0], [1.0, 1.0]]
    assert signals["pooled"].tolist() == [[1.0, -1.0], [1.0, 1.0]]
    assert signals["nonstepped"].tolist() == signals["pooled"].tolist()
    assert points["uniform"][0, 0] == pytest.approx(5 / 6)
    assert points["all_channels"][0, 0] == 0.5
    result = evaluate(points, limits, np.array([0, 1]), {"both": np.array([True, True])}, draws=128)["both"]
    assert result["means"]["pooled"]["single"] == 0.75
    assert result["vs_anchor"]["directions_gained"] == 1
    assert result["vs_uniform"]["delta"]["single"] == pytest.approx(1 / 12)
    with pytest.raises(ValueError, match="misordered"):
        group_scores(table.reverse(), scores)
