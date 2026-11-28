from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.specworld.analog_stage1 import FitAnalogs
from scripts.specworld.substructure_fold_roles import make_fold_visits, permitted_candidates, remap_bags
from scripts.specworld.substructure_source import allowed_reserve_donors, reserve_nodes
from scripts.specworld.train_substructure_v2 import visit_order


def test_resident_fold_corrects_positive_and_raw_rival_indices():
    active = np.array([1, 3, 4])
    compact = np.array([[0, 2, 7], [1, 0, -1], [2, 1, 14]])
    expected = np.array([[1, 4, -6], [3, 1, -1], [4, 3, -13]])
    np.testing.assert_array_equal(remap_bags(compact, active), expected)
    visits = visit_order(6, 2, 4, active=active)
    for epoch, row in enumerate(visits):
        np.testing.assert_array_equal(np.sort(row[row >= 0] - 6 * epoch), active)


def test_fold_nominations_withhold_key_family_and_unresolved_negatives():
    rows = pl.DataFrame({
        "row": [0, 1, 2, 3, 4],
        "scaffold": ["", "c1ccccc1", "", None, "C1CCCCC1"],
        "key_fold": [None, 2, 3, None, None],
        "family_fold": [None, 0, None, None, 3],
    })
    assert permitted_candidates(rows, 3)["row"].to_list() == [0, 1]
    assert permitted_candidates(rows, 2)["row"].to_list() == [0, 2, 4]


def test_odd_fit_fold_visits_and_swaps_use_only_fit_acquisitions():
    active = np.array([1, 3, 4, 5, 6])
    views = np.broadcast_to(np.arange(1, 8)[None, :, None], (3, 7, 2))
    donors = np.zeros((3, 7, 1), np.int64)
    pmz = np.arange(8)
    strata = np.zeros(8, np.int64)
    keys = np.arange(7)
    formula = np.arange(7)
    roots = np.r_[-1, np.arange(7)]
    visit, swap, report = make_fold_visits(
        active, views, donors, pmz, strata, keys, formula, roots, roots, batch=4, seed=7,
    )
    assert len(report) == 3
    for epoch, (batch, pairs) in enumerate(zip(np.split(visit, 3), np.split(swap, 3), strict=True)):
        np.testing.assert_array_equal(np.sort(batch[batch >= 0] - len(keys) * epoch), active)
        assert (batch[pairs >= 0] >= 0).all()
        for right, wrong in zip(batch, pairs, strict=True):
            live = wrong >= 0
            assert (right[wrong[live]] >= 0).all()
            np.testing.assert_array_equal(wrong[wrong[live]], np.flatnonzero(live))


def test_allowed_donor_is_applied_before_truncation():
    analog = FitAnalogs.__new__(FitAnalogs)
    analog.fit = SimpleNamespace(
        raw=SimpleNamespace(adduct_id=np.zeros(11, dtype=np.int64)),
        rows=np.arange(11), keys=np.array([f"key{i}" for i in range(11)]),
        scans=np.arange(11), scan_starts=np.arange(11), scan_counts=np.ones(11, dtype=np.int64),
    )
    analog.to_pack = np.arange(11)
    analog.to_fit = np.arange(11)
    analog.neighbors = np.broadcast_to(np.arange(1, 11), (11, 10))
    analog.similarity = np.full((11, 10, 1), .2)
    analog.roots = np.arange(11)
    analog.by_adduct = np.arange(11).reshape(-1, 1)
    analog.identities = np.arange(11, dtype=np.int64)
    _, scans = analog.choose(np.array([0]), np.array([0]), dropout=False, allowed_donors=np.arange(11) != 1)
    np.testing.assert_array_equal(scans[0], np.arange(2, 10))


def test_source_reserve_requires_served_formula_and_disjoint_recipient_family():
    roster = pl.DataFrame({
        "qid": [1, 2, 3, 4], "bag_id": [5, 6, 7, 8], "mol_id": [0, 1, 2, 3],
        "truth_key": ["alpha", "beta", "gamma", "delta"],
        "truth_formula": ["CH4", "C2H6", "C3H8", "C4H10"],
    })
    folded = SimpleNamespace(
        scope={"excluded_fold": 2},
        offers=roster.select("qid", "bag_id").with_columns(
            rank=pl.lit(0), ok=pl.lit(True), formula=pl.Series(["CH4", "CH4", "C3H8", "C4H10"]),
        ),
        scaffold=pl.DataFrame({"mol_id": [0, 1, 2, 3], "scaffold": ["", "", "c1ccccc1", ""]}),
        key_folds=pl.DataFrame({"metric_key": ["alpha"], "key_fold": [0]}),
        scaffold_folds=pl.DataFrame({"scaffold": ["c1ccccc1"], "family_fold": [2]}),
    )
    assert reserve_nodes(roster, folded)["qid"].to_list() == [1, 4]


def test_source_donor_must_clear_both_physical_owner_and_exact_key_veto():
    roles = pl.DataFrame({"lib_row": [0, 1, 2], "key": ["ok", "alias", "held"]})
    blocked = pl.DataFrame({"qid": [12], "metric_key": ["held"]})
    got = allowed_reserve_donors(roles, np.array([8, 12, 10]), blocked)
    assert got["lib_row"].to_list() == [0]
