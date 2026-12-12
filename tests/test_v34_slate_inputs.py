"""Independent fixtures for the all-offer projection and private role checks."""

import json

import numpy as np
import pytest

from scripts.v34 import slate_inputs as grid
from scripts.v34 import slate_inputs_ancestry as ancestry


def test_complete_sorted_grid_deduplicates_per_scan_and_keeps_unsupported_slots():
    # Shared drawings within and across owners. The final owner has no acquisitions.
    g = grid.schedule([0, 0, 0, 0, 1, 2], [88, 5, 88, -1, 5, 5], [0, 1, 0], 3)
    assert g["scan_ids"].tolist() == [0, 0, 1, 2, 2]
    assert g["rows"].tolist() == [5, 88, 5, 5, 88]
    assert g["slot_off"].tolist() == [0, 2, 4, 6, 6, 7, 7]
    assert g["slot_instance"].tolist() == [1, 4, 0, 3, 1, 4, 2]
    with pytest.raises(ValueError, match="owner"):
        grid.schedule([1], [88], [1], 1)


def test_archive_reuse_first_duplicate_role_and_negative_cases():
    g = grid.schedule([0, 0, 0], [20, 15, 8], [0], 1)
    old = np.array([[20, 8], [8, 20]])
    assert grid.reuse(g, [0, 0], old).tolist() == [1, -1, 0]
    with pytest.raises(ValueError, match="missing"):
        grid.reuse(g, [0], np.array([[8, 9]]))
    with pytest.raises(ValueError, match="missing"):
        grid.reuse(g, [1], np.array([[8, 20]]))


def test_formula_unknowns_cannot_equate_to_other_unknowns():
    ids = grid.formula_groups(["CH4", "", "", "CH4", "H2O"])
    assert ids[0] == ids[3]
    assert len(np.unique(ids)) == 4


def test_equal_scan_weight_empty_peak_scans_and_no_supported_scan():
    d = grid.schedule([0, 1, 2], [8, 11, 42], [0, 1, 0, 0], 3)
    d.update(owner=np.array([0, 1, 2]), off=np.array([0, 2, 3, 3, 4]), supported=np.array([0, 0, 1, 1], bool))
    x = np.array([4.0, 6.0, -3.0, 1.0])
    slots, counts = grid.aggregate(d, x, per_peak=True)
    np.testing.assert_allclose(slots, [2, -3, np.nan])
    assert counts.tolist() == [3, 1, 0]
    slots, counts = grid.aggregate(d, x, per_peak=True, supported_only=True)
    np.testing.assert_allclose(slots, [0.5, np.nan, np.nan])
    assert counts.tolist() == [2, 0, 0]
    # Aggregate decisions based on global scans even when the fragment subset is empty.
    np.testing.assert_allclose(grid.aggregate(d, [4, 5, 6, 8])[0], [6, 5, np.nan])
    for invalid in ([4, 5, 6], [4, 5, 6, np.inf]):
        with pytest.raises(ValueError, match="invalid scalar"):
            grid.aggregate(d, invalid)


def test_family_masks_and_repaired_endpoints_reject_every_overlap():
    family = np.array([8, 9, 7, 9, 4, 8])
    flags = [{"formula": np.arange(6) == 2}, {"copy": np.arange(6) == 1}]
    history = np.arange(6) == 0
    assert ancestry.owner_mask(family, flags, True, history).tolist() == [0, 0, 0, 0, 1, 0]
    assert ancestry.owner_mask(family, flags, False, history).tolist() == [0, 0, 1, 0, 1, 0]
    missing = np.ones(6, bool)
    flags = [{"alias": np.arange(6) == 3, "unresolved": missing, "formula": np.arange(6) == 1}]
    drawn = np.array([0, 4, 8, 11, 16, 20])
    unknown = np.arange(6) == 4
    assert not ancestry.eligible(flags, formula=False).any()
    for condition, expected in ((False, [0, 1, 0, 0, 1, 1]), (True, [0, 0, 0, 0, 0, 1])):
        valid = ancestry.complete(flags, drawn, np.array([8]), unknown, formula=condition)
        assert valid.tolist() == expected
    with pytest.raises(ValueError, match="uncertified"):
        ancestry.complete(flags, drawn, np.array([0]), unknown, formula=False)


def test_archive_compatibility_requires_owner_and_both_different_endpoints():
    owners = np.array([True, False])
    endpoints = np.array([True, True, False])
    pairs = np.array([[0, 0, 1], [0, 1, 2], [1, 0, 1], [0, 2, 1]])
    assert ancestry.challenge(owners, endpoints, pairs).tolist() == [True, False, False, False]


def test_load_rejects_unexpected_judge_input_or_unsigned_projection(tmp_path):
    path = tmp_path / "receipt.json"
    bad = dict(schema=grid.SCHEMA, transfer=grid.TRANSFER_SHA, files={"truth.npy": ""})
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="content mismatch"):
        grid.load("0" * 64, tmp_path)
    with pytest.raises(ValueError, match="unexpected fields"):
        grid.load(grid.sha(path), tmp_path)


def test_oracle_matches_exhaustive_slot_assignments_with_ties_locked_and_missing():
    from itertools import permutations

    from casmi.metric import grouped_rr
    from scripts.v34 import slate_inputs_power as power

    score = np.array([5, 5, 4, 1, 0, 3, 1, 1, 2, 1], float)
    start = np.array([0, 5, 8])
    truth = np.arange(len(score)) == 3
    truth[6] = True  # fixed while its two rivals exchange places
    move = np.array([1, 0, 1, 1, 1, 1, 0, 1, 1, 1], bool)
    prior = np.nan_to_num(grouped_rr(start, truth, score))
    values = power.rr_slots(start, score)
    high, low, mean = power.limits(start, values, truth, prior, move)
    rr = []
    for active in permutations([0, 2, 3, 4]):
        for fixed in ([5, 7], [7, 5]):
            order = np.arange(len(score))
            order[[0, 2, 3, 4]] = active
            order[[5, 7]] = fixed
            rr.append(np.nan_to_num(grouped_rr(start, truth, score[order])) - prior)
    np.testing.assert_allclose(high, np.max(rr, axis=0))
    np.testing.assert_allclose(low, np.min(rr, axis=0))
    np.testing.assert_allclose(mean, np.mean(rr, axis=0))


def test_oracle_cutoff_and_tie_credit():
    from scripts.v34 import slate_inputs_power as power

    values = power.rr_slots(np.array([0]), np.r_[-np.arange(25), -24, -25])
    np.testing.assert_allclose(values[-3:], [0.5 / 25, 0.5 / 25, 0])
    with pytest.raises(ValueError, match="geometry"):
        power.rr_slots(np.array([0]), np.array([1.0, np.nan]))


def test_acquisition_screen_requires_one_supported_scan_and_averages_order():
    from scripts.v34.slate_inputs_selection import accounting

    # Owner zero satisfies the two tests on different scans. Either second test removes it.
    masks = dict(energy=[1, 0, 1, 0], instrument=[0, 1, 1, 1], coverage=[1, 1, 1, 1])
    accepted, debit = accounting(np.array([0, 0, 1, 2]), masks, 3)
    np.testing.assert_array_equal(accepted, [0, 1, 0])
    np.testing.assert_allclose(debit["energy"], [0.5, 0, 1])
    np.testing.assert_allclose(debit["instrument"], [0.5, 0, 0])
    np.testing.assert_allclose(debit["coverage"], [0, 0, 0])
    with pytest.raises(ValueError, match="without scans"):
        accounting(np.array([0, 0, 1, 2]), masks, 4)
