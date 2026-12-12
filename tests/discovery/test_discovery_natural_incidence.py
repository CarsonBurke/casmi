"""Synthetic tests for custody, status reconstruction and source transfer."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import natural_incidence_census as census


def test_common_scan_must_match_and_have_both_roles():
    o = pl.DataFrame({"mol_id": [4, 8]})
    scans = pl.DataFrame({"mol": [0, 1, 1, 1], "spec_id": [3, 4, 5, 6]})
    common = pl.DataFrame(
        {"scan_id": [3, 4, 5], "mol_id": [4, 8, 8]}, schema_overrides={"scan_id": pl.UInt32}
    )
    allow_scans = np.array([True, False, True, True])
    owner_ok = np.array([False, True])
    fit = census.fold_projection(o, scans, allow_scans, owner_ok, common)
    assert fit.rows() == [(5, 8)]
    with pytest.raises(ValueError, match="mismatched acquisition"):
        census.fold_projection(o, scans, allow_scans, owner_ok, common.with_columns(mol_id=pl.lit(4)))


def test_reference_closure_crosses_branches_and_rejects_all_conflicting_owners():
    a, b, c, d, e, f = (letter * 14 for letter in "ABCDEF")
    groups = census.reference_closure(
        [[a], [c], [a, d], [e], [f]], np.array([a, c, b, d], "S14"), np.array([b, b, a, ""], "S14")
    )
    assert groups[:2] == [{a.encode(), b.encode(), c.encode()}] * 2
    assert groups[2] == groups[0] | {d.encode()}
    assert census.clean_identities(groups, {e.encode()}).tolist() == [False, False, False, False, True]
    with pytest.raises(ValueError, match="invalid key"):
        census.reference_closure([["AB"]], np.array([], "S14"), np.array([], "S14"))


def test_owner_and_scan_denominators_differ():
    tab = pl.DataFrame({"rows": [[1, 2], [3]], "missing": [True, False], "ambiguous": [True, False]})
    assert census.census(tab) == {
        "owners": 2,
        "scans": 3,
        "absences": 1,
        "absent_scans": 2,
        "ambiguous_absences": 1,
    }


def test_element_subset_not_mass_only():
    from scripts.discovery import natural_incidence as ni

    db = (
        np.array([50.0, 100.0]),
        np.pad(np.array([[0, 3], [4, 2]], np.int16), ((0, 0), (0, 14))),
        np.array([0, 1, 3]),
        np.array([0, 1], np.int32),
    )
    data = ni.Physical(
        np.array([0]),
        np.array([100.0 + ni.PROTON]),
        pl.Series(["[M+H]+"]),
        np.array([0, 2]),
        np.array([50.0 + ni.PROTON, 100.0 + ni.PROTON]),
        np.array([0.1, 0.9], np.float32),
        np.array([0, 1]),
    )
    x = ni.transform(db, data)[0]
    assert x[ni.FEATURES.index("best_explained")] == 0
    assert x[ni.FEATURES.index("np")] == pytest.approx(np.log(2.0))
    db[1][0, 1] = 2
    assert ni.transform(db, data)[0, ni.FEATURES.index("best_explained")] == 1


def test_reporter_permutation_and_count_control():
    from scripts.discovery import natural_incidence as ni

    features = np.arange(7.0)[:, None] * np.ones((1, len(ni.FEATURES)))
    y = np.array([False] * 5 + [True] * 2)
    packet = {"fits": {name: ni.effects(features[:, :k], y) for name, k in ni.ARMS.items()}}
    models = dict.fromkeys(ni.SCOPES, packet)
    out = ni.scores(features, models)
    assert np.allclose(ni.expit(out["outside_gnps_constant"]), y.mean())
    assert ni.expit(out["outside_gnps_full"]).mean() == pytest.approx(y.mean(), abs=1e-5)
    assert np.array_equal(out["all_full"][::-1], ni.scores(features[::-1], models)["all_full"])


def test_packed_subset_equals_elementwise_for_all_lanes():
    from scripts.discovery import natural_incidence as ni

    maxima = np.array([96, 194, 89, 88, 49, 49, 63, 39, 18, 12, 0, 0, 0, 0, 0, 0], np.int16)
    formulas = np.vstack(
        [np.zeros_like(maxima), maxima, np.diag(maxima), np.tile(maxima, (16, 1)) - np.diag(maxima)]
    )
    packed = ni.pack_formulas(formulas)
    for p, parent in enumerate(formulas):
        for j, frag in enumerate(formulas):
            assert ni.subset(packed, p, j, j + 1) == bool((frag <= parent).all())
            assert ni.subset(packed, p, j, min(j + 3, len(formulas))) == bool(
                (formulas[j : j + 3] <= parent).all(1).any()
            )
    formulas[0, 12] = 1
    with pytest.raises(ValueError, match="unrepresentable"):
        ni.pack_formulas(formulas)


def test_physical_pack_and_acquisition_order():
    from scripts.discovery.natural_incidence_issue import packed

    raw = pl.DataFrame(
        {
            "molecule_id": ["a", "a", "b"],
            "spectrum_id": ["1", "2", "3"],
            "ms2_mzs": [[5.0, 10.0], [5.0, 10.0], [45.0, 52.0]],
            "ms2_normalized_intensities": [[1.0, 4.0], [1.0, 4.0], [1.0, 4.0]],
            "precursor_mz": [21.0, 21.0, 98.0],
            "adduct": ["[M+H]+"] * 3,
        }
    )
    names, data = packed(raw)
    assert names.to_list() == ["a", "b"]
    assert data.owner_off.tolist() == [0, 2, 3]
    assert np.allclose(data.weight, [1 / 3, 2 / 3] * 3)
    with pytest.raises(ValueError, match="broken scan"):
        packed(raw[[0, 2, 1]])


def test_family_weights_match_explicit_pair_repetition_with_ties():
    from scripts.discovery.natural_incidence_judge import matched_pairs, pair_auc

    y = np.array([True, False, False, True, True, False, True])
    values = np.array([1.0, 1.0, 0.0, 2.0, 1.0, 1.0, 9.0])
    strata = np.array([0, 0, 0, 1, 1, 1, 2])
    pairs = matched_pairs(y, strata)
    assert len(pairs) == 2
    w = np.array([[1] * 7, [3, 1, 0, 1, 4, 2, 1], [0] * 7])
    auc = pair_auc(values, pairs, w)
    for result, counts in zip(auc[:2], w[:2], strict=True):
        idx = np.repeat(np.arange(len(y)), counts)
        scores = [
            (values[i] > values[j]) + 0.5 * (values[i] == values[j])
            for i in idx
            for j in idx
            if y[i] and not y[j] and strata[i] == strata[j]
        ]
        assert result == pytest.approx(np.mean(scores))
    assert np.isnan(auc[-1])
