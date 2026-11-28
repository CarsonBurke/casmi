import numpy as np
import polars as pl

from casmi.specworld.union_library import matched_pairs
from scripts.specworld.union_analog_features import neighbor_scores
from scripts.specworld.union_reference_roles import assign_classes, independent_references


def test_independent_reference_bank_excludes_copies_across_all_recipients():
    scans = pl.DataFrame({"qid": [1, 1, 2, 2, 2, 2], "scan": [1, 2, 3, 4, 5, 6],
                         "copy_root": [1, 2, 3, 1, 5, 5]})
    bags = pl.DataFrame({"qid": [1, 2], "spectra": [[1], [3]]})
    assert independent_references(scans, bags)["scan"].to_list() == [2, 5]


def test_class_assignment_uses_exact_quotas_and_eligible_c1_only():
    owners = pl.DataFrame({"qid": list(range(100)), "fold": [0] * 100})
    have_independent = owners.head(40)
    roles = assign_classes(owners, have_independent)
    assert dict(roles.group_by("cls").len().iter_rows()) == {"C1": 16, "C2": 45, "C3": 39}
    assert roles.filter(pl.col("cls") == "C1").join(have_independent, on="qid", how="anti").is_empty()
    assert roles.equals(assign_classes(owners.reverse(), have_independent))


def test_reference_pairing_keeps_same_adduct_ce_and_vetoes_both_physical_views():
    candidates = pl.DataFrame({"qid": [1, 2], "metric_key": ["A", "A"]})
    queries = pl.DataFrame({"qid": [1, 2], "condition_scan": [6, 7], "peak_scan": [8, 9],
                            "adduct": ["H", "H"], "mode": ["+", "+"], "unit": [1, 1],
                            "energy": [15., 15.], "precursor_mz": [200., 200.],
                            "condition_copy": [2, 8], "peak_copy": [3, 9]})
    refs = pl.DataFrame({"metric_key": ["A"] * 5, "qid": [1, 1, 1, 1, 1],
                         "ref_scan": [1, 2, 3, 4, 5], "ref_copy": [1, 2, 3, 4, 5],
                         "adduct": ["H", "H", "H", "Na", "H"], "mode": ["+"] * 5,
                         "unit": [1, 1, 1, 1, 2], "energy": [20.] * 5, "precursor_mz": [200.] * 5})
    pairs = matched_pairs(candidates, queries, refs)
    assert pairs.select("qid", "peak_scan", "ref_scan").rows() == [(1, 8, 1)]


def test_legacy_reductions_remove_own_exact_donor_key(monkeypatch):
    from scripts.specworld import union_analog_features

    monkeypatch.setattr(union_analog_features, "tanimoto_packed", lambda left, right: np.array([[1., .5]]))
    candidate = pl.DataFrame({"qid": [1], "metric_key": ["A"], "isomer_row": [0]})
    neighbours = {1: (np.array([0, 1]), np.array(["A", "B"]), np.array([.9, .4]))}
    result = neighbor_scores(candidate, neighbours, np.zeros((1, 1)), np.zeros((2, 1)))
    assert np.allclose(result.select(union_analog_features.FEATURES).row(0), [.2, .5, .5, .5])
