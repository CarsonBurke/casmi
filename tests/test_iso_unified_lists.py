import polars as pl
import pytest

from casmi.chem import formula_mass, parse_adduct, parse_formula
from scripts.iso_unified.lists_s3 import false_formula_pairs, make_slates


def test_wrong_formula_binds_observed_ion_not_truth_neutral_mass():
    ion = parse_adduct("[M+Na]+")
    good = formula_mass(parse_formula("C6H12O6"))
    a = pl.DataFrame({"mol_id": [9], "formula": ["C7H8O5"], "precursor_mz": [ion.ion_mz(good)], "adduct": [ion.name]})
    bank = pl.DataFrame({"formula": ["C6H12O6", "C7H8O5", "C6H11O6"], "group": [1, 2, 3],
                         "mass": [good, good, good - 1.0078]})
    assert false_formula_pairs(a, bank).to_dicts() == [{"mol_id": 9, "donor_group": 1, "precursor_ppm": 0.}]


def test_absent_slate_has_no_truth_equivalent_and_same_width():
    keys = [f"ANCHOR{chr(65 + n)}XXXXXXX" for n in range(24)]
    anchors = pl.DataFrame({"mol_id": list(range(len(keys))), "group": 9, "truth_key": keys, "formula": "C2H4",
                            "precursor_mz": 29., "adduct": "[M+H]+", "list_row": 9,
                            "fit_spectra": [[32]] * len(keys)})
    rivals = pl.DataFrame({"row": [10, 11, 12, 13], "key": ["A", "B", "C", "D"], "formula": "C2H4",
                           "kind": 1, "origin": "same_formula", "precursor_ppm": None}).join(
                               anchors.select("mol_id"), how="cross")
    rivals = pl.concat([rivals, anchors.select(row=pl.lit(99, pl.Int64), key="truth_key", formula="formula",
                                               kind=pl.lit(1, pl.Int64), origin=pl.lit("same_formula"),
                                               precursor_ppm=pl.lit(None), mol_id="mol_id")], how="vertical_relaxed")
    bags, candidates = make_slates(anchors, rivals, 4)
    count = candidates.group_by("bag_id").agg(n=pl.len(), present=pl.col("is_true").sum())
    assert bags["bag_has_truth"].any() and not bags["bag_has_truth"].all()
    assert (count["n"] == 4).all()
    assert (bags.join(count,on="bag_id")["present"] == bags.join(count,on="bag_id")["bag_has_truth"]).all()
    assert 99 not in candidates["row"]


def test_project_counts_does_not_reuse_neighboring_pairs():
    import numpy as np

    from scripts.iso_unified.geometry import project_counts

    hit, costs = project_counts(np.array([1, 3, 6, 7]), np.array([2, 3, 6]), np.array([80, 90, 30]))
    np.testing.assert_array_equal(hit, [False, True, True, False])
    np.testing.assert_array_equal(costs, [90, 30])


def test_edge_projection_rejects_a_sibling_graph_suffix(tmp_path):
    import numpy as np

    from scripts.iso_unified.geometry import verify_vectors
    from scripts.iso_unified.lists_s3 import edge_plan

    bags = pl.DataFrame({"bag_id": [0], "spectra": [[10]]})
    lists = pl.DataFrame({"bag_id": [0, 0], "row": [0, 1]})
    source = tmp_path / "edges.npz"
    np.savez(source, keys=np.array([10, (1 << 32) | 10]), edges=np.array([44, 33]))
    with pytest.raises(ValueError, match="witnessed row prefix"):
        edge_plan(bags, lists, source, tmp_path, reuse_limit=1)
    assert edge_plan(bags, lists, source, tmp_path, reuse_limit=2)["counted"] == 2
    with pytest.raises(ValueError, match="invalid edge count vectors"):
        verify_vectors(np.array([10]), np.array([44, 33]))
