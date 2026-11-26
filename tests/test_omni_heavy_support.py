import numpy as np
import polars as pl

from casmi.chem import ELECTRON, ELEMENT_MASSES, formula_vector, parse_formula
from scripts.omni_np.heavy_support import (
    I_C,
    I_N,
    I_O,
    added_metrics,
    bounded_third,
    graph_products,
    novel_ions,
    observed,
    restored_formula_rows,
    select_pairs,
)


def vec(formula):
    return formula_vector(parse_formula(formula))


def test_native_cut_neutral_losses_need_concrete_attached_atoms_and_h_witness():
    atoms = np.zeros((4, 9), np.int8)
    atoms[:, 0] = [I_N, I_C, I_C, I_C]
    atoms[:, 2] = [2, 2, 2, 3]
    bonds = np.array([[0, 1], [1, 2], [2, 3]], np.int16)
    features = np.column_stack((np.ones(3, np.int8), np.zeros((3, 2), np.int8)))
    # The first parent includes the beta H donor, the second has the same amine but lacks the donor.
    products, metadata = graph_products(
        atoms, bonds, features, np.array([0b111, 0b11], np.uint64), np.zeros(2, np.uint64),
        [[2, -1, -1], [1, -1, -1]], np.stack([vec("C2H6N"), vec("CH4N")]), restore=False,
    )
    assert products["nh3"] == {tuple(vec("C2H3"))}
    assert metadata["nh3_sites"] == 1
    assert products["third"] == set()

    # Moving the native cut down the alkyl chain leaves a remote carboxyl group outside the local witness.
    atoms = np.zeros((7, 9), np.int8)
    atoms[:, 0] = [I_O, I_C, I_O, I_C, I_C, I_C, I_C]
    atoms[:, 2] = [0, 0, 1, 2, 2, 2, 3]
    bonds = np.array([[0, 1], [1, 2], [1, 3], [3, 4], [4, 5], [5, 6]], np.int16)
    features = np.column_stack((np.array([2, 1, 1, 1, 1, 1], np.int8), np.zeros((6, 2), np.int8)))
    products, metadata = graph_products(
        atoms, bonds, features, np.array([0b1111, 0b111111], np.uint64), np.zeros(2, np.uint64),
        [[3, -1, -1], [5, -1, -1]], np.stack([vec("C2H3O2"), vec("C4H7O2")]), restore=False,
    )
    assert products["co2"] == {tuple(vec("CH3"))}
    assert metadata["co2_sites"] == 1


def test_priority_bounded_cuts_require_all_three_edges_on_boundary():
    # Star cut at two selected edges, with each unselected third leaving a distinct center component.
    lo, hi, tested, limited = bounded_third(5, np.zeros(4, np.int16), np.arange(1, 5, dtype=np.int16),
                                            np.array([0, 1], np.int16), 10)
    assert set(lo) == {0b01001, 0b10001}
    assert not hi.any()
    assert tested == 2
    assert not limited
    lo, _, tested, limited = bounded_third(5, np.zeros(4, np.int16), np.arange(1, 5, dtype=np.int16),
                                          np.array([0, 1], np.int16), 1)
    assert len(lo) == 1 and tested == 2 and limited


def test_charged_composition_dedup_and_weights_at_observed_peaks():
    products = {arm: set() for arm in ("third", "co", "co2", "nh3", "ch3oh")}
    products["co"] = {tuple(vec("C3H4")), tuple(vec("C2H4"))}
    products["third"] = {tuple(vec("C2H4"))}
    # The C3 product duplicates a native H2O-loss item. C2 can be reported by both routes, counted once in union.
    result = novel_ions(products, [vec("C3H6O")], charge=1, carrier=None)
    expected = vec("C2H5") @ ELEMENT_MASSES - ELECTRON
    for key in ("co", "third", "loss", "union"):
        np.testing.assert_allclose(result[key], [expected])
    np.testing.assert_array_equal(observed(result["union"], np.array([expected, 50.0]), 100.0, 5, .001), [True, False])
    assert not observed(result["union"], np.array([expected]), 10, 30, .003).any()
    old_t = np.array([1, 0, 0, 0], bool)
    old_r = np.array([0, 1, 0, 0], bool)
    add_t = np.array([0, 1, 1, 1], bool)
    add_r = np.array([1, 0, 0, 1], bool)
    np.testing.assert_allclose(added_metrics(old_t, old_r, add_t, add_r, [.1, .2, .3, .4]),
                               [.9, .5, .3, 0.0, .2, -.2])


def test_pairs_keep_exact_key_exclusion_and_stratified_formula_fallback():
    rows = pl.DataFrame({"qid": [0, 0, 0, 0, 1, 1], "ik14": list("abcdef"), "row": range(6),
                         "mkey": list("aabcde"), "smiles": list("abcdef"), "formula": ["X", "X", "Y", "X", "X", "Y"],
                         "is_true": [True, False, False, False, True, False], "ok": [True] * 6,
                         "ll": [1., 5., 3., 0., 1., 2.]})
    pairs = select_pairs(rows)
    assert pairs.select("row", "row_rival", "same_formula").rows() == [(0, 3, True), (4, 5, False)]



def test_complete_fallback_collapses_multiple_paths_and_keeps_native_formulas_out(monkeypatch):
    monkeypatch.setattr("scripts.omni_np.heavy_support.MAX_FRAGMENTS", 5)
    atom = np.zeros((5, 9), np.int8)
    atom[:, 0] = [I_C, I_O, I_O, I_C, I_N]
    bonds = np.column_stack((np.zeros(4, np.int16), np.arange(1, 5, dtype=np.int16)))
    added, stats = restored_formula_rows(atom, bonds, np.stack([vec("CO")]))
    assert {tuple(formula) for formula in added} == {tuple(vec("C2")), tuple(vec("CN"))}
    assert stats["third_paths"] == 4
    assert stats["new_formulas"] == 2


def test_compact_routes_preserve_native_paths_and_refuse_incomplete_formula_coverage(monkeypatch):
    import pytest

    from casmi.molstore import MolRecord
    from casmi.structure import graph
    from scripts.omni_np.compact_three_cut import compact_record

    monkeypatch.setattr("scripts.omni_np.heavy_support.MAX_FRAGMENTS", 5)
    atom = np.zeros((5, 9), np.int8)
    atom[:, 0] = [I_C, I_O, I_O, I_C, I_N]
    bonds = np.column_stack((np.zeros(4, np.int16), np.arange(1, 5, dtype=np.int16)))
    bond_feat = np.column_stack((np.ones(4, np.int8), np.zeros((4, 2), np.int8)))
    formulas = np.stack([vec("C2NO2"), vec("CO")])
    record = MolRecord(1, graph.clipped(atom), bonds, bond_feat, np.array([31, 3], np.uint64),
                       np.zeros(2, np.uint64), np.array([0, 2], np.int8),
                       np.array([[-1, -1, -1], [1, 2, -1]], np.int16), np.array([0, 1], np.int32),
                       formulas, formulas @ ELEMENT_MASSES)
    with pytest.raises(ValueError, match="do not fit"):
        compact_record(record, atom, limit=3)
    restored = compact_record(record, atom, limit=4)
    np.testing.assert_array_equal(restored.frag_lo[:2], record.frag_lo)
    np.testing.assert_array_equal(restored.frag_cut_bonds[:2], record.frag_cut_bonds)
    np.testing.assert_array_equal(restored.formulas[:2], record.formulas)
    assert restored.status == 0
    assert {tuple(v) for v in restored.formulas[2:]} == {tuple(vec("C2")), tuple(vec("CN"))}
    assert len(set(restored.frag_formula[2:])) == 2


def test_overlay_row_remap_preserves_bag_order_and_deduplicates_physical_count_keys():
    from casmi.e2s.ktrain import keys_of
    from scripts.omni_np.compact_held_overlay import remap, table_keys

    table = pl.DataFrame({"qid": [4, 7, 4], "row": pl.Series([2, 2, 3], dtype=pl.UInt32),
                          "rank": [0, 0, 1], "ok": [True, True, False]})
    projection = pl.DataFrame({"original": [2], "replacement": [11]})
    staged = remap(table, projection)
    assert staged.drop("row").equals(table.drop("row"))
    assert staged["row"].dtype == pl.UInt32
    assert staged["row"].to_list() == [11, 11, 3]
    q = pl.DataFrame({"qid": [4, 7], "spectra": [[1, 1, 2], [2, 3]]})
    np.testing.assert_array_equal(table_keys(staged, q), keys_of([11, 11, 11], [1, 2, 3]))
