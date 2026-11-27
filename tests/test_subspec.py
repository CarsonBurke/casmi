import numpy as np
import polars as pl
from rdkit import Chem

from casmi.structure.graph import _columns, drawn_graph
from scripts.subspec.graphs import GraphBook, reconstruct

from scripts.subspec.run import supported_rr, tolerance
from scripts.subspec.search import Hit, containment, ladder, observed_products, shifted_pairs


def test_ladder_removes_the_anchor_and_counts_unique_ions():
    mz, intensity = ladder(np.array([200., 101., 150., 100.]), np.ones(4), 199.)
    np.testing.assert_array_equal(mz, [100., 101., 150.])
    n, cos, ref = containment(mz, intensity, np.array([100., 100.001, 101., 150.]), np.ones(4))
    assert n == 3
    assert abs(ref - .75) < 1.e-8
    assert abs(cos - np.sqrt(.75)) < 1.e-8


def test_product_anchors_and_shifted_companion_peaks():
    mz = np.array([85., 145., 160., 190., 200., 295., 300.])
    hits = observed_products(mz, np.array([100., 1., 3., 2., 4., 10., 30.]), 300.)
    np.testing.assert_array_equal(mz[hits], [200., 160., 190., 145.])
    assert shifted_pairs(np.array([120., 145., 200., 220., 245., 300.]), np.array([120., 145.]), 200., 300.) == 2
    assert tolerance(Hit(1., 0, 1, 2, "X", 200., 300., 100., 4, .8, .8)) == .01


def test_frozen_rr_preserves_query_misses_and_collapses_aliases():
    rows = pl.DataFrame({"qid": [1, 1, 1], "ik14": ["A", "B", "C"], "is_true": [True, False, False],
                         "key": ["true_key", "wrong_key", "wrong_key"], "score": [0., 0., 0.]})
    bags = pl.DataFrame({"qid": [1, 2]})
    assert supported_rr(rows, bags, ["score"])["score"].to_list() == [.75, 0.]


def test_cached_aromatic_core_has_a_mass_consistent_single_cut():
    core = "c1ccc2cc(O)ccc2c1"
    conjugate = "c1ccc2cc(OC3OC(CO)C(O)C(O)C3O)ccc2c1"
    graphs = [drawn_graph(Chem.MolFromSmiles(s)) for s in (core, conjugate)]
    columns, lengths = _columns(graphs)
    columns.update({name: np.r_[0, lens.cumsum()] for name, lens in lengths.items()})
    molecules = {s: reconstruct(columns, i, primary=True) for i, s in enumerate((core, conjugate))}
    book = GraphBook.__new__(GraphBook)
    book._get = molecules.__getitem__
    hit = book._compare(conjugate, core)
    assert hit is not None and hit.one_cut
    assert hit.heavy_atoms == 11
    assert hit.loss_formula == "C6H10O5"
    assert hit.compatible(162.05282, .001)
    assert len(hit.attachment_atoms) == 1
    assert book._compare(core, conjugate) is None
