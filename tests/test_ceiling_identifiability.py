from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.ceiling_audit import identifiability as ident


def test_repeat_test_separates_evidence_from_unsupported_pairs(monkeypatch):
    cells = {(6, 0, 0, True, 1, 4, 4): [1, 2, 3]}
    other = {
        "truth": cells,
        "below": {next(iter(cells)): [4]},
        "inside": {next(iter(cells)): [5]},
        "unmatched": {(6, 1, 0, True, 1, 4, 4): [6]},
    }
    fake = SimpleNamespace(
        path=Path("comparison-store"), adduct_id=[6], domain_id=[0], high_res=[True],
        adducts=SimpleNamespace(names=("test",)),
    )
    monkeypatch.setattr(ident, "fragment_arrays", lambda store, row: (np.arange(3), np.ones(3)))
    values = {1: .9, 2: .7, 3: .6, 4: .3, 5: .7, 6: .1}
    monkeypatch.setattr(ident, "score_cell", lambda query, lib, row, fine: values[row])
    bag = {"truth_key": "truth", "truth_formula": "C2H6", "panel": "w1", "qid": 3,
           "cls": "C2", "spectra": [0]}
    keys = set(other)
    q, p = ident.evaluate(bag, fake, fake, keys, keys, other, {},
                          (np.array([1]), np.array([20.]), np.array([20.])))
    q = dict(zip(ident.QUERY_SCHEMA, q, strict=True))
    assert (q["tested_rivals"], q["separated_rivals"], q["overlap_rivals"]) == (2, 1, 1)
    assert (q["placebo_separated"], q["placebo_contrasts"]) == (1, 1)
    assert (q["query_domain_rivals"], q["known_ce_rivals"]) == (2, 2)
    pairs = {row[2]: row[-1] for row in p}
    assert pairs == {"below": "separated", "inside": "overlap", "unmatched": "unsupported"}


def test_board_readout_preserves_class_weights_and_unknown_mix():
    query = pl.DataFrame([
        ("w1", 1, "C1", "a", "F", 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0),
        ("w1", 2, "C2", "b", "F", 1, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0),
        ("w1", 3, "C3", "c", "F", 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    ], schema=ident.QUERY_SCHEMA, orient="row")
    all_classes = ident.readout(query, board=True)
    assert all_classes["any_overlap"]["rate"] == .16
    assert all_classes["separated_pairs"]["rate"] == .9 / 1.06
    assert ident.readout(query.head(2), board=True) == {"unsupported_board_weight": .39}


def test_reference_buckets_exclude_components_filed_under_different_keys():
    refs = pl.DataFrame({
        "ref_row": [0, 1, 2, 3, 4], "formula": ["F"] * 5, "key": ["a", "a", "b", "a", "c"],
        "n_peaks": [3] * 5, "adduct_id": [6] * 5, "lib_id": [2] * 5, "domain_id": [1] * 5,
        "high_res": [True] * 5, "ce_unit": [1] * 5, "ce_lo5": [4] * 5, "ce_hi5": [4] * 5,
    })
    roots = np.array([0, 0, 0, 3, 4])
    blocked = np.array([False, False, False, False, True])
    physical, candidates, buckets, conflicts = ident.reference_buckets(refs, roots, blocked)
    assert physical["F"] == {"a", "b", "c"}
    assert candidates["F"] == {"a"}
    assert list(buckets["F"]["a"].values()) == [[3]]
    assert conflicts == 1
