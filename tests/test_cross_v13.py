"""Offer flags, exact key holds and sensitive side effects on tiny crossed menus."""

import polars as pl
import pytest

from scripts.discovery.cross_v13_exclude import clear
from scripts.discovery.cross_v13_seal import impact, validate


def tiny():
    return pl.DataFrame(
        {
            "qid": [0, 0, 0, 0, 1],
            "slot": [0, 1, 2, 3, 0],
            "molecule_id": ["a", "a", "a", "a", "b"],
            "score": [4.0, 3.0, 2.0, 1.0, 1.0],
            "ik14": ["a", "b", "c", "d", "a"],
            "formula": ["F"] * 5,
            "smiles": ["A", "B", "C", "D", "A"],
            "in_pubchem": [True, False, False, False, True],
            "in_coconut": [False] * 5,
            "in_lotus": [False] * 5,
            "member": [True, False, False, False, True],
            "written": [False] * 5,
            "generated": [False, False, True, True, False],
            "in_library": [True, True, True, False, True],
            "lib_mol_id": [1, 1, 1, None, 1],
        }
    )


def test_donor_only_removal_and_collision():
    src = tiny()
    filtered, redraw = clear(src, pl.DataFrame({"qid": [0], "lib_mol_id": [1]}))
    assert filtered["ik14"].to_list() == ["a", "c", "d", "a"]
    assert filtered["in_library"].to_list() == [False, False, False, True]
    assert filtered["lib_mol_id"].to_list() == [None, None, None, 1]
    assert redraw.select("qid", "ik14").rows() == [(0, "c")]


def test_ordinal_and_origin_checks():
    x = tiny()
    expected = pl.DataFrame({"qid": [0, 1], "molecule_id": ["a", "b"], "n": [4, 1]})
    validate(x, expected)
    with pytest.raises(AssertionError):
        validate(x.with_columns(member=pl.lit(False)), expected)
    with pytest.raises(AssertionError):
        validate(x.with_columns(slot=pl.lit(0)), expected)
    with pytest.raises(AssertionError):
        validate(x.with_columns(molecule_id=pl.lit("a")), expected)


def test_drawing_change_counts_even_for_same_key():
    x = tiny()
    changed = x.with_columns(smiles=pl.when(pl.col("qid") == 1).then(pl.lit("Z")).otherwise("smiles"))
    report = impact(x, changed)
    assert report["first_fraction"] == report["share"] == 0.5
    assert report["first_changed"] == report["shared_members"] == 1
