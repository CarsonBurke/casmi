import numpy as np
import polars as pl
import pytest

from casmi.e2s.isomers import Group
from scripts.iso_rag.held_roster import Candidate, _lane_counts, formula_rivals, issue, verify_roster


def _roster():
    return pl.DataFrame({
        "qid": [0, 1], "mol_id": [10, 11], "metric_key": ["A" * 14, "B" * 14],
        "key": ["A" * 14, "B" * 14], "smiles": ["CCO", "CN"], "formula": ["C2H6O", "CH5N"],
        "spectra": [[4, 6], [7]], "component": [1, 2], "lane": ["selection", "calibration"],
    })


def test_blocked_key_alias_dedup_and_charged_formula_fallback():
    class Store:
        ik14 = np.array(["D" * 14, "E" * 14, "F" * 14, "G" * 14], dtype="S14")

        def group(self, formula):
            if formula == "CH5N":
                raise KeyError(formula)
            return Group(0, 0, 4, 4)

        def formula(self, index):
            return "C2H6O"

        def metric_keys(self, rows, workers):
            return np.array(["D" * 14, "A" * 14, "F" * 14, "F" * 14], dtype="S14")[rows]

        def smiles(self, rows):
            return np.array(["CCO", "COC", "C(O)C", "OC(C)"])[rows].tolist()

    atlas = pl.DataFrame({
        "key": ["I" * 14, "H" * 14, "J" * 14], "metric_key": ["I" * 14, "H" * 14, "H" * 14],
        "smiles": ["C[C+](O)", "COC", "C[OH+]C"], "formula": ["C2H6O+", "C2H6O", "C2H6O+"],
    })
    lanes = {"C2H6O": "selection", "CH5N": "calibration", "C2H6O+": "calibration"}
    banks, counts = formula_rivals(Store(), lanes, atlas, {"A" * 14, "D" * 14}, 3, 1)
    assert counts["sampled_catalogue_representatives"] == 4
    assert [c.key for c in banks["C2H6O"]] == ["F" * 14, "H" * 14]
    assert not banks["CH5N"]
    assert banks["C2H6O+"] == [Candidate("I" * 14, "I" * 14, "C[C+](O)", -1, "corpus")]


def test_matched_twins_and_unsupported_absent_stay_in_denominator():
    names = ["C" * 14, "D" * 14, "E" * 14]
    bank = [Candidate(name, name, spelling, row, "catalogue") for row, (name, spelling) in
            enumerate(zip(names, ["CCO", "COC", "OCC"], strict=True))]
    bags, rows = issue(_roster(), {"C2H6O": bank, "CH5N": []}, {"A" * 14, "B" * 14})
    assert bags["bag_id"].to_list() == [0, 1, 2, 3]
    assert bags["variant"].to_list() == ["primary", "absent", "primary", "absent"]
    assert bags["matched_width"].to_list() == [True, True, False, False]
    assert bags["spectra"].to_list() == [[4, 6], [4, 6], [7], [7]]
    a = rows.filter(bag_id=0).sort("rank")
    b = rows.filter(bag_id=1).sort("rank")
    assert a.height == b.height == 3
    assert a.filter("is_true")["key"].to_list() == ["A" * 14]
    assert a.filter(~pl.col("is_true")).select("rank", "key").join(b.select("rank", "key"), on=("rank", "key")).height == 2
    assert not b["is_true"].any()
    assert rows.filter(bag_id=2)["key"].to_list() == ["B" * 14]
    assert not rows.filter(bag_id=3).height


def test_signed_lane_counts_and_acquisitions_required():
    r = _roster()
    admitted = pl.DataFrame({"mol_id": [10, 10, 11], "spec_row": [4, 6, 7], "kept_for_lane": [True, True, True]})
    declarations = _lane_counts(r)
    verify_roster(r, admitted, declarations)
    with pytest.raises(ValueError, match="independently admitted"):
        verify_roster(r, admitted.with_columns(kept_for_lane=pl.col("spec_row") != 7), declarations)
    with pytest.raises(ValueError, match="component crosses"):
        verify_roster(r.with_columns(component=pl.lit(1)), admitted, declarations)
