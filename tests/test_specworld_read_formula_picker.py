import polars as pl
import pytest

from scripts.specworld.read_formula_picker import formula_report


def test_formula_report_counts_missing_and_matched_spectra():
    truth = pl.DataFrame({"qid": [1, 2, 3], "family": ["a", "b", "b"], "truth_formula": ["C", "CH2", "C2"]})
    ranks = pl.DataFrame({
        "qid": [1] * 8,
        "formula": ["C", "CH2"] * 4,
        "arm": ["right"] * 2 + ["precursor"] * 2 + ["right_matched"] * 2 + ["perm"] * 2,
        "rank": [1, 2, 2, 1, 1, 2, 2, 1],
    })
    legacy = pl.DataFrame({"qid": [1, 2], "formula": ["C", "CH2"]})
    report = formula_report(truth, ranks, legacy)
    assert report["queries"] == 3 and report["families"] == 2
    assert report["counts"]["right"]["r1"] == 1
    assert report["counts"]["precursor"]["r1"] == 0
    assert report["counts"]["right"]["coverage"] == 1
    assert report["counts"]["legacy"]["r1"] == 2
    assert report["matched"]["counts"]["perm"]["r3"] == 1
    assert report["matched"]["right_vs_perm"]["1"][0] == 1
    with pytest.raises(ValueError, match="same keys"):
        formula_report(truth, ranks.head(7), legacy)
