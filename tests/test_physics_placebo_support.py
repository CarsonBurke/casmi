import polars as pl
import pytest

from scripts.physics.placebo_support import origin, summarize_placebo


def test_origin_preserves_generated_and_written_precedence():
    actual = pl.DataFrame({"raw": ["reference", "natural_product_db", "pubchem", "generated", "written", None]})
    assert actual.select(origin(pl.col("raw"))).to_series().to_list() == [
        "catalogue", "catalogue", "catalogue", "generated", "c2-written", "unresolved",
    ]


def test_donor_summary_conditions_on_readable_support_and_finite_margins():
    frame = pl.DataFrame({
        "origin": ["generated"] * 4,
        "allocated_judge_loss": [.04, .01, .09, .12],
        "full_truth_only": [.02, 0.0, None, .2],
        "full_rival_only": [.01, 0.0, None, .1],
        "f_native": [2.0, 3.0, 2.0, 2.0],
        "f_donor": [1.0, -1.0, 1.0, float("nan")],
        "f_residual": [1.0, 4.0, 1.0, float("nan")],
    })
    summary = summarize_placebo(frame, ["origin"]).row(0, named=True)
    assert summary["common_pairs"] == 2
    assert summary["common_debit"] == pytest.approx(.05)
    assert summary["differing_debit"] == pytest.approx(.04)
    assert summary["donor_persistent_debit"] == pytest.approx(.04)
    assert summary["f_residual"] == pytest.approx(1.6)
