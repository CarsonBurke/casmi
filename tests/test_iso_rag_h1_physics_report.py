import polars as pl
import pytest

from scripts.iso_rag.h1_physics_report import rate


def test_coverage_uses_physical_peak_count_and_keeps_null_empty_support():
    frame = pl.DataFrame({
        "raw_weight": [0.2, 0.3, 0.5],
        "matched": [True, True, False],
        "keep": [True, False, True],
    })
    measured = frame.select(
        rate(pl.col("matched"), pl.lit(True), "raw_count_rate", weighted=False),
        rate(pl.col("matched"), pl.col("keep"), "retained_weight_rate"),
        rate(pl.col("matched"), pl.lit(False), "no_weight"),
    ).row(0, named=True)
    assert measured["raw_count_rate"] == pytest.approx(2 / 3)
    assert measured["retained_weight_rate"] == pytest.approx(2 / 7)
    assert measured["no_weight"] is None
