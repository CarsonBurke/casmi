import numpy as np
import polars as pl
import pytest

from scripts.physics.c2_peak_placement import FULL, RELEASE, stored_extents, stratum, summarize


def test_released_quota_and_strict_half_loss():
    query = pl.DataFrame({"qid": [0, 1, 2, 3], "q_spectra": [[0], [1], [2, 3], []]})
    offsets = np.array([0, 128, 257, 357, 457])
    expected = {
        "qid": [0, 1, 2, 3],
        "full_peaks": [128, 129, 200, 0],
        "released_peaks": [64, 64, 118, 0],
        "peak_loss": ["≤50%", ">50%", "≤50%", "≤50%"],
    }
    assert stratum(stored_extents(query, offsets)).to_dict(as_series=False) == expected


def test_placement_gate_and_c2_firsts_use_paired_native_baseline():
    extent = stratum(pl.DataFrame({"qid": [0, 1, 2], "full_peaks": [129, 129, 128],
                                  "released_peaks": [64, 64, 64]}))
    base = pl.DataFrame({
        "qid": [0, 1, 2], "key": ["A", "B", "C"], "formula": ["F1", "F1", "F2"],
        "cls": ["C2", "C2", "C3"], "pool": ["np", "np", "e180"], "judge_weight": [.7, .1, .2],
        "old_rank": [2, 1, 2], "baseline": [.5, 1., .5],
    })
    full = base.with_columns(arm=pl.lit(FULL), new_rank=pl.Series([1, 2, 2]),
                             rr=pl.Series([1., .5, .5]), delta=pl.Series([.5, -.5, 0.]))
    release = base.with_columns(arm=pl.lit(RELEASE), new_rank=pl.Series([1, 1, 2]),
                                rr=pl.Series([1., 1., .5]), delta=pl.Series([.5, 0., 0.]))
    read = summarize(pl.concat([full, release]).reverse(), extent)
    assert read["gate"] == "pass"
    assert read["native_full"]["C2"]["first_won"] == read["native_full"]["C2"]["first_lost"] == 1
    assert read["native_full"]["C3"]["delta"] == 0
    paired = next(cell for cell in read["cells"] if cell["reference"] == RELEASE and cell["class"] == "C2"
                  and cell["peak_loss"] == ">50%")
    assert paired["first_won"] == 0 and paired["first_lost"] == 1
    assert paired["delta"] == pytest.approx(-.0625)
    with pytest.raises(ValueError, match="same .510 baseline"):
        summarize(pl.concat([full, release.with_columns(pl.col("old_rank") + 1)]), extent)
