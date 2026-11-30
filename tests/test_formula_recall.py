"""Unit tests for casmi.v8_unify.formula_recall."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify.formula_recall import (
    _softmax_logp,
    fuse_formula_menu,
    select_shelf_with_quotas,
    select_window_rescue_formulas,
)


def test_softmax_logp_stability():
    probs = _softmax_logp(np.array([-1000.0, -1001.0, -1002.0]))
    assert np.isfinite(probs).all()
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    assert probs[0] > probs[1] > probs[2]
    assert len(_softmax_logp(np.array([]))) == 0


def test_select_window_rescue_formulas_filters_existing_and_prob():
    fh_df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2],
            "formula": ["C10H12O2", "C11H14O", "C9H10O3", "C20H30O2", "C19H28O3"],
            "fh_logp": [-1.0, -2.0, -6.0, -0.5, -3.0],
            "fh_prob": [0.72, 0.27, 0.005, 0.92, 0.08],
            "fh_rank": [1, 2, 3, 1, 2],
        }
    )
    existing = pl.DataFrame({"qid": [1, 2], "formula": ["C10H12O2", "C19H28O3"]})
    rescued = select_window_rescue_formulas(fh_df, existing, top_k=3, min_prob=0.01)
    assert rescued.select(["qid", "formula"]).rows() == [
        (1, "C11H14O"),
        (2, "C20H30O2"),
    ]


def test_fuse_formula_menu_modes():
    s1 = ["F1", "F2", "F3", "F4"]
    fh = ["F5", "F2", "F6"]
    assert fuse_formula_menu(s1, fh, mode="slot3", k=5) == ["F1", "F2", "F5", "F3", "F4"]
    assert fuse_formula_menu(s1, fh, mode="slot2", k=4) == ["F1", "F5", "F2", "F3"]
    assert fuse_formula_menu(s1, fh, mode="s1_only", k=3) == ["F1", "F2", "F3"]
    assert fuse_formula_menu(s1, fh, mode="fh_only", k=2) == ["F5", "F2"]
    rrf = fuse_formula_menu(s1, fh, mode="rrf", k=4)
    assert rrf[0] == "F2"  # top-2 in both -> highest RRF
    with pytest.raises(ValueError, match="Unknown formula fusion mode"):
        fuse_formula_menu(s1, fh, mode="bogus")


def test_select_shelf_with_quotas_rescues_spectral_and_formula():
    # Query 1: 6 candidates; C4 has low Stage-1 score (-5) but highest spectral score (10)
    # C5/C6 have formula F_FH (FH top-1) with low Stage-1 score (-6, -7)
    wide = pl.DataFrame(
        {
            "qid": [1] * 6,
            "ik14": ["C1", "C2", "C3", "C4", "C5", "C6"],
            "formula": ["F1", "F1", "F1", "F1", "F_FH", "F_FH"],
            "score": [5.0, 4.0, 3.0, -5.0, -6.0, -7.0],
            "inv_max": [1.0, 0.9, 0.8, 10.0, 2.0, 1.5],
        }
    )
    fh = pl.DataFrame({"qid": [1], "formula": ["F_FH"], "fh_rank": [1]})

    # Baseline top-4 misses C4 and C5
    base = select_shelf_with_quotas(wide, top_k=4)
    assert set(base["ik14"].to_list()) == {"C1", "C2", "C3", "C4"}

    # With spectral_quota=1 and fh_quota_per_formula=1 on top_k=4:
    # primary gets 2 (C1, C2), spectral quota gets 1 (C4), FH quota gets 1 (C5) -> total 4 unique
    rescued = select_shelf_with_quotas(
        wide,
        top_k=4,
        spectral_col="inv_max",
        spectral_quota=1,
        fh_df=fh,
        fh_top_k=1,
        fh_quota_per_formula=1,
    )
    assert rescued.height == 4
    assert set(rescued["ik14"].to_list()) == {"C1", "C2", "C4", "C5"}


def test_select_shelf_with_quotas_backfills_when_fh_already_present():
    wide = pl.DataFrame(
        {
            "qid": [1] * 5,
            "ik14": ["A1", "A2", "A3", "A4", "A5"],
            "formula": ["F1", "F1", "F1", "F1", "F1"],
            "score": [5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )
    fh = pl.DataFrame({"qid": [1], "formula": ["F1"], "fh_rank": [1]})
    out = select_shelf_with_quotas(wide, top_k=4, fh_df=fh, fh_top_k=1, fh_quota_per_formula=2)
    assert out.height == 4
    assert set(out["ik14"].to_list()) == {"A1", "A2", "A3", "A4"}
