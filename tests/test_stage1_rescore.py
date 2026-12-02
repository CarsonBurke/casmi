"""Unit tests for `src/casmi/v10_native/stage1_rescore.py` (`Stage1-v15-Rescore`)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.v10_native.serve import LEGACY_FORBIDDEN_SCORE_COLS, select_v10_native_slate
from casmi.v10_native.stage1_rescore import (
    Stage1RescoreConfig,
    compute_blended_score,
    fuse_stage1_rescore_slate,
    zscore_per_query,
)

# Simple valid distinct SMILES for RDKit metric_key resolution tests
_SMILES = [
    "C",
    "CC",
    "CCC",
    "CCCC",
    "CCCCC",
    "CCCCCC",
    "CCO",
    "CCCO",
    "CCCCO",
    "CCN",
    "CCCN",
    "c1ccccc1",
]


def _make_synthetic_slots() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1, 1, 1],
            "ik14": ["IK00", "IK01", "IK02", "IK03", "IK04", "IK_EDIT", "IK_WRIT"],
            "smiles": [_SMILES[0], _SMILES[1], _SMILES[2], _SMILES[3], _SMILES[4], _SMILES[9], _SMILES[10]],
            "formula": ["CH4", "C2H6", "C3H8", "C4H10", "C5H12", "C2H7N", "C3H9N"],
            "member": [True, True, True, True, True, False, False],
            "written": [False, False, False, False, False, False, True],
            "generated": [False, False, False, False, False, True, True],
            "release": [-1.0, -2.0, -3.0, -4.0, -5.0, -1.0, -1.0],
            "q": [-5.0, -6.0, -7.0, -8.0, -9.0, -10.0, None],
            "prior": [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, None],
            "f0": pl.Series([-10.0, -20.0, -30.0, -40.0, -50.0, -15.0, -15.0], dtype=pl.Float32),
            "a": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
            "s2": [99.0, 88.0, 77.0, 66.0, 55.0, 44.0, 33.0],
        }
    )


def _make_synthetic_pool() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1],
            "ik14": ["IK00", "IK04", "IK_TAIL1", "IK_TAIL2", "IK_TAIL3"],
            "smiles": [_SMILES[0], _SMILES[4], _SMILES[6], _SMILES[7], _SMILES[8]],
            # IK_TAIL1 shares formula "C2H6" -> should inherit f0=-20.0; IK_TAIL2 has unseen formula -> median f0
            "formula": ["CH4", "C5H12", "C2H6", "C99H99O", "C4H10O"],
            "s1_v5_score": [10.0, 9.5, 9.0, 8.5, 1.0],
            "legacy_score": [5.0, 1.0, 0.2, 0.1, 0.05],
            "score": [123.0, 100.0, -25.0, -26.0, -27.0],
        }
    )


def test_union_rescore_preserves_legacy_rescues_tail_and_inherits_f0() -> None:
    slots = _make_synthetic_slots()
    pool = _make_synthetic_pool()
    cfg = Stage1RescoreConfig(mode="union", k_member=6, k_legacy=3)
    fused, stats = fuse_stage1_rescore_slate(slots, pool, cfg=cfg)

    # Legacy forbidden score cols stripped
    assert not (set(fused.columns) & LEGACY_FORBIDDEN_SCORE_COLS)
    assert "score" not in fused.columns

    # Non-member (edit + written) preserved untouched
    hyps = fused.filter(pl.col("hyp"))
    assert set(hyps["ik14"].to_list()) == {"IK_EDIT", "IK_WRIT"}

    # Members: top-3 legacy (IK00, IK01, IK02) + top-3 novel v5 (IK04 [from slots], IK_TAIL1, IK_TAIL2)
    mems = fused.filter(~pl.col("hyp")).sort("release", descending=True)
    assert mems["ik14"].to_list() == ["IK00", "IK01", "IK02", "IK04", "IK_TAIL1", "IK_TAIL2"]
    assert stats["legacy_kept_rows"] == 3
    assert stats["rescued_from_slots_rows"] == 1
    assert stats["rescued_new_tail_rows"] == 2

    # IK04 was in slots -> preserves its original q=-9.0 and f0=-50.0
    row_ik04 = mems.filter(pl.col("ik14") == "IK04").to_dicts()[0]
    assert row_ik04["q"] == pytest.approx(-9.0)
    assert row_ik04["f0"] == pytest.approx(-50.0)

    # IK_TAIL1 is new tail with matching formula C2H6 -> inherits f0=-20.0, q=None
    row_t1 = mems.filter(pl.col("ik14") == "IK_TAIL1").to_dicts()[0]
    assert row_t1["q"] is None
    assert row_t1["f0"] == pytest.approx(-20.0)

    # IK_TAIL2 is new tail with unseen formula -> inherits per-query median f0 (-20.0)
    row_t2 = mems.filter(pl.col("ik14") == "IK_TAIL2").to_dicts()[0]
    assert row_t2["q"] is None
    assert row_t2["f0"] == pytest.approx(-20.0)

    # Integrates cleanly with select_v10_native_slate
    slate, _ = select_v10_native_slate(fused, k=8, k_member=6, k_written=1, k_edit=1, workers=1)
    assert slate.height == 8
    assert slate["metric_key"].n_unique() == 8
    assert "IK_TAIL1" in set(slate["ik14"].to_list())
    assert "IK_TAIL2" in set(slate["ik14"].to_list())


def test_blend_mode_zscore_and_logrank() -> None:
    slots = _make_synthetic_slots()
    pool = _make_synthetic_pool()

    # zscore blend is invariant to affine rescaling of inputs
    qids = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    a = np.array([1.0, 2.0, 3.0, 10.0, 20.0])
    b = np.array([0.0, 0.5, 1.0, -1.0, 1.0])
    s1 = compute_blended_score(a, b, qids, alpha=0.5, kind="zscore")
    s2 = compute_blended_score(a * 7.0 + 100.0, b * 3.0 - 50.0, qids, alpha=0.5, kind="zscore")
    assert np.allclose(s1, s2, atol=1e-6)

    # logrank blend works end-to-end in fuse_stage1_rescore_slate
    cfg = Stage1RescoreConfig(mode="blend", k_member=3, blend_alpha=0.5, blend_kind="logrank")
    fused, stats = fuse_stage1_rescore_slate(slots, pool, cfg=cfg, pool_legacy_col="legacy_score")
    assert stats["fused_member_rows"] == 3
    assert set(fused.filter(~pl.col("hyp"))["ik14"].to_list()) == {"IK00", "IK04", "IK_TAIL1"}


def test_forbidden_pc_sids_rejected() -> None:
    slots = _make_synthetic_slots().with_columns(pl.lit(1.0).alias("pc_sids"))
    pool = _make_synthetic_pool()
    with pytest.raises(ValueError, match="forbidden"):
        fuse_stage1_rescore_slate(slots, pool)

    slots_clean = _make_synthetic_slots()
    pool_bad = _make_synthetic_pool().with_columns(pl.lit(1.0).alias("pc_sids"))
    with pytest.raises(ValueError, match="forbidden"):
        fuse_stage1_rescore_slate(slots_clean, pool_bad)


def test_zscore_per_query_handles_nan_and_constant() -> None:
    qids = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    vals = np.array([1.0, np.nan, 3.0, 5.0, 5.0])
    z = zscore_per_query(vals, qids, missing_fill=-10.0)
    assert z[0] == pytest.approx(-1.0)
    assert z[1] == pytest.approx(-10.0)
    assert z[2] == pytest.approx(1.0)
    assert z[3] == pytest.approx(0.0)
    assert z[4] == pytest.approx(0.0)


def test_generated_and_hyp_candidates_never_promoted_to_member() -> None:
    slots = _make_synthetic_slots()
    pool = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "ik14": ["IK_EDIT", "IK_GEN_ONLY", "IK_TAIL1", "IK_TAIL2"],
            "smiles": [_SMILES[9], _SMILES[11], _SMILES[6], _SMILES[7]],
            "formula": ["C2H7N", "C6H6", "C2H6", "C3H8O"],
            "generated": [False, True, False, False],
            "s1_v5_score": [100.0, 99.0, 9.0, 8.0],
        }
    )
    cfg = Stage1RescoreConfig(mode="union", k_member=5, k_legacy=3)
    fused, _ = fuse_stage1_rescore_slate(slots, pool, cfg=cfg)
    mems = set(fused.filter(~pl.col("hyp"))["ik14"].to_list())
    assert "IK_EDIT" not in mems
    assert "IK_GEN_ONLY" not in mems
    assert {"IK_TAIL1", "IK_TAIL2"}.issubset(mems)
