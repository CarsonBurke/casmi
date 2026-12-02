"""Unit tests for `v10-Native`: Zero-LightGBM, 100%-Coverage Stage-2 Serving Engine."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.v10_native.serve import (
    V10NativeConfig,
    V10NativeDecisionParams,
    _z_col,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    sanitize_v10_slots,
    select_v10_native_slate,
)

# 36 distinct valid simple organic SMILES (distinct metric_keys, fast RDKit parsing)
_BASE_SMILES: list[str] = [
    "C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC",
    "CO", "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO",
    "CN", "CCN", "CCCN", "CCCCN", "CCCCCN", "CCCCCCN",
    "CC=O", "CCC=O", "CCCC=O", "CCCCC=O",
    "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "CCCCC(=O)O",
    "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "Oc1ccccc1",
    "Nc1ccccc1", "Fc1ccccc1", "Clc1ccccc1", "Brc1ccccc1",
    "C1CCCCC1", "C1CCCC1",
]


def _make_synthetic_slots(n_queries: int = 2, n_per_q: int = 36) -> pl.DataFrame:
    rng = np.random.default_rng(20261201)
    rows: list[dict] = []
    for qid in range(1, n_queries + 1):
        for i in range(n_per_q):
            is_member = i < 20
            is_written = i >= 28
            is_edit = (not is_member) and (not is_written)
            rows.append(
                {
                    "qid": qid,
                    "ik14": f"IK{qid:02d}{i:010d}",
                    "smiles": _BASE_SMILES[i % len(_BASE_SMILES)],
                    "written": is_written,
                    "member": is_member,
                    "generated": is_edit,
                    "release": float(n_per_q - i),
                    "q": float(-5.0 - 0.2 * i + rng.normal(0.0, 0.1)),
                    "prior": float(-8.0 - 0.1 * i),
                    "f0": float(-2.0 if i % 2 == 0 else -4.0),
                    "a": float(-6.0 - 0.15 * i) if not is_member else None,
                    "formula": "C6H12O" if i % 2 == 0 else "C6H14",
                    "specuni_rag": float(2.5 - 0.1 * i + (0.8 if i == 5 else 0.0)),
                    "specuni_norag": float(2.0 - 0.1 * i),
                    "specuni_fwd": float(-1.0 - 0.05 * i),
                    "specuni_p_absent": 0.20 if qid == 1 else 0.85,
                }
            )
    return pl.DataFrame(rows)


def test_zero_s2_e0_fwd_invariance_absent_vs_scrambled() -> None:
    """100% invariance when legacy `s2`, `s`, `e0`, and `Forward-v4/v5` are absent vs scrambled."""
    base = _make_synthetic_slots(n_queries=2, n_per_q=36)
    rng = np.random.default_rng(42)
    scrambled = base.with_columns(
        pl.Series("s2", rng.normal(0.0, 50.0, size=base.height)),
        pl.Series("s", rng.normal(0.0, 50.0, size=base.height)),
        pl.Series("e2e_score", rng.normal(0.0, 50.0, size=base.height)),
        pl.Series("tc_rag", rng.normal(0.0, 50.0, size=base.height)),
        pl.Series("fwd40_ll", rng.normal(0.0, 50.0, size=base.height)),
        pl.Series("fwd5_ll", rng.normal(0.0, 50.0, size=base.height)),
    )

    sl_clean, km_clean = select_v10_native_slate(base, k=32, k_member=18, k_written=7, k_edit=7, workers=1)
    sl_scram, km_scram = select_v10_native_slate(scrambled, k=32, k_member=18, k_written=7, k_edit=7, workers=1)
    assert sl_clean.select("qid", "ik14", "metric_key").equals(sl_scram.select("qid", "ik14", "metric_key"))

    sc_a, top25_a, _, diag_a = allocate_v10_native_slots(sl_clean, key_map=km_clean, workers=1)
    sc_b, top25_b, _, diag_b = allocate_v10_native_slots(sl_scram, key_map=km_scram, workers=1)

    np.testing.assert_allclose(sc_a, sc_b, rtol=0.0, atol=0.0)
    assert top25_a.equals(top25_b)
    assert diag_a["coverage"] == 1.0
    assert diag_a["dup_metric_key_qids"] == 0
    assert diag_b["dup_metric_key_qids"] == 0
    assert np.isfinite(sc_a).all()
    for sm_list in top25_a["smiles"].to_list():
        assert len(sm_list) == 25
        assert len(set(sm_list)) == 25


def test_zero_pc_sids_strict_guard() -> None:
    """Rejects any `pc_sids` column immediately at sanitization, selection, and allocation."""
    df = _make_synthetic_slots(n_queries=1, n_per_q=30).with_columns(pl.lit(123).alias("pc_sids"))
    with pytest.raises(ValueError, match="pc_sids"):
        sanitize_v10_slots(df)
    with pytest.raises(ValueError, match="pc_sids"):
        select_v10_native_slate(df, k=30, workers=1)
    with pytest.raises(ValueError, match="pc_sids"):
        allocate_v10_native_slots(df, workers=1)


def test_strict_100pct_coverage_fails_fast_on_missing_specuni() -> None:
    """Zero silent fallback: any NaN/null `specuni_rag` or `specuni_p_absent` raises RuntimeError."""
    df = _make_synthetic_slots(n_queries=1, n_per_q=30)
    sl, km = select_v10_native_slate(df, k=30, workers=1)
    bad_rag = sl.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(float("nan")).otherwise(pl.col("specuni_rag")).alias("specuni_rag")
    )
    with pytest.raises(RuntimeError, match="100.0% finite specuni_rag"):
        allocate_v10_native_slots(bad_rag, key_map=km, workers=1)

    bad_pa = sl.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(float("inf")).otherwise(pl.col("specuni_p_absent")).alias("specuni_p_absent")
    )
    with pytest.raises(RuntimeError, match="100.0% finite specuni_p_absent"):
        allocate_v10_native_slots(bad_pa, key_map=km, workers=1)


def test_channel_balanced_selection_dedupes_metric_keys_and_backfills() -> None:
    """Selection deduplicates duplicate metric_keys across channels and backfills to exact top_k."""
    base = _make_synthetic_slots(n_queries=1, n_per_q=36)
    # Inject a written duplicate of member #0 SMILES ("C") with higher release
    dup_row = base.filter(pl.col("smiles") == "C").with_columns(
        pl.lit("IKDUP000000001").alias("ik14"),
        pl.lit(True).alias("written"),
        pl.lit(False).alias("member"),
        pl.lit(999.0).alias("release"),
    )
    with_dup = pl.concat([base, dup_row], how="vertical_relaxed")
    sl, km = select_v10_native_slate(with_dup, k=30, k_member=18, k_written=6, k_edit=6, workers=1)
    assert sl.height == 30
    assert sl["metric_key"].n_unique() == 30
    # Member priority kept over duplicate written copy for "C"
    c_rows = sl.filter(pl.col("smiles") == "C")
    assert c_rows.height == 1
    assert bool(c_rows["member"][0]) is True
    assert bool(c_rows["written"][0]) is False
    # All three channels represented
    assert int((~sl["hyp"]).sum()) >= 18
    assert int(sl["written"].sum()) >= 6
    assert int((sl["hyp"] & ~sl["written"]).sum()) >= 6
    # Verify top25 has 25 distinct metric_keys
    _, top25, _, diag = allocate_v10_native_slots(sl, key_map=km, top_slots=25, workers=1)
    assert diag["dup_metric_key_qids"] == 0
    assert len(top25["smiles"][0]) == 25


def test_p_absent_monotonicity_and_shift_invariance() -> None:
    """Higher `specuni_p_absent` promotes hypotheses; affine shifts in inputs leave top-25 invariant."""
    df = _make_synthetic_slots(n_queries=1, n_per_q=32)
    sl, km = select_v10_native_slate(df, k=32, k_member=18, k_written=7, k_edit=7, workers=1)
    params = V10NativeDecisionParams()

    low_pa = sl.with_columns(pl.lit(0.05).alias("specuni_p_absent"))
    high_pa = sl.with_columns(pl.lit(0.95).alias("specuni_p_absent"))
    _, _, _, diag_lo = allocate_v10_native_slots(low_pa, params=params, key_map=km, workers=1)
    _, _, _, diag_hi = allocate_v10_native_slots(high_pa, params=params, key_map=km, workers=1)
    assert diag_hi["pi_p50"] > diag_lo["pi_p50"]

    # Shift invariance: adding constant offsets to specuni_rag and f0 leaves final scores & top25 identical
    shifted = sl.with_columns(
        (pl.col("specuni_rag") + 123.456).alias("specuni_rag"),
        (pl.col("f0") - 78.9).alias("f0"),
    )
    sc_orig, top_orig, _, _ = allocate_v10_native_slots(sl, params=params, key_map=km, workers=1)
    sc_shift, top_shift, _, _ = allocate_v10_native_slots(shifted, params=params, key_map=km, workers=1)
    np.testing.assert_allclose(sc_orig, sc_shift, rtol=1e-10, atol=1e-10)
    assert top_orig.equals(top_shift)


def test_combine_specuni_ensemble_zscore_parity() -> None:
    """Per-model z-score combination is invariant to per-model affine shifts and preserves p_absent mean."""
    qids = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    r1 = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    r2 = np.array([4.0, 2.0, 0.0, 5.0, 15.0, 25.0])
    p1 = np.array([0.2, 0.2, 0.2, 0.8, 0.8, 0.8])
    p2 = np.array([0.4, 0.4, 0.4, 0.6, 0.6, 0.6])

    out_a = combine_specuni_ensemble([r1, r2], [r1, r2], [r1, r2], [p1, p2], qids)
    # Scaling & shifting model 1 linearly does not change z-scored rag/norag/fwd
    out_b = combine_specuni_ensemble([3.5 * r1 + 99.0, r2], [r1, r2], [r1, r2], [p1, p2], qids)
    np.testing.assert_allclose(out_a[0], out_b[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_a[3], 0.5 * (p1 + p2), rtol=1e-12, atol=1e-12)


def test_null_q_imputation_winsorized_and_per_channel_z_su() -> None:
    """Fix #3: lower-tail NULL-q imputation, Winsorized qid z_q, per-channel z_su, and k_member=80 default."""
    cfg = V10NativeConfig()
    assert cfg.k_member == 80
    assert cfg.top_k == 96

    # 1. NULL q must be imputed to -1.5 (NOT 0.0 mean), and extreme -200 outlier clipped to -3.0
    #    Singleton secondary formula must NOT be zeroed out (grouped by qid, not formula).
    df_q = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1, 1],
            "formula": ["F1", "F1", "F1", "F1", "F1", "F_SINGLETON"],
            "q": [-5.0, -6.0, -10.0, -12.0, None, -4.0],
        }
    )
    zq = _z_col(df_q, "q", ("qid",), clip_val=3.0, null_z=-1.5)
    assert np.isclose(zq[4], -1.5, atol=1e-12)  # NULL q gets lower-tail -1.5, NOT 0.0
    assert zq[4] < zq[3] or zq[4] < 0.0  # Strictly below mean (never boosted to 0.0)
    assert zq[5] > 0.5  # Singleton secondary formula retains its positive z-score!

    # Extreme outlier clipped to [-3.0, +3.0]
    df_out = pl.DataFrame({"qid": [1] * 12, "q": [-10.0] * 11 + [-200.0]})
    z_out = _z_col(df_out, "q", ("qid",), clip_val=3.0, null_z=-1.5)
    assert float(z_out[-1]) == -3.0

    # All-NULL query falls back cleanly to 0.0
    df_all_null = pl.DataFrame({"qid": [1, 1, 1], "q": pl.Series([None, None, None], dtype=pl.Float64)})
    np.testing.assert_allclose(_z_col(df_all_null, "q", ("qid",), clip_val=3.0, null_z=-1.5), 0.0)

    # 2. Per-channel z_su: adding a +10.0 offset ONLY to hyp specuni_rag leaves within-member
    #    z_su and relative member scores strictly invariant!
    base = _make_synthetic_slots(n_queries=1, n_per_q=32)
    sl, km = select_v10_native_slate(base, k=32, k_member=18, k_written=7, k_edit=7, workers=1)
    params = V10NativeDecisionParams(w_c2_lo=0.30, w_c2_hi=0.30)
    sc_a, _, _, _ = allocate_v10_native_slots(sl, params=params, key_map=km, workers=1)
    shifted_hyp = sl.with_columns(
        pl.when(pl.col("hyp"))
        .then(pl.col("specuni_rag") + 10.0)
        .otherwise(pl.col("specuni_rag"))
        .alias("specuni_rag")
    )
    sc_b, _, _, _ = allocate_v10_native_slots(shifted_hyp, params=params, key_map=km, workers=1)
    m_mask = ~sl["hyp"].to_numpy().astype(bool)
    # Differences between any two members are identical (within-member log_softmax is invariant to hyp shift)
    m_diff_a = sc_a[m_mask] - sc_a[m_mask][0]
    m_diff_b = sc_b[m_mask] - sc_b[m_mask][0]
    np.testing.assert_allclose(m_diff_a, m_diff_b, rtol=1e-10, atol=1e-10)

