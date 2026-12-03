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
    """Per-model global_sd & z_per_query combination are invariant to per-model affine transforms and preserve p_absent mean."""
    qids = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    r1 = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    r2 = np.array([4.0, 2.0, 0.0, 5.0, 15.0, 25.0])
    p1 = np.array([0.2, 0.2, 0.2, 0.8, 0.8, 0.8])
    p2 = np.array([0.4, 0.4, 0.4, 0.6, 0.6, 0.6])

    for mode in ("global_sd", "z_per_query"):
        out_a = combine_specuni_ensemble([r1, r2], [r1, r2], [r1, r2], [p1, p2], qids, mode=mode)
        # Scaling & shifting model 1 linearly does not change normalized rag/norag/fwd
        out_b = combine_specuni_ensemble([3.5 * r1 + 99.0, r2], [r1, r2], [r1, r2], [p1, p2], qids, mode=mode)
        np.testing.assert_allclose(out_a[0], out_b[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_a[3], 0.5 * (p1 + p2), rtol=1e-12, atol=1e-12)


def test_combine_specuni_ensemble_preserves_confident_margin() -> None:
    """`global_sd` preserves sharp Rank-1 margins when one model is confident and another is uncertain."""
    # Query 1: Model 1 is confident (cand 0 leads by +8.0); Model 2 is nearly flat (cand 1 leads by +0.1).
    # Query 2: Both models have normal spread (~4.0) so both models have similar global_sd.
    qids = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    m1 = np.array([8.0, 0.0, 0.0, 4.0, 0.0, -4.0])
    m2 = np.array([0.0, 0.1, 0.0, 4.0, 0.0, -4.0])
    p = np.full(6, 0.2)

    rag_glob, _, _, _ = combine_specuni_ensemble([m1, m2], [m1, m2], [m1, m2], [p, p], qids, mode="global_sd")
    rag_z, _, _, _ = combine_specuni_ensemble([m1, m2], [m1, m2], [m1, m2], [p, p], qids, mode="z_per_query")
    # Under global_sd, confident Model 1 decisively picks cand 0 on query 1
    assert rag_glob[0] > rag_glob[1] + 0.5
    # Under z_per_query, flat Model 2 gets amplified to cancel Model 1's +8.0 lead
    assert (rag_glob[0] - rag_glob[1]) > (rag_z[0] - rag_z[1]) + 0.5

    # Default calibrated cross-channel prior & upstream C1-gate parameters
    dp = V10NativeDecisionParams()
    assert dp.pi_bias == -2.40
    assert dp.w_hm_adv == 0.35
    assert dp.w_ana_tan == 0.0
    cfg_def = V10NativeConfig()
    assert np.isclose(cfg_def.c1_min_prob, 0.80)
    assert cfg_def.quarantine is True
    assert cfg_def.rag_delta_cap is None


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


def test_c1_peakformer_live_store_and_zero_match_decoy(tmp_path) -> None:
    """Live `C1PeakFormer` auto-detection & `C1CandidateStore` emits finite probs and 0.0 on 0-peak decoys."""
    import torch

    from casmi.isoformer.c1_peakformer import C1PeakFormer, C1PeakFormerConfig
    from casmi.spectra import SpectrumStore
    from casmi.v8_unify.serve_c1_matcher import build_live_c1_store, load_c1_matcher_checkpoint

    def _write_store(root, scans: list[dict]) -> SpectrumStore:
        root.mkdir(parents=True, exist_ok=True)
        n = len(scans)
        mz_parts = [np.asarray(sc["mz"], dtype=np.float32) for sc in scans]
        in_parts = [np.asarray(sc["inten"], dtype=np.float32) for sc in scans]
        off = np.zeros(n + 1, dtype=np.int64)
        for i, m in enumerate(mz_parts):
            off[i + 1] = off[i] + len(m)
        mz = np.concatenate(mz_parts) if any(len(m) for m in mz_parts) else np.zeros(0, dtype=np.float32)
        inten = np.concatenate(in_parts) if any(len(x) for x in in_parts) else np.zeros(0, dtype=np.float32)
        adducts = [str(sc.get("adduct", "[M+H]+")) for sc in scans]
        vocab = sorted(set(adducts))
        aidx = {a: i for i, a in enumerate(vocab)}
        (root / "adducts.txt").write_text("\n".join(vocab))
        np.save(root / "peak_off.npy", off)
        np.save(root / "mz.npy", mz)
        np.save(root / "intensity.npy", inten)
        np.save(root / "ce.npy", np.array([float(sc.get("ce", 20.0)) for sc in scans], dtype=np.float32))
        pl.DataFrame(
            {
                "spec_row": np.arange(n, dtype=np.int64),
                "spec_id": [f"S{i}" for i in range(n)],
                "mol_id": np.array([int(sc["mol_id"]) for sc in scans], dtype=np.int64),
                "precursor_mz": np.array([float(sc["pmz"]) for sc in scans], dtype=np.float64),
                "adduct_id": np.array([aidx[a] for a in adducts], dtype=np.int16),
                "lib_id": np.zeros(n, dtype=np.int8),
                "domain_id": np.zeros(n, dtype=np.int8),
                "mode": ["pos"] * n,
                "adduct": adducts,
                "lib": [str(sc.get("lib", "qlib")) for sc in scans],
                "n_peaks": np.array([len(sc["mz"]) for sc in scans], dtype=np.int32),
                "high_res": [True] * n,
            }
        ).write_parquet(root / "meta.parquet")
        return SpectrumStore(root)

    # Save a tiny C1PeakFormer checkpoint
    pf_cfg = C1PeakFormerConfig(d_model=32, n_heads=2, n_self_layers=1, n_cross_layers=1, d_ff=64, p_max=16)
    pf_model = C1PeakFormer(pf_cfg).eval()
    ckpt_p = tmp_path / "peakformer_tiny.pt"
    torch.save({"cfg": pf_cfg.to_dict(), "state_dict": pf_model.state_dict()}, ckpt_p)

    loaded, meta = load_c1_matcher_checkpoint(ckpt_p, torch.device("cpu"))
    assert isinstance(loaded, C1PeakFormer)
    assert meta["arch"] == "c1_peakformer"
    assert meta["suppress_only"] is True

    # Query spectrum with 3 fragments; ref 0 matches all 3, ref 1 has disjoint peaks (0 matched), ref 2 is empty
    q_store = _write_store(
        tmp_path / "qstore",
        [{"mol_id": 10, "pmz": 301.107, "mz": [100.05, 150.08, 200.12], "inten": [100.0, 60.0, 40.0], "lib": "qlib"}],
    )
    r_store = _write_store(
        tmp_path / "rstore",
        [
            {"mol_id": 100, "pmz": 301.107, "mz": [100.051, 150.079, 200.121], "inten": [95.0, 55.0, 35.0], "lib": "rlib"},
            {"mol_id": 101, "pmz": 301.107, "mz": [71.02, 85.04, 123.09], "inten": [100.0, 80.0, 50.0], "lib": "rlib"},
            {"mol_id": 102, "pmz": 301.107, "mz": [], "inten": [], "lib": "rlib"},
        ],
    )
    ref_structs = pl.DataFrame(
        {"mol_id": [100, 101, 102], "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]}
    )
    mat_slate = pl.DataFrame(
        {"qid": [1, 1, 1], "ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"], "row": [10, 20, 30]}
    )
    queries_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})

    c1_store, tel = build_live_c1_store(
        ckpt_p,
        mat_slate,
        queries_df,
        q_store,
        r_store,
        ref_structs,
        torch.device("cpu"),
        use_fp16=False,
        quarantine=False,
        exclude_same_lib=True,
        id_col="qid",
    )
    assert c1_store is not None
    assert tel["arch"] == "c1_peakformer"
    feat = c1_store.assemble(np.array([1], dtype=np.int64), np.array([[10, 20, 30]], dtype=np.int64))
    assert feat.shape == (1, 3, 5)
    assert torch.isfinite(feat).all()
    # Row 10 (matched candidate): finite calibrated probability in (0, 1] and c1_has_match == 1.0
    assert 0.0 < float(feat[0, 0, 1]) <= 1.0
    assert float(feat[0, 0, 4]) == 1.0
    # Row 20 (0-matched-peak decoy) & Row 30 (empty ref scan): exact 0.0 probability and c1_has_match == 0.0
    assert float(feat[0, 1, 1]) == 0.0
    assert float(feat[0, 1, 4]) == 0.0
    assert float(feat[0, 2, 1]) == 0.0
    assert float(feat[0, 2, 4]) == 0.0


def test_forward_rag_from_base_fp32_upcast_handles_extreme_magnitudes() -> None:
    """`forward_rag_from_base` upcasts `lib_readout` & `post_cand` to FP32 so extreme magnitudes never NaN."""
    import torch

    from casmi.specuni.model import SpecUni, SpecUniConfig
    from casmi.v10_native.serve import (
        DEFAULT_C1_CKPT,
        DEFAULT_LIBRARY_OPEN,
        DEFAULT_SPECEMBED_INDEX,
        DEFAULT_SPECUNI_CKPTS,
    )

    assert len(DEFAULT_SPECUNI_CKPTS) == 4
    assert DEFAULT_C1_CKPT == "runs/c1_matcher/peakformer_v3/best.pt"
    assert DEFAULT_LIBRARY_OPEN == "data/library_open_v2"
    assert DEFAULT_SPECEMBED_INDEX == "data/cache/specembed_ann_v1_library_open_v2"

    cfg = SpecUniConfig(
        d_mol=32,
        mol_layers=1,
        mol_heads=2,
        frag_layers=1,
        frag_heads=2,
        noise_layers=1,
        d_spec=32,
        spec_layers=1,
        spec_heads=2,
        d_cross=32,
        cross_layers=1,
        cross_heads=2,
        d_duel=32,
        duel_axial_layers=1,
        duel_heads=2,
        use_library_rag=True,
        use_c1_readout=True,
        use_absent_head=True,
    )
    model = SpecUni(cfg).eval()
    b, c, p = 1, 4, 8
    # Extreme magnitudes (3e4 would overflow FP16 when squared/dot-producted inside attention)
    h_base = torch.full((b, c, cfg.d_cross), 3e4, dtype=torch.float32)
    qp = torch.randn(b, p, cfg.d_spec)
    w = torch.full((b, p), 1.0 / p)
    peak_valid = torch.ones((b, p), dtype=torch.bool)
    cand_valid = torch.ones((b, c), dtype=torch.bool)
    zeros_c = torch.zeros((b, c), dtype=torch.float32)
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model.forward_rag_from_base(
            h_base=h_base,
            qp=qp,
            w=w,
            peak_valid=peak_valid,
            cand_valid=cand_valid,
            cand_formula_id=torch.zeros((b, c), dtype=torch.long),
            ll_fwd=zeros_c,
            ll_ion=zeros_c,
            s_duel=zeros_c,
            explained_bag=torch.full((b, c), 0.5),
            unmatched_bag=torch.full((b, c), 0.5),
            bag_spec_gate=torch.ones((b,)),
            library=None,
        )
    assert torch.isfinite(out.score).all()
    assert torch.isfinite(out.p_absent).all()


def test_rag_delta_cap_clamps_nuclear_spikes_and_preserves_shift_invariance() -> None:
    """`rag_delta_cap` bounds per-model `rag - norag` before ensemble combination, including single-model."""
    qids = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    # Model 1: candidate 2 has a nuclear +18.0 FP C1/RAG spike over a terrible -5.0 NoRAG physics score
    nr1 = np.array([3.0, 1.0, -5.0, 2.0, 0.0, -2.0])
    r1 = np.array([3.5, 1.0, 13.0, 2.5, 0.0, -2.0])  # delta[2] = +18.0
    # Model 2: clean physics-agreeing model
    nr2 = np.array([3.0, 1.0, -4.0, 2.0, 0.0, -2.0])
    r2 = np.array([3.5, 1.0, -4.0, 2.5, 0.0, -2.0])
    p = np.full(6, 0.2)

    # Without cap, nuclear +18.0 spike on Model 1 beats candidate 0 in single-model AND distorts ensemble
    r_uncap_1, _, _, _ = combine_specuni_ensemble([r1], [nr1], [nr1], [p], qids, rag_delta_cap=None)
    assert r_uncap_1[2] > r_uncap_1[0]

    # With cap=4.0 (query-median centered), candidate 2 is bounded to nr1[2] + 4.0 = -1.0 while
    # non-spiking candidates keep exact relative margins (r_cap_1[0] - r_cap_1[1] == 2.5), so cand 0 wins!
    r_cap_1, _, _, _ = combine_specuni_ensemble([r1], [nr1], [nr1], [p], qids, rag_delta_cap=4.0)
    assert np.isclose(r_cap_1[2], -1.0, atol=1e-12)
    assert np.isclose(r_cap_1[0] - r_cap_1[1], 2.5, atol=1e-12)
    assert r_cap_1[0] > r_cap_1[2]

    # Multi-model ensemble: cap=4.0 prevents nuclear spike from overriding Model 2 and preserves shift invariance
    r_ens_a, _, _, _ = combine_specuni_ensemble([r1, r2], [nr1, nr2], [nr1, nr2], [p, p], qids, rag_delta_cap=4.0)
    r_ens_b, _, _, _ = combine_specuni_ensemble(
        [r1 + 50.0, r2 - 12.0], [nr1 + 50.0, nr2 - 12.0], [nr1, nr2], [p, p], qids, rag_delta_cap=4.0
    )
    assert r_ens_a[0] > r_ens_a[2] + 1.0
    np.testing.assert_allclose(r_ens_a, r_ens_b, rtol=1e-12, atol=1e-12)

    # Optional floor bounds extreme negative RAG shifts
    r_neg = np.array([3.0, -15.0, -5.0, 2.0, 0.0, -2.0])
    r_fl, _, _, _ = combine_specuni_ensemble([r_neg], [nr1], [nr1], [p], qids, rag_delta_cap=4.0, rag_delta_floor=-4.0)
    assert np.isclose(r_fl[1], nr1[1] - 4.0, atol=1e-12)

    # Invalid negative cap / positive floor raises ValueError
    with pytest.raises(ValueError, match="rag_delta_cap"):
        combine_specuni_ensemble([r1], [nr1], [nr1], [p], qids, rag_delta_cap=-1.0)
    with pytest.raises(ValueError, match="rag_delta_floor"):
        combine_specuni_ensemble([r1], [nr1], [nr1], [p], qids, rag_delta_floor=1.0)


def test_rag_delta_guard_query_centering_preserves_offset_models() -> None:
    """Query-constant Stage-2b offsets (+15/-8 per query) never clip back to NoRAG under `rag_delta_cap`."""
    qids = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    nr1 = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.0, -4.0])
    # Pure analog signal on q1 (+0.8..-0.6), plus a +18.0 nuclear spike on q2 cand 3 (idx 7)
    r1_clean = np.array([1.8, 1.2, 0.8, 0.4, 2.3, 1.1, 0.0, 14.0])
    # Add large query-varying constant offsets (+15.0 on q1, -8.5 on q2) to rag ONLY (norag unchanged)
    q_offset = np.array([15.0, 15.0, 15.0, 15.0, -8.5, -8.5, -8.5, -8.5])
    r1_shifted = r1_clean + q_offset
    nr2 = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.0, -4.0])
    r2 = np.array([1.5, 1.0, 0.5, 0.0, 2.2, 1.0, 0.0, -4.0])
    p = np.full(8, 0.2)

    # Single-model: shifted vs unshifted produce BIT-IDENTICAL guarded outputs under cap=5.0
    g_clean, _, _, _ = combine_specuni_ensemble([r1_clean], [nr1], [nr1], [p], qids, rag_delta_cap=5.0)
    g_shift, _, _, _ = combine_specuni_ensemble([r1_shifted], [nr1], [nr1], [p], qids, rag_delta_cap=5.0)
    np.testing.assert_allclose(g_clean, g_shift, rtol=1e-12, atol=1e-12)
    # On q1 (no spikes, +15 offset), 100% of within-query RAG relative margins are preserved (NOT clipped to NoRAG!)
    np.testing.assert_allclose(g_shift[:4] - g_shift[3], r1_clean[:4] - r1_clean[3], rtol=1e-12, atol=1e-12)
    # On q2 (cand 7 has +18 spike on top of -8.5 offset), spike is bounded so cand 4 beats cand 7
    assert g_shift[4] > g_shift[7]

    # Multi-model ensemble: arbitrary per-query rag offsets are 100% invariant under cap=5.0
    e_clean, _, _, _ = combine_specuni_ensemble([r1_clean, r2], [nr1, nr2], [nr1, nr2], [p, p], qids, rag_delta_cap=5.0)
    e_shift, _, _, _ = combine_specuni_ensemble(
        [r1_shifted, r2 + 22.0], [nr1, nr2], [nr1, nr2], [p, p], qids, rag_delta_cap=5.0
    )
    np.testing.assert_allclose(e_clean, e_shift, rtol=1e-12, atol=1e-12)
    assert e_shift[4] > e_shift[7]


def test_c1_candidate_store_min_prob_gate() -> None:
    """`C1CandidateStore.from_dataframe(..., min_prob=...)` zeros all features for low-probability pairs."""
    from casmi.isoformer.c1_sidecar import C1CandidateStore

    df = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "row": [10, 20, 30],
            "c1_logit": [3.5, 0.2, -1.0],
            "c1_prob": [0.92, 0.55, 0.15],
            "c1_max_n_matched": [8, 4, 2],
            "c1_compat_pol_match_frac": [1.0, 0.5, 0.5],
        }
    )
    st_all = C1CandidateStore.from_dataframe(df, id_col="qid", min_prob=0.0)
    st_gate = C1CandidateStore.from_dataframe(df, id_col="qid", min_prob=0.70)

    f_all = st_all.assemble(np.array([1], dtype=np.int64), np.array([[10, 20, 30]], dtype=np.int64))
    f_gate = st_gate.assemble(np.array([1], dtype=np.int64), np.array([[10, 20, 30]], dtype=np.int64))

    # Without gate, all 3 rows have c1_has_match == 1.0
    assert float(f_all[0, 0, 4]) == 1.0
    assert float(f_all[0, 1, 4]) == 1.0
    assert float(f_all[0, 2, 4]) == 1.0

    # With min_prob=0.70, ONLY row 10 (prob=0.92) passes; rows 20 & 30 are zeroed cleanly
    assert float(f_gate[0, 0, 4]) == 1.0
    assert np.isclose(float(f_gate[0, 0, 1]), 0.92, atol=1e-6)
    assert float(f_gate[0, 1].abs().sum()) == 0.0
    assert float(f_gate[0, 2].abs().sum()) == 0.0


def test_eval_h1_np500_w1_specembed_v2_cli_plumbing(tmp_path) -> None:
    """`eval_h1_np500_w1.py` cleanly wires `--specembed-v2`, overrides, and `batch_queries=2`."""
    import importlib.util
    from pathlib import Path

    from casmi.v10_native.serve import (
        DEFAULT_LIBRARY_OPEN,
        DEFAULT_SPECEMBED_CKPT,
        DEFAULT_SPECEMBED_INDEX,
        DEFAULT_SPECEMBED_V2_CKPT,
        DEFAULT_SPECEMBED_V2_INDEX,
    )

    script_p = Path(__file__).resolve().parents[1] / "scripts/v10_native/eval_h1_np500_w1.py"
    spec = importlib.util.spec_from_file_location("eval_h1_np500_w1_testmod", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ap = mod._build_arg_parser()
    base = tmp_path / "repo"
    args_v1 = ap.parse_args(["--out", str(tmp_path / "o1"), "--data-root", str(base / "data"), "--use-union-rag"])
    assert args_v1.batch_queries == 2
    se_c1, se_i1, lib1 = mod._resolve_union_rag_paths(args_v1, base)
    assert se_c1 == base / DEFAULT_SPECEMBED_CKPT
    assert se_i1 == base / DEFAULT_SPECEMBED_INDEX
    assert lib1 == base / DEFAULT_LIBRARY_OPEN

    args_v2 = ap.parse_args(
        ["--out", str(tmp_path / "o2"), "--data-root", str(base / "data"), "--use-union-rag", "--specembed-v2"]
    )
    se_c2, se_i2, lib2 = mod._resolve_union_rag_paths(args_v2, base)
    assert se_c2 == base / DEFAULT_SPECEMBED_V2_CKPT
    assert se_i2 == base / DEFAULT_SPECEMBED_V2_INDEX
    assert lib2 == base / DEFAULT_LIBRARY_OPEN

    custom_ckpt = tmp_path / "custom_se.pt"
    custom_idx = tmp_path / "custom_idx"
    args_ov = ap.parse_args(
        [
            "--out",
            str(tmp_path / "o3"),
            "--data-root",
            str(base / "data"),
            "--use-union-rag",
            "--specembed-v2",
            "--specembed-ckpt",
            str(custom_ckpt),
            "--specembed-index",
            str(custom_idx),
        ]
    )
    se_c3, se_i3, _ = mod._resolve_union_rag_paths(args_ov, base)
    assert se_c3 == custom_ckpt
    assert se_i3 == custom_idx

    c1_corp = tmp_path / "library_open_v2"
    args_c1 = ap.parse_args(
        [
            "--out",
            str(tmp_path / "o4"),
            "--data-root",
            str(base / "data"),
            "--c1-corpus-dir",
            str(c1_corp),
            "--c1-min-prob",
            "0.70",
            "--c1-min-prob-diag",
            "0.80",
        ]
    )
    assert args_c1.use_union_rag is False
    assert args_c1.c1_corpus_dir == c1_corp
    assert np.isclose(args_c1.c1_min_prob, 0.70)
    assert np.isclose(args_c1.c1_min_prob_diag, 0.80)

    # Verify W1 C1 row remapping drops stale table row indices and maps onto PackedStore row IDs
    raw_c1 = pl.DataFrame(
        {
            "bag_id": [10, 10],
            "row": [99999, 88888],
            "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
            "c1_logit": [4.0, -1.0],
            "c1_prob": [0.91, 0.20],
            "c1_max_n_matched": [6, 2],
            "c1_compat_pol_match_frac": [1.0, 0.5],
        }
    )
    w1_c = pl.DataFrame(
        {
            "bag_id": [10, 10, 10],
            "ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "row": [42, 43, 44],
        }
    )
    mapped = mod._map_w1_c1_to_packed_rows(raw_c1, w1_c).sort("row")
    assert mapped["row"].to_list() == [42, 43]
    assert mapped["key"].to_list() == ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"]


def test_v105_consensus_100pct_coverage_zero_nan_and_swapguard_invariance() -> None:
    """`v10.5` consensus enforces 100.0% finite coverage, strips legacy cols, and is permutation/affine invariant."""
    import pytest

    from casmi.v10_native.serve import (
        OrthogonalPhysicsConfig,
        allocate_v10_native_slots,
        compute_fwd40_bilat,
        fuse_orthogonal_physics_consensus,
        sanitize_v10_slots,
    )

    smiles_pool = ["CCO", "CCCO", "CCCCO", "CC(C)O", "CC(=O)O", "CCOC", "CCC(=O)O", "CCN"]
    rows = []
    rng = np.random.default_rng(7)
    for qid in (0, 1):
        for i, smi in enumerate(smiles_pool):
            is_hyp = i >= 5
            rows.append(
                {
                    "qid": qid,
                    "ik14": f"IK{qid}_{i:02d}",
                    "smiles": smi,
                    "member": not is_hyp,
                    "written": i == 7,
                    "hyp": is_hyp,
                    "q": float(rng.normal(-5.0, 1.0)),
                    "prior": -10.0,
                    "f0": -2.0 if i % 2 == 0 else -3.0,
                    "specuni_rag": float(rng.normal(0.0, 2.0)),
                    "specuni_p_absent": 0.15 if qid == 0 else 0.75,
                    "phys_e2e_tta": float(rng.normal(1.0, 3.0)),
                    "phys_tc_tta_norag": float(rng.normal(-2.0, 0.5)),
                    "phys_fwd40_tta_ll": float(rng.normal(-50.0, 8.0)),
                    "phys_fwd40_unm_sum": float(np.clip(rng.uniform(0.0, 1.05), 0.0, 1.05)),
                    # Legacy forbidden columns that MUST still be stripped on entry!
                    "s2": 999.0 if i == 0 else -999.0,
                    "e2e_score": -1234.0,
                    "tc_rag": 5678.0,
                    "fwd40_bilat": -4321.0,
                }
            )
    df = pl.DataFrame(rows)
    bilat = compute_fwd40_bilat(
        df["phys_fwd40_tta_ll"].to_numpy(),
        df["phys_fwd40_unm_sum"].to_numpy(),
        alpha_bilat=1.0,
    )
    assert np.isfinite(bilat).all()
    df = df.with_columns(pl.Series("phys_fwd40_bilat", bilat, dtype=pl.Float64))

    # sanitize_v10_slots strips legacy partial-coverage cols while preserving v10.5 100%-coverage phys_* cols
    san = sanitize_v10_slots(df)
    for legacy_c in ("s2", "e2e_score", "tc_rag", "fwd40_bilat"):
        assert legacy_c not in san.columns
    for clean_c in ("phys_e2e_tta", "phys_tc_tta_norag", "phys_fwd40_bilat"):
        assert clean_c in san.columns

    cfg = OrthogonalPhysicsConfig(enabled=True, w_e2e=0.30, w_tc=0.15, w_fwd40=0.30)
    cons_df, tel = fuse_orthogonal_physics_consensus(san, cfg)
    assert tel["coverage"] == 1.0 and tel["nan_count"] == 0
    assert np.isfinite(cons_df["phys_consensus"].to_numpy()).all()

    # Exact permutation + positive affine invariance (SwapGuard mathematical invariant)
    perm_idx = rng.permutation(san.height).tolist()
    san_aff = san[perm_idx].with_columns(
        (pl.col("phys_e2e_tta") * 3.7 + 42.0).alias("phys_e2e_tta"),
        (pl.col("phys_tc_tta_norag") * 0.25 - 17.5).alias("phys_tc_tta_norag"),
        (pl.col("phys_fwd40_bilat") * 2.1 + 99.0).alias("phys_fwd40_bilat"),
    )
    cons_perm, _ = fuse_orthogonal_physics_consensus(san_aff, cfg)
    inv_order = np.argsort(perm_idx)
    np.testing.assert_allclose(
        cons_df["phys_consensus"].to_numpy(),
        cons_perm["phys_consensus"].to_numpy()[inv_order],
        atol=1e-12,
        rtol=1e-12,
    )

    # Downstream allocate_v10_native_slots produces 0 NaNs & 0 dup metric_keys
    sc, top25, _, diag = allocate_v10_native_slots(cons_df, top_slots=25, workers=1)
    assert np.isfinite(sc).all()
    assert diag["used_phys_consensus"] is True
    assert diag["dup_metric_key_qids"] == 0
    assert top25.height == 2

    # Partial coverage / single NaN MUST raise RuntimeError (zero partial-coverage tail bias!)
    bad_e2e = san["phys_e2e_tta"].to_numpy().copy()
    bad_e2e[3] = np.nan
    with pytest.raises(RuntimeError, match="100.0% finite"):
        fuse_orthogonal_physics_consensus(san.with_columns(pl.Series("phys_e2e_tta", bad_e2e)), cfg)


def test_v105_ce_zero_equals_nan_across_all_three_engines() -> None:
    """`CE=0.0` sentinel produces bit-identical tensors to `CE=NaN` in Forward, IsoFormer (E2E), and TreeCross."""
    import torch

    from casmi.forward.kinetics import Acquisition
    from casmi.forward.model import ConditionEncoder, ForwardConfig
    from casmi.forward.tta import extract_stepped_components
    from casmi.isoformer.model import _ce_features, _scan_pair_features
    from casmi.isoformer.tta import transform_ce_slots
    from casmi.treecross.tta import _transform_ce_tensor

    ce_nan = torch.tensor(
        [
            [float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],
            [20.0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],
            [20.0, 40.0, 60.0, float("nan"), float("nan"), float("nan")],
        ],
        dtype=torch.float32,
    )
    ce_zero = ce_nan.clone()
    ce_zero[0, 0] = 0.0
    ce_zero[0, 1] = -1.0  # non-positive sentinel too

    # 1. Forward: ConditionEncoder, Acquisition.energies, extract_stepped_components
    torch.manual_seed(0)
    fcfg = ForwardConfig(d_model=32, n_adducts=8)
    cond = ConditionEncoder(fcfg).eval()
    adduct = torch.tensor([0, 1, 2], dtype=torch.long)
    lib_id = torch.tensor([0, 0, 0], dtype=torch.long)
    dom = torch.tensor([0, 1, 2], dtype=torch.long)
    mode = torch.tensor([1, 1, 0], dtype=torch.long)
    pmz = torch.tensor([250.0, 350.0, 450.0], dtype=torch.float32)
    with torch.no_grad():
        c_nan = cond(adduct, lib_id, dom, mode, ce_nan, pmz)
        c_zero = cond(adduct, lib_id, dom, mode, ce_zero, pmz)
    assert torch.equal(c_nan, c_zero), "Forward ConditionEncoder diverged on CE=0.0 vs CE=NaN"

    acq = Acquisition(adducts=("[M+H]+", "[M-H]-")).eval()
    cls = torch.tensor([0, 0, 0], dtype=torch.long)
    with torch.no_grad():
        u1_n, u2_n, lp_n = acq.energies(ce_nan, pmz.double(), dom, cls)
        u1_z, u2_z, lp_z = acq.energies(ce_zero, pmz.double(), dom, cls)
    assert torch.equal(u1_n, u1_z) and torch.equal(u2_n, u2_z) and torch.equal(lp_n, lp_z)

    sc_n, sv_n, mm_n = extract_stepped_components(ce_nan)
    sc_z, sv_z, mm_z = extract_stepped_components(ce_zero)
    assert mm_n == mm_z and torch.equal(sv_n, sv_z)
    assert torch.equal(sc_n[sv_n], sc_z[sv_z])

    # 2. IsoFormer (E2E): _ce_features, _scan_pair_features, transform_ce_slots
    f_nan = _ce_features(ce_nan, pmz)
    f_zero = _ce_features(ce_zero, pmz)
    assert torch.equal(f_nan, f_zero), "IsoFormer _ce_features diverged on CE=0.0 vs CE=NaN"

    sp_nan = _scan_pair_features(adduct[None, :], mode[None, :], ce_nan[None, :, :])
    sp_zero = _scan_pair_features(adduct[None, :], mode[None, :], ce_zero[None, :, :])
    assert torch.equal(sp_nan, sp_zero), "IsoFormer _scan_pair_features diverged on CE=0.0 vs CE=NaN"

    u_valid = torch.tensor([True, True, True])
    tf_nan = transform_ce_slots(ce_nan, u_valid, ce_mode="fill_nan", ce_value=30.0)
    tf_zero = transform_ce_slots(ce_zero, u_valid, ce_mode="fill_nan", ce_value=30.0)
    assert float(tf_zero[0, 0]) == 30.0
    assert torch.equal(torch.isnan(tf_nan), torch.isnan(tf_zero))
    assert torch.equal(tf_nan[~torch.isnan(tf_nan)], tf_zero[~torch.isnan(tf_zero)])

    # 3. TreeCross-TTA: _transform_ce_tensor
    tc_nan = _transform_ce_tensor(ce_nan, u_valid, ce_mode="fill_nan", ce_value=30.0)
    tc_zero = _transform_ce_tensor(ce_zero, u_valid, ce_mode="fill_nan", ce_value=30.0)
    assert float(tc_zero[0, 0]) == 30.0
    assert torch.equal(torch.isnan(tc_nan), torch.isnan(tc_zero))
    assert torch.equal(tc_nan[~torch.isnan(tc_nan)], tc_zero[~torch.isnan(tc_zero)])


def test_v105_align_hybrid_queries_to_capped_preserves_other_shards(tmp_path) -> None:
    """2-shard safe `max_scans=16` alignment keeps active shard capped and non-shard qids intact for `live_donors`."""
    from casmi.v10_native.serve import _align_hybrid_queries_to_capped

    hq = pl.DataFrame(
        {
            "qid": [10, 20, 30],
            "spectra": [list(range(24)), list(range(100, 105)), list(range(200, 225))],
        }
    )
    hq_path = tmp_path / "hq.parquet"
    hq.write_parquet(hq_path)

    # Shard 0 owns qids 10 (capped to 16) and 20 (untouched 5); qid 30 belongs to shard 1
    q_sub_shard0 = pl.DataFrame(
        {
            "qid": [10, 20],
            "spectra": [list(range(16)), list(range(100, 105))],
        }
    )
    out_p = _align_hybrid_queries_to_capped(hq_path, q_sub_shard0, tmp_path / "hq_aligned.parquet")
    aligned = pl.read_parquet(out_p).sort("qid")
    assert aligned["qid"].to_list() == [10, 20, 30]
    assert aligned["spectra"].to_list()[0] == list(range(16))
    assert aligned["spectra"].to_list()[1] == list(range(100, 105))
    assert aligned["spectra"].to_list()[2] == list(range(200, 225))


def test_v106_bounded_member_s2_fusion_invariants() -> None:
    """`v10.6` `w_s2 > 0` fuses `s2` strictly on DB members (`~hyp`), is invariant to hyp `s2`, and blocks `pc_sids`."""
    from casmi.v10_native.serve import (
        V10NativeDecisionParams,
        allocate_v10_native_slots,
        sanitize_v10_slots,
    )

    smiles_pool = [
        "CCO",
        "CCCO",
        "CCCCO",
        "CC(C)O",
        "CC(=O)O",
        "CCC(=O)O",
        "c1ccccc1",
        "Cc1ccccc1",
        "CCc1ccccc1",
        "CCN",
        "CCCN",
        "CCCCN",
    ]
    rows = []
    for qid in (0, 1):
        for i, smi in enumerate(smiles_pool):
            is_hyp = i >= 8
            rows.append(
                {
                    "qid": qid,
                    "ik14": f"IK{qid:02d}{i:010d}",
                    "smiles": smi,
                    "member": not is_hyp,
                    "written": i >= 10,
                    "generated": is_hyp,
                    "q": -10.0 + 0.4 * i,
                    "prior": -15.0,
                    "f0": -1.0,
                    "release": float(20 - i),
                    "specuni_rag": 0.5 * (i if not is_hyp else (i - 8)),
                    "specuni_p_absent": 0.15,
                    "phys_consensus": 0.3 * (i if not is_hyp else (i - 8)),
                    "s2": float((10 - i) + (1.7 if (i % 2 == 0) else -0.4)) if not is_hyp else float("nan"),
                    "s": 999.0,  # legacy post-writer s MUST still be stripped!
                    "e2e_score": -999.0,  # legacy e0 MUST still be stripped!
                }
            )
    df = pl.DataFrame(rows)

    # 1. Default keep_s2=False strips s2; keep_s2=True preserves ONLY s2 (still strips s, e2e_score)
    san_pure = sanitize_v10_slots(df, keep_s2=False)
    assert "s2" not in san_pure.columns and "s" not in san_pure.columns and "e2e_score" not in san_pure.columns
    san_s2 = sanitize_v10_slots(df, keep_s2=True)
    assert "s2" in san_s2.columns and "s" not in san_s2.columns and "e2e_score" not in san_s2.columns

    # 2. pc_sids is ALWAYS forbidden even with keep_s2=True / w_s2 > 0
    with pytest.raises(ValueError, match="forbidden"):
        allocate_v10_native_slots(
            df.with_columns(pl.lit(1.0).alias("pc_sids")),
            params=V10NativeDecisionParams(w_s2=1.0),
            workers=1,
        )

    # 3. w_s2=0.0 is strictly invariant to s2
    sc_zero_a, _, _, diag_zero = allocate_v10_native_slots(df, params=V10NativeDecisionParams(w_s2=0.0), workers=1)
    sc_zero_b, _, _, _ = allocate_v10_native_slots(
        df.with_columns((pl.col("s2") * -50.0).alias("s2")),
        params=V10NativeDecisionParams(w_s2=0.0),
        workers=1,
    )
    np.testing.assert_allclose(sc_zero_a, sc_zero_b, atol=0.0, rtol=0.0)
    assert diag_zero["w_s2"] == 0.0

    # 4. w_s2=1.0 is strictly invariant to hyp s2 values/NaNs and positive affine shifts of member s2
    p_v106 = V10NativeDecisionParams(w_s2=1.0)
    sc_a, top_a, _, diag_a = allocate_v10_native_slots(df, params=p_v106, workers=1)
    assert np.isfinite(sc_a).all()
    assert diag_a["w_s2"] == 1.0
    assert diag_a["member_s2_coverage"] == 1.0
    assert diag_a["dup_metric_key_qids"] == 0
    assert top_a.height == 2

    df_hyp_poison = df.with_columns(
        pl.when(~pl.col("member"))
        .then(pl.lit(1e6))
        .otherwise(pl.col("s2") * 3.5 + 123.4)
        .alias("s2")
    )
    sc_b, _, _, _ = allocate_v10_native_slots(df_hyp_poison, params=p_v106, workers=1)
    np.testing.assert_allclose(sc_a, sc_b, atol=1e-12, rtol=1e-12)

    # 5. Missing s2 column raises ValueError when w_s2 > 0
    with pytest.raises(ValueError, match="column 's2' is missing"):
        allocate_v10_native_slots(df.drop("s2"), params=p_v106, workers=1)


def test_v106_e2e_restores_highest_fp32_matmul_precision_after_specuni(tmp_path, monkeypatch) -> None:
    """Regression: `SpecUni` sets TF32 (`high`) matmul precision; `E2E-TTA` must restore `highest` before `score_packed`."""
    import json

    import torch

    import casmi.isoformer.fp_sidecar as fp_mod
    import casmi.isoformer.serve as iso_serve
    from casmi import receipt
    from casmi.v10_native.serve import (
        OrthogonalPhysicsCheckpoints,
        OrthogonalPhysicsConfig,
        score_v10_native_orthogonal_physics,
    )

    mat_dir = tmp_path / "mat"
    packed_dir = mat_dir / "packed"
    spectra_dir = mat_dir / "spectra"
    packed_dir.mkdir(parents=True)
    spectra_dir.mkdir(parents=True)
    (packed_dir / "packed.json").write_text(json.dumps({"molecules": 2}))
    (mat_dir / "edges.npz").write_bytes(b"stub")
    e2e_ckpt = tmp_path / "e2e.pt"
    bb_ckpt = tmp_path / "bb.pt"
    e2e_ckpt.write_bytes(b"e2e")
    bb_ckpt.write_bytes(b"bb")

    def fake_build_fp_sidecar(out_dir, *_args, **_kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        receipt.write(out_dir / "manifest.json", {"ok": True})

    seen_precisions: list[str] = []

    def fake_score_packed(_ckpt, _mat_dir, out_path, **_kwargs):
        seen_precisions.append(torch.get_float32_matmul_precision())
        pl.DataFrame({"qid": [0, 0], "ik14": ["R0", "R1"], "score": [1.5, -0.5], "p_absent": [0.1, 0.1]}).write_parquet(out_path)
        return {"reserved_bytes": 1024}

    class _NoOpCudaDevice:
        def __init__(self, _dev):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(fp_mod, "build_fp_sidecar", fake_build_fp_sidecar)
    monkeypatch.setattr(iso_serve, "score_packed", fake_score_packed)
    monkeypatch.setattr(torch.cuda, "device", _NoOpCudaDevice)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    slate = pl.DataFrame(
        {
            "qid": [0, 0],
            "row": [0, 1],
            "smiles": ["CCO", "CCCO"],
            "formula": ["C2H6O", "C3H8O"],
            "release": [1.0, 0.5],
        }
    )
    q_sub = pl.DataFrame({"qid": [0], "spectra": [[0]]})
    ortho_cfg = OrthogonalPhysicsConfig(enabled=True, w_e2e=0.20, w_tc=0.0, w_fwd40=0.0, e2e_max_candidates=64)
    ckpts = OrthogonalPhysicsCheckpoints(e2e_ckpt=e2e_ckpt, e2e_backbone_ckpt=bb_ckpt, e2e_backbone_sha="0" * 64)

    orig_prec = torch.get_float32_matmul_precision()
    try:
        # Simulate SpecUni having enabled TF32 ("high") earlier in the same process
        torch.set_float32_matmul_precision("high")
        assert torch.get_float32_matmul_precision() == "high"
        res, tel = score_v10_native_orthogonal_physics(
            ortho_cfg=ortho_cfg,
            ortho_ckpts=ckpts,
            mat_dir=mat_dir,
            packed_dir=packed_dir,
            spectra_dir=spectra_dir,
            mat_slate=slate,
            q_sub=q_sub,
            device=torch.device("cuda"),
            workers=1,
            force_fp16=False,
        )
        assert seen_precisions == ["highest"], f"Expected 'highest' inside score_packed, got {seen_precisions}"
        assert torch.get_float32_matmul_precision() == "high", "Must restore previous matmul precision in finally"
        assert tel["coverage"] == 1.0 and tel["nan_count"] == 0
        np.testing.assert_allclose(res["phys_e2e_tta"], [1.5, -0.5])
    finally:
        torch.set_float32_matmul_precision(orig_prec)


def test_select_v10_native_slate_tight_buffer_and_backfill(monkeypatch) -> None:
    """Tight per-query Pass-1 caps resolve far fewer SMILES and backfill exactly on dup/invalid bursts."""
    import casmi.v10_native.serve as serve_mod

    resolved_calls: list[int] = []

    def _fake_resolve(smiles, cache=None, *, workers=1):
        out = {} if cache is None else dict(cache)
        missing = [s for s in dict.fromkeys(smiles) if s and s not in out]
        resolved_calls.append(len(missing))
        for s in missing:
            if s.startswith("BAD_"):
                out[s] = ""
            elif s.startswith("DUPM_"):
                # Collides with member MK_0..MK_14
                out[s] = "MK_M_" + s.split("_", 1)[1]
            else:
                out[s] = "MK_" + s
        return out

    monkeypatch.setattr(serve_mod, "resolve_metric_keys", _fake_resolve)

    rows: list[dict] = []
    # Query 1: clean query (120 members, 60 edits, 60 written) -> Pass-1 only, zero deep-tail reads
    for i in range(120):
        rows.append({"qid": 1, "ik14": f"M1_{i:03d}", "smiles": f"M1_{i:03d}", "hyp": False, "member": True, "written": False, "release": 200.0 - i})
    for i in range(60):
        rows.append({"qid": 1, "ik14": f"E1_{i:03d}", "smiles": f"E1_{i:03d}", "hyp": True, "member": False, "written": False, "release": 100.0 - i})
    for i in range(60):
        rows.append({"qid": 1, "ik14": f"W1_{i:03d}", "smiles": f"W1_{i:03d}", "hyp": True, "member": False, "written": True, "release": 100.0 - i})

    # Query 2: heavy dup/invalid burst (first 15 edits collide with members, first 14 written are invalid)
    for i in range(100):
        rows.append({"qid": 2, "ik14": f"M_{i:03d}", "smiles": f"M_{i:03d}", "hyp": False, "member": True, "written": False, "release": 200.0 - i})
    for i in range(40):
        smi = f"DUPM_{i:03d}" if i < 15 else f"E2_{i:03d}"
        rows.append({"qid": 2, "ik14": f"E2_{i:03d}", "smiles": smi, "hyp": True, "member": False, "written": False, "release": 100.0 - i})
    for i in range(40):
        smi = f"BAD_{i:03d}" if i < 14 else f"W2_{i:03d}"
        rows.append({"qid": 2, "ik14": f"W2_{i:03d}", "smiles": smi, "hyp": True, "member": False, "written": True, "release": 100.0 - i})

    slots = pl.DataFrame(rows)
    selected, km = serve_mod.select_v10_native_slate(slots, k=96, k_member=80, k_edit=8, k_written=8, workers=1)

    # Exact k=96 unique metric_keys per query with exact 80/8/8 quotas on BOTH queries
    for q in (1, 2):
        sub = selected.filter(pl.col("qid") == q)
        assert sub.height == 96
        assert sub["metric_key"].n_unique() == 96
        assert int((~sub["hyp"]).sum()) == 80
        assert int((sub["hyp"] & ~sub["written"]).sum()) == 8
        assert int(sub["written"].sum()) == 8

    # Query 2 backfilled exact top-8 valid edits (E2_015..E2_022) and written (W2_014..W2_021)
    q2_edits = sorted(selected.filter((pl.col("qid") == 2) & pl.col("hyp") & ~pl.col("written"))["smiles"].to_list())
    q2_writes = sorted(selected.filter((pl.col("qid") == 2) & pl.col("written"))["smiles"].to_list())
    assert q2_edits == [f"E2_{i:03d}" for i in range(15, 23)]
    assert q2_writes == [f"W2_{i:03d}" for i in range(14, 22)]

    # Tight Pass-1 resolved 240 (120/q) + 44 backfill on q2 = 284 SMILES, far below naive 420
    assert resolved_calls[0] == 240
    assert sum(resolved_calls) < 300
    assert len(resolved_calls) >= 2  # Pass-1 + exact backfill pass on q2


def test_allocate_v10_native_slots_formula_head_shift_invariance_and_fallback() -> None:
    """`fh_logp` fusion is shift-invariant, penalizes rejected formulas on scored queries, and no-ops when absent."""
    from casmi.v10_native.serve import V10NativeDecisionParams, allocate_v10_native_slots

    # Query 1: scored by FormulaHead (F_GOOD top-1, F_BAD rejected -> null); Query 2: unscored (all null)
    base = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2],
            "ik14": ["A", "B", "C", "D", "E"],
            "smiles": ["CCO", "CCC", "CCN", "CCCC", "CCCO"],
            "metric_key": ["MK_A", "MK_B", "MK_C", "MK_D", "MK_E"],
            "hyp": [False, False, False, False, False],
            "member": [True, True, True, True, True],
            "written": [False, False, False, False, False],
            "formula": ["C2H6O", "C3H8", "C2H7N", "C4H10", "C3H8O"],
            "f0": [0.0, 0.0, 0.0, -1.0, -3.0],
            "fh_logp": [-1.0, -6.0, None, None, None],
            "specuni_rag": [1.0, 1.0, 1.0, 2.0, 1.0],
            "specuni_p_absent": [0.05, 0.05, 0.05, 0.05, 0.05],
        }
    )
    km = {s: mk for s, mk in zip(base["smiles"].to_list(), base["metric_key"].to_list(), strict=True)}
    p_no_fh = V10NativeDecisionParams(w_fh=0.0)
    p_with_fh = V10NativeDecisionParams(w_fh=0.50, fh_scale=5.0, fh_clip=4.0, fh_null_gap=-4.0)

    sc0, _, _, d0 = allocate_v10_native_slots(base, params=p_no_fh, key_map=km, workers=1)
    sc1, _, _, d1 = allocate_v10_native_slots(base, params=p_with_fh, key_map=km, workers=1)
    assert d0["fh_scored_rows"] == 0
    assert d1["fh_scored_rows"] == 2
    # On scored query 1: A (fh=-1 -> gap 0) > B (fh=-6 -> gap -1) > C (rejected null -> gap -4)
    assert sc1[0] > sc1[1] > sc1[2]
    # On unscored query 2: exact bit-identical fallback to w_fh=0.0
    np.testing.assert_allclose(sc1[3:], sc0[3:], rtol=0.0, atol=1e-12)
    # Exact invariance to arbitrary per-query additive shift on fh_logp
    shifted = base.with_columns((pl.col("fh_logp") + 42.5).alias("fh_logp"))
    sc_shift, _, _, _ = allocate_v10_native_slots(shifted, params=p_with_fh, key_map=km, workers=1)
    np.testing.assert_allclose(sc_shift, sc1, rtol=0.0, atol=1e-12)


