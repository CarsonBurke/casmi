"""Unit tests for `v11` clean meta-calibrator, head-decomposed & context-gated fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.v10_native import (
    V11_DEFAULT_B4_CONFIG,
    V11_DEFAULT_PL_META_5M_CONFIG,
    V11_DEFAULT_PL_META_6M_CONFIG,
    V11_FLAGSHIP_SPECUNI_5M_CKPTS,
    V11_FLAGSHIP_SPECUNI_6M_CKPTS,
    MonotoneGBDTMetaRanker,
    PlackettLuceMetaRanker,
    V11HeadDecompConfig,
    V11LinearConfig,
    allocate_v10_native_slots,
    extract_v11_meta_features,
    fuse_v11_head_decomp_consensus,
    fuse_v11_hybrid_consensus,
    fuse_v11_linear_consensus,
)
from casmi.v10_native.meta_v11 import MONOTONE_MAP, make_family_kfold

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_v11_slate(n_queries: int = 8, n_per_q: int = 16, *, norag_mode: bool = False) -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(20261203)
    rows: list[dict] = []
    y_list: list[float] = []
    for qid in range(1, n_queries + 1):
        for i in range(n_per_q):
            is_true = i == 0
            is_hyp = i >= (n_per_q - 4)
            sig = 2.5 if is_true else float(rng.normal(0.0, 0.8))
            nr = sig + float(rng.normal(0.0, 0.3))
            fwd = 0.7 * sig + float(rng.normal(0.0, 0.4))
            rag = nr if norag_mode else (nr + (1.2 if is_true else float(rng.normal(0.0, 0.4))) + 5.0 * qid)
            rows.append(
                {
                    "qid": qid,
                    "ik14": f"IK{qid:02d}{i:010d}",
                    "metric_key": f"MK{qid:02d}{i:010d}",
                    "smiles": f"C{'C' * (i % 12)}",
                    "hyp": is_hyp,
                    "member": not is_hyp,
                    "written": i >= (n_per_q - 2),
                    "formula": "C8H10O2" if i < (n_per_q // 2) else ("C9H12O" if i < n_per_q - 1 else "C10H14"),
                    "specuni_rag": rag,
                    "specuni_norag": nr,
                    "specuni_fwd": fwd,
                    "specuni_p_absent": 0.15,
                    "phys_tcv2_norag": (sig + float(rng.normal(0.0, 0.35))) + (10.0 if i >= n_per_q // 2 else -10.0),
                    "phys_tc_tta_norag": 0.8 * sig + float(rng.normal(0.0, 0.5)),
                    "phys_e2e_tta": 0.9 * sig + float(rng.normal(0.0, 0.4)),
                    "phys_fwd40_bilat": 0.7 * sig + float(rng.normal(0.0, 0.45)),
                    "f0": -1.0 if i < n_per_q // 2 else -6.0,
                    "fh_logp": -0.5 if i < n_per_q // 2 else -5.5,
                    "q": -4.0 + (2.0 if is_true else float(rng.normal(0.0, 1.0))),
                    "pmi": 1.0 + (1.5 if is_true else float(rng.normal(0.0, 1.0))),
                    "a": -3.0 + float(rng.normal(0.0, 0.5)) if is_hyp else None,
                    "c1_prob": 0.0 if norag_mode else (0.9 if is_true else 0.0),
                    "ana_s1": 0.0 if norag_mode else 0.75,
                    "ana_tan": 0.0 if norag_mode else (0.8 if is_true else 0.2),
                    "s2": (2.0 if is_true else float(rng.normal(0.0, 0.6))) if not is_hyp else 999.0,
                }
            )
            y_list.append(1.0 if is_true else 0.0)
    return pl.DataFrame(rows), np.asarray(y_list, dtype=np.float64)


def test_v11_zero_pc_sids_strict_guard() -> None:
    df, _ = _make_v11_slate(n_queries=2, n_per_q=10)
    bad = df.with_columns(pl.lit(42).alias("pc_sids"))
    with pytest.raises(ValueError, match="pc_sids"):
        fuse_v11_linear_consensus(bad, V11LinearConfig())
    with pytest.raises(ValueError, match="pc_sids"):
        fuse_v11_head_decomp_consensus(bad, V11HeadDecompConfig())
    with pytest.raises(ValueError, match="pc_sids"):
        extract_v11_meta_features(bad)


def test_v11_shift_invariance_and_2shard_parity() -> None:
    df, _ = _make_v11_slate(n_queries=4, n_per_q=16)
    # Add per-query constant offsets to every engine score + scale rag/norag linearly
    shifted = df.with_columns(
        (pl.col("specuni_rag") + 100.0 * pl.col("qid")).alias("specuni_rag"),
        (pl.col("specuni_norag") + 100.0 * pl.col("qid")).alias("specuni_norag"),
        (pl.col("specuni_fwd") - 50.0 * pl.col("qid")).alias("specuni_fwd"),
        (pl.col("phys_tcv2_norag") + 77.0 * pl.col("qid")).alias("phys_tcv2_norag"),
        (pl.col("phys_e2e_tta") - 33.0 * pl.col("qid")).alias("phys_e2e_tta"),
        (pl.col("phys_fwd40_bilat") + 12.5 * pl.col("qid")).alias("phys_fwd40_bilat"),
        (pl.col("f0") + 9.0 * pl.col("qid")).alias("f0"),
        (pl.col("fh_logp") - 4.0 * pl.col("qid")).alias("fh_logp"),
        (pl.col("s2") + 25.0 * pl.col("qid")).alias("s2"),
    )

    X1, names = extract_v11_meta_features(df, include_decision=True, use_s2=True)
    X2, _ = extract_v11_meta_features(shifted, include_decision=True, use_s2=True)
    np.testing.assert_allclose(X1, X2, rtol=1e-10, atol=1e-10)

    # Exact 2-shard parity: splitting by qid and concatenating matches full pass 0.0 ULP
    s0 = df.filter(pl.col("qid") <= 2)
    s1 = df.filter(pl.col("qid") > 2)
    X_s0, _ = extract_v11_meta_features(s0, include_decision=True, use_s2=True)
    X_s1, _ = extract_v11_meta_features(s1, include_decision=True, use_s2=True)
    np.testing.assert_allclose(X1, np.vstack([X_s0, X_s1]), rtol=0.0, atol=0.0)

    # Check Arm A & Arm B 2-shard parity too
    lin_full, _ = fuse_v11_linear_consensus(df, V11LinearConfig())
    lin_s0, _ = fuse_v11_linear_consensus(s0, V11LinearConfig())
    lin_s1, _ = fuse_v11_linear_consensus(s1, V11LinearConfig())
    np.testing.assert_allclose(
        lin_full["phys_consensus"].to_numpy(),
        np.concatenate([lin_s0["phys_consensus"].to_numpy(), lin_s1["phys_consensus"].to_numpy()]),
        rtol=0.0,
        atol=0.0,
    )


def test_v11_norag_swapguard_zero_rag_and_member_only_s2() -> None:
    df, _ = _make_v11_slate(n_queries=3, n_per_q=16, norag_mode=True)
    X, names = extract_v11_meta_features(df, include_decision=True, use_s2=True)
    idx = {k: i for i, k in enumerate(names)}
    # In pure-physics SwapGuard NoRAG mode, ALL RAG/C1/analog features MUST be identically 0.0
    for col in ("z_su_rag_delta_c", "su_rag_gated_c1", "su_rag_gated_ana", "c1_prob", "ana_tan_gated"):
        np.testing.assert_allclose(X[:, idx[col]], 0.0, atol=0.0)
    # s2 features MUST be identically 0.0 on ALL hyp=True rows even when raw s2=999.0 on hyp!
    hyp_mask = df["hyp"].to_numpy().astype(bool)
    for col in ("z_s2_m", "zf_s2_m", "gap_best_s2_m", "z_s2_x_phys_agree"):
        np.testing.assert_allclose(X[hyp_mask, idx[col]], 0.0, atol=0.0)
    # Formula-local TreeCross-v2 MUST be 0.0 on singleton formula ("C10H14")
    sing = (df["formula"] == "C10H14").to_numpy()
    np.testing.assert_allclose(X[sing, idx["zf_tcv2"]], 0.0, atol=0.0)


def test_v11_plackett_luce_and_monotone_gbdt_fit_and_roundtrip(tmp_path) -> None:
    df, y = _make_v11_slate(n_queries=24, n_per_q=16)
    X, names = extract_v11_meta_features(df, include_decision=True, use_s2=False)
    qids = df["qid"].to_numpy()

    for hdim in (0, 8):
        pl_ranker = PlackettLuceMetaRanker(names, hidden_dim=hdim, l2_reg=0.05, steps=150)
        pl_ranker.fit(X, qids, y)
        preds = pl_ranker.predict(X)
        assert np.isfinite(preds).all()
        # Non-negativity invariant on positive-monotone features
        for i, fn in enumerate(names):
            if MONOTONE_MAP.get(fn, 0) > 0:
                assert pl_ranker.w_[i] >= 0.0
        # Should rank truth #1 on majority of synthetic queries
        top1_hits = sum(
            1 for q in range(1, 25) if int(np.argmax(preds[qids == q])) == 0
        )
        assert top1_hits >= 20
        # JSON roundtrip exact parity
        p = tmp_path / f"pl_h{hdim}.json"
        pl_ranker.save(p)
        loaded = PlackettLuceMetaRanker.load(p)
        np.testing.assert_allclose(preds, loaded.predict(X), rtol=1e-12, atol=1e-12)

    gbdt = MonotoneGBDTMetaRanker(names, num_leaves=4, min_child_samples=10, n_estimators=40, n_jobs=1)
    gbdt.fit(X, qids, y)
    gpreds = gbdt.predict(X)
    assert np.isfinite(gpreds).all()
    assert sum(1 for q in range(1, 25) if int(np.argmax(gpreds[qids == q])) == 0) >= 20


def test_family_kfold_strict_family_disjointness() -> None:
    qids = np.arange(1, 21)
    fams = np.array([f"F{i // 2}" for i in range(20)])
    folds = make_family_kfold(qids, fams, n_splits=5)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    # No family appears in two different folds
    for f in set(fams.tolist()):
        assert len(set(folds[fams == f].tolist())) == 1


def test_allocate_v10_reuses_metric_key_without_rdkit_mismatch() -> None:
    df, _ = _make_v11_slate(n_queries=2, n_per_q=28)
    # Give unique simple valid SMILES so key_map fast-path matches RDKit path
    sm_pool = [f"{'C' * (i + 1)}" for i in range(28)]
    df = df.with_columns(
        pl.Series("smiles", sm_pool * 2),
        pl.Series("metric_key", [f"MK_{i:02d}" for i in range(28)] * 2),
    )
    sc, top25, km, diag = allocate_v10_native_slots(df, top_slots=25, key_map=None, workers=1)
    assert np.isfinite(sc).all()
    assert diag["dup_metric_key_qids"] == 0
    assert km["C"] == "MK_00"
    assert len(top25["smiles"][0]) == 25


def test_v11_hybrid_consensus_shipped_configs_invariants_and_2shard_parity() -> None:
    assert len(V11_FLAGSHIP_SPECUNI_5M_CKPTS) == 5
    assert len(V11_FLAGSHIP_SPECUNI_6M_CKPTS) == 6
    df, _ = _make_v11_slate(n_queries=4, n_per_q=16)

    # Pure B4 mode (`pl_ranker=None`) must match `fuse_v11_head_decomp_consensus` exactly
    b4_direct, _ = fuse_v11_head_decomp_consensus(df, V11_DEFAULT_B4_CONFIG)
    b4_via_hyb, tel_b4 = fuse_v11_hybrid_consensus(df, pl_ranker=None)
    assert tel_b4["mode"] == "v11_b4_only"
    np.testing.assert_allclose(b4_direct["phys_consensus"].to_numpy(), b4_via_hyb["phys_consensus"].to_numpy(), rtol=0.0, atol=0.0)

    # Shipped pure-JSON W1-disjoint Plackett-Luce calibrators (5m and 6m)
    s0 = df.filter(pl.col("qid") <= 2)
    s1 = df.filter(pl.col("qid") > 2)
    shifted = df.with_columns(
        (pl.col("specuni_rag") + 42.0 * pl.col("qid")).alias("specuni_rag"),
        (pl.col("specuni_norag") + 42.0 * pl.col("qid")).alias("specuni_norag"),
        (pl.col("specuni_fwd") - 15.0 * pl.col("qid")).alias("specuni_fwd"),
        (pl.col("phys_tcv2_norag") + 88.0 * pl.col("qid")).alias("phys_tcv2_norag"),
        (pl.col("phys_e2e_tta") - 11.0 * pl.col("qid")).alias("phys_e2e_tta"),
        (pl.col("phys_fwd40_bilat") + 7.5 * pl.col("qid")).alias("phys_fwd40_bilat"),
    )
    for rel_cfg in (V11_DEFAULT_PL_META_5M_CONFIG, V11_DEFAULT_PL_META_6M_CONFIG):
        cfg_path = _REPO_ROOT / rel_cfg
        assert cfg_path.exists(), f"Missing shipped v11 PL config: {cfg_path}"
        ranker = PlackettLuceMetaRanker.load(cfg_path)
        assert ranker.hidden_dim == 0
        assert "c1_prob" not in ranker.feature_names
        assert "ana_tan_gated" not in ranker.feature_names
        assert "pc_sids" not in ranker.feature_names
        # All positive-monotone weights strictly >= 0.0
        for i, fn in enumerate(ranker.feature_names):
            if MONOTONE_MAP.get(fn, 0) > 0:
                assert ranker.w_[i] >= 0.0

        # Path vs loaded object parity (0.0 ULP)
        h_path, tel = fuse_v11_hybrid_consensus(df, pl_ranker=cfg_path, pl_weight=0.50)
        h_obj, _ = fuse_v11_hybrid_consensus(df, pl_ranker=ranker, pl_weight=0.50)
        assert tel["mode"] == "v11_hybrid_b4_pl"
        assert tel["pl_n_features"] == 28
        np.testing.assert_allclose(h_path["phys_consensus"].to_numpy(), h_obj["phys_consensus"].to_numpy(), rtol=0.0, atol=0.0)

        # 2-shard parity (0.0 ULP)
        h_s0, _ = fuse_v11_hybrid_consensus(s0, pl_ranker=ranker, pl_weight=0.50)
        h_s1, _ = fuse_v11_hybrid_consensus(s1, pl_ranker=ranker, pl_weight=0.50)
        np.testing.assert_allclose(
            h_path["phys_consensus"].to_numpy(),
            np.concatenate([h_s0["phys_consensus"].to_numpy(), h_s1["phys_consensus"].to_numpy()]),
            rtol=0.0,
            atol=0.0,
        )

        # Shift invariance
        h_sh, _ = fuse_v11_hybrid_consensus(shifted, pl_ranker=ranker, pl_weight=0.50)
        np.testing.assert_allclose(h_path["phys_consensus"].to_numpy(), h_sh["phys_consensus"].to_numpy(), rtol=1e-10, atol=1e-10)

        # Zero `pc_sids` guard
        with pytest.raises(ValueError, match="pc_sids"):
            fuse_v11_hybrid_consensus(df.with_columns(pl.lit(1).alias("pc_sids")), pl_ranker=ranker)


def test_v11_dropin_phys_e2e_v2_and_norag_swapguard_hybrid() -> None:
    df, _ = _make_v11_slate(n_queries=3, n_per_q=16, norag_mode=True)
    # Rename `phys_e2e_tta` -> `phys_e2e_v2` to verify drop-in upgrade compatibility
    df_v2 = df.rename({"phys_e2e_tta": "phys_e2e_v2"})
    X_orig, names = extract_v11_meta_features(df, include_decision=False, use_s2=False)
    X_v2, _ = extract_v11_meta_features(df_v2, include_decision=False, use_s2=False)
    np.testing.assert_allclose(X_orig, X_v2, rtol=0.0, atol=0.0)

    cfg_path = _REPO_ROOT / V11_DEFAULT_PL_META_6M_CONFIG
    h_orig, _ = fuse_v11_hybrid_consensus(df, pl_ranker=cfg_path, pl_weight=0.50)
    h_v2, _ = fuse_v11_hybrid_consensus(df_v2, pl_ranker=cfg_path, pl_weight=0.50)
    assert np.isfinite(h_v2["phys_consensus"].to_numpy()).all()
    np.testing.assert_allclose(h_orig["phys_consensus"].to_numpy(), h_v2["phys_consensus"].to_numpy(), rtol=0.0, atol=0.0)


def test_v11_formula_head_db_rescue_invariants_graceful_fallback_and_2shard_parity(tmp_path: Path) -> None:
    """Verify `build_rescued_slate_from_fh`: DB rescue, zero `pc_sids`, graceful missing-DB fallback, 0.0 ULP 2-shard parity."""
    from casmi.v10_native import FormulaHeadV11Config, V10NativeDecisionParams, build_rescued_slate_from_fh

    # Synthetic DB with a forbidden `pc_sids` column (must NEVER be read!) + rescued formula `C6H6O` + stereoisomer dup
    db_p = tmp_path / "structures.parquet"
    pl.DataFrame(
        {
            "ik14": ["IKRESC00000001", "IKRESC00000002", "IKRESC00000003", "IKRESC00000004"],
            "smiles": ["Oc1ccccc1", "Oc1ccccc1", "C1=CC=C(C=C1)O", "CC1=CC(=O)C=C1"],
            "formula": ["C6H6O", "C6H6O", "C6H6O", "C6H6O"],
            "in_coconut": [True, False, True, False],
            "in_lotus": [True, False, False, True],
            "pc_sids": [99999, 1, 2, 3],
        }
    ).write_parquet(db_p)

    # Base slate: 2 queries, qid=1 misses C6H6O (only has C5H10O), qid=2 already has C6H6O
    base_rows = [
        {"qid": 1, "ik14": "IKBASE00000001", "metric_key": "MKBASE1", "smiles": "CCCCC=O", "formula": "C5H10O",
         "member": True, "hyp": False, "written": False, "generated": False, "q": -5.0, "pmi": 0.5, "f0": -1.0, "s2": 1.0},
        {"qid": 1, "ik14": "IKBASE00000002", "metric_key": "MKBASE2", "smiles": "CCCC(=O)C", "formula": "C5H10O",
         "member": True, "hyp": False, "written": False, "generated": False, "q": -6.0, "pmi": 0.2, "f0": -1.0, "s2": 0.5},
        {"qid": 2, "ik14": "IKBASE00000003", "metric_key": "MKBASE3", "smiles": "Oc1ccccc1", "formula": "C6H6O",
         "member": True, "hyp": False, "written": False, "generated": False, "q": -2.0, "pmi": 2.0, "f0": -0.5, "s2": 2.0},
    ]
    pre_slate = pl.DataFrame(base_rows)
    fh_df = pl.DataFrame(
        {
            "qid": pl.Series([1, 1, 2], dtype=pl.Int64),
            "formula": ["C6H6O", "C5H10O", "C6H6O"],
            "fh_logp": [-0.4, -3.5, -0.2],
            "fh_prob": [0.92, 0.04, 0.95],
            "fh_rank": pl.Series([1, 2, 1], dtype=pl.Int32),
        }
    )

    # 1. Graceful fallback when DB structures absent: keeps base rows, attaches fh_logp cleanly
    cfg = FormulaHeadV11Config(enabled=True, enable_db_rescue=True, rescue_top_k=3, rescue_min_prob=0.05)
    fb_slate, _, fb_tel = build_rescued_slate_from_fh(
        pre_slate=pre_slate,
        slots_df=pre_slate,
        fh_df=fh_df,
        db_structures_path=tmp_path / "missing_db.parquet",
        workers=1,
        cfg=cfg,
    )
    assert fb_tel["db_rescue_skipped"] == "db_structures_absent"
    assert fb_slate.height == pre_slate.height
    assert "fh_logp" in fb_slate.columns and fb_slate["fh_logp"].null_count() == 0

    # 2. Live DB rescue on full panel: adds unique-metric_key C6H6O rows ONLY to qid=1 (0 rows added to qid=2!)
    aug_full, km_full, tel_full = build_rescued_slate_from_fh(
        pre_slate=pre_slate,
        slots_df=pre_slate,
        fh_df=fh_df,
        db_structures_path=db_p,
        workers=1,
        cfg=cfg,
    )
    assert "pc_sids" not in aug_full.columns
    assert tel_full["rescued_queries"] == 1
    assert tel_full["rescued_rows_added"] == 2  # phenol (3 dup SMILES -> 1 unique metric_key) + methylcyclopentadienone
    assert aug_full.filter(pl.col("qid") == 2).height == 1
    resc_rows = aug_full.filter((pl.col("qid") == 1) & (pl.col("formula") == "C6H6O"))
    assert resc_rows.height == 2
    assert resc_rows["member"].all() and not resc_rows["hyp"].any()
    assert resc_rows["q"].null_count() == 2 and resc_rows["f0"].null_count() == 2 and resc_rows["s2"].null_count() == 2
    assert resc_rows["fh_logp"].null_count() == 0

    # 3. Verify rescued strong-physics truth clears conservative z_q_null=-1.5 and takes Rank-1 on a realistic-width slate
    decoy_rows = [
        {
            "qid": 1,
            "ik14": f"IKDEC000000{k:03d}",
            "metric_key": f"MKDEC{k:03d}",
            "smiles": f"{'C' * (k + 6)}O",
            "formula": "C5H10O",
            "member": True,
            "hyp": False,
            "written": False,
            "generated": False,
            "q": -5.5 + 0.3 * (k % 4),
            "pmi": 0.1 + 0.12 * (k % 5),
            "f0": -1.0,
            "s2": 0.5 + 0.18 * (k % 5),
            "fh_logp": -3.5,
            "fh_prob": 0.04,
            "fh_rank": 2,
        }
        for k in range(16)
    ]
    q1_wide = pl.concat([aug_full.filter(pl.col("qid") == 1), pl.DataFrame(decoy_rows).cast(aug_full.schema)], how="vertical")
    km_wide = {**km_full, **{r["smiles"]: r["metric_key"] for r in decoy_rows}}
    q1_scored = q1_wide.with_columns(
        pl.when(pl.col("smiles") == "Oc1ccccc1").then(5.0).otherwise(0.0).alias("specuni_rag"),
        pl.lit(0.1).alias("specuni_p_absent"),
    )
    _, top25, _, diag = allocate_v10_native_slots(
        q1_scored,
        params=V10NativeDecisionParams(w_f0=0.45, w_fh=0.35, w_fh_hm=0.20, w_s2=1.0),
        key_map=km_wide,
        workers=1,
    )
    assert diag["dup_metric_key_qids"] == 0
    assert top25["smiles"][0][0] == "Oc1ccccc1"

    # 4. Exact 0.0 ULP 2-shard parity
    aug_s0, _, _ = build_rescued_slate_from_fh(
        pre_slate=pre_slate.filter(pl.col("qid") == 1),
        slots_df=pre_slate.filter(pl.col("qid") == 1),
        fh_df=fh_df.filter(pl.col("qid") == 1),
        db_structures_path=db_p,
        workers=1,
        cfg=cfg,
    )
    aug_s1, _, _ = build_rescued_slate_from_fh(
        pre_slate=pre_slate.filter(pl.col("qid") == 2),
        slots_df=pre_slate.filter(pl.col("qid") == 2),
        fh_df=fh_df.filter(pl.col("qid") == 2),
        db_structures_path=db_p,
        workers=1,
        cfg=cfg,
    )
    merged_2sh = pl.concat([aug_s0, aug_s1], how="vertical_relaxed").sort(["qid", "ik14", "metric_key"])
    assert aug_full.sort(["qid", "ik14", "metric_key"]).equals(merged_2sh)


def test_v11_fh_rescue_inverse_filters_zero_scan_queries_and_uses_joint_max(tmp_path: Path, monkeypatch) -> None:
    """Regression: `build_rescued_slate_from_fh` must filter 0-scan / unrescued queries before `score_candidates` and pick `joint_max`."""
    import casmi.inverse.score as inv_score_mod
    from casmi.v10_native import FormulaHeadV11Config, build_rescued_slate_from_fh

    db_p = tmp_path / "structures.parquet"
    pl.DataFrame(
        {
            "ik14": ["IKR01", "IKR02"],
            "smiles": ["Oc1ccccc1", "CC1=CC(=O)C=C1"],
            "formula": ["C6H6O", "C6H6O"],
            "in_coconut": [False, True],
            "in_lotus": [False, True],
        }
    ).write_parquet(db_p)

    pre_slate = pl.DataFrame(
        [
            {"qid": 1, "ik14": "IKB01", "metric_key": "MKB01", "smiles": "CCCCC=O", "formula": "C5H10O",
             "member": True, "hyp": False, "written": False, "generated": False},
            {"qid": 99, "ik14": "IKB99", "metric_key": "MKB99", "smiles": "CCCCC=O", "formula": "C5H10O",
             "member": True, "hyp": False, "written": False, "generated": False},
        ]
    )
    fh_df = pl.DataFrame(
        {
            "qid": pl.Series([1, 99], dtype=pl.Int64),
            "formula": ["C6H6O", "C6H6O"],
            "fh_logp": [-0.3, -0.3],
            "fh_prob": [0.95, 0.95],
            "fh_rank": pl.Series([1, 1], dtype=pl.Int32),
        }
    )
    # Include a 0-scan unreadable query (qid=99) AND an unknown-adduct scan (sid=1) alongside valid qid=1 (sid=0)
    queries_df = pl.DataFrame(
        {
            "qid": pl.Series([1, 99, 200], dtype=pl.Int64),
            "spectra": [[0, 1], [], [0]],
        }
    )

    class _FakeStore:
        adduct_id = np.array([0, -1], dtype=np.int32)

    fake_inv = tmp_path / "inverse.pt"
    fake_inv.write_bytes(b"fake")
    seen_qids: list[int] = []
    seen_scans: list[list[int]] = []

    monkeypatch.setattr(inv_score_mod, "load_inverse", lambda *a, **kw: (object(), {}))

    def _fake_score_candidates(_m, _cfg, cands, q_df, _store, _dev, **_kw):
        seen_qids.extend(q_df["qid"].to_list())
        seen_scans.extend(q_df["spectra"].to_list())
        # Give IKR01 highest `joint_max` (0.99) while IKR02 has higher `inv_max` (0.95) -> must rank by `joint_max`!
        return cands.select("qid", "ik14").with_columns(
            pl.when(pl.col("ik14") == "IKR01").then(0.10).otherwise(0.95).alias("inv_max"),
            pl.when(pl.col("ik14") == "IKR01").then(0.99).otherwise(0.10).alias("joint_max"),
        )

    monkeypatch.setattr(inv_score_mod, "score_candidates", _fake_score_candidates)

    aug, _, tel = build_rescued_slate_from_fh(
        pre_slate=pre_slate,
        slots_df=pre_slate,
        fh_df=fh_df,
        db_structures_path=db_p,
        queries_df=queries_df,
        query_store=_FakeStore(),
        inverse_ckpt=fake_inv,
        workers=1,
        cfg=FormulaHeadV11Config(enabled=True, enable_db_rescue=True, max_rescue_per_query=1, max_total_k_after_rescue=10),
    )
    assert seen_qids == [1], f"Must only pass rescued readable qids, got {seen_qids}"
    assert seen_scans == [[0]], f"Must strip unknown-adduct scan -1 and empty [], got {seen_scans}"
    assert tel["inverse_scored"] is True
    assert tel["inverse_score_col"] == "joint_max"
    # With max_rescue_per_query=1, qid=1 must pick IKR01 (highest joint_max), NOT IKR02 (highest inv_max)
    q1_resc = aug.filter((pl.col("qid") == 1) & (pl.col("formula") == "C6H6O"))
    assert q1_resc["ik14"].to_list() == ["IKR01"]


