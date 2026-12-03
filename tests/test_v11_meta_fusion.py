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

_REPO_ROOT = Path(__file__).resolve().parents[1]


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
