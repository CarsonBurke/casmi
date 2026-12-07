"""Unit tests for Issuer v3.0 (Unified Exact-Key Finalist Posterior across ALL Routes)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi.specworld.clean_slim_issuer import (
    CleanSlimIssuerConfig,
    extract_clean_slim_features,
)
from casmi.specworld.exact_key_issuer import (
    BASE4_FIT_SENSORS,
    FIN_FEATURE_NAMES,
    MLP_FEATURE_NAMES,
    OUT_FEATURE_NAMES,
    ExactKeyIssuerConfig,
    UnifiedExactKeyIssuer,
    build_query_finalist_slates,
    fit_unified_exact_key_model,
    train_exact_key_fold,
)


def _make_synthetic_slate(n_queries: int = 25, seed: int = 20261206) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    owners: list[dict] = []
    for q in range(n_queries):
        cls = "C3" if q % 5 == 0 else ("C1" if q % 7 == 0 else "C2")
        pool = "np" if q % 3 == 0 else "lib"
        truth_mk = f"Q{q}_ND0" if cls == "C3" else f"Q{q}_DB0"
        owners.append({"qid": q, "truth_key": truth_mk, "cls": cls, "pool": pool, "family": f"fam_{q}"})

        # 6 DB candidates + 3 SA_edit + 2 SA_wri
        for j in range(6):
            mk = f"Q{q}_DB{j}"
            is_t = mk == truth_mk
            boost = 2.0 if is_t else 0.0
            rows.append(
                {
                    "qid": q,
                    "metric_key": mk,
                    "ik14": mk,
                    "smiles": f"C{q}O{j}",
                    "formula": "C10H12O2" if j < 4 else "C9H10O3",
                    "is_db": True,
                    "is_stagea": True,
                    "is_edit_stagea": False,
                    "is_wri_stagea": False,
                    "is_pass2_c3": False,
                    "is_gc_v3": False,
                    "is_true": is_t,
                    "fwd6_lce_bilat": float(boost + rng.normal(0.0, 0.5)),
                    "fwd6_explained": float(np.clip(0.75 + 0.15 * is_t + rng.normal(0.0, 0.05), 0.05, 0.99)),
                    "e2e_score": float(boost + rng.normal(0.0, 0.5)),
                    "e2e_v2_score": float(boost + rng.normal(0.0, 0.5)),
                    "s1u_v5": float(boost + rng.normal(0.0, 0.5)),
                    "fh_logp": float(-0.2 * j),
                    "fh_prob": float(max(0.05, 0.8 - 0.1 * j)),
                    "fh_rank": float(j + 1),
                    "abs_ppm": 1.2,
                    "prior": float(0.8 - 0.1 * j),
                    "ana_lib_max": float(0.6 if is_t else 0.2),
                    "c1_prob": 0.92 if (cls == "C1" and is_t) else 0.05,
                    "c1_max_n_matched": 3.0 if (cls == "C1" and is_t) else 0.0,
                    "c1_verified": bool(cls == "C1" and is_t),
                }
            )
        for j in range(5):
            mk = f"Q{q}_ND{j}"
            is_t = mk == truth_mk
            is_wri = j >= 3
            boost = 2.5 if is_t else -0.5
            rows.append(
                {
                    "qid": q,
                    "metric_key": mk,
                    "ik14": mk,
                    "smiles": f"N{q}C{j}",
                    "formula": "C10H12O2",
                    "is_db": False,
                    "is_stagea": True,
                    "is_edit_stagea": not is_wri,
                    "is_wri_stagea": is_wri,
                    "is_pass2_c3": False,
                    "is_gc_v3": False,
                    "is_true": is_t,
                    "fwd6_lce_bilat": float(boost + rng.normal(0.0, 0.5)),
                    "fwd6_explained": float(np.clip(0.70 + 0.20 * is_t + rng.normal(0.0, 0.05), 0.05, 0.99)),
                    "e2e_score": float(boost + rng.normal(0.0, 0.5)),
                    "e2e_v2_score": float(boost + rng.normal(0.0, 0.5)),
                    "s1u_v5": float(boost + rng.normal(0.0, 0.5)),
                    "fh_logp": float(-0.1 * j),
                    "fh_prob": 0.7,
                    "fh_rank": 1.0,
                    "abs_ppm": 1.0,
                    "prior": 0.0,
                    "ana_lib_max": float(0.7 if is_t else 0.1),
                    "c1_prob": 0.0,
                    "c1_max_n_matched": 0.0,
                    "c1_verified": False,
                }
            )
    df = pl.DataFrame(rows)
    own_df = pl.DataFrame(owners)
    folds = np.array([q % 5 for q in range(n_queries)], dtype=np.int32)
    return df, own_df, folds


def test_exact_key_feature_schema_clean() -> None:
    banned = ("s2", "pc_sids", "in_library", "truth", "label")
    for nm in FIN_FEATURE_NAMES + MLP_FEATURE_NAMES + OUT_FEATURE_NAMES:
        low = nm.lower()
        assert not any(b in low for b in banned), f"Banned token in feature {nm}"
    assert "p_absent_db" not in FIN_FEATURE_NAMES
    assert "p_absent_db" not in MLP_FEATURE_NAMES


def test_exact_key_probability_conservation_and_outside_finalists() -> None:
    df, own, _ = _make_synthetic_slate(n_queries=15)
    feats = extract_clean_slim_features(df, slim_engines=True)
    n = len(feats.qids)
    nq = len(feats.unique_qids)
    rng = np.random.default_rng(7)
    u_phys = rng.normal(0.0, 1.0, size=n)
    u_full = rng.normal(0.0, 1.0, size=n)
    u_nd = rng.normal(0.0, 1.0, size=n)
    j_row = rng.normal(0.0, 0.5, size=n)
    fg_eff = np.ones(nq, dtype=np.float64)
    p_abs = np.full(nq, 0.3, dtype=np.float64)
    sa_log = np.zeros(nq, dtype=np.float64)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))

    slates = build_query_finalist_slates(feats, u_phys, u_full, u_nd, j_row, fg_eff, p_abs, sa_log, cfg)
    q2t = dict(zip(own["qid"].to_list(), own["truth_key"].to_list(), strict=True))
    # Force 3 queries to have truth outside finalists -> tests OUTSIDE_FINALISTS target!
    q2t[0] = "MISSING_OUTSIDE_0"
    q2t[1] = "MISSING_OUTSIDE_1"
    q2t[2] = "MISSING_OUTSIDE_2"

    mdl = fit_unified_exact_key_model(slates, q2t, [1.0] * len(slates), l2_fin=2.0, l2_out=2.0)
    for sl in slates:
        lp_fin, lp_out = mdl.predict_query(sl.x_fin, sl.x_out, is_db_fin=sl.is_db_fin)
        total_p = float(np.sum(np.exp(lp_fin)) + np.exp(lp_out))
        assert abs(total_p - 1.0) < 1e-11
        assert 0.0 < float(np.exp(lp_out)) < 1.0


def test_exact_key_invariances_swapguard_and_roundtrip(tmp_path: Path) -> None:
    df, own, folds = _make_synthetic_slate(n_queries=25)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))

    fm0, log0, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=42)
    assert log0["ek_n_tr_queries"] > 0
    issuer = UnifiedExactKeyIssuer(cfg, [fm0])

    # 1. Row-order invariance (0.0 ULP!)
    iss_orig, _, sc_orig, _ = issuer.issue_top25(df, k=25)
    df_rev = df.reverse()
    iss_rev, _, _, _ = issuer.issue_top25(df_rev, k=25)
    assert iss_orig["metric_key"].to_list() == iss_rev["metric_key"].to_list()
    np.testing.assert_array_equal(iss_orig["score"].to_numpy(), iss_rev["score"].to_numpy())

    # 2. Duplicate-row invariance (0.0 ULP!)
    df_dup = pl.concat([df, df.head(15)], how="vertical")
    iss_dup, _, _, _ = issuer.issue_top25(df_dup, k=25)
    assert iss_orig["metric_key"].to_list() == iss_dup["metric_key"].to_list()
    np.testing.assert_array_equal(iss_orig["score"].to_numpy(), iss_dup["score"].to_numpy())

    # 2b. Float32/Float64 dtype invariance
    f64_cols = [c for c, dt in df.schema.items() if dt == pl.Float64]
    df_f32 = df.with_columns([pl.col(c).cast(pl.Float32) for c in f64_cols])
    iss_f32, _, _, _ = issuer.issue_top25(df_f32, k=25)
    assert iss_orig["metric_key"].to_list() == iss_f32["metric_key"].to_list()
    np.testing.assert_allclose(iss_orig["score"].to_numpy(), iss_f32["score"].to_numpy(), atol=1e-5, rtol=1e-5)

    # 3. Algebraic 0.0 ULP SwapGuard pure-physics reduction when fg_eff == 0.0
    comp = issuer.predict_components(feats)
    comp_zero = dict(comp)
    comp_zero["fg_eff"] = np.zeros_like(comp["fg_eff"])
    _, _, sc_zero, _ = issuer.issue_top25_from_components(feats, comp_zero, k=25)
    _, _, sc_phys, _ = issuer.issue_top25_from_components(feats, comp, k=25, physics_only=True)
    np.testing.assert_array_equal(sc_zero[feats.is_db], comp["u_phys"][feats.is_db])
    np.testing.assert_array_equal(sc_phys[feats.is_db], comp["u_phys"][feats.is_db])

    # 4. Save/Load round-trip identity (0.0 ULP!) + base4 FitGateV2 isolation
    assert fm0.fit_gate_v31 is not None
    assert set(fm0.fit_gate_v31.sensor_names).issubset(BASE4_FIT_SENSORS)
    assert "su31_ll_fwd" not in fm0.fit_gate_v31.sensor_names
    assert fm0.exact_key_model.mlp_w1.shape == (len(MLP_FEATURE_NAMES), cfg.mlp_hidden)
    assert float(np.linalg.norm(fm0.exact_key_model.mlp_w2)) > 0.0

    mdl_dir = tmp_path / "v3_model"
    issuer.save(mdl_dir)
    loaded = UnifiedExactKeyIssuer.load(mdl_dir)
    assert loaded.folds[0].fit_gate_v31 is not None
    assert loaded.folds[0].fit_gate_v31.sensor_names == fm0.fit_gate_v31.sensor_names
    iss_load, _, sc_load, _ = loaded.issue_top25(df, k=25)
    assert iss_orig["metric_key"].to_list() == iss_load["metric_key"].to_list()
    np.testing.assert_array_equal(sc_orig, sc_load)


def test_zero_val_fold_leakage() -> None:
    df, own, folds = _make_synthetic_slate(n_queries=25)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))

    fm_a, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=123)

    # Corrupt ALL labels in val_fold == 0 -> trained model MUST be 0.0 ULP identical!
    own_mut = own.with_columns(
        pl.when(pl.Series(folds == 0))
        .then(pl.lit("CORRUPTED_VAL_TRUTH"))
        .otherwise(pl.col("truth_key"))
        .alias("truth_key")
    )
    fm_b, _, _ = train_exact_key_fold(feats, own_mut, folds, val_fold=0, cfg=cfg, workers=1, seed=123)
    np.testing.assert_array_equal(fm_a.exact_key_model.fin_w, fm_b.exact_key_model.fin_w)
    np.testing.assert_array_equal(fm_a.exact_key_model.out_w, fm_b.exact_key_model.out_w)
    assert fm_a.exact_key_model.out_bias == fm_b.exact_key_model.out_bias
    assert fm_a.exact_key_model.nondb_logit_shift == fm_b.exact_key_model.nondb_logit_shift


def test_empty_db_duplicate_pass2_zero_ulp_invariance() -> None:
    """P1 #2 regression: duplicating a Pass-2 candidate on an empty-DB slate must have 0.0 ULP score effect."""
    df, own, folds = _make_synthetic_slate(n_queries=25)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=42)
    issuer = UnifiedExactKeyIssuer(cfg, [fm0])

    # Build an empty-DB slate with ONLY Pass-2 candidates
    p2_rows = [
        {
            "qid": 999,
            "metric_key": f"P2_KEY_{j}",
            "ik14": f"P2_KEY_{j}",
            "smiles": f"C10H12O{j}",
            "formula": "C10H12O2",
            "is_db": False,
            "is_stagea": False,
            "is_edit_stagea": False,
            "is_wri_stagea": False,
            "is_pass2_c3": True,
            "is_gc_v3": False,
            "is_true": j == 0,
            "fwd6_lce_bilat": float(3.0 - 0.8 * j),
            "fwd6_explained": float(0.85 - 0.10 * j),
            "e2e_score": float(2.0 - 0.5 * j),
            "e2e_v2_score": float(1.5 - 0.5 * j),
            "s1u_v5": float(1.0 - 0.3 * j),
            "fh_logp": -0.1 * j,
            "fh_prob": 0.7,
            "fh_rank": 1.0,
            "abs_ppm": 1.0,
            "prior": 0.0,
            "ana_lib_max": float(0.6 - 0.1 * j),
            "c1_prob": 0.0,
            "c1_max_n_matched": 0.0,
            "c1_verified": False,
        }
        for j in range(4)
    ]
    df_empty = pl.DataFrame(p2_rows)
    df_empty_dup = pl.concat([df_empty, df_empty.head(1)], how="vertical")

    iss_orig, _, _, _ = issuer.issue_top25(df_empty, k=25)
    iss_dup, _, _, _ = issuer.issue_top25(df_empty_dup, k=25)
    assert iss_orig["metric_key"].to_list() == iss_dup["metric_key"].to_list()
    np.testing.assert_array_equal(iss_orig["score"].to_numpy(), iss_dup["score"].to_numpy())


def test_oof_cache_fail_closed_on_row_shuffle(tmp_path: Path) -> None:
    """P1 regression: OOF cache loader must fail closed on row-shuffled or missing-fingerprint caches."""
    import pytest

    from casmi.specworld.exact_key_issuer import (
        load_base_oof_cache,
        oof_cache_fingerprint,
        save_base_oof_cache,
    )

    qids = np.array([1, 1, 2, 2], dtype=np.int64)
    mks = ["K0", "K1", "K2", "K3"]
    rfolds = np.array([0, 0, 1, 1], dtype=np.int32)
    fp = oof_cache_fingerprint(qids, mks, rfolds, Path("/tmp/export"))

    dummy = {f"{p}{f}": np.zeros(4, dtype=np.float64) for f in range(5) for p in ("p", "f", "n")}
    cache_p = tmp_path / "oof_cache.npz"
    save_base_oof_cache(cache_p, dummy, fp)

    loaded = load_base_oof_cache(cache_p, fp)
    assert len(loaded) == 5

    # Row-shuffled same-length arrays MUST fail closed with ValueError!
    fp_shuf = oof_cache_fingerprint(qids[::-1], list(reversed(mks)), rfolds[::-1], Path("/tmp/export"))
    with pytest.raises(ValueError, match="Provenance mismatch"):
        load_base_oof_cache(cache_p, fp_shuf)

    # Missing fingerprint cache MUST fail closed with ValueError!
    legacy_p = tmp_path / "legacy_cache.npz"
    np.savez_compressed(legacy_p, **dummy)
    with pytest.raises(ValueError, match="Missing required provenance fingerprint"):
        load_base_oof_cache(legacy_p, fp)


def test_oof_cache_fail_closed_on_same_key_swap_and_parquet_replace(tmp_path: Path) -> None:
    """Round-3 P1 regression: swapping two rows sharing (qid, metric_key, fold) OR replacing the parquet at the same path must raise ValueError."""
    import pytest

    from casmi.specworld.exact_key_issuer import (
        load_base_oof_cache,
        oof_cache_fingerprint,
        save_base_oof_cache,
    )

    pq_path = tmp_path / "w1.parquet"
    pq_path.write_bytes(b"parquet-v1-bytes")

    qids = np.array([1, 1, 2], dtype=np.int64)
    mks = ["SAME_KEY", "SAME_KEY", "OTHER_KEY"]
    smis = ["CCO", "COC", "CCC"]
    rfolds = np.array([0, 0, 1], dtype=np.int32)
    x_phys = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)

    fp = oof_cache_fingerprint(
        qids, mks, rfolds, tmp_path, smiles=smis, feature_arrays=(x_phys,), extra_physics_parquets=(pq_path,)
    )
    dummy = {f"{p}{f}": np.zeros(3, dtype=np.float64) for f in range(5) for p in ("p", "f", "n")}
    cache_p = tmp_path / "oof_cache.npz"
    save_base_oof_cache(cache_p, dummy, fp)
    assert len(load_base_oof_cache(cache_p, fp)) == 5

    # Swap rows 0 & 1 which share identical (qid=1, metric_key="SAME_KEY", fold=0) but differ in SMILES & scores
    fp_swap = oof_cache_fingerprint(
        qids,
        mks,
        rfolds,
        tmp_path,
        smiles=["COC", "CCO", "CCC"],
        feature_arrays=(x_phys[[1, 0, 2]],),
        extra_physics_parquets=(pq_path,),
    )
    with pytest.raises(ValueError, match="Provenance mismatch"):
        load_base_oof_cache(cache_p, fp_swap)

    # Replace parquet bytes at the exact same path -> must invalidate cache!
    pq_path.write_bytes(b"parquet-v2-bytes-replaced")
    fp_rep = oof_cache_fingerprint(
        qids, mks, rfolds, tmp_path, smiles=smis, feature_arrays=(x_phys,), extra_physics_parquets=(pq_path,)
    )
    with pytest.raises(ValueError, match="Provenance mismatch"):
        load_base_oof_cache(cache_p, fp_rep)


def test_oof_cache_fail_closed_on_truth_label_or_config_mutation(tmp_path: Path) -> None:
    """Round-4 P1 regression: mutating ONLY W1 truth labels or config flags must raise ValueError."""
    import pytest

    from casmi.specworld.exact_key_issuer import (
        load_base_oof_cache,
        oof_cache_fingerprint,
        save_base_oof_cache,
    )

    qids = np.array([1, 1, 2], dtype=np.int64)
    mks = ["K0", "K1", "K2"]
    rfolds = np.array([0, 0, 1], dtype=np.int32)
    owners_a = [(1, "K0", "C2", "np"), (2, "K2", "C3", "lib")]
    owners_b = [(1, "K1", "C2", "np"), (2, "K2", "C3", "lib")]
    cfg_a = {"use_base4_fit_gate": True, "fg_ctrl_q_lo": 0.925}
    cfg_b = {"use_base4_fit_gate": False, "fg_ctrl_q_lo": 0.900}

    fp_a = oof_cache_fingerprint(qids, mks, rfolds, tmp_path, owner_labels=owners_a, config_payload=cfg_a, seed=42)
    dummy = {f"{p}{f}": np.zeros(3, dtype=np.float64) for f in range(5) for p in ("p", "f", "n")}
    cache_p = tmp_path / "oof_cache.npz"
    save_base_oof_cache(cache_p, dummy, fp_a)
    assert len(load_base_oof_cache(cache_p, fp_a)) == 5

    # Mutate ONLY W1 truth_key -> MUST fail closed!
    fp_mut_truth = oof_cache_fingerprint(qids, mks, rfolds, tmp_path, owner_labels=owners_b, config_payload=cfg_a, seed=42)
    with pytest.raises(ValueError, match="Provenance mismatch"):
        load_base_oof_cache(cache_p, fp_mut_truth)

    # Mutate ONLY config flags -> MUST fail closed!
    fp_mut_cfg = oof_cache_fingerprint(qids, mks, rfolds, tmp_path, owner_labels=owners_a, config_payload=cfg_b, seed=42)
    with pytest.raises(ValueError, match="Provenance mismatch"):
        load_base_oof_cache(cache_p, fp_mut_cfg)


def test_oof_cache_fail_closed_on_precomputed_base_mode(tmp_path: Path) -> None:
    """Round-5 P1 regression: fresh base fitting vs precomputed_base_model_dir (or modified base fold files) must raise ValueError."""
    import pytest

    from casmi.specworld.exact_key_issuer import (
        load_base_oof_cache,
        oof_cache_fingerprint,
        save_base_oof_cache,
    )

    qids = np.array([1, 2], dtype=np.int64)
    mks = ["K0", "K1"]
    rfolds = np.array([0, 1], dtype=np.int32)

    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    (base_dir / "fold0_u_phys.txt").write_text("tree_v1")

    fp_fresh = oof_cache_fingerprint(qids, mks, rfolds, tmp_path, precomputed_base_model_dir=None)
    fp_pre = oof_cache_fingerprint(qids, mks, rfolds, tmp_path, precomputed_base_model_dir=base_dir)
    assert fp_fresh != fp_pre

    dummy = {f"{p}{f}": np.zeros(2, dtype=np.float64) for f in range(5) for p in ("p", "f", "n")}
    cache_p = tmp_path / "oof_cache.npz"
    save_base_oof_cache(cache_p, dummy, fp_fresh)
    assert len(load_base_oof_cache(cache_p, fp_fresh)) == 5

    with pytest.raises(ValueError, match="Provenance mismatch"):
        load_base_oof_cache(cache_p, fp_pre)

    # Mutating a file inside precomputed_base_model_dir also invalidates its fingerprint
    (base_dir / "fold0_u_phys.txt").write_text("tree_v2")
    fp_pre_v2 = oof_cache_fingerprint(qids, mks, rfolds, tmp_path, precomputed_base_model_dir=base_dir)
    assert fp_pre_v2 != fp_pre


def test_oof_cache_saved_inside_precomputed_base_dir_reloads_cleanly(tmp_path: Path) -> None:
    """Round-6 P1 regression: saving the OOF cache inside precomputed_base_model_dir must not self-invalidate on reload."""
    from casmi.specworld.exact_key_issuer import (
        load_base_oof_cache,
        oof_cache_fingerprint,
        save_base_oof_cache,
    )

    qids = np.array([1, 2], dtype=np.int64)
    mks = ["K0", "K1"]
    rfolds = np.array([0, 1], dtype=np.int32)

    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    (base_dir / "fold0_u_phys.txt").write_text("tree_v1")
    cache_p = base_dir / "my_custom_oof.npz"

    fp_before = oof_cache_fingerprint(
        qids, mks, rfolds, tmp_path, precomputed_base_model_dir=base_dir, cache_path=cache_p
    )
    dummy = {f"{p}{f}": np.zeros(2, dtype=np.float64) for f in range(5) for p in ("p", "f", "n")}
    save_base_oof_cache(cache_p, dummy, fp_before)

    fp_after = oof_cache_fingerprint(
        qids, mks, rfolds, tmp_path, precomputed_base_model_dir=base_dir, cache_path=cache_p
    )
    assert fp_after == fp_before
    assert len(load_base_oof_cache(cache_p, fp_after)) == 5


def test_v32_rival_prior_decoupled_from_fg_eff_and_zero_anchored() -> None:
    """Issuer v3.2: rival-specific DB gaps are 0.0 ULP decoupled from fg_eff (>0) and strictly zero-anchored."""
    df, _, _ = _make_synthetic_slate(n_queries=10)
    feats = extract_clean_slim_features(df, slim_engines=True)
    n = len(feats.qids)
    nq = len(feats.unique_qids)
    rng = np.random.default_rng(19)
    u_phys = rng.normal(0.0, 1.0, size=n)
    u_full = rng.normal(0.0, 2.0, size=n)
    u_nd = rng.normal(0.0, 1.0, size=n)
    j_row = rng.normal(0.0, 0.5, size=n)
    p_abs = np.full(nq, 0.3, dtype=np.float64)
    sa_log = np.zeros(nq, dtype=np.float64)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))

    sl_hi = build_query_finalist_slates(feats, u_phys, u_full, u_nd, j_row, np.full(nq, 1.0), p_abs, sa_log, cfg)
    sl_mid = build_query_finalist_slates(feats, u_phys, u_full, u_nd, j_row, np.full(nq, 0.25), p_abs, sa_log, cfg)

    i_sig = FIN_FEATURE_NAMES.index("db_rival_sig_gap")
    i_exp = FIN_FEATURE_NAMES.index("db_rival_exp_gap")
    i_phys = FIN_FEATURE_NAMES.index("db_phys_gap")
    for s1, s2 in zip(sl_hi, sl_mid, strict=True):
        assert s1.keys == s2.keys
        if bool(s1.is_db_fin.any()):
            for col in (i_sig, i_exp, i_phys):
                v1 = s1.x_fin[s1.is_db_fin, col]
                v2 = s2.x_fin[s2.is_db_fin, col]
                # 0.0 ULP decoupled from fg_eff when fg_eff > 0!
                np.testing.assert_array_equal(v1, v2)
                # Strictly zero-anchored at #1 DB finalist!
                assert float(np.max(v1)) == 0.0
                assert float(np.min(v1)) <= 0.0


def test_v32_specuni_prefix_resolution() -> None:
    """Issuer v3.2: extra physics sensor resolution prefers plug_ + su33_ -> su32_ -> su31_."""
    from casmi.specworld.exact_key_issuer import _resolve_extra_sensor

    a31 = np.array([1.0, 2.0])
    a32 = np.array([3.0, 4.0])
    a33 = np.array([5.0, 6.0])
    asdelta = np.array([7.0, 8.0])
    np.testing.assert_array_equal(_resolve_extra_sensor({"su31_score": a31}, "su31_score"), a31)
    np.testing.assert_array_equal(_resolve_extra_sensor({"plug_su31_score": a31}, "su31_score"), a31)
    np.testing.assert_array_equal(_resolve_extra_sensor({"su31_score": a31, "su32_score": a32}, "su31_score"), a32)
    np.testing.assert_array_equal(
        _resolve_extra_sensor({"plug_su31_score": a31, "plug_su33_score": a33}, "su31_score"),
        a33,
    )
    np.testing.assert_array_equal(
        _resolve_extra_sensor({"plug_sdelta_score": asdelta}, "sdelta_score"),
        asdelta,
    )


def test_v32_plug_su33_and_sdelta_nonzero_in_finalist_features() -> None:
    """P1 #1 regression: plug_su33_score and plug_sdelta_score must be NON-ZERO in finalist matrices."""
    df, _, _ = _make_synthetic_slate(n_queries=8, seed=101)
    # Attach distinct su33_score and sdelta_score where non-DB leads DB so lead_db != 0
    df = df.with_columns(
        pl.when(pl.col("is_db")).then(pl.lit(1.0)).otherwise(pl.lit(3.5)).alias("su33_score"),
        pl.when(pl.col("is_db")).then(pl.lit(0.5)).otherwise(pl.lit(2.75)).alias("sdelta_score"),
    )
    feats = extract_clean_slim_features(df, slim_engines=True, extra_physics_cols=("su33_score", "sdelta_score"))
    assert "plug_su33_score" in feats.fit_sensor_raws
    assert "plug_sdelta_score" in feats.fit_sensor_raws

    n = len(feats.qids)
    nq = len(feats.unique_qids)
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=("su33_score", "sdelta_score"))
    )
    slates = build_query_finalist_slates(
        feats,
        np.zeros(n),
        np.zeros(n),
        np.zeros(n),
        np.zeros(n),
        np.ones(nq),
        np.full(nq, 0.3),
        np.zeros(nq),
        cfg,
    )
    i_su = FIN_FEATURE_NAMES.index("su31_score_lead_db")
    i_sd = FIN_FEATURE_NAMES.index("sdelta_score_lead_db")
    i_mlp_su = MLP_FEATURE_NAMES.index("su31_score_lead_db")
    i_mlp_sd = MLP_FEATURE_NAMES.index("sdelta_score_lead_db")
    i_out_su = OUT_FEATURE_NAMES.index("best_su31_score")

    assert any(float(np.max(np.abs(sl.x_fin[:, i_su]))) > 0.5 for sl in slates)
    assert any(float(np.max(np.abs(sl.x_fin[:, i_sd]))) > 0.5 for sl in slates)
    assert any(float(np.max(np.abs(sl.x_mlp[:, i_mlp_su]))) > 0.5 for sl in slates)
    assert any(float(np.max(np.abs(sl.x_mlp[:, i_mlp_sd]))) > 0.5 for sl in slates)
    assert all(float(sl.x_out[i_out_su]) > 3.0 for sl in slates)


def test_v32_db_relative_log_odds_invariant_to_fg_eff() -> None:
    """P1 #2 + Round-2 P1 #1 regression: 5-fold ensemble relative DB log-odds must be invariant across fg_eff in {0.25, 0.5, 1.0}."""
    from dataclasses import replace

    from casmi.specworld.exact_key_issuer import ExactKeyFoldModel

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=77)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True), mlp_hidden=16)
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=77)
    assert float(np.linalg.norm(fm0.exact_key_model.mlp_w2)) > 0.0

    # Construct a 5-fold ensemble with distinct per-fold weights, MLP parameters, and out_bias
    # (probability-space averaging would drift with fg_eff due to fold-varying denominators Z_f!).
    rng = np.random.default_rng(2026)
    fold_models = [fm0]
    for f in range(1, 5):
        ek_f = replace(
            fm0.exact_key_model,
            fin_w=fm0.exact_key_model.fin_w + rng.normal(0.0, 0.25, size=fm0.exact_key_model.fin_w.shape),
            mlp_w1=fm0.exact_key_model.mlp_w1 + rng.normal(0.0, 0.15, size=fm0.exact_key_model.mlp_w1.shape),
            mlp_w2=fm0.exact_key_model.mlp_w2 + rng.normal(0.0, 0.30, size=fm0.exact_key_model.mlp_w2.shape),
            out_w=fm0.exact_key_model.out_w + rng.normal(0.0, 0.40, size=fm0.exact_key_model.out_w.shape),
            out_bias=float(fm0.exact_key_model.out_bias + rng.normal(0.0, 1.5)),
            nondb_logit_shift=float(-0.2 * f),
        )
        fold_models.append(
            ExactKeyFoldModel(
                fold=f,
                base_fold=fm0.base_fold,
                exact_key_model=ek_f,
                fit_gate_v31=fm0.fit_gate_v31,
            )
        )

    issuer = UnifiedExactKeyIssuer(cfg, fold_models)
    comp = issuer.predict_components(feats)
    ref_diffs: list[np.ndarray] = []
    for fge_val in (1.0, 0.5, 0.25):
        c_mod = dict(comp)
        c_mod["fg_eff"] = np.full_like(comp["fg_eff"], fge_val)
        _, _, sc, _ = issuer.issue_top25_from_components(feats, c_mod, k=25)
        cur_diffs: list[np.ndarray] = []
        for b, e in zip(feats.q_beg, feats.q_end, strict=True):
            idx = feats.q_order[b:e]
            db_sc = sc[idx[feats.is_db[idx]]]
            if len(db_sc) >= 2:
                cur_diffs.append(db_sc - db_sc[0])
        if not ref_diffs:
            ref_diffs = cur_diffs
        else:
            for d_ref, d_cur in zip(ref_diffs, cur_diffs, strict=True):
                np.testing.assert_allclose(d_cur, d_ref, atol=1e-13, rtol=0.0)


def test_v32_load_fails_closed_on_schema_version_mismatch(tmp_path: Path) -> None:
    """Round-2 P1 #2 regression: loading a bundle with missing or mismatched schema_version must raise ValueError."""
    import json

    import pytest

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=93)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=93)
    issuer = UnifiedExactKeyIssuer(cfg, [fm0])
    mdl_dir = tmp_path / "mismatched_schema_model"
    issuer.save(mdl_dir)

    meta_p = mdl_dir / "exact_key_meta.json"
    meta = json.loads(meta_p.read_text())

    # 1. Pre-fix schema_version ("v3.2") MUST fail closed
    meta_old = dict(meta)
    meta_old["schema_version"] = "v3.2"
    meta_p.write_text(json.dumps(meta_old))
    with pytest.raises(ValueError, match="Incompatible schema_version"):
        UnifiedExactKeyIssuer.load(mdl_dir)

    # 2. Missing schema_version MUST fail closed
    meta_missing = dict(meta)
    meta_missing.pop("schema_version", None)
    meta_p.write_text(json.dumps(meta_missing))
    with pytest.raises(ValueError, match="Incompatible schema_version"):
        UnifiedExactKeyIssuer.load(mdl_dir)


def test_v32_db_tail_gap_invariant_to_fg_eff_24db_keys() -> None:
    """Round-3 P1 regression: omitted DB tail keys must anchor strictly to min(db_finalists), keeping ALL DB finalist-to-tail gaps invariant across fg_eff in {0.25, 0.5, 1.0}."""
    from dataclasses import replace

    from casmi.specworld.exact_key_issuer import ExactKeyFoldModel

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=77)
    feats_tr = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True), mlp_hidden=16)
    fm0, _, _ = train_exact_key_fold(feats_tr, own, folds, val_fold=0, cfg=cfg, workers=1, seed=77)

    rng = np.random.default_rng(2027)
    fold_models = [fm0]
    for f in range(1, 5):
        ek_f = replace(
            fm0.exact_key_model,
            fin_w=fm0.exact_key_model.fin_w + rng.normal(0.0, 0.25, size=fm0.exact_key_model.fin_w.shape),
            mlp_w2=fm0.exact_key_model.mlp_w2 + rng.normal(0.0, 0.30, size=fm0.exact_key_model.mlp_w2.shape),
            out_bias=float(fm0.exact_key_model.out_bias + rng.normal(0.0, 1.0)),
        )
        fold_models.append(
            ExactKeyFoldModel(fold=f, base_fold=fm0.base_fold, exact_key_model=ek_f, fit_gate_v31=fm0.fit_gate_v31)
        )
    issuer = UnifiedExactKeyIssuer(cfg, fold_models)

    # Build a 24-DB-key + 4-non-DB-key query so omitted DB tail keys (> k_db_phys/k_db_full) definitely exist
    rows = []
    for j in range(24):
        rows.append(
            {
                "qid": 777,
                "metric_key": f"TAIL_DB_{j:02d}",
                "ik14": f"TAIL_DB_{j:02d}",
                "smiles": f"C{j+5}H{2*j+10}O",
                "formula": "C10H12O2",
                "is_db": True,
                "is_stagea": True,
                "is_edit_stagea": False,
                "is_wri_stagea": False,
                "is_pass2_c3": False,
                "is_gc_v3": False,
                "is_true": j == 0,
                "fwd6_lce_bilat": float(3.0 - 0.25 * j),
                "fwd6_explained": float(max(0.10, 0.90 - 0.03 * j)),
                "e2e_score": float(2.5 - 0.20 * j),
                "e2e_v2_score": float(2.5 - 0.20 * j),
                "s1u_v5": float(2.0 - 0.18 * j),
                "fh_logp": -0.05 * j,
                "fh_prob": 0.7,
                "fh_rank": 1.0,
                "abs_ppm": 1.0,
                "prior": float(max(0.05, 0.9 - 0.03 * j)),
                "ana_lib_max": 0.4,
                "c1_prob": 0.05,
                "c1_max_n_matched": 0.0,
                "c1_verified": False,
            }
        )
    for j in range(4):
        rows.append(
            {
                "qid": 777,
                "metric_key": f"TAIL_ND_{j:02d}",
                "ik14": f"TAIL_ND_{j:02d}",
                "smiles": f"N{j+5}C10",
                "formula": "C10H12O2",
                "is_db": False,
                "is_stagea": True,
                "is_edit_stagea": j < 2,
                "is_wri_stagea": j >= 2,
                "is_pass2_c3": False,
                "is_gc_v3": False,
                "is_true": False,
                "fwd6_lce_bilat": float(-3.0 - 1.5 * j),
                "fwd6_explained": 0.15,
                "e2e_score": float(-3.0 - 1.0 * j),
                "e2e_v2_score": float(-3.0 - 1.0 * j),
                "s1u_v5": float(-3.0 - 1.0 * j),
                "fh_logp": -0.5,
                "fh_prob": 0.5,
                "fh_rank": 2.0,
                "abs_ppm": 1.0,
                "prior": 0.0,
                "ana_lib_max": 0.1,
                "c1_prob": 0.0,
                "c1_max_n_matched": 0.0,
                "c1_verified": False,
            }
        )
    df_24 = pl.DataFrame(rows)
    feats_24 = extract_clean_slim_features(df_24, slim_engines=True)
    comp_24 = issuer.predict_components(feats_24)

    ref_db_gaps = None
    for fge_val in (1.0, 0.5, 0.25):
        c_mod = dict(comp_24)
        c_mod["fg_eff"] = np.full_like(comp_24["fg_eff"], fge_val)
        _, qs_df, sc, _ = issuer.issue_top25_from_components(feats_24, c_mod, k=25)
        assert int(qs_df["n_finalists"][0]) < 24  # Confirms omitted DB tail keys exist!
        db_sc = sc[feats_24.is_db]
        assert len(db_sc) == 24
        gaps = db_sc - db_sc[0]
        if ref_db_gaps is None:
            ref_db_gaps = gaps
        else:
            np.testing.assert_allclose(gaps, ref_db_gaps, atol=1e-12, rtol=0.0)


def test_v32_c1_promoted_db_gap_invariant_to_fg_eff() -> None:
    """Round-4 P1 regression: C1-promoted DB key anchors strictly to max(db_scores), keeping promoted DB finalist-to-tail gaps invariant across fg_eff in {0.25, 0.5, 1.0} even when a non-DB candidate outscores DB before promotion."""
    from dataclasses import replace

    from casmi.specworld.exact_key_issuer import ExactKeyFoldModel

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=77)
    feats_tr = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True), mlp_hidden=16)
    fm0, _, _ = train_exact_key_fold(feats_tr, own, folds, val_fold=0, cfg=cfg, workers=1, seed=77)

    rng = np.random.default_rng(2028)
    c1_idx = FIN_FEATURE_NAMES.index("db_c1_joint_ev")
    base_w0 = fm0.exact_key_model.fin_w.copy()
    base_w0[c1_idx] = 2.0
    fm0_c1 = ExactKeyFoldModel(
        fold=0,
        base_fold=fm0.base_fold,
        exact_key_model=replace(fm0.exact_key_model, fin_w=base_w0),
        fit_gate_v31=fm0.fit_gate_v31,
    )
    fold_models = [fm0_c1]
    for f in range(1, 5):
        wf = base_w0 + rng.normal(0.0, 0.25, size=base_w0.shape)
        wf[c1_idx] = 2.0
        ek_f = replace(
            fm0.exact_key_model,
            fin_w=wf,
            mlp_w2=fm0.exact_key_model.mlp_w2 + rng.normal(0.0, 0.30, size=fm0.exact_key_model.mlp_w2.shape),
            out_bias=float(fm0.exact_key_model.out_bias + rng.normal(0.0, 1.0)),
        )
        fold_models.append(
            ExactKeyFoldModel(fold=f, base_fold=fm0.base_fold, exact_key_model=ek_f, fit_gate_v31=fm0.fit_gate_v31)
        )
    issuer = UnifiedExactKeyIssuer(cfg, fold_models)

    # 20 DB keys (key 0 is C1-promoted) + 2 very high-scoring non-DB keys that outscore DB pre-promotion
    rows = []
    for j in range(20):
        rows.append(
            {
                "qid": 888,
                "metric_key": f"C1_DB_{j:02d}",
                "ik14": f"C1_DB_{j:02d}",
                "smiles": f"C{j+5}H{2*j+10}O",
                "formula": "C10H12O2",
                "is_db": True,
                "is_stagea": True,
                "is_edit_stagea": False,
                "is_wri_stagea": False,
                "is_pass2_c3": False,
                "is_gc_v3": False,
                "is_true": j == 0,
                "fwd6_lce_bilat": float(1.0 - 0.20 * j),
                "fwd6_explained": float(max(0.10, 0.70 - 0.02 * j)),
                "e2e_score": float(1.0 - 0.20 * j),
                "e2e_v2_score": float(1.0 - 0.20 * j),
                "s1u_v5": float(1.0 - 0.15 * j),
                "fh_logp": -0.05 * j,
                "fh_prob": 0.7,
                "fh_rank": 1.0,
                "abs_ppm": 1.0,
                "prior": float(max(0.05, 0.8 - 0.03 * j)),
                "ana_lib_max": 0.4,
                "c1_prob": 0.96 if j == 0 else 0.02,
                "c1_max_n_matched": 4.0 if j == 0 else 0.0,
                "c1_verified": j == 0,
            }
        )
    for j in range(2):
        rows.append(
            {
                "qid": 888,
                "metric_key": f"HIGH_ND_{j:02d}",
                "ik14": f"HIGH_ND_{j:02d}",
                "smiles": f"N{j+5}C10O",
                "formula": "C10H12O2",
                "is_db": False,
                "is_stagea": True,
                "is_edit_stagea": j == 0,
                "is_wri_stagea": j == 1,
                "is_pass2_c3": False,
                "is_gc_v3": False,
                "is_true": False,
                "fwd6_lce_bilat": 6.0,
                "fwd6_explained": 0.98,
                "e2e_score": 6.0,
                "e2e_v2_score": 6.0,
                "s1u_v5": 6.0,
                "fh_logp": 0.0,
                "fh_prob": 0.95,
                "fh_rank": 1.0,
                "abs_ppm": 0.5,
                "prior": 0.0,
                "ana_lib_max": 0.9,
                "c1_prob": 0.0,
                "c1_max_n_matched": 0.0,
                "c1_verified": False,
            }
        )
    df_c1 = pl.DataFrame(rows)
    feats_c1 = extract_clean_slim_features(df_c1, slim_engines=True)
    comp_c1 = issuer.predict_components(feats_c1)

    ref_db_gaps = None
    for fge_val in (1.0, 0.5, 0.25):
        c_mod = dict(comp_c1)
        c_mod["fg_eff"] = np.full_like(comp_c1["fg_eff"], fge_val)
        iss_c1, _, sc, aud = issuer.issue_top25_from_components(feats_c1, c_mod, k=25)
        assert aud["c1_promoted_queries"] == 1
        assert iss_c1.filter(pl.col("rank") == 1)["metric_key"][0] == "C1_DB_00"
        db_sc = sc[feats_c1.is_db]
        gaps = db_sc - db_sc[0]
        if ref_db_gaps is None:
            ref_db_gaps = gaps
        else:
            np.testing.assert_allclose(gaps, ref_db_gaps, atol=1e-12, rtol=0.0)


def test_v32_load_fails_closed_on_legacy_24_feature_bundle(tmp_path: Path) -> None:
    """P1 #3 regression: loading a legacy 24-feature v3.1 bundle must raise ValueError at load() time."""
    import json

    import pytest

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=91)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=91)
    issuer = UnifiedExactKeyIssuer(cfg, [fm0])
    mdl_dir = tmp_path / "legacy_v31_model"
    issuer.save(mdl_dir)

    meta_p = mdl_dir / "exact_key_meta.json"
    meta = json.loads(meta_p.read_text())
    assert meta["n_fin_features"] == len(FIN_FEATURE_NAMES)
    # Simulate legacy 24-feature v3.1 fold model
    ek0 = meta["folds"][0]["exact_key_model"]
    ek0["fin_feature_names"] = ek0["fin_feature_names"][:24]
    ek0["fin_w"] = ek0["fin_w"][:24]
    meta_p.write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="Incompatible finalist feature schema"):
        UnifiedExactKeyIssuer.load(mdl_dir)


def test_v32_oof_cache_fingerprint_invalidates_on_e2e_eq_mode_and_parquet_hash(tmp_path: Path) -> None:
    """oof_cache_fingerprint must change on e2e_eq_mode, e2e_eq_dir, or verified parquet bytes, and fail closed on missing/invalid inputs."""
    import pytest

    from casmi.specworld.exact_key_issuer import oof_cache_fingerprint

    qids = np.array([1, 1, 2], dtype=np.int64)
    mkeys = ["K1", "K2", "K3"]
    rfolds = np.array([0, 0, 1], dtype=np.int32)
    eq_dir = tmp_path / "e2e_eq"
    eq_dir.mkdir()
    pq_w1 = eq_dir / "w1.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["K1"], "e2e_v10_eq_score": [1.0], "e2e_v2_eq_score": [1.0]}).write_parquet(
        pq_w1
    )

    fp_none = oof_cache_fingerprint(qids, mkeys, rfolds, None, e2e_eq_mode="none")
    fp_sawri = oof_cache_fingerprint(
        qids, mkeys, rfolds, None, e2e_eq_dir=eq_dir, e2e_eq_mode="coalesce_sawri", e2e_eq_parquets=[pq_w1]
    )
    fp_coal = oof_cache_fingerprint(
        qids, mkeys, rfolds, None, e2e_eq_dir=eq_dir, e2e_eq_mode="coalesce", e2e_eq_parquets=[pq_w1]
    )
    assert fp_none != fp_sawri
    assert fp_sawri != fp_coal

    # Mutating verified parquet bytes must invalidate fingerprint
    pl.DataFrame({"qid": [1], "ik14": ["K1"], "e2e_v10_eq_score": [2.5], "e2e_v2_eq_score": [1.0]}).write_parquet(
        pq_w1
    )
    fp_sawri_mut = oof_cache_fingerprint(
        qids, mkeys, rfolds, None, e2e_eq_dir=eq_dir, e2e_eq_mode="coalesce_sawri", e2e_eq_parquets=[pq_w1]
    )
    assert fp_sawri_mut != fp_sawri

    # Fail closed on missing verified parquet or invalid mode
    with pytest.raises(FileNotFoundError, match="Missing verified e2e_eq parquet"):
        oof_cache_fingerprint(
            qids,
            mkeys,
            rfolds,
            None,
            e2e_eq_dir=eq_dir,
            e2e_eq_mode="coalesce_sawri",
            e2e_eq_parquets=[eq_dir / "missing.parquet"],
        )
    with pytest.raises(ValueError, match="Invalid e2e_eq_mode"):
        oof_cache_fingerprint(qids, mkeys, rfolds, None, e2e_eq_mode="bogus_mode")


def test_v32_config_e2e_eq_mode_sync_and_conflict_fail_closed() -> None:
    """ExactKeyIssuerConfig must sync e2e_eq_mode with base_cfg and fail closed on conflicts or invalid modes."""
    import pytest

    c1 = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True, e2e_eq_mode="coalesce_sawri"))
    assert c1.e2e_eq_mode == "coalesce_sawri"
    assert c1.base_cfg.e2e_eq_mode == "coalesce_sawri"

    c2 = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True), e2e_eq_mode="coalesce_sawri")
    assert c2.e2e_eq_mode == "coalesce_sawri"
    assert c2.base_cfg.e2e_eq_mode == "coalesce_sawri"

    # Round-trip & legacy dict without top-level e2e_eq_mode
    d = c2.to_dict()
    assert d["e2e_eq_mode"] == "coalesce_sawri"
    assert ExactKeyIssuerConfig.from_dict(d).e2e_eq_mode == "coalesce_sawri"
    d_legacy = dict(d)
    d_legacy.pop("e2e_eq_mode")
    assert ExactKeyIssuerConfig.from_dict(d_legacy).e2e_eq_mode == "coalesce_sawri"

    with pytest.raises(ValueError, match="Conflicting e2e_eq_mode"):
        ExactKeyIssuerConfig(
            base_cfg=CleanSlimIssuerConfig(slim_engines=True, e2e_eq_mode="coalesce"),
            e2e_eq_mode="coalesce_sawri",
        )
    with pytest.raises(ValueError, match="Invalid e2e_eq_mode"):
        ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True), e2e_eq_mode="invalid")


def _write_verified_e2e_eq_dir(eq_dir: Path, w1_eq_df: pl.DataFrame) -> Path:
    """Create a provenance-verified synthetic e2e_eq export dir and return its canonical `w1.parquet`."""
    import json

    from casmi.specworld.clean_slim_issuer import (
        _E2E_EQ_VERIFIED_PANELS,
        _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
        _REGISTERED_SG_PERM_SHA256,
        _sha256_file,
    )

    eq_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for panel in _E2E_EQ_VERIFIED_PANELS:
        pq = eq_dir / f"{panel}.parquet"
        w1_eq_df.write_parquet(pq)
        hashes[panel] = _sha256_file(pq)
    prov = {
        "sg_perm_donor_sha256": _REGISTERED_SG_PERM_SHA256,
        "max_scans_per_bag": 16,
        "sg_perm_packed_scan_set_sha256": _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
        "per_slate_sha256": hashes,
    }
    (eq_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    return eq_dir / "w1.parquet"


def test_v32_issue_top25_e2e_eq_coalesce_sawri_and_fail_closed(tmp_path: Path) -> None:
    """UnifiedExactKeyIssuer.issue_top25 must apply coalesce_sawri when verified parquets are supplied and fail closed when missing."""
    import pytest

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=94)
    # Clear legacy e2e scores on SA_wri rows (matching real canonical slates where SA_wri has null E2E)
    df_null_wri = df.with_columns(
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col("e2e_score")).alias("e2e_score"),
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col("e2e_v2_score")).alias("e2e_v2_score"),
    )
    w1_eq_df = df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("e2e_score").cast(pl.Float64).alias("e2e_v10_eq_score"),
        pl.col("e2e_v2_score").cast(pl.Float64).alias("e2e_v2_eq_score"),
    )
    eq_pq = _write_verified_e2e_eq_dir(tmp_path / "verified_e2e_eq", w1_eq_df)

    from casmi.specworld.clean_slim_issuer import attach_extra_physics_parquets

    df_attached, extra_cols = attach_extra_physics_parquets(
        df_null_wri, [eq_pq], slim_engines=True, e2e_eq_mode="coalesce_sawri"
    )
    feats = extract_clean_slim_features(df_attached, slim_engines=True, extra_physics_cols=extra_cols)
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=extra_cols, e2e_eq_mode="coalesce_sawri"),
        e2e_eq_mode="coalesce_sawri",
        mlp_hidden=16,
    )
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=94)
    issuer = UnifiedExactKeyIssuer(cfg, [fm0])

    # With verified e2e_eq parquet: succeeds and produces finite scores
    iss_df, _, sc, _ = issuer.issue_top25(df_null_wri, k=25, extra_physics_parquets=[eq_pq])
    assert iss_df.height > 0
    assert np.all(np.isfinite(sc))

    # Without e2e_eq parquet and without source columns: MUST fail closed!
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        issuer.issue_top25(df_null_wri, k=25, extra_physics_parquets=None)


def test_v32_issue_top25_e2e_eq_fails_closed_on_tampered_or_unverified_parquet(tmp_path: Path) -> None:
    """Serving P1 regression: UnifiedExactKeyIssuer.issue_top25() must reject unverified, tampered, or alias e2e_eq parquets fail-closed."""
    import pytest

    from casmi.specworld.clean_slim_issuer import attach_extra_physics_parquets

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=95)
    df_null_wri = df.with_columns(
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col("e2e_score")).alias("e2e_score"),
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col("e2e_v2_score")).alias("e2e_v2_score"),
    )
    w1_eq_df = df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("e2e_score").cast(pl.Float64).alias("e2e_v10_eq_score"),
        pl.col("e2e_v2_score").cast(pl.Float64).alias("e2e_v2_eq_score"),
    )
    ver_dir = tmp_path / "verified_e2e_eq"
    eq_pq = _write_verified_e2e_eq_dir(ver_dir, w1_eq_df)

    df_attached, extra_cols = attach_extra_physics_parquets(
        df_null_wri, [eq_pq], slim_engines=True, e2e_eq_mode="coalesce_sawri"
    )
    feats = extract_clean_slim_features(df_attached, slim_engines=True, extra_physics_cols=extra_cols)
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=extra_cols, e2e_eq_mode="coalesce_sawri"),
        e2e_eq_mode="coalesce_sawri",
        mlp_hidden=16,
    )
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=95)
    issuer = UnifiedExactKeyIssuer(cfg, [fm0])

    # 1. Unverified dir (missing provenance.json) MUST fail closed
    unver_pq = tmp_path / "unverified" / "w1.parquet"
    unver_pq.parent.mkdir()
    w1_eq_df.write_parquet(unver_pq)
    with pytest.raises(RuntimeError, match="missing provenance.json"):
        issuer.issue_top25(df_null_wri, k=25, extra_physics_parquets=[unver_pq])

    # 2. Unverified alias filename inside an otherwise verified dir MUST fail closed
    alias_pq = ver_dir / "w1_alias.parquet"
    w1_eq_df.write_parquet(alias_pq)
    with pytest.raises(RuntimeError, match="unverified parquet"):
        issuer.issue_top25(df_null_wri, k=25, extra_physics_parquets=[alias_pq])

    # 3. Tampered canonical parquet bytes (SHA-256 mismatch) MUST fail closed
    w1_eq_df.with_columns((pl.col("e2e_v10_eq_score") + 1.0).alias("e2e_v10_eq_score")).write_parquet(eq_pq)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        issuer.issue_top25(df_null_wri, k=25, extra_physics_parquets=[eq_pq])


def test_v32_issue_top25_e2e_eq_rejects_inline_cols_without_verified_parquet(tmp_path: Path) -> None:
    """Round-2 P1 regression: inline e2e_*_eq_score columns on df with only an ordinary physics sidecar (or no e2e_eq parquet) must fail closed, and inline columns must be dropped before attaching a verified e2e_eq parquet."""
    import pytest

    from casmi.specworld.clean_slim_issuer import attach_extra_physics_parquets

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=96)
    df_null_wri = df.with_columns(
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col("e2e_score")).alias("e2e_score"),
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col("e2e_v2_score")).alias("e2e_v2_score"),
    )
    w1_eq_df = df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("e2e_score").cast(pl.Float64).alias("e2e_v10_eq_score"),
        pl.col("e2e_v2_score").cast(pl.Float64).alias("e2e_v2_eq_score"),
    )
    eq_pq = _write_verified_e2e_eq_dir(tmp_path / "verified_e2e_eq", w1_eq_df)
    # Ordinary physics sidecar (no e2e_*_eq_score columns)
    ord_pq = tmp_path / "ordinary_phys.parquet"
    df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.lit(0.5, dtype=pl.Float64).alias("sdelta_score"),
    ).write_parquet(ord_pq)

    df_attached, extra_cols = attach_extra_physics_parquets(
        df_null_wri, [ord_pq, eq_pq], slim_engines=True, e2e_eq_mode="coalesce_sawri"
    )
    feats = extract_clean_slim_features(df_attached, slim_engines=True, extra_physics_cols=extra_cols)
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=extra_cols, e2e_eq_mode="coalesce_sawri"),
        e2e_eq_mode="coalesce_sawri",
        mlp_hidden=16,
    )
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=96)
    issuer = UnifiedExactKeyIssuer(cfg, [fm0])

    # Tampered inline e2e_*_eq_score columns on df
    df_inline_tampered = df_null_wri.with_columns(
        pl.lit(99.0, dtype=pl.Float64).alias("e2e_v10_eq_score"),
        pl.lit(99.0, dtype=pl.Float64).alias("e2e_v2_eq_score"),
    )

    # Inline columns + only ordinary physics sidecar MUST fail closed with ValueError!
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        issuer.issue_top25(df_inline_tampered, k=25, extra_physics_parquets=[ord_pq])

    # Inline columns + no sidecars at all MUST fail closed with ValueError!
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        issuer.issue_top25(df_inline_tampered, k=25, extra_physics_parquets=None)

    # Inline columns + verified e2e_eq parquet: inline columns MUST be ignored (0.0 ULP parity with clean df)!
    _, _, sc_clean, _ = issuer.issue_top25(df_null_wri, k=25, extra_physics_parquets=[ord_pq, eq_pq])
    _, _, sc_inline, _ = issuer.issue_top25(df_inline_tampered, k=25, extra_physics_parquets=[ord_pq, eq_pq])
    np.testing.assert_array_equal(sc_inline, sc_clean)


def test_v32_issue_top25_e2e_eq_ignores_bogus_inline_shift_temp_cols(tmp_path: Path) -> None:
    """Round-3 P1 regression: pre-existing __e2e_shift_* temp columns on df must be dropped before joining DB alignment shifts (exact 0.0 ULP parity with clean df)."""
    from casmi.specworld.clean_slim_issuer import attach_extra_physics_parquets

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=97)
    df_null_wri = df.with_columns(
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col("e2e_score")).alias("e2e_score"),
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col("e2e_v2_score")).alias("e2e_v2_score"),
    )
    w1_eq_df = df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        (pl.col("e2e_score").cast(pl.Float64) - 1.25).alias("e2e_v10_eq_score"),
        (pl.col("e2e_v2_score").cast(pl.Float64) - 0.75).alias("e2e_v2_eq_score"),
    )
    eq_pq = _write_verified_e2e_eq_dir(tmp_path / "verified_e2e_eq", w1_eq_df)

    df_attached, extra_cols = attach_extra_physics_parquets(
        df_null_wri, [eq_pq], slim_engines=True, e2e_eq_mode="coalesce_sawri"
    )
    feats = extract_clean_slim_features(df_attached, slim_engines=True, extra_physics_cols=extra_cols)
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=extra_cols, e2e_eq_mode="coalesce_sawri"),
        e2e_eq_mode="coalesce_sawri",
        mlp_hidden=16,
    )
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=97)
    issuer = UnifiedExactKeyIssuer(cfg, [fm0])

    df_bogus_shift = df_null_wri.with_columns(
        pl.lit(500.0, dtype=pl.Float64).alias("__e2e_shift_e2e_score"),
        pl.lit(-500.0, dtype=pl.Float64).alias("__e2e_shift_e2e_v2_score"),
    )
    _, _, sc_clean, _ = issuer.issue_top25(df_null_wri, k=25, extra_physics_parquets=[eq_pq])
    _, _, sc_bogus, _ = issuer.issue_top25(df_bogus_shift, k=25, extra_physics_parquets=[eq_pq])
    np.testing.assert_array_equal(sc_bogus, sc_clean)


def test_v32_train_eval_e2e_eq_provenance_fail_closed(tmp_path: Path, monkeypatch) -> None:
    """train_eval_exact_key_issuer must reuse SHIP-verified fail-closed provenance and panel resolver."""
    import sys

    import pytest

    repo_root = str(Path(__file__).resolve().parents[1])
    monkeypatch.syspath_prepend(repo_root)
    sys.modules.pop("scripts.specworld.train_eval_exact_key_issuer", None)
    sys.modules.pop("scripts.specworld.train_eval_clean_slim_issuer", None)
    from scripts.specworld import train_eval_clean_slim_issuer as slim_cli
    from scripts.specworld import train_eval_exact_key_issuer as ek_cli

    assert ek_cli._verify_e2e_eq_provenance is slim_cli._verify_e2e_eq_provenance
    assert ek_cli._resolve_panel_plugin_parquets is slim_cli._resolve_panel_plugin_parquets

    bad_dir = tmp_path / "missing_prov"
    bad_dir.mkdir()
    with pytest.raises(RuntimeError, match="missing provenance.json"):
        ek_cli._verify_e2e_eq_provenance(bad_dir)

    # Unverified parquet carrying e2e_v10_eq_score in extra_phys_dir must be rejected fail-closed
    rogue_dir = tmp_path / "rogue_extra"
    rogue_dir.mkdir()
    pl.DataFrame({"qid": [1], "ik14": ["A"], "e2e_v10_eq_score": [1.0]}).write_parquet(rogue_dir / "w1.parquet")
    with pytest.raises(RuntimeError, match="FAIL-CLOSED: unverified/cross-panel parquet"):
        ek_cli._resolve_panel_plugin_parquets(
            rogue_dir,
            tmp_path / "verified_dir",
            {"_verified_paths": {"w1": (tmp_path / "verified_dir/w1.parquet").resolve()}},
            need_e2e_eq=True,
            panel_key="w1",
            aliases=("w1",),
        )


def test_v33_continuous_c1_joint_model_and_pair_floor_gate() -> None:
    """Issuer v3.3: continuous C1xPhysics joint log-odds respects c1_pair_floor (zeroing negative-pair SwapGuard decoys) and promotes continuous C1+physics support smoothly without hard 0.65/0.85 cliffs."""
    from casmi.specworld.exact_key_issuer import (
        build_query_finalist_slates,
        fit_c1_joint_model,
    )

    df, own, _ = _make_synthetic_slate(n_queries=25, seed=133)
    # Inject rich C1 v5 columns: true DB keys get strong C1+pair, rival DB keys get weaker C1, and one decoy gets pair=-2.7 (below c1_pair_floor=-1.8)
    truth_set = set(zip(own["qid"].to_list(), own["truth_key"].to_list(), strict=True))
    seen_neg_q: set[int] = set()
    c1_p, c1_nm, c1_mg, c1_pr = [], [], [], []
    neg_keys_by_q: dict[int, str] = {}
    for q, mk, is_db in zip(df["qid"].to_list(), df["metric_key"].to_list(), df["is_db"].to_list(), strict=True):
        if is_db and (q, mk) in truth_set:
            c1_p.append(0.45 if q % 2 == 0 else 0.80)
            c1_nm.append(35.0)
            c1_mg.append(1.1)
            c1_pr.append(1.5)
        elif is_db and q not in seen_neg_q:
            seen_neg_q.add(q)
            neg_keys_by_q[q] = mk
            c1_p.append(0.30)
            c1_nm.append(6.0)
            c1_mg.append(0.1)
            c1_pr.append(-2.7 if q == 1 else -0.5)
        else:
            c1_p.append(0.0)
            c1_nm.append(0.0)
            c1_mg.append(float("nan"))
            c1_pr.append(float("nan"))

    df_c1 = df.with_columns(
        pl.Series("c1_prob", c1_p, dtype=pl.Float64),
        pl.Series("c1_max_n_matched", c1_nm, dtype=pl.Float64),
        pl.Series("c1_verified", [v >= 2.0 for v in c1_nm], dtype=pl.Boolean),
        pl.Series("c1_marg_logit", c1_mg, dtype=pl.Float64),
        pl.Series("c1_max_pair_logit", c1_pr, dtype=pl.Float64),
    )
    feats = extract_clean_slim_features(df_c1, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))
    n = len(feats.qids)
    nq = len(feats.unique_qids)
    u_phys = feats.raw_fwd6_lce.copy()
    u_full = u_phys.copy()
    u_nd = u_phys.copy()
    slates_raw = build_query_finalist_slates(
        feats, u_phys, u_full, u_nd, np.zeros(n), np.ones(nq), np.full(nq, 0.1), np.zeros(nq), cfg
    )
    q2tk = dict(zip(own["qid"].to_list(), own["truth_key"].to_list(), strict=True))
    c1_mdl = fit_c1_joint_model(slates_raw, q2tk, l2=0.02)
    assert c1_mdl is not None

    slates_scored = build_query_finalist_slates(
        feats, u_phys, u_full, u_nd, np.zeros(n), np.ones(nq), np.full(nq, 0.1), np.zeros(nq), cfg, c1_joint_models=[c1_mdl]
    )
    idx_ev = FIN_FEATURE_NAMES.index("db_c1_joint_ev")
    # On qid=1, rival with pair=-2.7 (< -1.8) must be gated out (c1_active=False, db_c1_joint_ev=0.0)!
    sl1 = next(sl for sl in slates_scored if sl.qid == 1)
    for k_s, act, ev in zip(sl1.keys, sl1.c1_active_fin.tolist(), sl1.x_fin[:, idx_ev].tolist(), strict=True):
        if k_s == neg_keys_by_q[1]:
            assert not act
            assert ev == 0.0
    # On qid=2 (even, c1_prob=0.45 < 0.65), truth must receive positive continuous C1 evidence!
    sl2 = next(sl for sl in slates_scored if sl.qid == 2)
    t_i = sl2.keys.index(q2tk[2])
    assert sl2.c1_active_fin[t_i]
    assert sl2.x_fin[t_i, idx_ev] > 0.0


def test_v33_five_engine_db_gaps_zero_anchored_and_fg_eff_invariant() -> None:
    """Issuer v3.3: all 5 per-engine DB gaps & db_eng_r1_gap are strictly zero-anchored (<=0 on DB, max_db==0, 0 on non-DB) and 0.0 ULP invariant to fg_eff > 0."""
    from casmi.specworld.exact_key_issuer import build_query_finalist_slates

    df, _, _ = _make_synthetic_slate(n_queries=6, seed=134)
    df = df.with_columns(
        pl.Series("su33_score", np.linspace(2.0, -1.0, df.height)),
        pl.Series("sdelta_score", np.linspace(1.5, -1.5, df.height)),
    )
    extra_cols = ("su33_score", "sdelta_score")
    feats = extract_clean_slim_features(df, slim_engines=True, extra_physics_cols=extra_cols)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=extra_cols))
    n = len(feats.qids)
    nq = len(feats.unique_qids)
    u_p = feats.raw_fwd6_lce.copy()
    sl_hi = build_query_finalist_slates(feats, u_p, u_p, u_p, np.zeros(n), np.ones(nq), np.full(nq, 0.2), np.zeros(nq), cfg)
    sl_lo = build_query_finalist_slates(feats, u_p, u_p, u_p, np.zeros(n), np.full(nq, 0.25), np.full(nq, 0.2), np.zeros(nq), cfg)

    db_gap_cols = ("db_eng_r1_gap", "db_fwd6_gap", "db_e2e10_gap", "db_e2e2_gap", "db_su33_gap", "db_sdelta_gap")
    col_idxs = [FIN_FEATURE_NAMES.index(c) for c in db_gap_cols]
    for s_h, s_l in zip(sl_hi, sl_lo, strict=True):
        if not s_h.keys or not bool(s_h.is_db_fin.any()):
            continue
        for ci in col_idxs:
            v_db = s_h.x_fin[s_h.is_db_fin, ci]
            assert float(np.max(v_db)) == 0.0
            assert float(np.min(v_db)) <= 0.0
            if bool((~s_h.is_db_fin).any()):
                assert np.all(s_h.x_fin[~s_h.is_db_fin, ci] == 0.0)
            np.testing.assert_array_equal(s_h.x_fin[s_h.is_db_fin, ci], s_l.x_fin[s_l.is_db_fin, ci])


def test_v33_c1_joint_model_roundtrip_and_schema_v33_fail_closed(tmp_path: Path) -> None:
    """Issuer v3.3: C1JointModel round-trips 0.0 ULP via save/load, and load() fails closed on legacy v3.2_r3 schema_version."""
    import json

    import pytest

    from casmi.specworld.exact_key_issuer import EXACT_KEY_SCHEMA_VERSION

    assert EXACT_KEY_SCHEMA_VERSION.startswith("v3.4")
    df, own, folds = _make_synthetic_slate(n_queries=25, seed=135)
    truth_set = set(zip(own["qid"].to_list(), own["truth_key"].to_list(), strict=True))
    seen_neg_q: set[int] = set()
    c1_p = []
    for q, mk, is_db in zip(df["qid"].to_list(), df["metric_key"].to_list(), df["is_db"].to_list(), strict=True):
        if is_db and (q, mk) in truth_set:
            c1_p.append(0.75)
        elif is_db and q not in seen_neg_q:
            seen_neg_q.add(q)
            c1_p.append(0.25)
        else:
            c1_p.append(0.0)
    c1_nm = [30.0 if p > 0 else 0.0 for p in c1_p]
    df = df.with_columns(
        pl.Series("c1_prob", c1_p, dtype=pl.Float64),
        pl.Series("c1_max_n_matched", c1_nm, dtype=pl.Float64),
        pl.Series("c1_verified", [v >= 2.0 for v in c1_nm], dtype=pl.Boolean),
        pl.Series("c1_max_pair_logit", [1.5 if p >= 0.5 else (-0.2 if p > 0 else float("nan")) for p in c1_p], dtype=pl.Float64),
    )
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True), mlp_hidden=8)
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=135)
    assert fm0.c1_joint_model is not None

    issuer = UnifiedExactKeyIssuer(cfg, [fm0])
    mdl_dir = tmp_path / "v33_model"
    issuer.save(mdl_dir)
    loaded = UnifiedExactKeyIssuer.load(mdl_dir)
    assert loaded.folds[0].c1_joint_model is not None

    _, _, sc1, _ = issuer.issue_top25(df, k=25)
    _, _, sc2, _ = loaded.issue_top25(df, k=25)
    np.testing.assert_array_equal(sc1, sc2)

    meta_p = mdl_dir / "exact_key_meta.json"
    meta = json.loads(meta_p.read_text())
    for bad_sv in ("v3.2_r3", "v3.3_r1"):
        meta["schema_version"] = bad_sv
        meta_p.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="Incompatible schema_version"):
            UnifiedExactKeyIssuer.load(mdl_dir)


def test_v33_c1_oof_crossfit_no_insample_fallback_and_zero_val_leakage() -> None:
    """codex-retainer P1 #1 regression: strict OOF mode (`c1_models_by_qid`) must NEVER fall back to in-sample `c1_joint_models` when a query's opposite-fold fit is missing/empty (must emit exact neutral 0.0), and `train_exact_key_fold` with rich C1 v5 columns must have 0.0 ULP zero `val_fold` label leakage."""
    from casmi.specworld.exact_key_issuer import (
        build_query_finalist_slates,
        fit_c1_joint_model,
    )

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=136)
    truth_set = set(zip(own["qid"].to_list(), own["truth_key"].to_list(), strict=True))
    seen_neg_q: set[int] = set()
    c1_p = []
    for q, mk, is_db in zip(df["qid"].to_list(), df["metric_key"].to_list(), df["is_db"].to_list(), strict=True):
        if is_db and (q, mk) in truth_set:
            c1_p.append(0.80)
        elif is_db and q not in seen_neg_q:
            seen_neg_q.add(q)
            c1_p.append(0.25)
        else:
            c1_p.append(0.0)
    c1_nm = [30.0 if p > 0 else 0.0 for p in c1_p]
    df_c1 = df.with_columns(
        pl.Series("c1_prob", c1_p, dtype=pl.Float64),
        pl.Series("c1_max_n_matched", c1_nm, dtype=pl.Float64),
        pl.Series("c1_verified", [v >= 2.0 for v in c1_nm], dtype=pl.Boolean),
        pl.Series("c1_marg_logit", [1.2 if p >= 0.5 else (-0.3 if p > 0 else float("nan")) for p in c1_p], dtype=pl.Float64),
        pl.Series("c1_max_pair_logit", [2.0 if p >= 0.5 else (-0.2 if p > 0 else float("nan")) for p in c1_p], dtype=pl.Float64),
    )
    feats = extract_clean_slim_features(df_c1, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True), mlp_hidden=8)
    n = len(feats.qids)
    nq = len(feats.unique_qids)
    u_p = feats.raw_fwd6_lce.copy()
    sl_raw = build_query_finalist_slates(feats, u_p, u_p, u_p, np.zeros(n), np.ones(nq), np.full(nq, 0.1), np.zeros(nq), cfg)
    q2tk = dict(zip(own["qid"].to_list(), own["truth_key"].to_list(), strict=True))
    in_sample_mdl = fit_c1_joint_model(sl_raw, q2tk, l2=0.02)
    assert in_sample_mdl is not None

    # Pass BOTH in_sample_mdl AND c1_models_by_qid where qid=1 is missing and qid=2 maps to ()
    c1_by_q = {int(q): [in_sample_mdl] for q in feats.unique_qids.tolist() if int(q) not in (1, 2)}
    c1_by_q[2] = ()
    sl_oof = build_query_finalist_slates(
        feats,
        u_p,
        u_p,
        u_p,
        np.zeros(n),
        np.ones(nq),
        np.full(nq, 0.1),
        np.zeros(nq),
        cfg,
        c1_joint_models=[in_sample_mdl],
        c1_models_by_qid=c1_by_q,
    )
    idx_ev = FIN_FEATURE_NAMES.index("db_c1_joint_ev")
    for q_chk in (1, 2):
        sl_q = next(s for s in sl_oof if s.qid == q_chk)
        assert np.all(sl_q.x_fin[:, idx_ev] == 0.0)
        assert sl_q.c1_joint_prob_fin is not None and np.all(sl_q.c1_joint_prob_fin == 0.0)

    # Zero val_fold leakage check with rich C1 v5 columns: mutating val_fold truth keys must not change fold 0 model!
    fm_a, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=136)
    own_mut = own.with_columns(
        pl.when(pl.Series(folds == 0)).then(pl.lit("BOGUS_VAL_TRUTH_KEY")).otherwise(pl.col("truth_key")).alias("truth_key")
    )
    fm_b, _, _ = train_exact_key_fold(feats, own_mut, folds, val_fold=0, cfg=cfg, workers=1, seed=136)
    assert fm_a.c1_joint_model is not None and fm_b.c1_joint_model is not None
    np.testing.assert_array_equal(fm_a.c1_joint_model.coef, fm_b.c1_joint_model.coef)
    np.testing.assert_array_equal(fm_a.exact_key_model.fin_w, fm_b.exact_key_model.fin_w)


def test_v33_load_fails_closed_on_corrupted_c1_joint_model_dims_or_nan(tmp_path: Path) -> None:
    """codex-retainer P1 #2 regression: load() must fail closed with ValueError when c1_joint_model has truncated coef (9 vs 10), mismatched feature names, or non-finite/non-positive stats."""
    import json

    import pytest

    df, own, folds = _make_synthetic_slate(n_queries=25, seed=137)
    truth_set = set(zip(own["qid"].to_list(), own["truth_key"].to_list(), strict=True))
    seen_neg_q: set[int] = set()
    c1_p = []
    for q, mk, is_db in zip(df["qid"].to_list(), df["metric_key"].to_list(), df["is_db"].to_list(), strict=True):
        if is_db and (q, mk) in truth_set:
            c1_p.append(0.75)
        elif is_db and q not in seen_neg_q:
            seen_neg_q.add(q)
            c1_p.append(0.25)
        else:
            c1_p.append(0.0)
    c1_nm = [30.0 if p > 0 else 0.0 for p in c1_p]
    df = df.with_columns(
        pl.Series("c1_prob", c1_p, dtype=pl.Float64),
        pl.Series("c1_max_n_matched", c1_nm, dtype=pl.Float64),
        pl.Series("c1_verified", [v >= 2.0 for v in c1_nm], dtype=pl.Boolean),
        pl.Series("c1_max_pair_logit", [1.5 if p >= 0.5 else (-0.2 if p > 0 else float("nan")) for p in c1_p], dtype=pl.Float64),
    )
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True), mlp_hidden=8)
    fm0, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=137)
    assert fm0.c1_joint_model is not None

    mdl_dir = tmp_path / "v33_c1_corrupt"
    UnifiedExactKeyIssuer(cfg, [fm0]).save(mdl_dir)
    meta_p = mdl_dir / "exact_key_meta.json"
    orig_meta = json.loads(meta_p.read_text())

    # 1. Truncated coef (9 vs 10)
    bad1 = json.loads(json.dumps(orig_meta))
    bad1["folds"][0]["c1_joint_model"]["coef"] = bad1["folds"][0]["c1_joint_model"]["coef"][:-1]
    meta_p.write_text(json.dumps(bad1))
    with pytest.raises(ValueError, match="Incompatible c1_joint_model"):
        UnifiedExactKeyIssuer.load(mdl_dir)

    # 2. Mismatched feature name
    bad2 = json.loads(json.dumps(orig_meta))
    bad2["folds"][0]["c1_joint_model"]["feature_names"][0] = "wrong_feature"
    meta_p.write_text(json.dumps(bad2))
    with pytest.raises(ValueError, match="Incompatible c1_joint_model"):
        UnifiedExactKeyIssuer.load(mdl_dir)

    # 3. Non-positive sd (0.0)
    bad3 = json.loads(json.dumps(orig_meta))
    bad3["folds"][0]["c1_joint_model"]["sd"][0] = 0.0
    meta_p.write_text(json.dumps(bad3))
    with pytest.raises(ValueError, match="Incompatible c1_joint_model"):
        UnifiedExactKeyIssuer.load(mdl_dir)


def test_v33_r2_train_serve_c1_context_zero_ulp_parity() -> None:
    """codex-retainer Round-2 REVISE regression: C1JointModel features (`x_c1`, `c1_joint_prob_fin`, `db_c1_joint_ev`) must be 0.0 ULP identical between booster-free training slates and booster-selected serving slates (zero train/serve skew!)."""
    from casmi.specworld.exact_key_issuer import build_query_finalist_slates, fit_c1_joint_model

    # Build a 20-DB-key query (> k_db_phys=8) so different u_phys/u_full select DIFFERENT DB finalists!
    rng = np.random.default_rng(3302)
    rows = []
    for q in range(1, 21):
        for j in range(20):
            rows.append(
                {
                    "qid": q,
                    "metric_key": f"Q{q}_DB{j:02d}",
                    "ik14": f"Q{q}_DB{j:02d}",
                    "smiles": f"C{j+4}H{2*j+8}O",
                    "formula": "C10H12O2",
                    "is_db": True,
                    "is_stagea": True,
                    "is_edit_stagea": False,
                    "is_wri_stagea": False,
                    "is_pass2_c3": False,
                    "is_gc_v3": False,
                    "is_true": j == 0,
                    "fwd6_lce_bilat": float(rng.normal(0.0, 2.0) + (2.0 if j == 0 else 0.0)),
                    "fwd6_explained": float(np.clip(rng.uniform(0.2, 0.9), 0.0, 1.0)),
                    "e2e_score": float(rng.normal(0.0, 2.0) + (1.5 if j == 0 else 0.0)),
                    "e2e_v2_score": float(rng.normal(0.0, 2.0) + (1.5 if j == 0 else 0.0)),
                    "s1u_v5": float(rng.normal(10.0, 2.0)),
                    "fh_logp": -0.05 * j,
                    "fh_prob": 0.7,
                    "fh_rank": 1.0,
                    "abs_ppm": 1.0,
                    "prior": float(rng.uniform(0.0, 1.0)),
                    "ana_lib_max": 0.3,
                    "c1_prob": 0.72 if j == 0 else (0.28 if j == 1 else 0.0),
                    "c1_max_n_matched": 35.0 if j in (0, 1) else 0.0,
                    "c1_verified": j in (0, 1),
                    "c1_marg_logit": 1.0 if j == 0 else (-0.2 if j == 1 else float("nan")),
                    "c1_max_pair_logit": 1.8 if j == 0 else (-0.4 if j == 1 else float("nan")),
                }
            )
    df = pl.DataFrame(rows)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))
    n = len(feats.qids)
    nq = len(feats.unique_qids)
    u_zero = feats.phys_consensus.copy()
    # Booster-free training slates
    sl_train = build_query_finalist_slates(
        feats, u_zero, u_zero, u_zero, np.zeros(n), np.ones(nq), np.zeros(nq), np.zeros(nq), cfg, u_phys_c1_safe=u_zero
    )
    q2tk = {q: f"Q{q}_DB00" for q in range(1, 21)}
    c1_mdl = fit_c1_joint_model(sl_train, q2tk, l2=0.02)
    assert c1_mdl is not None

    sl_train_scored = build_query_finalist_slates(
        feats,
        u_zero,
        u_zero,
        u_zero,
        np.zeros(n),
        np.ones(nq),
        np.zeros(nq),
        np.zeros(nq),
        cfg,
        u_phys_c1_safe=u_zero,
        c1_joint_models=[c1_mdl],
    )
    # Wildly different booster u_phys/u_full at serve time (changing which non-C1 DB finalists enter F_q!)
    u_phys_srv = rng.normal(0.0, 5.0, size=n)
    u_full_srv = rng.normal(0.0, 5.0, size=n)
    u_nd_srv = rng.normal(0.0, 5.0, size=n)
    sl_serve_scored = build_query_finalist_slates(
        feats,
        u_phys_srv,
        u_full_srv,
        u_nd_srv,
        np.zeros(n),
        np.ones(nq),
        np.zeros(nq),
        np.zeros(nq),
        cfg,
        u_phys_c1_safe=u_zero,
        c1_joint_models=[c1_mdl],
    )
    idx_ev = FIN_FEATURE_NAMES.index("db_c1_joint_ev")
    checked = 0
    for st, ss in zip(sl_train_scored, sl_serve_scored, strict=True):
        assert st.c1_x_fin is not None and ss.c1_x_fin is not None
        assert st.c1_joint_prob_fin is not None and ss.c1_joint_prob_fin is not None
        for i_t, k_s in enumerate(st.keys):
            if not bool(st.c1_active_fin[i_t]):
                continue
            i_s = ss.keys.index(k_s)
            np.testing.assert_array_equal(st.c1_x_fin[i_t], ss.c1_x_fin[i_s])
            assert st.c1_joint_prob_fin[i_t] == ss.c1_joint_prob_fin[i_s]
            assert st.x_fin[i_t, idx_ev] == ss.x_fin[i_s, idx_ev]
            checked += 1
    assert checked == 40


def test_v34_isodiff_zero_ulp_base_lgbm_invariance(tmp_path: Path) -> None:
    """Issuer v3.4: attaching IsoDiff-v3 sidecar leaves 96-row base LGBM matrices (x_phys/x_full/x_nondb_sa/phys_consensus) 0.0 ULP identical."""
    from casmi.specworld.clean_slim_issuer import attach_isodiff_parquets

    df, _, _ = _make_synthetic_slate(n_queries=8, seed=140)
    iso_p = tmp_path / "iso.parquet"
    iso_rows = []
    for i, (q, ik) in enumerate(zip(df["qid"].to_list(), df["ik14"].to_list(), strict=True)):
        scored = (i % 3) != 0
        iso_rows.append(
            {
                "qid": int(q),
                "ik14": str(ik),
                "isodiff_v3_delta": float((i % 5) - 2.0) if scored else 0.0,
                "isodiff_v3_score": float(2.0 - (i % 5)) if scored else -25.0,
                "isodiff_v3_gate": 0.85 if scored else 0.0,
            }
        )
    pl.DataFrame(iso_rows).write_parquet(iso_p)

    feats_base = extract_clean_slim_features(df, slim_engines=True)
    df_iso = attach_isodiff_parquets(df, [iso_p])
    feats_iso = extract_clean_slim_features(df_iso, slim_engines=True)

    np.testing.assert_array_equal(feats_base.x_phys, feats_iso.x_phys)
    np.testing.assert_array_equal(feats_base.x_full, feats_iso.x_full)
    np.testing.assert_array_equal(feats_base.x_nondb_sa, feats_iso.x_nondb_sa)
    np.testing.assert_array_equal(feats_base.phys_consensus, feats_iso.phys_consensus)
    assert feats_iso.isodiff_gate is not None and bool((feats_iso.isodiff_gate > 0.0).any())
    assert feats_iso.isodiff_delta is not None and bool(np.isfinite(feats_iso.isodiff_delta).any())
    assert bool(np.isnan(feats_iso.isodiff_delta[feats_iso.isodiff_gate == 0.0]).all())


def test_v34_isodiff_db_fg_eff_invariance_and_unscored_neutral_anchor() -> None:
    """Issuer v3.4: db_isodiff_gap/db_isodiff_score_gap are zero-anchored, 0.0 ULP invariant to fg_eff > 0, and anchor unscored DB finalists at neutral mean (no -20 cliff, never beating winners)."""
    from casmi.specworld.exact_key_issuer import build_query_finalist_slates

    df, _, _ = _make_synthetic_slate(n_queries=4, seed=141)
    # For each query, mark first 3 DB rows as IsoDiff-scored (+2.0, 0.0, -2.0) and remaining DB rows as unscored (gate=0.0, score=-25.0)
    deltas, scores, gates = [], [], []
    db_seen: dict[int, int] = {}
    for q, is_db in zip(df["qid"].to_list(), df["is_db"].to_list(), strict=True):
        if is_db:
            c = db_seen.get(q, 0)
            db_seen[q] = c + 1
            if c == 0:
                deltas.append(2.0)
                scores.append(3.0)
                gates.append(0.90)
            elif c == 1:
                deltas.append(0.0)
                scores.append(0.0)
                gates.append(0.90)
            elif c == 2:
                deltas.append(-2.0)
                scores.append(-3.0)
                gates.append(0.90)
            else:
                deltas.append(0.0)
                scores.append(-25.0)
                gates.append(0.0)
        else:
            deltas.append(2.5)
            scores.append(3.5)
            gates.append(0.90)
    df_iso = df.with_columns(
        pl.Series("isodiff_v3_delta", deltas, dtype=pl.Float64),
        pl.Series("isodiff_v3_score", scores, dtype=pl.Float64),
        pl.Series("isodiff_v3_gate", gates, dtype=pl.Float64),
    )
    feats = extract_clean_slim_features(df_iso, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))
    n = len(feats.qids)
    nq = len(feats.unique_qids)
    u_p = feats.raw_fwd6_lce.copy()
    sl_hi = build_query_finalist_slates(feats, u_p, u_p, u_p, np.zeros(n), np.ones(nq), np.full(nq, 0.2), np.zeros(nq), cfg)
    sl_lo = build_query_finalist_slates(feats, u_p, u_p, u_p, np.zeros(n), np.full(nq, 0.3), np.full(nq, 0.2), np.zeros(nq), cfg)

    idx_dg = FIN_FEATURE_NAMES.index("db_isodiff_gap")
    idx_sg = FIN_FEATURE_NAMES.index("db_isodiff_score_gap")
    idx_dl = FIN_FEATURE_NAMES.index("isodiff_delta_lead_db")
    for sh, sl in zip(sl_hi, sl_lo, strict=True):
        if not sh.keys or not bool(sh.is_db_fin.any()):
            continue
        for ci in (idx_dg, idx_sg):
            v_db = sh.x_fin[sh.is_db_fin, ci]
            assert float(np.max(v_db)) == 0.0
            assert float(np.min(v_db)) <= 0.0
            np.testing.assert_array_equal(sh.x_fin[sh.is_db_fin, ci], sl.x_fin[sl.is_db_fin, ci])
            if bool((~sh.is_db_fin).any()):
                assert np.all(sh.x_fin[~sh.is_db_fin, ci] == 0.0)
        # Check unscored DB finalists sit strictly between winner (0.0) and loser (min < neutral)
        v_db_d = sh.x_fin[sh.is_db_fin, idx_dg]
        if len(v_db_d) >= 4:
            # Neutral mean sits strictly between 0.0 (winner) and min (loser), never -25 cliff
            mid_vals = [v for v in v_db_d.tolist() if float(np.min(v_db_d)) < v < 0.0]
            assert len(mid_vals) >= 1
        # Non-DB IsoDiff lead is positive when non-DB beats best DB and scales with fg_eff
        if bool((~sh.is_db_fin).any()):
            assert float(np.max(sh.x_fin[~sh.is_db_fin, idx_dl])) > 0.0
            np.testing.assert_allclose(sh.x_fin[~sh.is_db_fin, idx_dl] * 0.3, sl.x_fin[~sl.is_db_fin, idx_dl], rtol=1e-12)


def test_v34_isodiff_duplicate_order_invariance_and_fingerprint_schema_fail_closed(tmp_path: Path) -> None:
    """Issuer v3.4: duplicate/reversed rows are 0.0 ULP invariant, oof_cache_fingerprint binds isodiff_parquets, and load() rejects v3.3_r2."""
    import json

    import pytest

    from casmi.specworld.exact_key_issuer import (
        EXACT_KEY_SCHEMA_VERSION,
        build_query_finalist_slates,
        oof_cache_fingerprint,
    )

    assert EXACT_KEY_SCHEMA_VERSION == "v3.4_r4"
    df, own, folds = _make_synthetic_slate(n_queries=15, seed=142)
    df_iso = df.with_columns(
        pl.Series("isodiff_v3_delta", np.linspace(-1.5, 1.5, df.height)),
        pl.Series("isodiff_v3_score", np.linspace(-2.0, 2.0, df.height)),
        pl.Series("isodiff_v3_gate", np.full(df.height, 0.85)),
    )
    # Duplicate first 3 rows with unscored (gate=0.0) and reverse order
    dup_unscored = df_iso.head(3).with_columns(
        pl.lit(0.0).alias("isodiff_v3_delta"),
        pl.lit(-30.0).alias("isodiff_v3_score"),
        pl.lit(0.0).alias("isodiff_v3_gate"),
    )
    df_rev = pl.concat([df_iso, dup_unscored]).reverse()

    f1 = extract_clean_slim_features(df_iso, slim_engines=True)
    f2 = extract_clean_slim_features(df_rev, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))
    sl1 = build_query_finalist_slates(
        f1, f1.raw_fwd6_lce, f1.raw_fwd6_lce, f1.raw_fwd6_lce, np.zeros(len(f1.qids)), np.ones(len(f1.unique_qids)), np.zeros(len(f1.unique_qids)), np.zeros(len(f1.unique_qids)), cfg
    )
    sl2 = build_query_finalist_slates(
        f2, f2.raw_fwd6_lce, f2.raw_fwd6_lce, f2.raw_fwd6_lce, np.zeros(len(f2.qids)), np.ones(len(f2.unique_qids)), np.zeros(len(f2.unique_qids)), np.zeros(len(f2.unique_qids)), cfg
    )
    for a, b in zip(sl1, sl2, strict=True):
        assert a.keys == b.keys
        np.testing.assert_array_equal(a.x_fin, b.x_fin)
        np.testing.assert_array_equal(a.x_mlp, b.x_mlp)

    # oof_cache_fingerprint must change when isodiff parquet bytes change
    p1 = tmp_path / "iso1.parquet"
    p2 = tmp_path / "iso2.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["A"], "isodiff_v3_delta": [0.5], "isodiff_v3_gate": [0.8]}).write_parquet(p1)
    pl.DataFrame({"qid": [1], "ik14": ["A"], "isodiff_v3_delta": [0.9], "isodiff_v3_gate": [0.8]}).write_parquet(p2)
    fp1 = oof_cache_fingerprint(f1.qids, f1.metric_keys, np.zeros(len(f1.qids), dtype=np.int32), None, isodiff_dir=tmp_path, isodiff_parquets=[p1])
    fp2 = oof_cache_fingerprint(f1.qids, f1.metric_keys, np.zeros(len(f1.qids), dtype=np.int32), None, isodiff_dir=tmp_path, isodiff_parquets=[p2])
    assert fp1 != fp2

    # Save/load roundtrip + fail-closed rejection of v3.3_r2
    fm, _, _ = train_exact_key_fold(f1, own, folds, val_fold=0, cfg=cfg, workers=1, seed=142)
    iss = UnifiedExactKeyIssuer(cfg, [fm])
    mdir = tmp_path / "v34_model"
    iss.save(mdir)
    iss_re = UnifiedExactKeyIssuer.load(mdir)
    _, _, sc1, _ = iss.issue_top25(df_iso, k=10)
    _, _, sc2, _ = iss_re.issue_top25(df_iso, k=10)
    np.testing.assert_array_equal(sc1, sc2)

    meta_p = mdir / "exact_key_meta.json"
    meta = json.loads(meta_p.read_text())
    meta["schema_version"] = "v3.3_r2"
    meta_p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Incompatible schema_version"):
        UnifiedExactKeyIssuer.load(mdir)


def test_v34_r2_su33_s_duel_best_s1u_centering_and_c1_in_u_full_invariance() -> None:
    """Issuer v3.4_r2: db_su33_duel_gap is zero-anchored & fg_eff invariant, best_s1u_v5 is centered (non-constant), and c1_in_u_full=False leaves x_full 0.0 ULP invariant to C1."""
    from casmi.specworld.exact_key_issuer import OUT_FEATURE_NAMES, build_query_finalist_slates

    df, _, _ = _make_synthetic_slate(n_queries=6, seed=143)
    df_s = df.with_columns(
        pl.Series("su33_score", np.linspace(2.0, -1.0, df.height)),
        pl.Series("su33_s_duel", np.linspace(2.5, -1.5, df.height)),
        pl.Series("s1u_v5", [8.0 if q % 2 == 0 else 18.0 for q in df["qid"].to_list()], dtype=pl.Float64),
    )
    extra_cols = ("su33_score", "su33_s_duel")
    feats = extract_clean_slim_features(df_s, slim_engines=True, extra_physics_cols=extra_cols)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=extra_cols))
    n = len(feats.qids)
    nq = len(feats.unique_qids)
    u_p = feats.raw_fwd6_lce.copy()
    sl_hi = build_query_finalist_slates(feats, u_p, u_p, u_p, np.zeros(n), np.ones(nq), np.full(nq, 0.2), np.zeros(nq), cfg)
    sl_lo = build_query_finalist_slates(feats, u_p, u_p, u_p, np.zeros(n), np.full(nq, 0.25), np.full(nq, 0.2), np.zeros(nq), cfg)

    idx_duel = FIN_FEATURE_NAMES.index("db_su33_duel_gap")
    idx_s1u = OUT_FEATURE_NAMES.index("best_s1u_v5")
    s1u_vals = []
    for sh, sl in zip(sl_hi, sl_lo, strict=True):
        if not sh.keys or not bool(sh.is_db_fin.any()):
            continue
        v_db = sh.x_fin[sh.is_db_fin, idx_duel]
        assert float(np.max(v_db)) == 0.0
        assert float(np.min(v_db)) < 0.0
        np.testing.assert_array_equal(v_db, sl.x_fin[sl.is_db_fin, idx_duel])
        s1u_vals.append(float(sh.x_out[idx_s1u]))
    # best_s1u_v5 must distinguish s1u=8.0 (-2.0) vs s1u=18.0 (+1.333), never constant 5.0!
    assert min(s1u_vals) < -1.5 and max(s1u_vals) > 1.0

    # c1_in_u_full=False: x_full must be 0.0 ULP invariant to changing C1 columns
    df_c1_mut = df_s.with_columns(pl.lit(0.95).alias("c1_prob"), pl.lit(40.0).alias("c1_max_n_matched"), pl.lit(True).alias("c1_verified"))
    f_no1 = extract_clean_slim_features(df_s, slim_engines=True, extra_physics_cols=extra_cols, c1_in_u_full=False)
    f_no2 = extract_clean_slim_features(df_c1_mut, slim_engines=True, extra_physics_cols=extra_cols, c1_in_u_full=False)
    np.testing.assert_array_equal(f_no1.x_full, f_no2.x_full)


def test_v34_r3_oof_meta_models_zero_insample_fallback_and_disjoint_folds() -> None:
    """Retainer P1 #1: _compute_disjoint_oof_meta_preds rejects in-sample fold overlap and emits exact neutral (0.5, 0.0) when a fold cannot be fit."""
    import pytest

    from casmi.specworld.clean_slim_issuer import DB_ABSENT_FEATURE_NAMES, SA_ARBITER_FEATURE_NAMES
    from casmi.specworld.exact_key_issuer import _compute_disjoint_oof_meta_preds

    rng = np.random.default_rng(144)
    nq = 60
    x_da = rng.normal(0.0, 1.0, size=(nq, len(DB_ABSENT_FEATURE_NAMES)))
    x_sa = rng.normal(0.0, 1.0, size=(nq, len(SA_ARBITER_FEATURE_NAMES)))
    q_folds = np.array([i % 4 for i in range(nq)], dtype=np.int32)
    # Fold 0 & 1 have both classes; fold 2 has ONLY class 0 (so fold 3 trained on fold 2 must stay neutral!)
    q_is_c3 = np.where(q_folds == 2, 0.0, ((np.arange(nq) // 4) % 2).astype(np.float64))
    q_w = np.ones(nq, dtype=np.float64)

    # Disjoint pairs: (0, [1]), (1, [0]), (2, [3]), (3, [2])
    p_abs, sa_lg = _compute_disjoint_oof_meta_preds(
        x_da, x_sa, q_is_c3, q_w, q_folds, [(0, [1]), (1, [0]), (2, [3]), (3, [2])]
    )
    # Fold 3 trained on single-class fold 2 -> MUST stay exact neutral (0.5, 0.0), NEVER in-sample!
    np.testing.assert_array_equal(p_abs[q_folds == 3], np.full((q_folds == 3).sum(), 0.5))
    np.testing.assert_array_equal(sa_lg[q_folds == 3], np.zeros((q_folds == 3).sum()))
    # Fold 0 trained on two-class fold 1 -> fitted non-neutral predictions
    assert float(np.std(sa_lg[q_folds == 0])) > 1e-4

    # In-sample overlap must raise ValueError fail-closed
    with pytest.raises(ValueError, match="In-sample fold overlap"):
        _compute_disjoint_oof_meta_preds(x_da, x_sa, q_is_c3, q_w, q_folds, [(0, [0, 1])])


def test_v34_r3_load_rejects_zero_or_nonfinite_normalization_scales(tmp_path: Path) -> None:
    """Retainer P1 #2: UnifiedExactKeyIssuer.load() fails closed on sd <= 0 or non-finite normalization scales."""
    import json

    import pytest

    df, own, folds = _make_synthetic_slate(n_queries=15, seed=145)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(base_cfg=CleanSlimIssuerConfig(slim_engines=True))
    fm, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=145)
    iss = UnifiedExactKeyIssuer(cfg, [fm])
    mdir = tmp_path / "v34_r3_model"
    iss.save(mdir)

    meta_p = mdir / "exact_key_meta.json"
    orig_text = meta_p.read_text()

    # 1. Mutate mlp_sd[0] -> 0.0
    meta = json.loads(orig_text)
    meta["folds"][0]["exact_key_model"]["mlp_sd"][0] = 0.0
    meta_p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="non-positive normalization scale"):
        UnifiedExactKeyIssuer.load(mdir)

    # 2. Mutate out_sd[0] -> 0.0
    meta = json.loads(orig_text)
    meta["folds"][0]["exact_key_model"]["out_sd"][0] = 0.0
    meta_p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="non-positive normalization scale"):
        UnifiedExactKeyIssuer.load(mdir)

    # 3. Mutate out_sd[0] -> NaN
    meta = json.loads(orig_text)
    meta["folds"][0]["exact_key_model"]["out_sd"][0] = float("nan")
    meta_p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="non-positive normalization scale"):
        UnifiedExactKeyIssuer.load(mdir)

    # 4. Mutate fit_gate_v31.scale[0] -> 0.0
    meta = json.loads(orig_text)
    if meta["folds"][0].get("fit_gate_v31") is not None:
        meta["folds"][0]["fit_gate_v31"]["scale"][0] = 0.0
        meta_p.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="non-positive scale"):
            UnifiedExactKeyIssuer.load(mdir)

    # 5. Malformed finite tensor shapes in exact_key_model and fit_gate_v31 must fail closed
    meta = json.loads(orig_text)
    meta["folds"][0]["exact_key_model"]["mlp_w1"] = meta["folds"][0]["exact_key_model"]["mlp_w1"][:-1]
    meta_p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Invalid tensor shape"):
        UnifiedExactKeyIssuer.load(mdir)

    meta = json.loads(orig_text)
    meta["folds"][0]["exact_key_model"]["mlp_b1"] = meta["folds"][0]["exact_key_model"]["mlp_b1"][:-1]
    meta_p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Invalid tensor shape"):
        UnifiedExactKeyIssuer.load(mdir)

    meta = json.loads(orig_text)
    meta["folds"][0]["exact_key_model"]["mlp_w2"] = meta["folds"][0]["exact_key_model"]["mlp_w2"][:-1]
    meta_p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Invalid tensor shape"):
        UnifiedExactKeyIssuer.load(mdir)

    meta = json.loads(orig_text)
    if meta["folds"][0].get("fit_gate_v31") is not None:
        meta["folds"][0]["fit_gate_v31"]["scale"] = meta["folds"][0]["fit_gate_v31"]["scale"][:-1]
        meta_p.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="Invalid vector shape"):
            UnifiedExactKeyIssuer.load(mdir)


def test_v34_r3_isodiff_provenance_and_finalist_roster_fail_closed(tmp_path: Path) -> None:
    """Retainer P1 #3: verify_isodiff_provenance and attach_isodiff_parquets fail closed on missing/tampered provenance or mismatched finalist roster."""
    import hashlib
    import json

    import pytest

    from casmi.specworld.clean_slim_issuer import (
        ISODIFF_VERIFIED_PANELS,
        attach_isodiff_parquets,
        verify_isodiff_provenance,
    )

    df, _, _ = _make_synthetic_slate(n_queries=6, seed=146)
    iso_dir = tmp_path / "isodiff_scores"
    iso_dir.mkdir()
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"fake-isodiff-checkpoint-bytes")
    ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    slate_hashes: dict[str, str] = {}
    for panel in ISODIFF_VERIFIED_PANELS:
        pq = iso_dir / f"{panel}.parquet"
        pl.DataFrame(
            {
                "qid": df["qid"].cast(pl.Int64),
                "ik14": df["ik14"].cast(pl.String),
                "isodiff_v3_delta": np.linspace(-1.0, 1.0, df.height),
                "isodiff_v3_score": np.linspace(-1.0, 1.0, df.height),
                "isodiff_v3_gate": np.full(df.height, 0.85),
            }
        ).write_parquet(pq)
        slate_hashes[panel] = hashlib.sha256(pq.read_bytes()).hexdigest()

    # 1. Missing provenance.json -> fails closed
    with pytest.raises(RuntimeError, match="missing provenance.json"):
        verify_isodiff_provenance(iso_dir)

    # 2. Valid provenance.json -> passes verify & attach
    prov_p = iso_dir / "provenance.json"
    prov = {
        "swapguard_passed": True,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": ckpt_sha,
        "per_slate_sha256": slate_hashes,
    }
    prov_p.write_text(json.dumps(prov))
    verified = verify_isodiff_provenance(iso_dir)
    assert verified["checkpoint_sha256"] == ckpt_sha
    attached = attach_isodiff_parquets(df, [iso_dir / "w1.parquet"], verify_provenance=True)
    assert "isodiff_v3_delta" in attached.columns

    # 2a. swapguard_passed missing or False -> fails closed
    for bad_sg in (False, None, "true"):
        prov_bad_sg = dict(prov)
        if bad_sg is None:
            prov_bad_sg.pop("swapguard_passed")
        else:
            prov_bad_sg["swapguard_passed"] = bad_sg
        prov_p.write_text(json.dumps(prov_bad_sg))
        with pytest.raises(RuntimeError, match="swapguard_passed=True"):
            verify_isodiff_provenance(iso_dir)
    prov_p.write_text(json.dumps(prov))

    # 2b. DB-only subset of a mixed Stage-A sidecar passes (>= 50% overlap), while wrong DB-only sidecar fails
    db_only_df = df.filter(pl.col("is_db"))
    attached_db = attach_isodiff_parquets(db_only_df, [iso_dir / "w1.parquet"], verify_provenance=True)
    assert "isodiff_v3_delta" in attached_db.columns

    # 3. Tampered checkpoint bytes -> fails closed
    ckpt.write_bytes(b"tampered-checkpoint-bytes")
    with pytest.raises(RuntimeError, match="checkpoint SHA-256 mismatch"):
        verify_isodiff_provenance(iso_dir)
    ckpt.write_bytes(b"fake-isodiff-checkpoint-bytes")

    # 4. Tampered parquet bytes -> fails closed
    bad_pq = iso_dir / "w1.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["ZZZ"], "isodiff_v3_delta": [0.1], "isodiff_v3_gate": [0.8]}).write_parquet(bad_pq)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_isodiff_provenance(iso_dir)

    # 5. Mismatched finalist roster -> fails closed even without provenance check
    mismatch_pq = tmp_path / "mismatch.parquet"
    pl.DataFrame(
        {
            "qid": df["qid"].cast(pl.Int64),
            "ik14": [f"WRONG_KEY_{i}" for i in range(df.height)],
            "isodiff_v3_delta": np.ones(df.height),
            "isodiff_v3_gate": np.full(df.height, 0.9),
        }
    ).write_parquet(mismatch_pq)
    with pytest.raises(ValueError, match="finalist-roster mismatch"):
        attach_isodiff_parquets(df, [mismatch_pq], verify_provenance=False)

    # 6. Zero overlapping qids -> fails closed
    disjoint_q_pq = tmp_path / "disjoint_q.parquet"
    pl.DataFrame(
        {
            "qid": [999999],
            "ik14": ["SOME_KEY"],
            "isodiff_v3_delta": [0.5],
            "isodiff_v3_gate": [0.9],
        }
    ).write_parquet(disjoint_q_pq)
    with pytest.raises(ValueError, match="zero overlapping qids"):
        attach_isodiff_parquets(df, [disjoint_q_pq], verify_provenance=False)

    # 6b. Partial qid coverage (only 1 of 6 target queries present) -> fails closed via qid_coverage denominator!
    first_q = int(df["qid"][0])
    partial_df = df.filter(pl.col("qid") == first_q)
    partial_pq = tmp_path / "partial_q.parquet"
    pl.DataFrame(
        {
            "qid": partial_df["qid"].cast(pl.Int64),
            "ik14": partial_df["ik14"].cast(pl.String),
            "isodiff_v3_delta": np.ones(partial_df.height),
            "isodiff_v3_gate": np.full(partial_df.height, 0.9),
        }
    ).write_parquet(partial_pq)
    with pytest.raises(ValueError, match="qid_coverage="):
        attach_isodiff_parquets(df, [partial_pq], verify_provenance=False)

    # 6c. All-zero isodiff_v3_gate with verify_provenance=True -> fails closed!
    zero_dir = tmp_path / "zero_iso"
    zero_dir.mkdir()
    z_hashes: dict[str, str] = {}
    for panel in ISODIFF_VERIFIED_PANELS:
        zpq = zero_dir / f"{panel}.parquet"
        pl.DataFrame(
            {
                "qid": df["qid"].cast(pl.Int64),
                "ik14": df["ik14"].cast(pl.String),
                "isodiff_v3_delta": np.zeros(df.height),
                "isodiff_v3_score": np.zeros(df.height),
                "isodiff_v3_gate": np.zeros(df.height),
            }
        ).write_parquet(zpq)
        z_hashes[panel] = hashlib.sha256(zpq.read_bytes()).hexdigest()
    (zero_dir / "provenance.json").write_text(
        json.dumps({"swapguard_passed": True, "checkpoint_path": str(ckpt), "checkpoint_sha256": ckpt_sha, "per_slate_sha256": z_hashes})
    )
    with pytest.raises(ValueError, match="zero active scored rows"):
        attach_isodiff_parquets(df, [zero_dir / "w1.parquet"], verify_provenance=True)

    # 7. Missing/unreadable checkpoint_path -> fails closed
    prov_missing_ckpt = dict(prov)
    prov_missing_ckpt["checkpoint_path"] = str(tmp_path / "does_not_exist.pt")
    prov_p.write_text(json.dumps(prov_missing_ckpt))
    with pytest.raises(RuntimeError, match="checkpoint_path is missing or unreadable"):
        verify_isodiff_provenance(iso_dir)

    # 8. issue_top25() with require_isodiff_provenance=True and no sidecar -> fails closed
    df_t, own_t, folds_t = _make_synthetic_slate(n_queries=15, seed=147)
    feats_t = extract_clean_slim_features(df_t, slim_engines=True)
    cfg_req = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True),
        require_isodiff_provenance=True,
        oof_it_phys=15,
        oof_it_full=15,
        oof_it_nd=15,
    )
    fm_t, _, _ = train_exact_key_fold(feats_t, own_t, folds_t, val_fold=0, cfg=cfg_req, workers=1, seed=147)
    iss_req = UnifiedExactKeyIssuer(cfg_req, [fm_t])
    with pytest.raises(ValueError, match="require_isodiff_provenance=True requires verified isodiff_parquets"):
        iss_req.issue_top25(df_t, k=10, isodiff_parquets=None)


def test_v34_r3_fixed_oof_boosting_rounds_independent_of_base_log() -> None:
    """Retainer P1 #1 (fcf19603): outer OOF base boosters use cfg.oof_it_* fixed deterministic rounds, never early-stopped base_log counts."""
    df, own, folds = _make_synthetic_slate(n_queries=15, seed=148)
    feats = extract_clean_slim_features(df, slim_engines=True)
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True),
        oof_it_phys=12,
        oof_it_full=12,
        oof_it_nd=12,
    )
    # Run once from scratch and once reusing precomputed_base_fold (where base_log has NO it_phys/it_full/it_nd!):
    # outer OOF predictions must be 0.0 ULP identical because both use fixed cfg.oof_it_*!
    fm1, _, oof1 = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=148)
    _, _, oof2 = train_exact_key_fold(
        feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=148, precomputed_base_fold=fm1.base_fold
    )
    for a, b in zip(oof1, oof2, strict=True):
        np.testing.assert_array_equal(a, b)


def test_v34_r4_live_vs_offline_serving_parity_su34_and_no_c1_in_u_full(tmp_path: Path) -> None:
    """Retainer P1 #1 (b018e3b6): live serve.py supports su34_* & c1_in_u_full=False with exact Top-25 parity vs offline Issuer v3.4_r4."""
    import csv

    from casmi.v15_clean.serve import _resolve_specuni_col_prefix, issue_v15_top25_and_submission

    assert _resolve_specuni_col_prefix(Path("runs/specuni/v34_zeroce_peakdiff_s2a/ema_stage2a.pt")) == "su34_"
    assert _resolve_specuni_col_prefix(Path("runs/specuni/v33_aliasclean/best.pt")) == "su33_"
    assert _resolve_specuni_col_prefix(Path("runs/specuni/v34_zeroce/best.pt"), "su33_") == "su33_"

    df, own, folds = _make_synthetic_slate(n_queries=15, seed=149)
    df_s = df.with_columns(
        pl.Series("su34_score", np.linspace(2.0, -1.0, df.height)),
        pl.Series("su34_s_duel", np.linspace(1.5, -1.5, df.height)),
        pl.Series("sdelta_score", np.linspace(1.0, -1.0, df.height)),
    )
    extra_cols = ("su34_score", "su34_s_duel", "sdelta_score")
    feats = extract_clean_slim_features(df_s, slim_engines=True, extra_physics_cols=extra_cols, c1_in_u_full=False)
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=extra_cols, c1_in_u_full=False),
        oof_it_phys=12,
        oof_it_full=12,
        oof_it_nd=12,
    )
    fm, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=149)
    iss = UnifiedExactKeyIssuer(cfg, [fm])
    mdir = tmp_path / "v34_r4_model"
    iss.save(mdir)

    # Offline top-25 predictions
    off_top25, _, _, _ = iss.issue_top25(df_s, k=25)
    off_by_q: dict[int, list[str]] = {}
    for (qv,), grp in off_top25.sort(["qid", "rank"]).group_by("qid", maintain_order=True):
        off_by_q[int(qv)] = [str(s) for s in grp["smiles"].to_list()]

    # Live serving entry point (`issue_v15_top25_and_submission`)
    qids = sorted(off_by_q.keys())
    qid_to_mid = {q: f"MOL_{q:04d}" for q in qids}
    sample_csv = tmp_path / "sample_submission.csv"
    with sample_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        for q in qids:
            w.writerow([qid_to_mid[q], "C"])
    out_csv = tmp_path / "submission.csv"
    rec = issue_v15_top25_and_submission(
        df_s,
        issuer_model_dir=mdir,
        sample_submission_path=sample_csv,
        out_csv=out_csv,
        qid_to_molecule_id=qid_to_mid,
        provenance={"test": True},
        shard_telemetry={},
    )
    assert rec["nan_scores"] == 0
    assert rec["duplicate_metric_keys"] == 0
    with out_csv.open("r", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    for mid, smis_str in rows:
        q = int(mid.split("_")[1])
        live_smis = smis_str.split(";")
        off_smis = off_by_q[q]
        assert live_smis[: len(off_smis)] == off_smis


def test_v34_r4_fail_closed_c1_override_and_input_provenance(tmp_path: Path) -> None:
    """Retainer P1 #2 (b018e3b6): missing C1 override dir/files fail closed, and SpecUni + C1 SHA-256 provenance is captured."""
    import hashlib
    import json

    import pytest

    from scripts.specworld.train_eval_exact_key_issuer import (
        _REQUIRED_C1_OVERRIDE_FILES,
        _collect_c1_override_provenance,
        _collect_extra_physics_provenance,
    )

    # 1. Missing C1 dir -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="--c1-scores-dir does not exist"):
        _collect_c1_override_provenance(tmp_path / "no_such_c1_dir")

    # 2. Incomplete C1 dir -> FileNotFoundError
    c1_dir = tmp_path / "c1_v6"
    c1_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="missing required C1 override parquet"):
        _collect_c1_override_provenance(c1_dir)

    # 3. Complete C1 dir + score_summary.json -> captures all 5 hashes + ckpt hash
    ckpt_p = tmp_path / "c1_best.pt"
    ckpt_p.write_bytes(b"c1-v6-ckpt")
    for _, fname in _REQUIRED_C1_OVERRIDE_FILES:
        pl.DataFrame({"qid": [1], "key": ["A"], "c1_prob": [0.5]}).write_parquet(c1_dir / fname)
    (c1_dir / "score_summary.json").write_text(json.dumps({"ckpt": str(ckpt_p)}))
    c1_prov = _collect_c1_override_provenance(c1_dir)
    assert set(c1_prov["per_slate_sha256"].keys()) == {"w1", "h1", "np500", "sg_right", "sg_perm"}
    assert c1_prov["checkpoint_sha256"] == hashlib.sha256(b"c1-v6-ckpt").hexdigest()

    # 4. Extra physics dir -> captures all 5 SpecUni hashes + su34_provenance.json
    ep_root = tmp_path / "su34_run"
    ep_dir = ep_root / "export"
    ep_dir.mkdir(parents=True)
    for panel in ("w1", "h1", "np500", "sg_right", "sg_perm"):
        pl.DataFrame({"qid": [1], "ik14": ["A"], "su34_score": [1.0]}).write_parquet(ep_dir / f"{panel}.parquet")
    (ep_root / "su34_provenance.json").write_text(json.dumps({"prefix": "su34_"}))
    ep_prov = _collect_extra_physics_provenance(ep_dir)
    assert set(ep_prov["per_slate_sha256"].keys()) == {"w1", "h1", "np500", "sg_right", "sg_perm"}
    assert ep_prov["su34_provenance.json"]["prefix"] == "su34_"


def test_v16_live_wiring_specuni_v34_isodiff_v3_fail_closed_and_parity(tmp_path: Path) -> None:
    """Retainer live-wiring (a4cb4ae3): SpecUni v34 + IsoDiff-v3 pinned digests, fail-closed missing/zero IsoDiff guard, and exact live-vs-offline Top-25 parity."""
    import csv

    import pytest

    from casmi.v15_clean.serve import PINNED_V15_CHECKPOINT_SHA256, issue_v15_top25_and_submission

    assert PINNED_V15_CHECKPOINT_SHA256["specuni_v34"].startswith("2b18863c")
    assert len(PINNED_V15_CHECKPOINT_SHA256["specuni_v34"]) == 64
    assert PINNED_V15_CHECKPOINT_SHA256["isodiff_v3"].startswith("9ac3f1d3")
    assert len(PINNED_V15_CHECKPOINT_SHA256["isodiff_v3"]) == 64

    df, own, folds = _make_synthetic_slate(n_queries=15, seed=150)
    df_full = df.with_columns(
        pl.Series("su34_score", np.linspace(2.0, -1.0, df.height)),
        pl.Series("su34_s_duel", np.linspace(1.5, -1.5, df.height)),
        pl.Series("sdelta_score", np.linspace(1.0, -1.0, df.height)),
        pl.Series("isodiff_v3_delta", np.linspace(-1.0, 1.5, df.height)),
        pl.Series("isodiff_v3_score", np.linspace(-1.5, 2.0, df.height)),
        pl.Series("isodiff_v3_gate", np.full(df.height, 0.88)),
    )
    extra_cols = ("su34_score", "su34_s_duel", "sdelta_score")
    feats = extract_clean_slim_features(df_full, slim_engines=True, extra_physics_cols=extra_cols, c1_in_u_full=False)
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=extra_cols, c1_in_u_full=False),
        require_isodiff_provenance=True,
        oof_it_phys=12,
        oof_it_full=12,
        oof_it_nd=12,
    )
    fm, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=150)
    iss = UnifiedExactKeyIssuer(cfg, [fm])
    mdir = tmp_path / "v16_model"
    iss.save(mdir)

    # 1. Offline Top-25 via issue_top25_from_components
    comp = iss.predict_components(feats)
    off_top25, _, _, _ = iss.issue_top25_from_components(feats, comp, k=25)
    off_by_q: dict[int, list[str]] = {}
    for (qv,), grp in off_top25.sort(["qid", "rank"]).group_by("qid", maintain_order=True):
        off_by_q[int(qv)] = [str(s) for s in grp["smiles"].to_list()]

    qids = sorted(off_by_q.keys())
    qid_to_mid = {q: f"MOL_{q:04d}" for q in qids}
    sample_csv = tmp_path / "sample_submission.csv"
    with sample_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        for q in qids:
            w.writerow([qid_to_mid[q], "C"])

    # 2. Fail-closed: missing isodiff_v3_* columns -> ValueError
    with pytest.raises(ValueError, match="missing columns"):
        issue_v15_top25_and_submission(
            df_full.drop("isodiff_v3_delta", "isodiff_v3_gate", "isodiff_v3_score"),
            issuer_model_dir=mdir,
            sample_submission_path=sample_csv,
            out_csv=tmp_path / "bad1.csv",
            qid_to_molecule_id=qid_to_mid,
            provenance={},
            shard_telemetry={},
        )

    # 3. Fail-closed: all-zero isodiff_v3_gate -> ValueError (both live & issue_top25_from_components)
    df_zero_iso = df_full.with_columns(pl.lit(0.0).alias("isodiff_v3_gate"), pl.lit(0.0).alias("isodiff_v3_delta"))
    with pytest.raises(ValueError, match="0 active isodiff_v3_gate"):
        issue_v15_top25_and_submission(
            df_zero_iso,
            issuer_model_dir=mdir,
            sample_submission_path=sample_csv,
            out_csv=tmp_path / "bad2.csv",
            qid_to_molecule_id=qid_to_mid,
            provenance={},
            shard_telemetry={},
        )
    feats_zero = extract_clean_slim_features(df_zero_iso, slim_engines=True, extra_physics_cols=extra_cols, c1_in_u_full=False)
    with pytest.raises(ValueError, match="0 active isodiff_gate"):
        iss.issue_top25_from_components(feats_zero, iss.predict_components(feats_zero), k=25)

    # 4. Live serving with active IsoDiff-v3 + SpecUni v34 + c1_in_u_full=False -> exact Top-25 parity!
    out_csv = tmp_path / "v16_sub.csv"
    rec = issue_v15_top25_and_submission(
        df_full,
        issuer_model_dir=mdir,
        sample_submission_path=sample_csv,
        out_csv=out_csv,
        qid_to_molecule_id=qid_to_mid,
        provenance={"v16": True},
        shard_telemetry={},
    )
    assert rec["nan_scores"] == 0
    assert rec["duplicate_metric_keys"] == 0
    with out_csv.open("r", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    for mid, smis_str in rows:
        q = int(mid.split("_")[1])
        live_smis = smis_str.split(";")
        off_smis = off_by_q[q]
        assert live_smis[: len(off_smis)] == off_smis


def test_v16_live_isodiff_v3_scorer_uncentered_parity_and_cli_forwarding(tmp_path: Path) -> None:
    """Retainer e9006a79 regression: exercise `_score_isodiff_v3_live` with real GatheredStore + build_full_spectra, verify exact uncentered `fwd6v2_lce_bilat + delta_score` parity, and verify launcher/Stage-B `--isodiff-v3-ckpt` forwarding."""
    import importlib.util

    import torch

    from casmi.e2s.kpack import GatheredStore, PackedSpectra
    from casmi.molstore import MolStore, mol_cache
    from casmi.spectra import SpectrumStore
    from casmi.v15_clean.serve import _score_isodiff_v3_live

    repo_root = Path(__file__).resolve().parents[1]
    s_spec = importlib.util.spec_from_file_location(
        "run_v15_stage_v16test",
        repo_root / "scripts/v15_clean/run_v15_stage.py",
    )
    assert s_spec is not None and s_spec.loader is not None
    sm = importlib.util.module_from_spec(s_spec)
    s_spec.loader.exec_module(sm)
    _make_cfg, build_parser = sm._make_cfg, sm.build_parser

    # 1. Build a minimal real SpectrumStore (2 scans) + MolStore (3 real SMILES)
    sp_dir = tmp_path / "spectra_store"
    sp_dir.mkdir(parents=True, exist_ok=True)
    scans = [
        {"mz": [50.0, 75.5, 100.1], "inten": [0.2, 0.8, 1.0], "pmz": 120.05, "ce": 20.0},
        {"mz": [45.0, 88.2], "inten": [0.4, 1.0], "pmz": 120.05, "ce": 40.0},
    ]
    mz_parts = [np.asarray(s["mz"], dtype=np.float32) for s in scans]
    in_parts = [np.asarray(s["inten"], dtype=np.float32) for s in scans]
    off = np.array([0, len(mz_parts[0]), len(mz_parts[0]) + len(mz_parts[1])], dtype=np.int64)
    (sp_dir / "adducts.txt").write_text("[M+H]+")
    np.save(sp_dir / "peak_off.npy", off)
    np.save(sp_dir / "mz.npy", np.concatenate(mz_parts))
    np.save(sp_dir / "intensity.npy", np.concatenate(in_parts))
    np.save(sp_dir / "ce.npy", np.array([s["ce"] for s in scans], dtype=np.float32))
    pl.DataFrame(
        {
            "spec_row": np.arange(2, dtype=np.int64),
            "spec_id": ["s0", "s1"],
            "mol_id": np.array([0, 1], dtype=np.int64),
            "precursor_mz": np.array([120.05, 120.05], dtype=np.float64),
            "adduct_id": np.zeros(2, dtype=np.int16),
            "lib_id": np.zeros(2, dtype=np.int8),
            "domain_id": np.zeros(2, dtype=np.int8),
            "mode": ["positive", "positive"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "lib": ["test", "test"],
            "high_res": [True, True],
            "n_peaks": [len(mz_parts[0]), len(mz_parts[1])],
        }
    ).write_parquet(sp_dir / "meta.parquet")
    store = SpectrumStore(sp_dir)

    smis = ["CCO", "CCN", "CCS"]
    mc = mol_cache(tmp_path / "mol_cache")
    mc.rows(smis, workers=1)
    ms = MolStore(mc)

    slate = pl.DataFrame(
        {
            "qid": [10, 10, 10, 20, 20],
            "ik14": ["IK_A", "IK_B", "IK_C", "IK_A", "IK_B"],
            "smiles": ["CCO", "CCN", "CCS", "CCO", "CCN"],
            "fwd6v2_lce_bilat": [3.5, 2.0, 1.25, -0.5, -1.75],
        }
    )
    qdf = pl.DataFrame({"qid": [10, 20], "spectra": [[0, 1], [1]]})

    class _MockScorer:
        def __init__(self) -> None:
            self.seen_types: tuple[type, type] | None = None

        def score_bags(self, gathered, packed_spectra, bags, max_k: int = 16):
            self.seen_types = (type(gathered), type(packed_spectra))
            out = []
            for mol_rows, _scan_slots in bags:
                k = len(mol_rows)
                deltas = np.linspace(0.4, -0.2, k, dtype=np.float64)
                # Deliberately return a centered `scores` array != base + delta to prove `_score_isodiff_v3_live` uses uncentered `fwd6v2_lce_bilat + delta`!
                out.append({"delta_score": deltas, "scores": np.zeros(k, dtype=np.float64), "gate": 0.91})
            return out

    mock = _MockScorer()
    iso_df, tel = _score_isodiff_v3_live(
        tmp_path / "iso.pt",
        tmp_path / "fwd.pt",
        slate,
        qdf,
        store,
        mc,
        ms,
        torch.device("cpu"),
        top_k=16,
        _scorer_override=mock,
    )
    assert mock.seen_types == (GatheredStore, PackedSpectra)
    assert tel["n_bags"] == 2
    assert tel["n_scored_rows"] == 5

    joined = iso_df.join(slate.select("qid", "ik14", "fwd6v2_lce_bilat"), on=["qid", "ik14"], how="inner")
    assert joined.height == 5
    np.testing.assert_array_equal(
        joined["isodiff_v3_score"].to_numpy(),
        joined["fwd6v2_lce_bilat"].to_numpy() + joined["isodiff_v3_delta"].to_numpy(),
    )
    np.testing.assert_allclose(joined["isodiff_v3_gate"].to_numpy(), 0.91, atol=0.0, rtol=0.0)

    # 2. Verify Kaggle launcher `_build_v15_stage_cmd` and `run_v15_stage` CLI forward `--isodiff-v3-ckpt` & `specuni_relpath`
    repo_root = Path(__file__).resolve().parents[1]
    k_spec = importlib.util.spec_from_file_location(
        "casmi_arm_v15_clean_5eng_v16test",
        repo_root / "kaggle/v15_clean_5eng/casmi_arm_v15_clean_5eng.py",
    )
    assert k_spec is not None and k_spec.loader is not None
    km = importlib.util.module_from_spec(k_spec)
    k_spec.loader.exec_module(km)

    v15_root = tmp_path / "v15_bundle"
    v7_root = tmp_path / "v7_bundle"
    v15_root.mkdir()
    v7_root.mkdir()
    header = {
        "run_stage_relpath": "scripts/v15_clean/run_v15_stage.py",
        "fwd6b_v2_relpath": "fwd6b_v2/best.pt",
        "specuni_v33_relpath": "specuni_v33/ema_stage2a.pt",
        "specuni_relpath": "specuni_v34/ema_stage2a.pt",
        "specdelta_v2_relpath": "specdelta_v2/best.pt",
        "e2e_v2_relpath": "e2e_v2/ema_fixed.pt",
        "c1_v6_relpath": "c1_v6/best.pt",
        "s1u_v5_relpath": "s1u_v5/best.pt",
        "s1u_adducts_relpath": "s1u_v5/adducts.json",
        "se3_relpath": "se3/best.pt",
        "se3_cache_relpath": "se3/cache",
        "c1_corpus_relpath": "c1_corpus",
        "curated_flags_relpath": "curated_flags.parquet",
        "issuer_model_relpath": "issuer",
        "isodiff_v3_relpath": "isodiff_v3/best.pt",
    }
    cmd = km._build_v15_stage_cmd(
        v15_root=v15_root,
        v7_root=v7_root,
        v15_header=header,
        writer_work=tmp_path / "writer_work",
        ranked=tmp_path / "ranked.parquet",
        queries=tmp_path / "queries.parquet",
        spectra_store=sp_dir,
        sample=tmp_path / "sub_sample.csv",
        out_csv=tmp_path / "sub.csv",
        out_receipt=tmp_path / "receipt.json",
        work_dir=tmp_path / "work",
        db_structures=None,
        devices="0,1",
        workers=2,
    )
    assert "--isodiff-v3-ckpt" in cmd
    iso_idx = cmd.index("--isodiff-v3-ckpt")
    assert cmd[iso_idx + 1] == str((v15_root / "isodiff_v3/best.pt").resolve())
    su_idx = cmd.index("--specuni-v33-ckpt")
    assert cmd[su_idx + 1] == str((v15_root / "specuni_v34/ema_stage2a.pt").resolve())

    # Parse through run_v15_stage.py CLI -> V15ServingConfig
    cli_args = cmd[2:]  # drop [sys.executable, stage_script]
    parsed = build_parser().parse_args(cli_args)
    serving_cfg = _make_cfg(parsed)
    assert serving_cfg.isodiff_v3_ckpt == (v15_root / "isodiff_v3/best.pt").resolve()
    assert serving_cfg.isodiff_top_k == 16
    assert serving_cfg.specuni_v33_ckpt == (v15_root / "specuni_v34/ema_stage2a.pt").resolve()


def test_isodiff_v3_scan_selector_filters_empty_before_16_cap(tmp_path: Path) -> None:
    """Retainer c6149ab5 P1: 17 scans (1 empty + 16 valid) must retain all 16 valid scans, matching replay."""
    import torch

    from casmi.isodiff_v3.infer_fwd6v2 import select_isodiff_scans
    from casmi.molstore import MolStore, mol_cache
    from casmi.spectra import SpectrumStore
    from casmi.v15_clean.serve import _score_isodiff_v3_live

    sp_dir = tmp_path / "spectra_17"
    sp_dir.mkdir(parents=True, exist_ok=True)
    # Scan 0 is empty (0 peaks); scans 1..16 are 16 valid scans
    mz_parts: list[np.ndarray] = [np.zeros(0, dtype=np.float32)]
    in_parts: list[np.ndarray] = [np.zeros(0, dtype=np.float32)]
    for i in range(1, 17):
        mz_parts.append(np.array([50.0 + i, 100.0 + i], dtype=np.float32))
        in_parts.append(np.array([0.5, 1.0], dtype=np.float32))
    off = np.zeros(18, dtype=np.int64)
    for i, m in enumerate(mz_parts):
        off[i + 1] = off[i] + len(m)
    (sp_dir / "adducts.txt").write_text("[M+H]+")
    np.save(sp_dir / "peak_off.npy", off)
    np.save(sp_dir / "mz.npy", np.concatenate(mz_parts))
    np.save(sp_dir / "intensity.npy", np.concatenate(in_parts))
    np.save(sp_dir / "ce.npy", np.array([float(10 + 2 * i) for i in range(17)], dtype=np.float32))
    pl.DataFrame(
        {
            "spec_row": np.arange(17, dtype=np.int64),
            "spec_id": [f"s{i}" for i in range(17)],
            "mol_id": np.zeros(17, dtype=np.int64),
            "precursor_mz": np.full(17, 150.05, dtype=np.float64),
            "adduct_id": np.zeros(17, dtype=np.int16),
            "lib_id": np.zeros(17, dtype=np.int8),
            "domain_id": np.zeros(17, dtype=np.int8),
            "mode": ["positive"] * 17,
            "adduct": ["[M+H]+"] * 17,
            "lib": ["test"] * 17,
            "high_res": [True] * 17,
            "n_peaks": [len(m) for m in mz_parts],
        }
    ).write_parquet(sp_dir / "meta.parquet")
    store = SpectrumStore(sp_dir)

    # Empty scan 0 and out-of-range 999 must be filtered BEFORE the 16-scan cap -> all 16 valid scans kept!
    sel = select_isodiff_scans([0, 999, *range(1, 17)], store, max_scans=16)
    assert sel == list(range(1, 17))
    assert len(sel) == 16

    # Verify `_score_isodiff_v3_live` forwards all 16 valid scan slots to the scorer
    mc = mol_cache(tmp_path / "mc17")
    mc.rows(["CCO", "CCN"], workers=1)
    ms = MolStore(mc)
    slate = pl.DataFrame(
        {
            "qid": [1, 1],
            "ik14": ["A", "B"],
            "smiles": ["CCO", "CCN"],
            "fwd6v2_lce_bilat": [2.0, 1.0],
        }
    )
    qdf = pl.DataFrame({"qid": [1], "spectra": [[0, *range(1, 17)]]})
    seen_n_scans: list[int] = []

    class _ScanCountScorer:
        def score_bags(self, gathered, packed_spectra, bags, max_k: int = 16):
            for _m, sc in bags:
                seen_n_scans.append(len(sc))
            return [{"delta_score": np.zeros(len(m), dtype=np.float64), "gate": 0.8} for m, _ in bags]

    _score_isodiff_v3_live(
        tmp_path / "iso.pt",
        tmp_path / "fwd.pt",
        slate,
        qdf,
        store,
        mc,
        ms,
        torch.device("cpu"),
        top_k=16,
        max_scans=16,
        _scorer_override=_ScanCountScorer(),
    )
    assert seen_n_scans == [16]


def test_apply_e2e_eq_partial_stagea_status2_live_tolerance_and_10pct_fail_closed(tmp_path: Path) -> None:
    """P0 #1 regression: live serving survives isolated `status=2` null E2E-eq rows without NaN, while failing closed if >10% are null or allow_partial_stagea=False."""
    import csv

    import pytest

    from casmi.specworld.clean_slim_issuer import _apply_e2e_eq
    from casmi.v15_clean.serve import issue_v15_top25_and_submission

    df, own, folds = _make_synthetic_slate(n_queries=12, seed=177)
    df_eq_base = df.with_columns(
        pl.col("e2e_score").cast(pl.Float64).alias("e2e_v10_eq_score"),
        pl.col("e2e_v2_score").cast(pl.Float64).alias("e2e_v2_eq_score"),
    )
    cfg = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, e2e_eq_mode="coalesce_sawri"),
        oof_it_phys=10,
        oof_it_full=10,
        oof_it_nd=10,
    )
    feats = extract_clean_slim_features(df_eq_base, slim_engines=True)
    fm, _, _ = train_exact_key_fold(feats, own, folds, val_fold=0, cfg=cfg, workers=1, seed=177)
    iss = UnifiedExactKeyIssuer(cfg, [fm])
    mdir = tmp_path / "e2e_partial_model"
    iss.save(mdir)

    # Inject 1 null `e2e_v10_eq_score` Stage-A candidate (simulating status=2 RDKit/graph failure)
    df_one_null = df_eq_base.with_row_index("_ri").with_columns(
        pl.when(pl.col("_ri") == 0).then(None).otherwise(pl.col("e2e_v10_eq_score")).alias("e2e_v10_eq_score"),
        pl.when(pl.col("_ri") == 0).then(None).otherwise(pl.col("e2e_v2_eq_score")).alias("e2e_v2_eq_score"),
    ).drop("_ri")

    # 1. Offline default `allow_partial_stagea=False` MUST still fail closed on 1 null
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        _apply_e2e_eq(df_one_null, mode="coalesce_sawri", context="offline_strict")

    # 2. `allow_partial_stagea=True` preserves finite `e2e_score` (never overwrites with null!)
    res_ok = _apply_e2e_eq(df_one_null, mode="coalesce_sawri", context="live_ok", allow_partial_stagea=True)
    assert res_ok["e2e_score"][0] is not None and np.isfinite(res_ok["e2e_score"][0])

    # 3. Live `issue_v15_top25_and_submission` succeeds with nan_scores == 0 and records n_null_e2e_eq_stagea == 1
    qids = sorted(df_one_null["qid"].unique().to_list())
    qid_to_mid = {int(q): f"MOL_{int(q):04d}" for q in qids}
    sample_csv = tmp_path / "sample.csv"
    with sample_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        for q in qids:
            w.writerow([qid_to_mid[int(q)], "C"])
    rec = issue_v15_top25_and_submission(
        df_one_null,
        issuer_model_dir=mdir,
        sample_submission_path=sample_csv,
        out_csv=tmp_path / "sub_ok.csv",
        qid_to_molecule_id=qid_to_mid,
        provenance={},
        shard_telemetry={},
    )
    assert rec["nan_scores"] == 0
    assert rec["n_null_e2e_eq_stagea"] == 1

    # 4. >10% null Stage-A rows MUST still fail closed even when allow_partial_stagea=True!
    n_null_bad = max(2, int(0.15 * df_eq_base.height))
    df_many_null = df_eq_base.with_row_index("_ri").with_columns(
        pl.when(pl.col("_ri") < n_null_bad).then(None).otherwise(pl.col("e2e_v10_eq_score")).alias("e2e_v10_eq_score"),
    ).drop("_ri")
    with pytest.raises(ValueError, match="allow_partial_stagea=True"):
        issue_v15_top25_and_submission(
            df_many_null,
            issuer_model_dir=mdir,
            sample_submission_path=sample_csv,
            out_csv=tmp_path / "sub_bad.csv",
            qid_to_molecule_id=qid_to_mid,
            provenance={},
            shard_telemetry={},
        )


def test_v17_dual_prefix_extra_physics_ingestion_and_resolution(tmp_path: Path) -> None:
    """v17: dual-column extra-physics parquet (su33_* + su35p1_* + sdelta_score) ingests all columns cleanly and resolves su35p1_s_duel first."""
    from casmi.specworld.clean_slim_issuer import attach_extra_physics_parquets
    from casmi.specworld.exact_key_issuer import _resolve_extra_sensor

    df, _, _ = _make_synthetic_slate(n_queries=6, seed=170)
    rng = np.random.default_rng(170)
    n = df.height
    dual_p = tmp_path / "dual_su33_su35p1.parquet"
    pl.DataFrame(
        {
            "qid": df["qid"],
            "ik14": df["ik14"],
            "su33_score": rng.normal(0.0, 1.0, size=n),
            "su33_ll_fwd": rng.normal(-2.0, 1.0, size=n),
            "su33_r_cross": rng.normal(1.0, 0.5, size=n),
            "su33_s_duel": rng.normal(0.0, 0.4, size=n),
            "su35p1_score": rng.normal(0.1, 1.0, size=n),
            "su35p1_ll_fwd": rng.normal(-2.0, 1.0, size=n),
            "su35p1_r_cross": rng.normal(0.9, 0.5, size=n),
            "su35p1_s_duel": rng.normal(0.2, 0.4, size=n),
            "sdelta_score": rng.normal(0.0, 1.0, size=n).astype(np.float32),
        }
    ).write_parquet(dual_p)

    df_enr, extra_cols = attach_extra_physics_parquets(df, [dual_p], slim_engines=True)
    expected = (
        "su33_score",
        "su33_ll_fwd",
        "su33_r_cross",
        "su33_s_duel",
        "su35p1_score",
        "su35p1_ll_fwd",
        "su35p1_r_cross",
        "su35p1_s_duel",
        "sdelta_score",
    )
    assert extra_cols == expected
    feats = extract_clean_slim_features(df_enr, slim_engines=True, extra_physics_cols=extra_cols)
    assert any("su33_score" in nm for nm in feats.phys_feat_names)
    assert any("su35p1_score" in nm for nm in feats.phys_feat_names)
    resolved = _resolve_extra_sensor(feats.fit_sensor_raws, "su31_s_duel")
    assert resolved is not None
    np.testing.assert_allclose(resolved, df_enr["su35p1_s_duel"].to_numpy(), rtol=0.0, atol=1e-12)


def test_v18_su36_prefix_extra_physics_ingestion_and_resolution(tmp_path: Path) -> None:
    """v18: su36_* extra-physics parquet ingests cleanly and resolves su36_s_duel ahead of su35p1_/su34_."""
    from casmi.specworld.clean_slim_issuer import attach_extra_physics_parquets
    from casmi.specworld.exact_key_issuer import _resolve_extra_sensor

    df, _, _ = _make_synthetic_slate(n_queries=6, seed=180)
    rng = np.random.default_rng(180)
    n = df.height
    su36_p = tmp_path / "su36_export.parquet"
    pl.DataFrame(
        {
            "qid": df["qid"],
            "ik14": df["ik14"],
            "su36_score": rng.normal(0.15, 1.0, size=n),
            "su36_ll_fwd": rng.normal(-2.0, 1.0, size=n),
            "su36_r_cross": rng.normal(0.95, 0.5, size=n),
            "su36_s_duel": rng.normal(0.25, 0.4, size=n),
            "sdelta_score": rng.normal(0.0, 1.0, size=n).astype(np.float32),
        }
    ).write_parquet(su36_p)

    df_enr, extra_cols = attach_extra_physics_parquets(df, [su36_p], slim_engines=True)
    expected = ("su36_score", "su36_ll_fwd", "su36_r_cross", "su36_s_duel", "sdelta_score")
    assert extra_cols == expected
    feats = extract_clean_slim_features(df_enr, slim_engines=True, extra_physics_cols=extra_cols)
    assert any("su36_score" in nm for nm in feats.phys_feat_names)
    resolved = _resolve_extra_sensor(feats.fit_sensor_raws, "su31_s_duel")
    assert resolved is not None
    np.testing.assert_allclose(resolved, df_enr["su36_s_duel"].to_numpy(), rtol=0.0, atol=1e-12)
