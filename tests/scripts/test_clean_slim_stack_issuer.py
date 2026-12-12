"""Unit tests for Clean Slim-Stack Open-Support Issuer v1 (Pillar 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.specworld.clean_slim_issuer import (
    DB_ABSENT_FEATURE_NAMES,
    SA_ARBITER_FEATURE_NAMES,
    CleanSlimFoldModel,
    CleanSlimIssuerConfig,
    CleanSlimStackIssuer,
    FitGateV2Model,
    RegularizedLogisticModel,
    _align_feature_matrix,
    attach_extra_physics_parquets,
    extract_clean_slim_features,
    flat_top_deadband,
    is_allowed_extra_physics_col,
)
from casmi.specworld.specmaster_issuer import (
    BANNED_LEGACY_AND_LEAK_COLUMNS,
    SCRAPPED_SLIM_ENGINE_COLUMNS,
    assert_clean_feature_names,
)


def _make_synthetic_slate(n_q: int = 4, n_db: int = 8, n_nd: int = 4, n_p2: int = 3, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for q in range(1, n_q + 1):
        for i in range(n_db):
            mk = f"Q{q}_DB_{i}"
            rows.append(
                {
                    "qid": q,
                    "metric_key": mk,
                    "ik14": mk,
                    "smiles": "CCO",
                    "formula": "C10H16O2" if i < n_db // 2 else "C10H18O",
                    "is_db": True,
                    "is_stagea": True,
                    "is_wri_stagea": False,
                    "is_edit_stagea": False,
                    "is_pass2_c3": False,
                    "is_gc_v3": False,
                    "is_multi_route": False,
                    "fwd6_lce_bilat": float(rng.normal(2.0, 1.5)),
                    "fwd6_explained": float(rng.uniform(0.3, 0.9)),
                    "e2e_score": float(rng.normal(1.5, 1.2)),
                    "e2e_v2_score": float(rng.normal(1.0, 1.0)),
                    "s1u_v5": float(rng.normal(15.0, 2.0)),
                    "fh_logp": float(-0.5 * (i % 3)),
                    "fh_prob": float(0.6 if i < n_db // 2 else 0.3),
                    "fh_rank": float(1 if i < n_db // 2 else 2),
                    "abs_ppm": float(rng.uniform(0.5, 4.0)),
                    "ana_lib_max": float(rng.uniform(0.1, 0.8)),
                    "ana_lib_cos_tan": float(rng.uniform(0.1, 0.7)),
                    "ana_uni_max": float(rng.uniform(0.1, 0.7)),
                    "c1_prob": 0.0,
                    "c1_max_n_matched": 0.0,
                    "c1_verified": False,
                    "pc_literature": float(rng.integers(0, 50)),
                    "pc_synonyms": float(rng.integers(0, 100)),
                    "pc_patents": float(rng.integers(0, 20)),
                    "pc_n_cids": float(rng.integers(1, 10)),
                    "coconut_organisms": float(rng.integers(0, 5)),
                    "lotus_organisms": float(rng.integers(0, 5)),
                    "in_coconut": bool(i % 2 == 0),
                    "in_lotus": bool(i % 3 == 0),
                    "in_hmdb": False,
                    "in_chebi": False,
                    "in_lipidmaps": False,
                    "in_npatlas": False,
                    "np_likeness": float(rng.normal(0.5, 1.0)),
                    "q": float(rng.normal(-5.0, 2.0)),
                    "pmi": float(rng.normal(1.0, 1.5)),
                    "prior": float(rng.normal(-6.0, 2.0)),
                    "n_routes": 1.0,
                    "guided_flag": 0.0,
                    # Banned legacy/leak columns present in raw slate (MUST be ignored!)
                    "s2": float(rng.normal(0.0, 5.0)),
                    "base_score": float(rng.normal(0.0, 5.0)),
                    "u_member": float(rng.normal(0.0, 5.0)),
                    "release": float(rng.normal(0.0, 5.0)),
                    "pc_sids": float(rng.integers(0, 1000)),
                    "in_library": True,
                    "fwd5_lce_bilat": float(rng.normal(0.0, 5.0)),
                    "tc_rag": float(rng.normal(0.0, 5.0)),
                }
            )
        for i in range(n_nd):
            mk = f"Q{q}_ND_{i}"
            rows.append(
                {
                    "qid": q,
                    "metric_key": mk,
                    "ik14": mk,
                    "smiles": "CCC",
                    "formula": "C10H16O2",
                    "is_db": False,
                    "is_stagea": True,
                    "is_wri_stagea": i % 2 == 0,
                    "is_edit_stagea": i % 2 == 1,
                    "is_pass2_c3": False,
                    "is_gc_v3": False,
                    "is_multi_route": False,
                    "fwd6_lce_bilat": float(rng.normal(1.0, 1.5)),
                    "fwd6_explained": float(rng.uniform(0.2, 0.8)),
                    "e2e_score": float(rng.normal(1.0, 1.2)),
                    "e2e_v2_score": float(rng.normal(0.8, 1.0)),
                    "s1u_v5": float(rng.normal(14.5, 2.0)),
                    "fh_logp": -0.2,
                    "fh_prob": 0.6,
                    "fh_rank": 1.0,
                    "abs_ppm": 1.5,
                    "ana_lib_max": 0.4,
                    "ana_lib_cos_tan": 0.3,
                    "ana_uni_max": 0.3,
                    "c1_prob": 0.0,
                    "c1_max_n_matched": 0.0,
                    "c1_verified": False,
                    "pc_literature": 0.0,
                    "pc_synonyms": 0.0,
                    "pc_patents": 0.0,
                    "pc_n_cids": 0.0,
                    "coconut_organisms": 0.0,
                    "lotus_organisms": 0.0,
                    "in_coconut": False,
                    "in_lotus": False,
                    "in_hmdb": False,
                    "in_chebi": False,
                    "in_lipidmaps": False,
                    "in_npatlas": False,
                    "np_likeness": 0.0,
                    "q": float(rng.normal(-4.0, 2.0)),
                    "pmi": float(rng.normal(1.5, 1.5)),
                    "prior": float(rng.normal(-5.5, 2.0)),
                    "n_routes": 1.0,
                    "guided_flag": 0.0,
                    "s2": 99.0,
                    "base_score": 99.0,
                    "u_member": 99.0,
                    "release": 99.0,
                    "pc_sids": 999.0,
                    "in_library": False,
                    "fwd5_lce_bilat": 99.0,
                    "tc_rag": 99.0,
                }
            )
        for i in range(n_p2):
            mk = f"Q{q}_P2_{i}"
            rows.append(
                {
                    "qid": q,
                    "metric_key": mk,
                    "ik14": mk,
                    "smiles": "CCCC",
                    "formula": "C10H16O2",
                    "is_db": False,
                    "is_stagea": False,
                    "is_wri_stagea": False,
                    "is_edit_stagea": False,
                    "is_pass2_c3": True,
                    "is_gc_v3": i == 0,
                    "is_multi_route": False,
                    "fwd6_lce_bilat": float(rng.normal(2.5, 1.0)) if i < n_p2 - 1 else float("nan"),
                    "fwd6_explained": float(rng.uniform(0.4, 0.9)) if i < n_p2 - 1 else float("nan"),
                    "e2e_score": float("nan"),
                    "e2e_v2_score": float("nan"),
                    "s1u_v5": float("nan"),
                    "fh_logp": -0.1,
                    "fh_prob": 0.6,
                    "fh_rank": 1.0,
                    "abs_ppm": 1.0,
                    "ana_lib_max": 0.5,
                    "ana_lib_cos_tan": 0.4,
                    "ana_uni_max": 0.4,
                    "c1_prob": 0.0,
                    "c1_max_n_matched": 0.0,
                    "c1_verified": False,
                    "pc_literature": 0.0,
                    "pc_synonyms": 0.0,
                    "pc_patents": 0.0,
                    "pc_n_cids": 0.0,
                    "coconut_organisms": 0.0,
                    "lotus_organisms": 0.0,
                    "in_coconut": False,
                    "in_lotus": False,
                    "in_hmdb": False,
                    "in_chebi": False,
                    "in_lipidmaps": False,
                    "in_npatlas": False,
                    "np_likeness": 0.0,
                    "q": float("nan"),
                    "pmi": float("nan"),
                    "prior": float("nan"),
                    "n_routes": 1.0,
                    "guided_flag": 0.0,
                    "s2": -99.0,
                    "base_score": -99.0,
                    "u_member": -99.0,
                    "release": -99.0,
                    "pc_sids": 0.0,
                    "in_library": False,
                    "fwd5_lce_bilat": -99.0,
                    "tc_rag": -99.0,
                }
            )
    return pl.DataFrame(rows)


class _DummyBooster:
    """Minimal deterministic booster stub for fast algebraic unit tests."""

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.weights


def _make_stub_issuer(feats, *, fg_bias: float = 5.0, abs_bias: float = 0.0) -> CleanSlimStackIssuer:
    cfg = CleanSlimIssuerConfig(slim_engines=True)
    w_phys = np.linspace(0.05, 0.25, feats.x_phys.shape[1])
    w_full = np.linspace(-0.20, 0.30, feats.x_full.shape[1])
    w_nd = np.linspace(0.02, 0.15, feats.x_nondb_sa.shape[1])
    fg_m = RegularizedLogisticModel(
        feature_names=feats.fit_feat_names,
        mu=np.zeros(15),
        sd=np.ones(15),
        coef=np.zeros(15),
        bias=fg_bias,
    )
    da_m = RegularizedLogisticModel(
        feature_names=DB_ABSENT_FEATURE_NAMES,
        mu=np.zeros(len(DB_ABSENT_FEATURE_NAMES)),
        sd=np.ones(len(DB_ABSENT_FEATURE_NAMES)),
        coef=np.zeros(len(DB_ABSENT_FEATURE_NAMES)),
        bias=abs_bias,
    )
    sa_m = RegularizedLogisticModel(
        feature_names=SA_ARBITER_FEATURE_NAMES,
        mu=np.zeros(len(SA_ARBITER_FEATURE_NAMES)),
        sd=np.ones(len(SA_ARBITER_FEATURE_NAMES)),
        coef=np.zeros(len(SA_ARBITER_FEATURE_NAMES)),
        bias=-1.0,
    )
    fm = CleanSlimFoldModel(
        fold=0,
        u_phys_booster=_DummyBooster(w_phys),  # type: ignore[arg-type]
        u_full_booster=_DummyBooster(w_full),  # type: ignore[arg-type]
        u_nondb_sa_booster=_DummyBooster(w_nd),  # type: ignore[arg-type]
        fit_gate_model=fg_m,
        db_absent_model=da_m,
        sa_arbiter_model=sa_m,
        sa_logit_shift=-0.8,
        sa_temp_db=0.70,
        sa_temp_nd=0.75,
        phys_feat_names=feats.phys_feat_names,
        full_feat_names=feats.full_feat_names,
        nondb_feat_names=feats.nondb_feat_names,
    )
    return CleanSlimStackIssuer(cfg, [fm])


def test_zero_banned_and_scrapped_columns() -> None:
    df = _make_synthetic_slate()
    feats = extract_clean_slim_features(df, slim_engines=True)
    for names in (feats.phys_feat_names, feats.full_feat_names, feats.nondb_feat_names):
        assert_clean_feature_names(names, slim_engines=True)
        for c in names:
            assert c not in BANNED_LEGACY_AND_LEAK_COLUMNS
            assert "pc_sids" not in c
            assert "in_library" not in c
            assert not any(c.startswith(s) for s in SCRAPPED_SLIM_ENGINE_COLUMNS)

    with pytest.raises(ValueError):
        assert_clean_feature_names(["fwd6_lce__z", "pc_sids"], slim_engines=True)
    with pytest.raises(ValueError):
        assert_clean_feature_names(["fwd6_lce__z", "in_library"], slim_engines=True)
    with pytest.raises(ValueError):
        assert_clean_feature_names(["fwd6_lce__z", "s2"], slim_engines=True)
    with pytest.raises(ValueError):
        assert_clean_feature_names(["fwd5_lce_bilat__z"], slim_engines=True)


def test_u_phys_zero_ulp_invariance_to_priors_and_legacy() -> None:
    df1 = _make_synthetic_slate(seed=11)
    df2 = df1.with_columns(
        (pl.col("pc_synonyms") * 100.0 + 500.0).alias("pc_synonyms"),
        (pl.col("pc_n_cids") * 50.0 + 25.0).alias("pc_n_cids"),
        (pl.col("pc_literature") * 10.0 + 99.0).alias("pc_literature"),
        (~pl.col("in_coconut")).alias("in_coconut"),
        (pl.col("q") * -3.0).alias("q"),
        (pl.col("s1u_v5") + 10.0).alias("s1u_v5"),
        (pl.col("ana_lib_max") * 0.1).alias("ana_lib_max"),
        pl.lit(0.99).alias("c1_prob"),
        pl.lit(5.0).alias("c1_max_n_matched"),
        pl.lit(True).alias("c1_verified"),
        (pl.col("s2") * -10.0).alias("s2"),
        (pl.col("base_score") * -10.0).alias("base_score"),
        (pl.col("u_member") * -10.0).alias("u_member"),
        (pl.col("pc_sids") + 12345.0).alias("pc_sids"),
        (pl.col("fwd5_lce_bilat") + 999.0).alias("fwd5_lce_bilat"),
    )
    f1 = extract_clean_slim_features(df1, slim_engines=True)
    f2 = extract_clean_slim_features(df2, slim_engines=True)
    # Exact 0.0 ULP bitwise equality on x_phys!
    np.testing.assert_array_equal(f1.x_phys, f2.x_phys)

    issuer = _make_stub_issuer(f1)
    c1 = issuer.predict_components(f1)
    c2 = issuer.predict_components(f2)
    np.testing.assert_array_equal(c1["u_phys"], c2["u_phys"])


def test_flat_top_deadband_and_algebraic_fit_gate_reduction() -> None:
    vals = np.array([0.0, 0.10, 0.15, 0.275, 0.40, 0.85, 1.0])
    out = flat_top_deadband(vals, lo=0.15, hi=0.40)
    assert out[0] == 0.0 and out[1] == 0.0 and out[2] == 0.0
    assert abs(out[3] - 0.5) < 1e-12
    assert out[4] == 1.0 and out[5] == 1.0 and out[6] == 1.0

    df = _make_synthetic_slate(seed=19)
    feats = extract_clean_slim_features(df, slim_engines=True)

    # SwapGuard null case: fit_gate <= 0.15 => fg_eff == 0.0 => score_db == u_phys (0.0 ULP!)
    issuer_off = _make_stub_issuer(feats, fg_bias=-8.0, abs_bias=-5.0)
    comp_off = issuer_off.predict_components(feats)
    assert float(comp_off["fg_eff"].max()) == 0.0
    np.testing.assert_array_equal(comp_off["score_db"], comp_off["u_phys"])

    # Issued scores on DB rows must equal u_phys identically and promote 0 C1 FPs
    df_c1 = df.with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.95).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(4.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(True).otherwise(False).alias("c1_verified"),
    )
    iss_off, _, sc_off, aud_off = issuer_off.issue_top25(df_c1, k=25)
    assert aud_off["c1_promoted_queries"] == 0
    db_mask = df_c1["is_db"].to_numpy()
    np.testing.assert_array_equal(sc_off[db_mask], comp_off["u_phys"][db_mask])
    assert iss_off.height > 0

    # Real spectrum case: fit_gate >= 0.40 => fg_eff == 1.0 => score_db == u_full (0.0 ULP!)
    issuer_on = _make_stub_issuer(feats, fg_bias=+8.0)
    comp_on = issuer_on.predict_components(feats)
    assert float(comp_on["fg_eff"].min()) == 1.0
    # On queries where prior_trust == 1.0, score_db == u_full identically (0.0 ULP!)
    for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
        if comp_on["prior_trust"][qi] == 1.0:
            idx = feats.q_order[b:e]
            np.testing.assert_array_equal(comp_on["score_db"][idx], comp_on["u_full"][idx])


def test_hard_p2_eligible_mask_c1_atomic_and_metric_key_dedupe() -> None:
    df = _make_synthetic_slate(n_q=2, n_db=6, n_nd=2, n_p2=3, seed=23)
    # Give Q1_DB_3 physics-consistent scores + verified high-confidence C1 match (must block Pass-2 & promote to Rank 1!)
    # Give Q2 an unverified C1 match (n_matched=1 < 2: must NOT promote!)
    df = df.with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(0.92).when(pl.col("metric_key") == "Q2_DB_2").then(0.95).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(3.0).when(pl.col("metric_key") == "Q2_DB_2").then(1.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(True).when(pl.col("metric_key") == "Q2_DB_2").then(True).otherwise(False).alias("c1_verified"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(10.0).otherwise(pl.col("fwd6_lce_bilat")).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(0.95).otherwise(pl.col("fwd6_explained")).alias("fwd6_explained"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(10.0).otherwise(pl.col("e2e_score")).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(10.0).otherwise(pl.col("e2e_v2_score")).alias("e2e_v2_score"),
    )
    # Duplicate one DB metric_key row to verify canonical dedupe BEFORE capping
    dup_row = df.filter(pl.col("metric_key") == "Q2_DB_0").with_columns(pl.lit(-5.0).alias("fwd6_lce_bilat"))
    df_dup = pl.concat([df, dup_row], how="vertical")

    feats = extract_clean_slim_features(df_dup, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0, abs_bias=+2.0)
    iss, _, _, aud = issuer.issue_top25(df_dup, k=25)

    # Atomic C1: Q1 promoted, Q2 NOT promoted (only 1 peak!)
    assert aud["c1_promoted_queries"] == 1
    q1_r1 = iss.filter((pl.col("qid") == 1) & (pl.col("rank") == 1))
    assert q1_r1["metric_key"].to_list() == ["Q1_DB_3"]
    # Hard p2_eligible mask: Q1 has verified C1 => ZERO Pass-2 rows in Q1 Top-25!
    q1_p2 = iss.filter((pl.col("qid") == 1) & pl.col("is_pass2"))
    assert q1_p2.height == 0
    # Pass-2 row with NaN physics (`Q2_P2_2`) MUST be excluded (`has_core_phys == False`)
    assert "Q2_P2_2" not in iss.filter(pl.col("qid") == 2)["metric_key"].to_list()
    # Canonical metric_key dedupe: Q2_DB_0 appears at most once
    q2_keys = iss.filter(pl.col("qid") == 2)["metric_key"].to_list()
    assert q2_keys.count("Q2_DB_0") == 1
    assert len(q2_keys) == len(set(q2_keys))

    # Physics veto check: a high-prob C1 FP with large u_phys deficit (gap > c1_hi_phys_veto_gap) MUST be vetoed!
    df_veto = _make_synthetic_slate(n_q=2, n_db=6, n_nd=2, n_p2=3, seed=23).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(0.95).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(10.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(True).otherwise(False).alias("c1_verified"),
    )
    feats_v = extract_clean_slim_features(df_veto, slim_engines=True)
    issuer_v = _make_stub_issuer(feats_v, fg_bias=+6.0, abs_bias=+2.0)
    _, _, _, aud_v = issuer_v.issue_top25(df_veto, k=25)
    assert aud_v["c1_promoted_queries"] == 0
    assert aud_v["c1_boosted_r1_queries"] == 0


def test_c1_boosted_r1_counts_tier2_flips_and_physics_veto_zeroes_boost() -> None:
    """Verify:
    1. A Tier-2 C1 boost (`c1_prob=0.70`, `phys_gap > c1_phys_confirm_gap` but `<= c1_hi_phys_veto_gap`)
       that pushes a candidate to Rank 1 is counted in `c1_boosted_r1_queries` (for SwapGuard `perm_c1_fp`).
    2. A physics-vetoed C1 candidate (`phys_gap > c1_hi_phys_veto_gap`) does not promote and reverts to `u_phys`.
    """
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=0, n_p2=0, seed=41)
    # Force Q1_DB_0 and Q1_DB_1 to nearly tie in physics (gap ~ 0.40, between confirm_gap=0.30 and veto_gap=1.25)
    df = df.with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0)
        .when(pl.col("metric_key") == "Q1_DB_1").then(4.9)
        .otherwise(-2.0).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.80)
        .when(pl.col("metric_key") == "Q1_DB_1").then(0.79)
        .otherwise(0.10).alias("fwd6_explained"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0)
        .when(pl.col("metric_key") == "Q1_DB_1").then(4.9)
        .otherwise(-2.0).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0)
        .when(pl.col("metric_key") == "Q1_DB_1").then(4.9)
        .otherwise(-2.0).alias("e2e_v2_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(0.70).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(5.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(True).otherwise(False).alias("c1_verified"),
    )
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0, abs_bias=-4.0)
    # Use c1_phys_confirm_thr=0.80 (>0.70) and large t2 boost so Q1_DB_1 flips Rank 1 purely via Tier-2 C1 boost
    object.__setattr__(
        issuer,
        "cfg",
        CleanSlimIssuerConfig(slim_engines=True, c1_phys_confirm_thr=0.80, c1_t2_boost=5.0),
    )
    iss, _, _, aud = issuer.issue_top25(df, k=25)
    r1_key = iss.filter(pl.col("rank") == 1)["metric_key"].to_list()[0]
    assert r1_key == "Q1_DB_1"
    assert aud["c1_promoted_queries"] == 0
    assert aud["c1_boosted_r1_queries"] == 1

    # Exact score tie-break flip: Q1_DB_A (lexicographically < Q1_DB_Z) starts below Q1_DB_Z,
    # and Tier-2 C1 boost raises Q1_DB_A into an EXACT score tie so it wins Rank 1 on metric_key order!
    df_tie = df.with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(pl.lit("Q1_DB_Z"))
        .when(pl.col("metric_key") == "Q1_DB_1").then(pl.lit("Q1_DB_A"))
        .otherwise(pl.col("metric_key")).alias("metric_key")
    )
    feats_t = extract_clean_slim_features(df_tie, slim_engines=True)
    issuer_t = _make_stub_issuer(feats_t, fg_bias=+6.0, abs_bias=-4.0)
    comp_t = issuer_t.predict_components(feats_t)
    s_z = float(comp_t["score_db"][df_tie["metric_key"].to_list().index("Q1_DB_Z")])
    s_a = float(comp_t["score_db"][df_tie["metric_key"].to_list().index("Q1_DB_A")])
    exact_tie_boost = max(0.0, s_z - s_a)
    object.__setattr__(
        issuer_t,
        "cfg",
        CleanSlimIssuerConfig(slim_engines=True, c1_phys_confirm_thr=0.80, c1_t2_boost=exact_tie_boost),
    )
    iss_t, _, _, aud_t = issuer_t.issue_top25(df_tie, k=25)
    assert iss_t.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_DB_A"
    assert aud_t["c1_boosted_r1_queries"] == 1

    # Zero tier-2 boost (`c1_t2_boost=0.0`) on an already Rank-1 candidate MUST NOT flag a C1 boost flip!
    df_z = df_tie.with_columns(pl.when(pl.col("metric_key") == "Q1_DB_A").then(8.0).otherwise(pl.col("fwd6_lce_bilat")).alias("fwd6_lce_bilat"))
    issuer_z = _make_stub_issuer(extract_clean_slim_features(df_z, slim_engines=True), fg_bias=+6.0, abs_bias=-4.0)
    object.__setattr__(issuer_z, "cfg", CleanSlimIssuerConfig(slim_engines=True, c1_phys_confirm_thr=0.80, c1_t2_boost=0.0))
    _, _, _, aud_z = issuer_z.issue_top25(df_z, k=25)
    assert aud_z["c1_boosted_r1_queries"] == 0

    # Indirect mixed-slate flip: Tier-2 boost on DB_1 lowers DB_0's log-softmax probability below an unboosted Pass-2 row!
    df_ind = _make_synthetic_slate(n_q=1, n_db=3, n_nd=0, n_p2=2, seed=53).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).when(pl.col("metric_key") == "Q1_DB_1").then(4.9).when(pl.col("metric_key") == "Q1_P2_0").then(5.5).otherwise(-5.0).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.80).when(pl.col("metric_key") == "Q1_DB_1").then(0.79).when(pl.col("metric_key") == "Q1_P2_0").then(0.85).otherwise(0.05).alias("fwd6_explained"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).when(pl.col("metric_key") == "Q1_DB_1").then(4.9).otherwise(-5.0).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).when(pl.col("metric_key") == "Q1_DB_1").then(4.9).otherwise(-5.0).alias("e2e_v2_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(0.70).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(5.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(True).otherwise(False).alias("c1_verified"),
    )
    feats_i = extract_clean_slim_features(df_ind, slim_engines=True)
    issuer_i = _make_stub_issuer(feats_i, fg_bias=+6.0, abs_bias=-0.30)
    comp_i = issuer_i.predict_components(feats_i)
    gap_i = max(0.0, float(comp_i["score_db"][0] - comp_i["score_db"][1]))
    # Without boost Q1_DB_0 is Rank 1; with Tier-2 boost on Q1_DB_1, DB log-softmax spreads mass and unboosted Q1_P2_0 wins Rank 1!
    object.__setattr__(issuer_i, "cfg", CleanSlimIssuerConfig(slim_engines=True, c1_phys_confirm_thr=0.80, c1_t2_boost=0.0, p2_max_pi=0.40))
    iss_i0, _, _, aud_i0 = issuer_i.issue_top25(df_ind, k=25)
    assert iss_i0.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_DB_0"
    assert aud_i0["c1_boosted_r1_queries"] == 0
    object.__setattr__(issuer_i, "cfg", CleanSlimIssuerConfig(slim_engines=True, c1_phys_confirm_thr=0.80, c1_t2_boost=gap_i * 0.99, p2_max_pi=0.40))
    iss_i1, _, _, aud_i1 = issuer_i.issue_top25(df_ind, k=25)
    assert iss_i1.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_P2_0"
    assert aud_i1["c1_boosted_r1_queries"] == 1

    # Stage-A + Pass-2 protection (Issuer v2.2): when Stage-A non-DB is present on a DB query (`fge > 0`),
    # Pass-2 is capped below `best_db_lp - 1e-3`, so a Tier-2 C1 boost on DB_1 cannot indirectly flip
    # Stage-A Rank-1 (`Q1_ND_0`) over to Pass-2 (`Q1_P2_0`).
    df_sa = _make_synthetic_slate(n_q=1, n_db=3, n_nd=1, n_p2=2, seed=61).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).when(pl.col("metric_key") == "Q1_DB_1").then(4.9).when(pl.col("metric_key") == "Q1_ND_0").then(8.0).when(pl.col("metric_key") == "Q1_P2_0").then(6.0).otherwise(-5.0).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.80).when(pl.col("metric_key") == "Q1_DB_1").then(0.79).when(pl.col("metric_key") == "Q1_ND_0").then(0.95).when(pl.col("metric_key") == "Q1_P2_0").then(0.90).otherwise(0.05).alias("fwd6_explained"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).when(pl.col("metric_key") == "Q1_DB_1").then(4.9).when(pl.col("metric_key") == "Q1_ND_0").then(8.0).otherwise(-5.0).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).when(pl.col("metric_key") == "Q1_DB_1").then(4.9).when(pl.col("metric_key") == "Q1_ND_0").then(8.0).otherwise(-5.0).alias("e2e_v2_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(0.70).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(5.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(True).otherwise(False).alias("c1_verified"),
    )
    feats_sa = extract_clean_slim_features(df_sa, slim_engines=True)
    issuer_sa = _make_stub_issuer(feats_sa, fg_bias=+6.0, abs_bias=+2.0)
    issuer_sa.folds[0].sa_arbiter_model.bias = 2.5
    comp_sa = issuer_sa.predict_components(feats_sa)
    gap_sa = max(0.0, float(comp_sa["score_db"][0] - comp_sa["score_db"][1]))
    jt_sa = float(comp_sa["u_nondb_sa"][3] - max(comp_sa["u_nondb_sa"][:3])) - 0.5
    object.__setattr__(issuer_sa, "cfg", CleanSlimIssuerConfig(slim_engines=True, c1_phys_confirm_thr=0.80, c1_t2_boost=0.0, sa_r1_jdiff_thr=jt_sa, sa_r1_pi_floor=0.10))
    iss_sa0, _, _, aud_sa0 = issuer_sa.issue_top25(df_sa, k=25)
    assert iss_sa0.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_ND_0"
    assert aud_sa0["c1_boosted_r1_queries"] == 0
    object.__setattr__(issuer_sa, "cfg", CleanSlimIssuerConfig(slim_engines=True, c1_phys_confirm_thr=0.80, c1_t2_boost=gap_sa * 0.99, sa_r1_jdiff_thr=jt_sa, sa_r1_pi_floor=0.10))
    iss_sa1, _, _, aud_sa1 = issuer_sa.issue_top25(df_sa, k=25)
    assert iss_sa1.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_ND_0"
    assert aud_sa1["c1_boosted_r1_queries"] == 0


def test_extra_physics_plugin_interface(tmp_path: Path) -> None:
    df = _make_synthetic_slate(n_q=2, n_db=4, n_nd=1, n_p2=0, seed=31)
    plug_p = tmp_path / "specmaster_phys_v1.parquet"
    pl.DataFrame(
        {
            "qid": df["qid"],
            "metric_key": df["metric_key"],
            "sm_phys_score": np.linspace(-1.0, 2.0, df.height),
            "s2": np.ones(df.height),  # banned: must be silently skipped by plugin loader
            "fwd5_lce_bilat": np.ones(df.height),  # scrapped: must be skipped in slim mode
        }
    ).write_parquet(plug_p)

    df_enr, attached = attach_extra_physics_parquets(df, [plug_p], slim_engines=True)
    assert attached == ("sm_phys_score",)
    feats = extract_clean_slim_features(df_enr, slim_engines=True, extra_physics_cols=attached)
    assert "sm_phys_score__z" in feats.phys_feat_names
    assert "sm_phys_score" in feats.fit_sensor_raws
    assert_clean_feature_names(feats.phys_feat_names, slim_engines=True)


def test_fit_gate_v2_wires_extra_physics_and_is_prior_invariant(tmp_path: Path) -> None:
    df = _make_synthetic_slate(n_q=10, n_db=6, n_nd=2, n_p2=0, seed=41)
    plug_p = tmp_path / "specuni_v31.parquet"
    pl.DataFrame(
        {
            "qid": df["qid"],
            "metric_key": df["metric_key"],
            "su31_phys": np.linspace(-2.0, 3.0, df.height),
        }
    ).write_parquet(plug_p)

    df_enr, attached = attach_extra_physics_parquets(df, [plug_p], slim_engines=True)
    assert attached == ("su31_phys",)
    feats = extract_clean_slim_features(df_enr, slim_engines=True, extra_physics_cols=attached)
    assert "plug_su31_phys" in feats.fit_sensor_raws

    fg = FitGateV2Model.fit_on_w1(
        feats,
        feats.is_db,
        np.ones(len(feats.unique_qids), dtype=np.bool_),
        q_lo=0.05,
        q_hi=0.20,
    )
    # FitGateV2Model uses strictly candidate-local base sensors (never rival-coupled plug-ins or ana_lib)
    assert "plug_su31_phys" not in fg.sensor_names
    assert "ana_lib" not in fg.sensor_names
    assert set(fg.sensor_names) <= {"s1u_v5", "e2e_v2", "fwd6_expl", "e2e_v10"}

    # JSON round-trip preserves exact j_max and fg_eff
    fg_rt = FitGateV2Model.from_dict(fg.to_dict())
    j1, e1 = fg.predict_fg_eff(feats)
    j2, e2 = fg_rt.predict_fg_eff(feats)
    np.testing.assert_array_equal(j1, j2)
    np.testing.assert_array_equal(e1, e2)

    # Zero-ULP invariance to priors and ana_lib (no prior-correlated SwapGuard leak!)
    df_pert = df_enr.with_columns(
        (pl.col("pc_synonyms") * 50.0 + 100.0).alias("pc_synonyms"),
        (pl.col("ana_lib_max") * 0.05).alias("ana_lib_max"),
    )
    feats_pert = extract_clean_slim_features(df_pert, slim_engines=True, extra_physics_cols=attached)
    j_pert, e_pert = fg.predict_fg_eff(feats_pert)
    np.testing.assert_array_equal(j1, j_pert)
    np.testing.assert_array_equal(e1, e_pert)


def test_fit_gate_v2_strict_training_mask_no_oof_leak() -> None:
    df = _make_synthetic_slate(n_q=8, n_db=6, n_nd=0, n_p2=0, seed=51)
    feats1 = extract_clean_slim_features(df, slim_engines=True)
    # Perturb held-out queries (qid >= 5) massively; training mask has ONLY 4 queries (< 20!)
    df_pert = df.with_columns(
        pl.when(pl.col("qid") >= 5).then(pl.col("s1u_v5") - 100.0).otherwise(pl.col("s1u_v5")).alias("s1u_v5"),
        pl.when(pl.col("qid") >= 5).then(pl.col("e2e_v2_score") - 100.0).otherwise(pl.col("e2e_v2_score")).alias("e2e_v2_score"),
    )
    feats2 = extract_clean_slim_features(df_pert, slim_engines=True)
    row_tr = feats1.is_db & (feats1.qids <= 4)
    q_tr = feats1.unique_qids <= 4
    fg1 = FitGateV2Model.fit_on_w1(feats1, row_tr, q_tr, q_lo=0.05, q_hi=0.25)
    fg2 = FitGateV2Model.fit_on_w1(feats2, row_tr, q_tr, q_lo=0.05, q_hi=0.25)
    assert fg1.deadband_lo == fg2.deadband_lo
    assert fg1.deadband_hi == fg2.deadband_hi
    assert fg1.q50 == fg2.q50
    assert fg1.scale == fg2.scale

    with pytest.raises(ValueError):
        FitGateV2Model.fit_on_w1(feats1, row_tr, np.zeros(len(feats1.unique_qids), dtype=np.bool_))


def test_plugin_strict_allowlist_and_serving_schema_alignment(tmp_path: Path) -> None:
    df = _make_synthetic_slate(n_q=2, n_db=4, n_nd=1, n_p2=0, seed=53)
    plug_p = tmp_path / "mixed_plugin.parquet"
    pl.DataFrame(
        {
            "qid": df["qid"],
            "metric_key": df["metric_key"],
            "su31_score": np.linspace(0.0, 1.0, df.height),
            "ana_lib_leak": np.ones(df.height),
            "n_routes": np.full(df.height, 99.0),
            "is_true": np.ones(df.height),
            "prior_custom": np.ones(df.height),
            "fwd6_lce_bilat": np.full(df.height, -999.0),  # must NOT overwrite built-in sensor!
            "s2": np.ones(df.height),
        }
    ).write_parquet(plug_p)

    df_enr, attached = attach_extra_physics_parquets(df, [plug_p], slim_engines=True)
    assert attached == ("su31_score",)
    assert not is_allowed_extra_physics_col("ana_lib_leak")
    assert not is_allowed_extra_physics_col("n_routes")
    assert not is_allowed_extra_physics_col("is_true")
    assert not is_allowed_extra_physics_col("prior_custom")
    assert not is_allowed_extra_physics_col("fwd6_lce_bilat")
    np.testing.assert_array_equal(df_enr["fwd6_lce_bilat"].to_numpy(), df["fwd6_lce_bilat"].to_numpy())

    # Serving guard: predict_components MUST fail closed if pre-extracted feats contain untrained extra_physics_cols!
    f_base = extract_clean_slim_features(df, slim_engines=True)
    issuer_base = _make_stub_issuer(f_base)
    f_extra = extract_clean_slim_features(df_enr, slim_engines=True, extra_physics_cols=attached)
    assert f_extra.x_phys.shape[1] > f_base.x_phys.shape[1]
    with pytest.raises(ValueError, match="extra_physics_cols mismatch"):
        issuer_base.predict_components(f_extra)
    # Direct feature-matrix alignment by persisted name still aligns cleanly when extra columns are present
    aligned = _align_feature_matrix(f_extra.x_phys, f_extra.phys_feat_names, f_base.phys_feat_names, context="test_align")
    assert aligned.shape == f_base.x_phys.shape

    # Fail-closed when a persisted feature column is missing
    with pytest.raises(ValueError, match="Missing required persisted feature"):
        _align_feature_matrix(f_base.x_phys, f_base.phys_feat_names, ("nonexistent_col",), context="test")


def test_u_phys_zero_ulp_invariance_to_catalogue_flags() -> None:
    df1 = _make_synthetic_slate(n_q=3, n_db=5, n_nd=3, n_p2=2, seed=61)
    df2 = df1.with_columns(
        (~pl.col("is_db")).alias("is_db"),
        (~pl.col("is_stagea")).alias("is_stagea"),
        (~pl.col("is_wri_stagea")).alias("is_wri_stagea"),
        (~pl.col("is_edit_stagea")).alias("is_edit_stagea"),
        (~pl.col("in_coconut")).alias("in_coconut"),
        (~pl.col("in_lotus")).alias("in_lotus"),
        (~pl.col("in_hmdb")).alias("in_hmdb"),
        (~pl.col("in_chebi")).alias("in_chebi"),
        (~pl.col("in_lipidmaps")).alias("in_lipidmaps"),
        (~pl.col("in_npatlas")).alias("in_npatlas"),
    )
    f1 = extract_clean_slim_features(df1, slim_engines=True)
    f2 = extract_clean_slim_features(df2, slim_engines=True)
    np.testing.assert_array_equal(f1.x_phys, f2.x_phys)

    issuer = _make_stub_issuer(f1)
    np.testing.assert_array_equal(issuer.predict_components(f1)["u_phys"], issuer.predict_components(f2)["u_phys"])


def test_fg_eff_zero_has_no_missingness_shortcut() -> None:
    df = _make_synthetic_slate(n_q=2, n_db=5, n_nd=2, n_p2=0, seed=67).with_columns(
        pl.lit(float("nan")).alias("e2e_score"),
        pl.lit(float("nan")).alias("s1u_v5"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.95).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(4.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(True).otherwise(False).alias("c1_verified"),
    )
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer_off = _make_stub_issuer(feats, fg_bias=-8.0)
    comp_off = issuer_off.predict_components(feats)
    _, _, sc_off, aud_off = issuer_off.issue_top25_from_components(feats, comp_off, k=25)
    assert aud_off["c1_promoted_queries"] == 0
    db_mask = df["is_db"].to_numpy()
    np.testing.assert_array_equal(sc_off[db_mask], comp_off["u_phys"][db_mask])


def test_stagea_empty_db_query_issues_all_candidates() -> None:
    df = _make_synthetic_slate(n_q=1, n_db=0, n_nd=4, n_p2=0, seed=71)
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0)

    iss, _, sc, _ = issuer.issue_top25(df, k=25)
    assert iss.height == 4
    assert sorted(iss["metric_key"].to_list()) == ["Q1_ND_0", "Q1_ND_1", "Q1_ND_2", "Q1_ND_3"]
    assert all(s > -5e5 for s in sc.tolist())

    iss_phys, _, _, _ = issuer.issue_top25(df, k=25, physics_only=True)
    assert iss_phys.height == 4


def test_deterministic_canonical_metric_key_tie_breaking() -> None:
    # 4 identical DB candidates with exact tied scores -> must sort by ascending metric_key regardless of input order
    base = _make_synthetic_slate(n_q=1, n_db=4, n_nd=0, n_p2=0, seed=79)
    # Make all numeric physics/prior features identical across the 4 rows so scores tie identically
    row0 = base.head(1)
    keys_a = ["KEY_D", "KEY_B", "KEY_C", "KEY_A"]
    keys_b = ["KEY_A", "KEY_C", "KEY_B", "KEY_D"]
    df_a = pl.concat([row0.with_columns(pl.lit(k).alias("metric_key"), pl.lit(k).alias("ik14")) for k in keys_a])
    df_b = pl.concat([row0.with_columns(pl.lit(k).alias("metric_key"), pl.lit(k).alias("ik14")) for k in keys_b])

    fa = extract_clean_slim_features(df_a, slim_engines=True)
    issuer = _make_stub_issuer(fa, fg_bias=+6.0)
    iss_a, _, _, _ = issuer.issue_top25(df_a, k=25)
    iss_b, _, _, _ = issuer.issue_top25(df_b, k=25)
    assert iss_a["metric_key"].to_list() == ["KEY_A", "KEY_B", "KEY_C", "KEY_D"]
    assert iss_b["metric_key"].to_list() == ["KEY_A", "KEY_B", "KEY_C", "KEY_D"]


def test_untrained_plugin_columns_zero_ulp_invariance(tmp_path: Path) -> None:
    # Forbidden substrings anywhere in the column name (case-insensitive!) must be rejected
    for bad_col in (
        "su31_s2_rank",
        "su31_S2_RANK",
        "SU31_Prior_V1",
        "su31_route",
        "su31_prior_v1",
        "su31_rank",
        "sm_phys_s2",
        "su31_ana_lib",
    ):
        assert not is_allowed_extra_physics_col(bad_col), f"Expected {bad_col} to be rejected"

    df = _make_synthetic_slate(n_q=3, n_db=6, n_nd=2, n_p2=0, seed=83)
    plug_p = tmp_path / "untrained_plug.parquet"
    pl.DataFrame(
        {
            "qid": df["qid"],
            "metric_key": df["metric_key"],
            "su31_score": np.linspace(-5.0, 5.0, df.height),
            "sm_phys_score": np.linspace(5.0, -5.0, df.height),
            "su31_s2_rank": np.ones(df.height),
        }
    ).write_parquet(plug_p)

    # Model trained WITHOUT extra_physics_cols must be 0.0 ULP invariant when untrained parquets are passed
    f_base = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(f_base, fg_bias=+6.0)
    iss1, _, sc1, _ = issuer.issue_top25(df, k=25)
    iss2, _, sc2, _ = issuer.issue_top25(df, k=25, extra_physics_parquets=[plug_p])
    np.testing.assert_array_equal(sc1, sc2)
    assert iss1["metric_key"].to_list() == iss2["metric_key"].to_list()

    # Model configured ONLY for `su31_score` must ignore serving-only `su30_norag` (0.0 ULP delta!)
    p_only = tmp_path / "su31_only.parquet"
    p_both = tmp_path / "su31_and_su30.parquet"
    su31_vals = np.linspace(-2.0, 2.0, df.height)
    pl.DataFrame({"qid": df["qid"], "metric_key": df["metric_key"], "su31_score": su31_vals}).write_parquet(p_only)
    pl.DataFrame(
        {
            "qid": df["qid"],
            "metric_key": df["metric_key"],
            "su31_score": su31_vals,
            "su30_norag": np.linspace(10.0, -10.0, df.height),
        }
    ).write_parquet(p_both)
    df_su31, att = attach_extra_physics_parquets(df, [p_only], slim_engines=True)
    f_su31 = extract_clean_slim_features(df_su31, slim_engines=True, extra_physics_cols=att)
    issuer_su31 = _make_stub_issuer(f_su31, fg_bias=+6.0)
    issuer_su31.cfg = CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=att)
    iss_a, _, sc_a, _ = issuer_su31.issue_top25(df, k=25, extra_physics_parquets=[p_only])
    iss_b, _, sc_b, _ = issuer_su31.issue_top25(df, k=25, extra_physics_parquets=[p_both])
    np.testing.assert_array_equal(sc_a, sc_b)
    assert iss_a["metric_key"].to_list() == iss_b["metric_key"].to_list()

    # Inline `su30_norag` / `su30_fwd` columns directly in input df must also have 0.0 ULP effect when untrained!
    df_inline = df.with_columns(
        pl.Series("su30_norag", np.linspace(10.0, -10.0, df.height)),
        pl.Series("su30_fwd", np.linspace(-8.0, 8.0, df.height)),
    )
    iss_inl, _, sc_inl, _ = issuer.issue_top25(df_inline, k=25)
    np.testing.assert_array_equal(sc1, sc_inl)
    assert iss1["metric_key"].to_list() == iss_inl["metric_key"].to_list()


def test_stagea_monotonic_cap_no_crowding_25db_80nd() -> None:
    df = _make_synthetic_slate(n_q=1, n_db=25, n_nd=80, n_p2=0, seed=89)
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0)

    # Construct components where DB has descending scores and 80 challengers have intermediate jdiff_q = 1.0
    # and high pi_sa_nondb = 0.90 so raw Bayesian lp_nd would exceed best_db_lp for multiple challengers
    n = len(feats.qids)
    u_phys = np.zeros(n, dtype=np.float64)
    u_full = np.zeros(n, dtype=np.float64)
    u_nd = np.zeros(n, dtype=np.float64)
    db_pos = np.flatnonzero(feats.is_db)
    nd_pos = np.flatnonzero((~feats.is_db) & feats.is_stagea)
    u_full[db_pos] = np.linspace(5.0, 0.2, len(db_pos))
    u_phys[db_pos] = u_full[db_pos]
    u_nd[db_pos] = np.linspace(2.0, 0.0, len(db_pos))
    # 80 narrow-spread challengers: max is 3.0 (jdiff_q = 3.0 - 2.0 = 1.0, in [0.85, 1.45)), spread only 0.02!
    u_nd[nd_pos] = np.linspace(3.0, 2.98, len(nd_pos))

    comp = {
        "u_phys": u_phys,
        "u_full": u_full,
        "u_nondb_sa": u_nd,
        "fit_gate": np.array([1.0]),
        "fg_eff": np.array([1.0]),
        "prior_trust": np.array([1.0]),
        "fg_row": np.ones(n),
        "score_db": u_full,
        "p_absent_db": np.array([0.5]),
        "p_sa_nondb": np.array([0.95]),
        "sa_temp_db": np.array([0.75]),
        "sa_temp_nd": np.array([0.50]),
    }
    iss, _, _, _ = issuer.issue_top25_from_components(feats, comp, k=25)
    assert iss.height == 25
    # Rank 1 must be DB, challengers must NOT tie at a flat ceiling, and at most 4 challengers may enter Top-25!
    assert bool(iss["is_db"][0]) is True
    nd_scores = iss.filter(~pl.col("is_db"))["score"].to_numpy()
    assert len(nd_scores) <= 4, f"Too many challengers crowded Top-25: {len(nd_scores)}"
    if len(nd_scores) >= 2:
        assert np.unique(np.round(nd_scores, 8)).size == len(nd_scores), "Challengers flattened into ties!"
    n_db_in_top25 = int(iss["is_db"].sum())
    assert n_db_in_top25 >= 21, f"DB ranks 2..25 were crowded out by narrow-spread challengers (only {n_db_in_top25}/25 DB)"

    # Reversing 80 tied challengers must select the EXACT same 4 keys via (-score, metric_key) tie-breaking!
    u_nd_tied = u_nd.copy()
    u_nd_tied[nd_pos] = 3.0
    comp_tied = dict(comp, u_nondb_sa=u_nd_tied)
    iss_t1, _, _, _ = issuer.issue_top25_from_components(feats, comp_tied, k=25)
    df_rev = pl.concat([df.filter(pl.col("is_db")), df.filter(~pl.col("is_db")).reverse()])
    feats_rev = extract_clean_slim_features(df_rev, slim_engines=True)
    iss_t2, _, _, _ = issuer.issue_top25_from_components(feats_rev, comp_tied, k=25)
    ch_t1 = iss_t1.filter(~pl.col("is_db"))["metric_key"].to_list()
    ch_t2 = iss_t2.filter(~pl.col("is_db"))["metric_key"].to_list()
    assert len(ch_t1) == 4 and ch_t1 == ch_t2


def test_terminal_swapguard_tie_aware_spearman() -> None:
    import importlib.util
    import math

    script_path = Path(__file__).resolve().parents[2] / "scripts/specworld/train_eval_clean_slim_issuer.py"
    spec = importlib.util.spec_from_file_location("train_eval_clean_slim_issuer_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _terminal_issued_median_rho = mod._terminal_issued_median_rho

    # Two disjoint Top-3 lists -> both have 3 tied missing keys (rank 26); tie-aware Spearman must be invariant to key names
    iss_r1 = pl.DataFrame({"qid": [1, 1, 1], "metric_key": ["A", "B", "C"], "rank": [1, 2, 3]})
    iss_p1 = pl.DataFrame({"qid": [1, 1, 1], "metric_key": ["D", "E", "F"], "rank": [1, 2, 3]})
    iss_r2 = pl.DataFrame({"qid": [1, 1, 1], "metric_key": ["Z", "Y", "X"], "rank": [1, 2, 3]})
    iss_p2 = pl.DataFrame({"qid": [1, 1, 1], "metric_key": ["C", "B", "A"], "rank": [1, 2, 3]})
    assert _terminal_issued_median_rho(iss_r1, iss_p1) == _terminal_issued_median_rho(iss_r2, iss_p2)

    # Zero comparable queries must return NaN (fail-closed), NEVER 0.0!
    empty_df = pl.DataFrame(schema={"qid": pl.Int64, "metric_key": pl.String, "rank": pl.Int32})
    assert math.isnan(_terminal_issued_median_rho(empty_df, empty_df))


def test_fit_gate_v21_whole_row_resampling_and_5x_duplication_invariance(tmp_path: Path) -> None:
    """Verify v2.1 FitGateV2Model joint whole-row resampling of non-truth W1 training DB decoys:
    1. Automatically lowers deadband when genuinely orthogonal extra physics sensors are attached.
    2. Duplicating sensors 5x (identical correlated copies) leaves deadband & gate activation
       UNCHANGED (proves cross-sensor correlations are preserved; independent resampling would shrink!).
    3. Strictly respects `row_decoy_tr_mask` (truth rows excluded from decoy null pool).
    """
    df = _make_synthetic_slate(n_q=12, n_db=8, n_nd=0, n_p2=0, seed=71)
    rng = np.random.default_rng(72)
    plug_p = tmp_path / "extra_5eng.parquet"
    pl.DataFrame(
        {
            "qid": df["qid"],
            "metric_key": df["metric_key"],
            "su31_score": rng.normal(0.0, 1.5, df.height),
            "su31_ll_fwd": rng.normal(-1.0, 1.5, df.height),
            "su31_r_cross": rng.normal(1.0, 1.2, df.height),
            "su31_s_duel": rng.normal(0.0, 1.0, df.height),
            "sdelta_score": rng.normal(5.0, 2.5, df.height),
        }
    ).write_parquet(plug_p)

    df_ext, attached = attach_extra_physics_parquets(df, [plug_p], slim_engines=True)
    feats_base = extract_clean_slim_features(df, slim_engines=True)
    feats_ext = extract_clean_slim_features(df_ext, slim_engines=True, extra_physics_cols=attached)

    q_tr = np.ones(len(feats_base.unique_qids), dtype=np.bool_)
    dec_mask = feats_base.is_db.copy()
    dec_mask[::8] = False  # exclude 1 truth row per query
    fg_base = FitGateV2Model.fit_on_w1(feats_base, feats_base.is_db, q_tr, row_decoy_tr_mask=dec_mask, seed=123)
    fg_ext = FitGateV2Model.fit_on_w1(feats_ext, feats_ext.is_db, q_tr, row_decoy_tr_mask=dec_mask, seed=123)
    fg_ext_2 = FitGateV2Model.fit_on_w1(feats_ext, feats_ext.is_db, q_tr, row_decoy_tr_mask=dec_mask, seed=123)

    assert fg_ext.deadband_lo == fg_ext_2.deadband_lo
    assert fg_ext.deadband_hi == fg_ext_2.deadband_hi
    # Orthogonal candidate-local `plug_su31_ll_fwd` lowers decoy null deadband while rival-coupled
    # `su31_score`, `su31_s_duel`, `su31_r_cross`, and `sdelta_score` are strictly excluded!
    assert fg_ext.deadband_lo < fg_base.deadband_lo
    assert fg_ext.deadband_hi < fg_base.deadband_hi
    assert (fg_ext.deadband_hi - fg_ext.deadband_lo) >= 0.25 - 1e-9

    # Duplicated correlated base sensors leave deadband & fg_eff unchanged under joint whole-row resampling
    s_raw = rng.normal(0.0, 1.5, df.height)
    feats_1x = extract_clean_slim_features(df, slim_engines=True)
    feats_1x.fit_sensor_raws = {"s1u_v5": s_raw.copy()}
    feats_4x = extract_clean_slim_features(df, slim_engines=True)
    feats_4x.fit_sensor_raws = {k: s_raw.copy() for k in ("s1u_v5", "e2e_v2", "fwd6_expl", "e2e_v10")}
    fg_1x = FitGateV2Model.fit_on_w1(feats_1x, feats_1x.is_db, q_tr, row_decoy_tr_mask=dec_mask, seed=123)
    fg_4x = FitGateV2Model.fit_on_w1(feats_4x, feats_4x.is_db, q_tr, row_decoy_tr_mask=dec_mask, seed=123)
    assert abs(fg_1x.deadband_lo - fg_4x.deadband_lo) < 1e-12
    assert abs(fg_1x.deadband_hi - fg_4x.deadband_hi) < 1e-12
    j1, e1 = fg_1x.predict_fg_eff(feats_1x)
    j4, e4 = fg_4x.predict_fg_eff(feats_4x)
    np.testing.assert_allclose(j1, j4, atol=1e-12)
    np.testing.assert_allclose(e1, e4, atol=1e-12)


def test_c1_zero_ulp_specdelta_isolation_and_physics_veto_reverts_to_u_phys(tmp_path: Path) -> None:
    """Verify v2.1 audit-clean C1 safeguards:
    1. `sdelta_x_no_c1` lives strictly in `x_full` ONLY (excluded from `x_phys` and `x_nondb_sa`).
    2. `u_phys_c1_safe` has exact 0.0 ULP SpecDelta isolation (0% of `u_phys_booster` and 0% of
       `plug_sdelta_score__z`), so arbitrary `sdelta_score` perturbations cannot affect C1 confirmation/veto.
    3. A physics-vetoed C1 candidate reverts its `score_db` cleanly to `u_phys` so it can NEVER
       ride C1 features in `u_full` to Rank 1 while bypassing `perm_c1_fp`.
    """
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=2, n_p2=0, seed=81)
    df = df.with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.92).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(4.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(True).otherwise(False).alias("c1_verified"),
    )
    # 1 & 2: Exact 0.0 ULP isolation of `u_phys_c1_safe` from extreme `sdelta_score` perturbations
    plug_a = tmp_path / "sdelta_a.parquet"
    plug_b = tmp_path / "sdelta_b.parquet"
    pl.DataFrame({"qid": df["qid"], "metric_key": df["metric_key"], "sdelta_score": [-50.0, 50.0, 0.0, 0.0, 0.0, 0.0]}).write_parquet(plug_a)
    pl.DataFrame({"qid": df["qid"], "metric_key": df["metric_key"], "sdelta_score": [50.0, -50.0, 10.0, -10.0, 5.0, -5.0]}).write_parquet(plug_b)
    df_a, att_a = attach_extra_physics_parquets(df, [plug_a], slim_engines=True)
    df_b, att_b = attach_extra_physics_parquets(df, [plug_b], slim_engines=True)
    feats_a = extract_clean_slim_features(df_a, slim_engines=True, extra_physics_cols=att_a)
    feats_b = extract_clean_slim_features(df_b, slim_engines=True, extra_physics_cols=att_b)
    assert "sdelta_x_no_c1" in feats_a.full_feat_names
    assert "sdelta_x_no_c1" not in feats_a.phys_feat_names
    assert "sdelta_x_no_c1" not in feats_a.nondb_feat_names

    issuer_sd = _make_stub_issuer(feats_a, fg_bias=+6.0, abs_bias=-4.0)
    object.__setattr__(issuer_sd, "cfg", CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=att_a))
    comp_a = issuer_sd.predict_components(feats_a)
    comp_b = issuer_sd.predict_components(feats_b)
    np.testing.assert_array_equal(comp_a["u_phys_c1_safe"], comp_b["u_phys_c1_safe"])

    # 3: Physics-vetoed C1 candidate MUST revert to `u_phys` (cannot ride `u_full` C1 features to R1!)
    comp_v = dict(comp_a)
    comp_v["u_phys"] = np.array([-2.0, 2.0, -1.0, -1.0, -3.0, -3.0], dtype=np.float64)
    comp_v["u_phys_c1_safe"] = np.array([-2.0, 2.0, -1.0, -1.0, -3.0, -3.0], dtype=np.float64)
    comp_v["u_full"] = np.array([5.0, 1.0, 0.0, 0.0, -3.0, -3.0], dtype=np.float64)
    comp_v["score_db"] = comp_v["u_full"].copy()
    comp_v["fg_eff"] = np.array([1.0], dtype=np.float64)
    iss_v, _, _, aud_v = issuer_sd.issue_top25_from_components(feats_a, comp_v, k=25)
    assert aud_v["c1_promoted_queries"] == 0
    assert aud_v["c1_boosted_r1_queries"] == 0
    assert iss_v.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_DB_1"


def test_terminal_swapguard_common_candidate_rho_and_coverage_floor() -> None:
    """Verify full-slate common-candidate Spearman rho catches identical rank order even when
    Top-25 issued sets are completely disjoint, and enforces `n_common_comparable >= max(10, 0.80 * n_total)`."""
    import importlib.util
    import math

    script_path = Path(__file__).resolve().parents[2] / "scripts/specworld/train_eval_clean_slim_issuer.py"
    spec = importlib.util.spec_from_file_location("train_eval_clean_slim_issuer_mod2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mix_r = pl.DataFrame({"qid": [1, 1, 1, 1], "metric_key": ["A", "B", "C", "D"]})
    mix_p = pl.DataFrame({"qid": [1, 1, 1, 1], "metric_key": ["A", "B", "C", "D"]})
    # Identical ordering on common candidates -> full-slate common rho MUST be +1.0!
    sc_r = np.array([4.0, 3.0, 2.0, 1.0])
    sc_p = np.array([40.0, 30.0, 20.0, 10.0])
    rho_c, n_c = mod._terminal_common_median_rho(mix_r, mix_p, sc_r, sc_p)
    assert rho_c == 1.0 and n_c == 1

    # Coverage floor: 1 comparable query out of 100 MUST FAIL even when rho == 0.0!
    assert not mod._terminal_swapguard_term_passed(
        perm_mix=0.05, med_rho_mix=-0.8, med_rho_common=0.0, n_common_comparable=1, n_total=100, perm_c1_fp=0
    )
    assert not mod._terminal_swapguard_term_passed(
        perm_mix=0.05, med_rho_mix=-0.8, med_rho_common=0.0, n_common_comparable=79, n_total=100, perm_c1_fp=0
    )
    assert mod._terminal_swapguard_term_passed(
        perm_mix=0.05, med_rho_mix=-0.8, med_rho_common=0.0, n_common_comparable=80, n_total=100, perm_c1_fp=0
    )

    # Disjoint Top-25 issued lists return (NaN, 0) for top25_common_rho
    iss_r = pl.DataFrame({"qid": [1, 1], "metric_key": ["A", "B"], "rank": [1, 2]})
    iss_p = pl.DataFrame({"qid": [1, 1], "metric_key": ["C", "D"], "rank": [1, 2]})
    rho_t25, n_t25 = mod._terminal_top25_common_median_rho(iss_r, iss_p)
    assert math.isnan(rho_t25) and n_t25 == 0
    rho_same, n_same = mod._terminal_top25_common_median_rho(iss_r, iss_r)
    assert rho_same == 1.0 and n_same == 1


def test_c1_counterfactual_catches_below_tier_learned_u_full_r1_flip() -> None:
    """Verify `_count_c1_counterfactual_r1_flips` catches a Rank-1 flip caused by a below-tier
    verified C1 feature (`c1_prob=0.10 < 0.65`, `c1_has_2peaks=1.0`) acting through `u_full`."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts/specworld/train_eval_clean_slim_issuer.py"
    spec = importlib.util.spec_from_file_location("train_eval_clean_slim_issuer_mod3", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=0, n_p2=0, seed=91).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).when(pl.col("metric_key") == "Q1_DB_1").then(4.0).otherwise(-2.0).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(0.10).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(3.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_1").then(True).otherwise(False).alias("c1_verified"),
    )
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0, abs_bias=-4.0)
    # Replace u_full booster with a stub that reads `c1_has_2peaks` (below-tier verified C1 feature!)
    idx_c1_2p = feats.full_feat_names.index("c1_has_2peaks")

    class _C1LearnedFullBooster:
        def predict(self, x: np.ndarray) -> np.ndarray:
            return 0.1 * x[:, 0].astype(np.float64) + 10.0 * x[:, idx_c1_2p].astype(np.float64)

    issuer.folds[0].u_full_booster = _C1LearnedFullBooster()
    iss_c1, _, _, aud_c1 = issuer.issue_top25(df, k=25)
    # Explicit tier-1/tier-2 counters are 0 (because c1_prob=0.10 < 0.65!), yet Rank-1 flipped to Q1_DB_1!
    assert aud_c1["c1_promoted_queries"] == 0
    assert aud_c1["c1_boosted_r1_queries"] == 0
    assert iss_c1.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_DB_1"
    # Exact C1-zeroed counterfactual MUST catch this learned C1 Rank-1 flip!
    assert mod._count_c1_counterfactual_r1_flips(issuer, df, iss_c1, k=25) == 1


def test_v22_arbitration_invariants() -> None:
    """Verify Issuer v2.2 arbitration invariants:
    1. `sa_low_ch_cap` caps Stage-A non-DB challengers above the DB tail when `jdiff_q < 0.85`.
    2. `prior_trust` stays 1.0 when `u_full` and `u_phys` agree at Rank 1.
    """
    df = _make_synthetic_slate(n_q=1, n_db=6, n_nd=10, n_p2=0, seed=101).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(8.0).otherwise(-1.0).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(8.0).otherwise(-1.0).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(8.0).otherwise(-1.0).alias("e2e_v2_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.0).otherwise(500.0).alias("pc_synonyms"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.0).otherwise(500.0).alias("pc_literature"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(False).otherwise(True).alias("in_coconut"),
    )
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0, abs_bias=-4.0)

    # 1. When u_full agrees with u_phys on Q1_DB_0, prior_trust MUST remain 1.0 even though Q1_DB_0 has bottom prior!
    class _AgreeFullBooster:
        def predict(self, x: np.ndarray) -> np.ndarray:
            out = np.zeros(len(x), dtype=np.float64)
            out[0] = 5.0
            return out

    issuer.folds[0].u_full_booster = _AgreeFullBooster()
    comp = issuer.predict_components(feats)
    assert float(comp["prior_trust"][0]) == 1.0

    # 2. With 10 Stage-A non-DB rows and jdiff_q < 0.85, at most sa_low_ch_cap (=4) stay above db_tail_floor!
    _, _, sc, _ = issuer.issue_top25_from_components(feats, comp, k=25)
    db_min = float(np.min(sc[feats.is_db]))
    nd_above_tail = int((sc[(~feats.is_db) & feats.is_stagea] > db_min - 0.5).sum())
    assert nd_above_tail <= issuer.cfg.sa_low_ch_cap


def test_v22_prior_trust_tiebreak_row_order_invariant() -> None:
    """Reversing 4 tied DB rows must leave `prior_trust` and Rank-1 `metric_key` bit-identical."""
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=0, n_p2=0, seed=111).with_columns(
        pl.when(pl.col("metric_key").is_in(["Q1_DB_0", "Q1_DB_1"])).then(6.0).otherwise(-2.0).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key").is_in(["Q1_DB_0", "Q1_DB_1"])).then(6.0).otherwise(-2.0).alias("e2e_score"),
        pl.when(pl.col("metric_key").is_in(["Q1_DB_0", "Q1_DB_1"])).then(6.0).otherwise(-2.0).alias("e2e_v2_score"),
        pl.when(pl.col("metric_key").is_in(["Q1_DB_0", "Q1_DB_1"])).then(18.0).otherwise(10.0).alias("s1u_v5"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.0).otherwise(500.0).alias("pc_synonyms"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.0).otherwise(500.0).alias("pc_literature"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(False).otherwise(True).alias("in_coconut"),
    )
    df_rev = df.reverse()
    feats_fwd = extract_clean_slim_features(df, slim_engines=True)
    feats_rev = extract_clean_slim_features(df_rev, slim_engines=True)

    # Constant u_full tie across all 4 DB rows so raw argmax would flip under reversal, while (-score, metric_key) stays identical!
    class _ConstFullBooster:
        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.zeros(len(x), dtype=np.float64)

    issuer_fwd = _make_stub_issuer(feats_fwd, fg_bias=+6.0, abs_bias=-4.0)
    issuer_rev = _make_stub_issuer(feats_rev, fg_bias=+6.0, abs_bias=-4.0)
    issuer_fwd.folds[0].u_full_booster = _ConstFullBooster()
    issuer_rev.folds[0].u_full_booster = _ConstFullBooster()

    comp_fwd = issuer_fwd.predict_components(feats_fwd)
    comp_rev = issuer_rev.predict_components(feats_rev)
    assert float(comp_fwd["prior_trust"][0]) == float(comp_rev["prior_trust"][0])

    iss_fwd, _, _, _ = issuer_fwd.issue_top25_from_components(feats_fwd, comp_fwd, k=25)
    iss_rev, _, _, _ = issuer_rev.issue_top25_from_components(feats_rev, comp_rev, k=25)
    assert iss_fwd.filter(pl.col("rank") == 1)["metric_key"].to_list() == iss_rev.filter(pl.col("rank") == 1)["metric_key"].to_list()

    # Duplicate-key swap invariance: two duplicate Q1_DB_0 rows with tied physics and different priors
    dup_hi = df.filter(pl.col("metric_key") == "Q1_DB_0").with_columns(pl.lit(800.0).alias("pc_synonyms"), pl.lit(True).alias("in_coconut"))
    df_dup_a = pl.concat([df, dup_hi], how="vertical")
    df_dup_b = pl.concat([dup_hi, df], how="vertical")
    fa, fb = extract_clean_slim_features(df_dup_a, slim_engines=True), extract_clean_slim_features(df_dup_b, slim_engines=True)
    ia, ib = _make_stub_issuer(fa, fg_bias=+6.0, abs_bias=-4.0), _make_stub_issuer(fb, fg_bias=+6.0, abs_bias=-4.0)
    ia.folds[0].u_full_booster, ib.folds[0].u_full_booster = _ConstFullBooster(), _ConstFullBooster()
    assert float(ia.predict_components(fa)["prior_trust"][0]) == float(ib.predict_components(fb)["prior_trust"][0])


def test_v22_pass2_tail_never_displaces_stagea_in_top25() -> None:
    """With 20 DB + 10 Stage-A + 5 zero-margin Pass-2 rows, Pass-2 tail must sit below BOTH DB and Stage-A."""
    df = _make_synthetic_slate(n_q=1, n_db=20, n_nd=10, n_p2=5, seed=121).with_columns(
        pl.when(pl.col("is_db")).then(3.0).when(pl.col("is_stagea")).then(1.5).otherwise(2.5).alias("fwd6_lce_bilat"),
        pl.when(pl.col("is_db")).then(0.75).when(pl.col("is_stagea")).then(0.60).otherwise(0.65).alias("fwd6_explained"),
    )
    feats = extract_clean_slim_features(df, slim_engines=True)
    # p_ab_q moderate (<0.72) so Pass-2 takes the tail branch while p2_elig is True!
    issuer = _make_stub_issuer(feats, fg_bias=+6.0, abs_bias=-0.2)
    comp = issuer.predict_components(feats)
    iss, _, sc, _ = issuer.issue_top25_from_components(feats, comp, k=25)

    p2_mask = feats.is_pass2
    sa_mask = (~feats.is_db) & feats.is_stagea
    assert float(np.max(sc[p2_mask])) < float(np.min(sc[feats.is_db]))
    assert float(np.max(sc[p2_mask])) < float(np.min(sc[sa_mask]))
    # Top-25 must contain all 20 DB + 5 Stage-A rows and 0 Pass-2 rows!
    assert int(iss["is_pass2"].sum()) == 0


def test_v22_duplicate_winning_db_row_bit_identical() -> None:
    """Duplicating the winning DB row on a serving slate with Pass-2 candidates must leave
    `issue_top25` ranks and scores bit-for-bit invariant (zero log(2) dilution or margin collapse)."""
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=0, n_p2=3, seed=131).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0)
        .when(pl.col("is_db")).then(1.0)
        .otherwise(4.5).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(0.85)
        .when(pl.col("is_db")).then(0.30)
        .otherwise(0.80).alias("fwd6_explained"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0)
        .when(pl.col("is_db")).then(0.5)
        .otherwise(0.0).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0)
        .when(pl.col("is_db")).then(0.5)
        .otherwise(0.0).alias("e2e_v2_score"),
    )
    dup_win = df.filter(pl.col("metric_key") == "Q1_DB_0")
    df_dup = pl.concat([df, dup_win], how="vertical")

    feats_base = extract_clean_slim_features(df, slim_engines=True)
    feats_dup = extract_clean_slim_features(df_dup, slim_engines=True)

    # Constant-per-row-feature booster so any difference comes purely from issuance / DB normalization / arbiter!
    class _FixedScoreBooster:
        def __init__(self, key_scores: dict[str, float], keys: list[str]) -> None:
            self._s = np.array([key_scores[k] for k in keys], dtype=np.float64)

        def predict(self, x: np.ndarray) -> np.ndarray:
            return self._s[: len(x)].copy()

    kmap = {"Q1_DB_0": 3.0, "Q1_DB_1": 0.5, "Q1_DB_2": 0.2, "Q1_DB_3": 0.0, "Q1_P2_0": 0.0, "Q1_P2_1": 0.0, "Q1_P2_2": 0.0}
    issuer_base = _make_stub_issuer(feats_base, fg_bias=+6.0, abs_bias=-0.10)
    issuer_dup = _make_stub_issuer(feats_dup, fg_bias=+6.0, abs_bias=-0.10)
    for iss_obj, f_obj in ((issuer_base, feats_base), (issuer_dup, feats_dup)):
        iss_obj.folds[0].u_phys_booster = _FixedScoreBooster(kmap, f_obj.metric_keys)
        iss_obj.folds[0].u_full_booster = _FixedScoreBooster(kmap, f_obj.metric_keys)
        # Give db_absent_model a strong negative weight on db_u_full_margin so margin collapse would trigger Pass-2!
        iss_obj.folds[0].db_absent_model.coef[0] = -2.5

    comp_base = issuer_base.predict_components(feats_base)
    comp_dup = issuer_dup.predict_components(feats_dup)
    assert float(comp_base["p_absent_db"][0]) == float(comp_dup["p_absent_db"][0])

    iss_base, _, _, _ = issuer_base.issue_top25_from_components(feats_base, comp_base, k=25)
    iss_dup, _, _, _ = issuer_dup.issue_top25_from_components(feats_dup, comp_dup, k=25)
    assert iss_base.filter(pl.col("rank") == 1)["metric_key"].to_list() == ["Q1_DB_0"]
    assert iss_base["metric_key"].to_list() == iss_dup["metric_key"].to_list()
    assert iss_base["rank"].to_list() == iss_dup["rank"].to_list()
    assert np.array_equal(iss_base["score"].to_numpy(), iss_dup["score"].to_numpy())


def test_v22_full_issue_top25_duplicate_nonwinning_winning_and_tautomer_db_invariant() -> None:
    """End-to-end `issue_top25(df)` (including query-relative feature transforms) must be
    bit-for-bit invariant to duplicating a NON-winning DB row, a WINNING DB row, or adding
    a weaker tautomer copy sharing the same canonical `metric_key`."""
    df = _make_synthetic_slate(n_q=1, n_db=6, n_nd=2, n_p2=2, seed=141)
    feats0 = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats0, fg_bias=+6.0, abs_bias=-0.5)
    iss_base, _, _, _ = issuer.issue_top25(df, k=25)
    win_key = iss_base.filter(pl.col("rank") == 1)["metric_key"].to_list()[0]
    lose_key = [k for k in df.filter(pl.col("is_db"))["metric_key"].to_list() if k != win_key][-1]

    # 1. Exact duplicate of a NON-winning DB row
    df_dup_lose = pl.concat([df, df.filter(pl.col("metric_key") == lose_key)], how="vertical")
    # 2. Exact duplicate of the WINNING DB row
    df_dup_win = pl.concat([df, df.filter(pl.col("metric_key") == win_key)], how="vertical")
    # 3. Tautomer copy sharing the same canonical metric_key (different SMILES, identical scores)
    taut_same = df.filter(pl.col("metric_key") == win_key).with_columns(pl.lit("CC(=O)O").alias("smiles"))
    df_dup_taut_same = pl.concat([df, taut_same], how="vertical")

    for df_var in (df_dup_lose, df_dup_win, df_dup_taut_same):
        iss_var, _, _, _ = issuer.issue_top25(df_var, k=25)
        assert iss_var["metric_key"].to_list() == iss_base["metric_key"].to_list()
        assert iss_var["rank"].to_list() == iss_base["rank"].to_list()
        assert np.array_equal(iss_var["score"].to_numpy(), iss_base["score"].to_numpy())

    # 4. Different-score tautomer copy is 100% order-invariant regardless of placement
    taut_diff = df.filter(pl.col("metric_key") == win_key).with_columns(
        (pl.col("fwd6_lce_bilat") - 1.5).alias("fwd6_lce_bilat"),
        (pl.col("e2e_score") - 1.5).alias("e2e_score"),
        pl.lit("CC(=O)O").alias("smiles"),
    )
    iss_ta, _, _, _ = issuer.issue_top25(pl.concat([df, taut_diff], how="vertical"), k=25)
    iss_tb, _, _, _ = issuer.issue_top25(pl.concat([taut_diff, df], how="vertical"), k=25)
    assert iss_ta["metric_key"].to_list() == iss_tb["metric_key"].to_list()
    assert iss_ta["rank"].to_list() == iss_tb["rank"].to_list()
    assert np.allclose(iss_ta["score"].to_numpy(), iss_tb["score"].to_numpy(), atol=1e-12, rtol=0.0)


def test_v22_extra_physics_rep_tiebreak_row_order_invariant() -> None:
    """Same-key rows tied on `(fwd6_lce, e2e, e2e_v2, s1u_v5)` but differing in `sdelta_score`
    must yield identical Rank 1, scores, and emitted SMILES under full row reversal."""
    df = _make_synthetic_slate(n_q=1, n_db=5, n_nd=0, n_p2=0, seed=151).with_columns(
        pl.Series("sdelta_score", [0.1, 0.2, 0.3, 0.4, 0.5], dtype=pl.Float64),
    )
    taut_hi_sd = df.filter(pl.col("metric_key") == "Q1_DB_0").with_columns(
        pl.lit(4.5).alias("sdelta_score"),
        pl.lit("CC(=O)C").alias("smiles"),
    )
    df_a = pl.concat([df, taut_hi_sd], how="vertical")
    df_b = df_a.reverse()

    fa = extract_clean_slim_features(df_a, slim_engines=True, extra_physics_cols=("sdelta_score",))
    fb = extract_clean_slim_features(df_b, slim_engines=True, extra_physics_cols=("sdelta_score",))
    issuer = _make_stub_issuer(fa, fg_bias=+6.0, abs_bias=-4.0)
    object.__setattr__(issuer, "cfg", CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=("sdelta_score",)))

    iss_a, _, _, _ = issuer.issue_top25_from_components(fa, issuer.predict_components(fa), k=25)
    iss_b, _, _, _ = issuer.issue_top25_from_components(fb, issuer.predict_components(fb), k=25)
    assert iss_a["metric_key"].to_list() == iss_b["metric_key"].to_list()
    assert iss_a["smiles"].to_list() == iss_b["smiles"].to_list()
    assert np.allclose(iss_a["score"].to_numpy(), iss_b["score"].to_numpy(), atol=1e-12, rtol=0.0)


def test_v22_keto_enol_tautomer_always_emits_stronger_smiles() -> None:
    """Reversing a keto/enol tautomer pair sharing `metric_key` must ALWAYS emit the stronger
    tautomer SMILES (never the weaker enol) at identical rank & score."""
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=0, n_p2=0, seed=161).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(pl.lit("CC(=O)C")).otherwise(pl.col("smiles")).alias("smiles"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).otherwise(0.0).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).otherwise(0.0).alias("e2e_score"),
    )
    enol = df.filter(pl.col("metric_key") == "Q1_DB_0").with_columns(
        pl.lit("CC(=C)O").alias("smiles"),
        pl.lit(1.0).alias("fwd6_lce_bilat"),
        pl.lit(1.0).alias("e2e_score"),
    )
    df_keto_first = pl.concat([df, enol], how="vertical")
    df_enol_first = pl.concat([enol, df], how="vertical")

    fk = extract_clean_slim_features(df_keto_first, slim_engines=True)

    # Monotone booster scoring keto (`fwd6_lce=5.0`) strictly higher than enol (`fwd6_lce=1.0`)
    idx_f6 = fk.full_feat_names.index("fwd6_lce__z")

    class _MonoF6Booster:
        def predict(self, x: np.ndarray) -> np.ndarray:
            return 2.0 * x[:, idx_f6].astype(np.float64)

    issuer = _make_stub_issuer(fk, fg_bias=+6.0, abs_bias=-4.0)
    issuer.folds[0].u_full_booster = _MonoF6Booster()

    iss_k, _, _, _ = issuer.issue_top25(df_keto_first, k=25)
    iss_e, _, _, _ = issuer.issue_top25(df_enol_first, k=25)
    assert iss_k.filter(pl.col("rank") == 1)["metric_key"].to_list() == ["Q1_DB_0"]
    assert iss_k.filter(pl.col("rank") == 1)["smiles"].to_list() == ["CC(=O)C"]
    assert iss_e.filter(pl.col("rank") == 1)["smiles"].to_list() == ["CC(=O)C"]
    assert iss_k["metric_key"].to_list() == iss_e["metric_key"].to_list()
    assert iss_k["smiles"].to_list() == iss_e["smiles"].to_list()
    assert np.allclose(iss_k["score"].to_numpy(), iss_e["score"].to_numpy(), atol=1e-12, rtol=0.0)


def test_v22_e2e_tta_rep_tiebreak_row_order_invariant() -> None:
    """Same-key rows differing ONLY in `e2e_tta_score`, reversed, must yield identical Rank 1 & SMILES."""
    df = _make_synthetic_slate(n_q=1, n_db=5, n_nd=0, n_p2=0, seed=171).with_columns(
        pl.Series("e2e_tta_score", [0.1, 0.2, 0.3, 0.4, 0.5], dtype=pl.Float64),
    )
    taut_hi_tta = df.filter(pl.col("metric_key") == "Q1_DB_0").with_columns(
        pl.lit(4.5).alias("e2e_tta_score"),
        pl.lit("CC(=O)C").alias("smiles"),
    )
    df_a = pl.concat([df, taut_hi_tta], how="vertical")
    df_b = df_a.reverse()

    fa = extract_clean_slim_features(df_a, slim_engines=True)
    fb = extract_clean_slim_features(df_b, slim_engines=True)
    issuer = _make_stub_issuer(fa, fg_bias=+6.0, abs_bias=-4.0)

    iss_a, _, _, _ = issuer.issue_top25_from_components(fa, issuer.predict_components(fa), k=25)
    iss_b, _, _, _ = issuer.issue_top25_from_components(fb, issuer.predict_components(fb), k=25)
    assert iss_a["metric_key"].to_list() == iss_b["metric_key"].to_list()
    assert iss_a["smiles"].to_list() == iss_b["smiles"].to_list()
    assert np.allclose(iss_a["score"].to_numpy(), iss_b["score"].to_numpy(), atol=1e-12, rtol=0.0)


def test_v22_c1_vetoed_enol_never_beats_nonvetoed_keto_smiles() -> None:
    """When a C1-vetoed enol has a higher pre-veto `score_db` than its non-vetoed keto
    counterpart sharing `metric_key`, final dedup MUST use post-veto `score_db` and ALWAYS
    emit the non-vetoed keto SMILES regardless of row order."""
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=0, n_p2=0, seed=181).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(pl.lit("CC(=O)C")).otherwise(pl.col("smiles")).alias("smiles"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).otherwise(-1.0).alias("fwd6_lce_bilat"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).otherwise(-1.0).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(5.0).otherwise(-1.0).alias("e2e_v2_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(18.0).otherwise(12.0).alias("s1u_v5"),
    )
    # Enol shares Q1_DB_0, has TERRIBLE physics (so phys_gap > 2.25 -> C1-vetoed!) + verified C1 flag
    vetoed_enol = df.filter(pl.col("metric_key") == "Q1_DB_0").with_columns(
        pl.lit("CC(=C)O").alias("smiles"),
        pl.lit(-10.0).alias("fwd6_lce_bilat"),
        pl.lit(-10.0).alias("e2e_score"),
        pl.lit(-10.0).alias("e2e_v2_score"),
        pl.lit(4.0).alias("s1u_v5"),
        pl.lit(0.90).alias("c1_prob"),
        pl.lit(5.0).alias("c1_max_n_matched"),
        pl.lit(True).alias("c1_verified"),
    )
    df_keto_first = pl.concat([df, vetoed_enol], how="vertical")
    df_enol_first = pl.concat([vetoed_enol, df], how="vertical")

    fk = extract_clean_slim_features(df_keto_first, slim_engines=True)
    idx_c1 = fk.full_feat_names.index("c1_has_2peaks")
    idx_f6 = fk.full_feat_names.index("fwd6_lce__z")

    # Pre-veto u_full gives vetoed_enol a HUGE score via c1_has_2peaks (+20.0), while keto gets +3.0;
    # post-veto, vetoed_enol reverts to u_phys (negative), so keto (+3.0) MUST win the emitted SMILES!
    class _C1BiasedFullBooster:
        def predict(self, x: np.ndarray) -> np.ndarray:
            return 2.0 * x[:, idx_f6].astype(np.float64) + 20.0 * x[:, idx_c1].astype(np.float64)

    issuer = _make_stub_issuer(fk, fg_bias=+6.0, abs_bias=-4.0)
    issuer.folds[0].u_full_booster = _C1BiasedFullBooster()

    iss_k, _, _, _ = issuer.issue_top25(df_keto_first, k=25)
    iss_e, _, _, _ = issuer.issue_top25(df_enol_first, k=25)
    assert iss_k.filter(pl.col("rank") == 1)["metric_key"].to_list() == ["Q1_DB_0"]
    assert iss_k.filter(pl.col("rank") == 1)["smiles"].to_list() == ["CC(=O)C"]
    assert iss_e.filter(pl.col("rank") == 1)["smiles"].to_list() == ["CC(=O)C"]
    assert iss_k["metric_key"].to_list() == iss_e["metric_key"].to_list()
    assert iss_k["smiles"].to_list() == iss_e["smiles"].to_list()
    assert np.allclose(iss_k["score"].to_numpy(), iss_e["score"].to_numpy(), atol=1e-12, rtol=0.0)


def test_v22_identical_physics_smiles_different_catalogue_row_order_invariant() -> None:
    """Reversing two rows with identical `metric_key`, identical physics, and identical SMILES
    differing ONLY in catalogue/prior counts must leave Rank 1, scores, and SMILES invariant."""
    df = _make_synthetic_slate(n_q=1, n_db=5, n_nd=0, n_p2=0, seed=191)
    dup_hi_prior = df.filter(pl.col("metric_key") == "Q1_DB_0").with_columns(
        pl.lit(5000.0).alias("pc_synonyms"),
        pl.lit(2000.0).alias("pc_literature"),
        pl.lit(500.0).alias("pc_n_cids"),
        pl.lit(True).alias("in_coconut"),
    )
    df_a = pl.concat([df, dup_hi_prior], how="vertical")
    df_b = df_a.reverse()

    fa = extract_clean_slim_features(df_a, slim_engines=True)
    issuer = _make_stub_issuer(fa, fg_bias=+6.0, abs_bias=-4.0)
    iss_a, _, _, _ = issuer.issue_top25(df_a, k=25)
    iss_b, _, _, _ = issuer.issue_top25(df_b, k=25)
    assert iss_a["metric_key"].to_list() == iss_b["metric_key"].to_list()
    assert iss_a["smiles"].to_list() == iss_b["smiles"].to_list()
    assert np.allclose(iss_a["score"].to_numpy(), iss_b["score"].to_numpy(), atol=1e-12, rtol=0.0)


def test_v22_identical_scores_smiles_different_formula_row_order_invariant() -> None:
    """Reversing two same-key, same-SMILES, same-score rows differing ONLY in `formula`
    (one non-empty, one empty/null) must leave Rank 1, scores, and SMILES invariant."""
    df = _make_synthetic_slate(n_q=1, n_db=5, n_nd=0, n_p2=0, seed=201)
    dup_empty_formula = df.filter(pl.col("metric_key") == "Q1_DB_0").with_columns(
        pl.lit("").alias("formula"),
    )
    df_a = pl.concat([df, dup_empty_formula], how="vertical")
    df_b = df_a.reverse()

    fa = extract_clean_slim_features(df_a, slim_engines=True)
    issuer = _make_stub_issuer(fa, fg_bias=+6.0, abs_bias=-4.0)
    iss_a, _, _, _ = issuer.issue_top25(df_a, k=25)
    iss_b, _, _, _ = issuer.issue_top25(df_b, k=25)
    assert iss_a["metric_key"].to_list() == iss_b["metric_key"].to_list()
    assert iss_a["smiles"].to_list() == iss_b["smiles"].to_list()
    assert np.allclose(iss_a["score"].to_numpy(), iss_b["score"].to_numpy(), atol=1e-12, rtol=0.0)


def test_v22_nested_list_column_ignored_cleanly() -> None:
    """Passing unused nested/temporal/binary columns (`List`, `Duration`, `Datetime`, `Date`,
    `Binary`, `Struct`) into `issue_top25` must never raise `InvalidOperationError` and must
    yield bit-identical output."""
    from datetime import date, datetime, timedelta

    df = _make_synthetic_slate(n_q=1, n_db=5, n_nd=1, n_p2=1, seed=211)
    n = df.height
    df_exotic = df.with_columns(
        pl.Series("spectra", [[1, 2, 3]] * n, dtype=pl.List(pl.Int64)),
        pl.Series("rt_dur", [timedelta(seconds=1)] * n, dtype=pl.Duration("ns")),
        pl.Series("acq_dt", [datetime(2026, 12, 6, 1, 2, 3)] * n),
        pl.Series("acq_date", [date(2026, 12, 6)] * n),
        pl.Series("raw_blob", [b"\x00\x01"] * n, dtype=pl.Binary),
        pl.Series("meta_struct", [{"a": 1, "b": "x"}] * n),
    )
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0, abs_bias=-4.0)

    iss_base, _, _, _ = issuer.issue_top25(df, k=25)
    iss_exotic, _, _, _ = issuer.issue_top25(df_exotic, k=25)
    assert iss_exotic["metric_key"].to_list() == iss_base["metric_key"].to_list()
    assert iss_exotic["smiles"].to_list() == iss_base["smiles"].to_list()
    assert np.array_equal(iss_exotic["score"].to_numpy(), iss_base["score"].to_numpy())


def test_v23_pure_physics_arbiter_zero_prior_leak_and_duplicate_invariance() -> None:
    """Verify v2.3 SA arbiter features contain ZERO prior/u_full columns, are 0.0 ULP invariant
    to arbitrary catalogue prior perturbations, and are bit-identical under SA_nd/DB duplication & reversal."""
    from casmi.specworld.clean_slim_issuer import SA_ARBITER_FEATURE_NAMES, build_query_arbiter_features

    assert "db_u_full_ent" not in SA_ARBITER_FEATURE_NAMES
    assert "db_u_full_margin" not in SA_ARBITER_FEATURE_NAMES
    assert "delta_u_phys" in SA_ARBITER_FEATURE_NAMES
    assert "delta_u_phys_ndtop" in SA_ARBITER_FEATURE_NAMES

    df = _make_synthetic_slate(n_q=2, n_db=6, n_nd=6, n_p2=0, seed=221)
    df_pri = df.with_columns(
        pl.lit(9999.0).alias("pc_synonyms"),
        pl.lit(9999.0).alias("pc_literature"),
        pl.lit(True).alias("in_coconut"),
    )
    f_base = extract_clean_slim_features(df, slim_engines=True)
    f_pri = extract_clean_slim_features(df_pri, slim_engines=True)
    rng = np.random.default_rng(222)
    up = rng.normal(0.0, 1.0, len(f_base.qids))
    uf = rng.normal(0.0, 1.0, len(f_base.qids))
    un = rng.normal(0.0, 1.0, len(f_base.qids))
    _, x_sa_base = build_query_arbiter_features(f_base, up, uf, un)
    _, x_sa_pri = build_query_arbiter_features(f_pri, up, uf + 10.0, un)
    np.testing.assert_array_equal(x_sa_base, x_sa_pri)

    # Duplicate winning SA_nd row + reverse entire slate -> bit-identical issued output
    dup_nd = df.filter(pl.col("metric_key") == "Q1_ND_0")
    df_dup = pl.concat([df, dup_nd], how="vertical")
    df_dup_rev = df_dup.reverse()
    issuer = _make_stub_issuer(f_base, fg_bias=+6.0, abs_bias=-4.0)
    iss_base, _, _, _ = issuer.issue_top25(df, k=25)
    iss_dup, _, _, _ = issuer.issue_top25(df_dup, k=25)
    iss_rev, _, _, _ = issuer.issue_top25(df_dup_rev, k=25)
    assert iss_base["metric_key"].to_list() == iss_dup["metric_key"].to_list() == iss_rev["metric_key"].to_list()
    assert np.allclose(iss_base["score"].to_numpy(), iss_dup["score"].to_numpy(), atol=1e-12, rtol=0.0)
    assert np.allclose(iss_base["score"].to_numpy(), iss_rev["score"].to_numpy(), atol=1e-12, rtol=0.0)


def test_v23_pure_physics_r1_guard_blocks_low_phys_allows_high_phys() -> None:
    """Verify v2.3 pure-physics R1 guard: when pi_eff >= sa_r1_pi_floor, an SA_edit candidate
    beating DB on pure physics takes Rank 1, whereas one losing on pure physics is capped below Rank 1."""
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=3, n_p2=0, seed=231)
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0, abs_bias=-4.0)
    comp = issuer.predict_components(feats)
    comp["fg_eff"] = np.array([1.0], dtype=np.float64)
    comp["p_sa_nondb"] = np.array([0.85], dtype=np.float64)
    comp["score_db"] = np.array([1.0, 0.2, 0.0, -0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    comp["u_nondb_sa"] = np.array([0.0, -0.5, -0.8, -1.0, 2.5, 0.2, -0.3], dtype=np.float64)

    # Case 1: SA_edit top candidate BEATS DB on pure physics (dp_top = +1.0 >= -0.15) -> wins Rank 1!
    comp_win = dict(comp)
    comp_win["u_phys"] = np.array([0.5, 0.0, -0.2, -0.5, 1.5, -0.3, -0.5], dtype=np.float64)
    comp_win["u_phys_c1_safe"] = comp_win["u_phys"].copy()
    iss_win, _, _, aud_win = issuer.issue_top25_from_components(feats, comp_win, k=25)
    assert aud_win["sa_nondb_r1_queries"] == 1
    assert iss_win.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_ND_0"

    # Case 2: SA_edit top candidate LOSES to DB on pure physics (dp_top = -1.5 < -0.15) -> blocked from Rank 1!
    comp_lose = dict(comp)
    comp_lose["u_phys"] = np.array([2.0, 0.0, -0.2, -0.5, 0.5, -0.3, -0.5], dtype=np.float64)
    comp_lose["u_phys_c1_safe"] = comp_lose["u_phys"].copy()
    iss_lose, _, _, aud_lose = issuer.issue_top25_from_components(feats, comp_lose, k=25)
    assert aud_lose["sa_nondb_r1_queries"] == 0
    assert iss_lose.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_DB_0"


def test_v23_su32_plugin_allowlist_and_nondb_raw_gaps_prior_free() -> None:
    """Verify `su32_*` is allowed as pure-physics plug-in and `x_nondb_sa` exposes prior-free raw gaps."""
    from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col

    assert is_allowed_extra_physics_col("su32_score")
    assert is_allowed_extra_physics_col("su32_ll_fwd")
    assert is_allowed_extra_physics_col("su32_r_cross")
    assert is_allowed_extra_physics_col("su32_s_duel")
    assert not is_allowed_extra_physics_col("su32_prior_leak")

    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=2, n_p2=0, seed=241)
    feats = extract_clean_slim_features(df, slim_engines=True)
    assert "fwd6_lce__rgap" in feats.nondb_feat_names
    assert "c2_q__rgap" in feats.nondb_feat_names
    assert not any(nm.startswith(("clean_prior_alg__", "log_pc_")) for nm in feats.nondb_feat_names)


def test_v23_single_row_r1_guard_blocks_enol_borrowing_keto_physics() -> None:
    """Verify P1 #2 single-row canonical Rank-1 guard: adding a weaker-`u_nd` physics-supported
    keto row of the SAME `metric_key` NEVER lets an unsupported (or low-physics) enol row
    borrow keto's physics to steal Rank 1."""
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=2, n_p2=0, seed=251)
    # Create a keto tautomer row sharing Q1_ND_0's metric_key with strong core physics
    keto_row = df.filter(pl.col("metric_key") == "Q1_ND_0").with_columns(
        pl.lit("KETO_SMILES").alias("smiles"),
        pl.lit(18.0).alias("s1u_v5"),
    )
    # Mark original Q1_ND_0 as an unsupported enol (NaN s1u_v5, no core physics)
    df_enol = df.with_columns(
        pl.when(pl.col("metric_key") == "Q1_ND_0").then(pl.lit("ENOL_SMILES")).otherwise(pl.col("smiles")).alias("smiles"),
        pl.when(pl.col("metric_key") == "Q1_ND_0").then(pl.lit(float("nan"))).otherwise(pl.col("s1u_v5")).alias("s1u_v5"),
    )
    df_both = pl.concat([df_enol, keto_row], how="vertical")
    feats = extract_clean_slim_features(df_both, slim_engines=True)
    issuer = _make_stub_issuer(feats, fg_bias=+6.0, abs_bias=-4.0)
    comp = issuer.predict_components(feats)
    comp["fg_eff"] = np.array([1.0], dtype=np.float64)
    comp["p_sa_nondb"] = np.array([0.85], dtype=np.float64)
    # Indices: 0..3 DB, 4 enol (Q1_ND_0), 5 Q1_ND_1, 6 keto (Q1_ND_0)
    comp["score_db"] = np.array([1.0, 0.2, 0.0, -0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    # Enol wins u_nd (0.90 over DB max 0.0 -> jdiff=0.90 < wri_jdiff_floor=1.20), keto is weaker (0.50)
    comp["u_nondb_sa"] = np.array([0.0, -0.5, -0.8, -1.0, 0.90, -0.3, 0.50], dtype=np.float64)
    # Keto has huge u_phys (+3.0 > DB max +1.0), enol has low u_phys (-2.0)
    comp["u_phys"] = np.array([1.0, 0.0, -0.2, -0.5, -2.0, -0.5, 3.0], dtype=np.float64)
    comp["u_phys_c1_safe"] = comp["u_phys"].copy()

    iss, _, _, aud = issuer.issue_top25_from_components(feats, comp, k=25)
    assert aud["sa_nondb_r1_queries"] == 0
    assert iss.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_DB_0"

    # Also verify row-reversal invariance of the single-row guard
    feats_rev = extract_clean_slim_features(df_both.reverse(), slim_engines=True)
    comp_rev = {
        k: (v[::-1] if isinstance(v, np.ndarray) and len(v) == len(feats.qids) else v)
        for k, v in comp.items()
    }
    iss_rev, _, _, aud_rev = issuer.issue_top25_from_components(feats_rev, comp_rev, k=25)
    assert aud_rev["sa_nondb_r1_queries"] == 0
    assert iss_rev.filter(pl.col("rank") == 1)["metric_key"].to_list()[0] == "Q1_DB_0"


def test_v23_r1_guard_tiebreak_phys_elig_row_order_invariant() -> None:
    """Verify P1 #2 tie-break invariance: reversing two same-key SA_nd rows tied on
    `(u_nondb_sa, u_phys, smiles)` where only one has finite `raw_s1u` MUST produce
    bit-identical Rank-1 decisions and scores."""
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=1, n_p2=0, seed=261)
    row_fin = df.filter(pl.col("metric_key") == "Q1_ND_0").with_columns(
        pl.lit("SAME_SMILES").alias("smiles"),
        pl.lit(18.0).alias("s1u_v5"),
    )
    row_nan = row_fin.with_columns(pl.lit(float("nan")).alias("s1u_v5"))
    df_db = df.filter(pl.col("is_db"))
    df_a = pl.concat([df_db, row_fin, row_nan], how="vertical")
    df_b = pl.concat([df_db, row_nan, row_fin], how="vertical")

    fa = extract_clean_slim_features(df_a, slim_engines=True)
    fb = extract_clean_slim_features(df_b, slim_engines=True)
    issuer = _make_stub_issuer(fa, fg_bias=+6.0, abs_bias=-4.0)

    comp = issuer.predict_components(fa)
    comp["fg_eff"] = np.array([1.0], dtype=np.float64)
    comp["p_sa_nondb"] = np.array([0.85], dtype=np.float64)
    # 0..3 DB, 4 & 5 same-key SA_nd tied on (u_nondb_sa=0.90, u_phys=2.0, smiles="SAME_SMILES")
    comp["score_db"] = np.array([1.0, 0.2, 0.0, -0.5, 0.0, 0.0], dtype=np.float64)
    comp["u_nondb_sa"] = np.array([0.0, -0.5, -0.8, -1.0, 0.90, 0.90], dtype=np.float64)
    comp["u_phys"] = np.array([1.0, 0.0, -0.2, -0.5, 2.0, 2.0], dtype=np.float64)
    comp["u_phys_c1_safe"] = comp["u_phys"].copy()

    iss_a, _, _, aud_a = issuer.issue_top25_from_components(fa, comp, k=25)
    iss_b, _, _, aud_b = issuer.issue_top25_from_components(fb, comp, k=25)
    assert aud_a["sa_nondb_r1_queries"] == aud_b["sa_nondb_r1_queries"] == 1
    assert iss_a["metric_key"].to_list() == iss_b["metric_key"].to_list()
    assert iss_a["smiles"].to_list() == iss_b["smiles"].to_list()
    assert np.array_equal(iss_a["score"].to_numpy(), iss_b["score"].to_numpy())


def test_fit_gate_v2_ignores_nondb_writer_rows_and_excludes_s_duel(tmp_path: Path) -> None:
    """Verify `FitGateV2Model` is strictly candidate-local & 0.0 ULP slate-independent:
    1. Uses ONLY the 4 candidate-local base sensors (`s1u_v5`, `e2e_v2`, `fwd6_expl`, `e2e_v10`),
       NEVER rival-coupled plug-ins (`su31_*`, `sdelta_*`).
    2. Mutating `SA_wri` rows, removing all `SA_wri` rows, or perturbing `su31_*`/`sdelta_*` on
       DB and non-DB rows causes exact 0.0 ULP change in `FitGateV2Model.predict_j_max`.
    """
    df = _make_synthetic_slate(n_q=6, n_db=6, n_nd=4, n_p2=0, seed=311).with_columns(
        pl.when(~pl.col("is_db")).then(pl.lit(True)).otherwise(pl.lit(False)).alias("is_wri_stagea"),
        pl.lit(False).alias("is_edit_stagea"),
    )
    plug = df.select(
        pl.col("qid"),
        pl.col("ik14"),
        pl.when(pl.col("is_db")).then(pl.lit(-5.0)).otherwise(pl.lit(15.0)).alias("su31_score"),
        pl.when(pl.col("is_db")).then(pl.lit(0.1)).otherwise(pl.lit(9.0)).alias("su31_r_cross"),
        pl.when(pl.col("is_db")).then(pl.lit(-3.0)).otherwise(pl.lit(4.0)).alias("su31_ll_fwd"),
        pl.when(pl.col("is_db")).then(pl.lit(-2.0)).otherwise(pl.lit(12.0)).alias("sdelta_score"),
        pl.when(pl.col("is_db")).then(pl.lit(0.5)).otherwise(pl.lit(5.0)).alias("su31_s_duel"),
    )
    plug_path = tmp_path / "plug.parquet"
    plug.write_parquet(plug_path)

    df_ext, ecols = attach_extra_physics_parquets(df, [plug_path], slim_engines=True)
    feats_with_wri = extract_clean_slim_features(df_ext, slim_engines=True, extra_physics_cols=ecols)
    q_tr = np.ones(len(feats_with_wri.unique_qids), dtype=np.bool_)
    fg = FitGateV2Model.fit_on_w1(feats_with_wri, feats_with_wri.is_db, q_tr, seed=7)

    assert set(fg.sensor_names) == {"s1u_v5", "e2e_v2", "fwd6_expl", "e2e_v10", "plug_su31_ll_fwd"}

    # 1. Corrupt SA_wri base & plug-in scores AND corrupt DB rival-coupled su31_score/s_duel/r_cross/sdelta_score -> 0.0 ULP identical!
    df_ext_hi = df_ext.with_columns(
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(999.0)).otherwise(pl.col("s1u_v5")).alias("s1u_v5"),
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(999.0)).otherwise(pl.col("su31_ll_fwd")).alias("su31_ll_fwd"),
        pl.lit(999.0).alias("su31_score"),
        pl.lit(999.0).alias("su31_s_duel"),
        pl.lit(999.0).alias("su31_r_cross"),
        pl.lit(999.0).alias("sdelta_score"),
    )
    feats_hi = extract_clean_slim_features(df_ext_hi, slim_engines=True, extra_physics_cols=ecols)
    j1 = fg.predict_j_max(feats_with_wri)
    j2 = fg.predict_j_max(feats_hi)
    assert np.array_equal(j1, j2)

    # 2. Drop ALL SA_wri rows completely -> 0.0 ULP identical!
    feats_no_wri = extract_clean_slim_features(
        df_ext.filter(~pl.col("is_wri_stagea")), slim_engines=True, extra_physics_cols=ecols
    )
    j3 = fg.predict_j_max(feats_no_wri)
    assert np.array_equal(j1, j3)


def test_fit_gate_v2_adding_sawri_rows_and_mixed_flags_zero_ulp() -> None:
    """Adding new `SA_wri` rows (even with extreme scores or `is_edit_stagea=True` accidentally set)
    MUST have exact 0.0 ULP effect on `FitGateV2Model.predict_j_max`."""
    df_base = _make_synthetic_slate(n_q=4, n_db=6, n_nd=0, n_p2=0, seed=333)
    f_base = extract_clean_slim_features(df_base, slim_engines=True)
    q_tr = np.ones(len(f_base.unique_qids), dtype=np.bool_)
    fg = FitGateV2Model.fit_on_w1(f_base, f_base.is_db, q_tr, seed=11)

    extra_wri = df_base.group_by("qid").head(2).with_columns(
        pl.lit(False).alias("is_db"),
        pl.lit(True).alias("is_stagea"),
        pl.lit(True).alias("is_wri_stagea"),
        pl.lit(True).alias("is_edit_stagea"),  # is_wri_stagea MUST still win exclusion!
        pl.lit(999.0).alias("s1u_v5"),
        pl.lit(999.0).alias("e2e_score"),
        (pl.col("metric_key") + "_WRI").alias("metric_key"),
        (pl.col("ik14") + "_W").alias("ik14"),
    )
    df_plus = pl.concat([df_base, extra_wri], how="vertical")
    f_plus = extract_clean_slim_features(df_plus, slim_engines=True)
    np.testing.assert_array_equal(fg.predict_j_max(f_base), fg.predict_j_max(f_plus))


def test_fit_gate_v2_writer_e2e_tta_mutation_zero_ulp_invariant() -> None:
    """Mutating ONLY `SA_wri` `e2e_tta_score` on a multi-query slate MUST cause exact
    0.0 ULP change in BOTH `FitGateV2Model.predict_j_max` and `q_fit_feats` across every query."""
    df = _make_synthetic_slate(n_q=6, n_db=6, n_nd=4, n_p2=0, seed=341).with_columns(
        pl.when(~pl.col("is_db")).then(pl.lit(True)).otherwise(pl.lit(False)).alias("is_wri_stagea"),
        pl.lit(False).alias("is_edit_stagea"),
        (pl.col("e2e_score") + 0.5).alias("e2e_tta_score"),
    )
    f1 = extract_clean_slim_features(df, slim_engines=True)
    fg = FitGateV2Model.fit_on_w1(f1, f1.is_db, np.ones(len(f1.unique_qids), dtype=np.bool_), seed=17)

    df_mut = df.with_columns(
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(500.0)).otherwise(pl.col("e2e_tta_score")).alias("e2e_tta_score")
    )
    f2 = extract_clean_slim_features(df_mut, slim_engines=True)
    np.testing.assert_array_equal(fg.predict_j_max(f1), fg.predict_j_max(f2))
    np.testing.assert_array_equal(f1.q_fit_feats, f2.q_fit_feats)


def test_fit_gate_v2_db_nan_stock_writer_tta_zero_ulp_invariant() -> None:
    """When DB rows have NaN stock scores (`e2e_v10=NaN`) and `SA_wri` rows have finite
    stock + mutated `e2e_tta_score`, `_db_anchored_centered_tta` MUST NEVER fall back to
    writer rows outside `anchor_mask` (exact 0.0 ULP invariance of `j_max` and `q_fit_feats`)."""
    df = _make_synthetic_slate(n_q=6, n_db=6, n_nd=4, n_p2=0, seed=347).with_columns(
        pl.when(~pl.col("is_db")).then(pl.lit(True)).otherwise(pl.lit(False)).alias("is_wri_stagea"),
        pl.lit(False).alias("is_edit_stagea"),
        pl.when(pl.col("is_db")).then(pl.lit(float("nan"))).otherwise(pl.col("e2e_score") + 1.0).alias("e2e_v10"),
        (pl.col("e2e_score") + 0.5).alias("e2e_tta_score"),
    )
    f1 = extract_clean_slim_features(df, slim_engines=True)
    fg = FitGateV2Model.fit_on_w1(f1, f1.is_db, np.ones(len(f1.unique_qids), dtype=np.bool_), seed=19)

    df_mut = df.with_columns(
        pl.when(pl.col("is_wri_stagea")).then(pl.lit(500.0)).otherwise(pl.col("e2e_tta_score")).alias("e2e_tta_score")
    )
    f2 = extract_clean_slim_features(df_mut, slim_engines=True)
    np.testing.assert_array_equal(fg.predict_j_max(f1), fg.predict_j_max(f2))
    np.testing.assert_array_equal(f1.q_fit_feats, f2.q_fit_feats)


def test_fit_gate_v2_removing_writer_finite_stock_zero_ulp_invariant() -> None:
    """When DB rows have NaN stock (`e2e_v10=NaN`) and `SA_wri` rows have finite stock,
    removing ALL `SA_wri` rows MUST leave `FitGateV2Model.predict_j_max` and `q_fit_feats`
    0.0 ULP identical (stock-vs-base branch choice strictly respects `anchor_mask`)."""
    df = _make_synthetic_slate(n_q=6, n_db=6, n_nd=4, n_p2=0, seed=353).with_columns(
        pl.when(~pl.col("is_db")).then(pl.lit(True)).otherwise(pl.lit(False)).alias("is_wri_stagea"),
        pl.lit(False).alias("is_edit_stagea"),
        pl.when(pl.col("is_db")).then(pl.lit(float("nan"))).otherwise(pl.col("e2e_score") + 2.0).alias("e2e_v10"),
        (pl.col("e2e_score") + 0.5).alias("e2e_tta_score"),
    )
    f_with = extract_clean_slim_features(df, slim_engines=True)
    fg = FitGateV2Model.fit_on_w1(f_with, f_with.is_db, np.ones(len(f_with.unique_qids), dtype=np.bool_), seed=23)

    f_no_wri = extract_clean_slim_features(df.filter(~pl.col("is_wri_stagea")), slim_engines=True)
    np.testing.assert_array_equal(fg.predict_j_max(f_with), fg.predict_j_max(f_no_wri))
    np.testing.assert_array_equal(f_with.q_fit_feats, f_no_wri.q_fit_feats)


def test_v23_sa_phys_elig_require_s1u_flag(tmp_path: Path) -> None:
    """Verify `sa_phys_elig_require_s1u=True` (default) vs `False` on an `SA_wri` row
    with finite `su31_score`/`sdelta_score` (`has_core_phys=True`) and `s1u_v5=NaN`."""
    df = _make_synthetic_slate(n_q=1, n_db=4, n_nd=1, n_p2=0, seed=321).with_columns(
        pl.when(~pl.col("is_db")).then(pl.lit(float("nan"))).otherwise(pl.col("s1u_v5")).alias("s1u_v5"),
    )
    plug = df.select(
        pl.col("qid"),
        pl.col("ik14"),
        pl.lit(3.0).alias("su31_score"),
        pl.lit(2.0).alias("sdelta_score"),
    )
    plug_path = tmp_path / "plug_wri.parquet"
    plug.write_parquet(plug_path)
    df_ext, ecols = attach_extra_physics_parquets(df, [plug_path], slim_engines=True)
    feats = extract_clean_slim_features(df_ext, slim_engines=True, extra_physics_cols=ecols)

    db_idx = np.flatnonzero(feats.is_db)
    nd_idx = np.flatnonzero((~feats.is_db) & feats.is_stagea)
    u_phys = np.where(feats.is_db, 1.0, 2.5)
    u_nd = np.where(feats.is_db, 0.0, 0.90)

    from casmi.specworld.clean_slim_issuer import _sa_nd_top_key_phys_margin

    hcp_req, dp_req = _sa_nd_top_key_phys_margin(feats, db_idx, nd_idx, u_phys, u_nd, require_s1u=True)
    hcp_free, dp_free = _sa_nd_top_key_phys_margin(feats, db_idx, nd_idx, u_phys, u_nd, require_s1u=False)
    assert hcp_req is False
    assert hcp_free is True
    assert dp_req == dp_free == 1.5


def test_fwd6v2_allowlist_and_substitute_preserves_pass2(tmp_path: Path) -> None:
    """Verify `fwd6v2_` prefix is allowlisted and `substitute_fwd6v2=True` replaces legacy
    `fwd6_lce_bilat`/`fwd6_explained` on Stage-A rows while coalescing Pass-2 rows and keeping
    `fwd6v2_lce_stock` as an extra physics column without duplicating substituted columns."""
    from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col

    assert is_allowed_extra_physics_col("fwd6v2_lce_bilat")
    assert is_allowed_extra_physics_col("fwd6v2_explained")
    assert is_allowed_extra_physics_col("fwd6v2_lce_stock")
    assert not is_allowed_extra_physics_col("fwd6v2_prior_rank")

    df = _make_synthetic_slate(n_q=2, n_db=3, n_nd=2, n_p2=2, seed=401)
    stagea = df.filter(pl.col("is_db") | pl.col("is_stagea"))
    plug = stagea.select(
        "qid",
        "ik14",
        pl.lit(9.25).alias("fwd6v2_lce_bilat"),
        pl.lit(0.88).alias("fwd6v2_explained"),
        pl.lit(8.50).alias("fwd6v2_lce_stock"),
        pl.lit(1.25).alias("su33_score"),
    )
    plug_path = tmp_path / "triple.parquet"
    plug.write_parquet(plug_path)

    # Without substitution: all 4 columns attached as extra physics
    df_add, cols_add = attach_extra_physics_parquets(df, [plug_path], slim_engines=True, substitute_fwd6v2=False)
    assert set(cols_add) == {"fwd6v2_lce_bilat", "fwd6v2_explained", "fwd6v2_lce_stock", "su33_score"}
    assert df_add.height == df.height

    # With substitution: legacy fwd6_lce_bilat & fwd6_explained replaced on Stage-A, preserved on Pass-2,
    # and only fwd6v2_lce_stock + su33_score remain in attached extra columns.
    df_sub, cols_sub = attach_extra_physics_parquets(df, [plug_path], slim_engines=True, substitute_fwd6v2=True)
    assert set(cols_sub) == {"fwd6v2_lce_stock", "su33_score"}
    assert "fwd6v2_lce_bilat" not in df_sub.columns
    assert "fwd6v2_explained" not in df_sub.columns

    sa_mask = (df_sub["is_db"] | df_sub["is_stagea"]).to_numpy()
    p2_mask = ~sa_mask
    np.testing.assert_allclose(df_sub["fwd6_lce_bilat"].to_numpy()[sa_mask], 9.25)
    np.testing.assert_allclose(df_sub["fwd6_explained"].to_numpy()[sa_mask], 0.88)
    np.testing.assert_array_equal(
        df_sub["fwd6_lce_bilat"].to_numpy()[p2_mask],
        df["fwd6_lce_bilat"].to_numpy()[p2_mask],
    )


def test_verify_sg_perm_vs_right_fail_closed() -> None:
    """Verify SwapGuard permutation diff check passes at >99% diff and fails closed on identical scores."""
    from scripts.specworld.score_equal_stagea_fwd6v2 import verify_sg_perm_vs_right

    r = pl.DataFrame({"qid": [1] * 200, "ik14": [f"K{i:03d}" for i in range(200)], "s": [float(i) for i in range(200)]})
    p_good = r.with_columns((pl.col("s") + 1.5).alias("s"))
    res = verify_sg_perm_vs_right(r, p_good, "s", min_diff_frac=0.99)
    assert res["diff_frac"] == 1.0
    assert res["n_common_rows"] == 200

    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        verify_sg_perm_vs_right(r, r, "s", min_diff_frac=0.99)


def test_score_fwd6v2_reuse_existing_fail_closed(tmp_path: Path) -> None:
    """P1 #1: Fail-closed cache reuse requires matching ckpt_sha256, sg_perm_donor_sha256, and live parquet SHA-256."""
    import json

    from scripts.specworld.score_equal_stagea_fwd6v2 import _can_reuse_existing_slate, _sha256_file

    scores_dir = tmp_path / "fwd6v2_scores"
    scores_dir.mkdir(parents=True)
    p = scores_dir / "h1.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["K1"], "fwd6v2_lce_bilat": [1.0]}).write_parquet(p)
    h_p = _sha256_file(p)

    # Missing provenance.json: False when reuse_existing=False, RuntimeError when reuse_existing=True
    assert not _can_reuse_existing_slate(tmp_path, "h1", p, ckpt_sha="ck1", sg_perm_sha="dn1", reuse_existing=False)
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _can_reuse_existing_slate(tmp_path, "h1", p, ckpt_sha="ck1", sg_perm_sha="dn1", reuse_existing=True)

    # Matching provenance.json -> True
    prov = {"ckpt_sha256": "ck1", "sg_perm_donor_sha256": "dn1", "per_slate_sha256": {"h1": h_p}}
    (tmp_path / "provenance.json").write_text(json.dumps(prov))
    assert _can_reuse_existing_slate(tmp_path, "h1", p, ckpt_sha="ck1", sg_perm_sha="dn1", reuse_existing=True)

    # Mismatched ckpt_sha256 -> False / FAIL-CLOSED
    assert not _can_reuse_existing_slate(tmp_path, "h1", p, ckpt_sha="ck_other", sg_perm_sha="dn1", reuse_existing=False)
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _can_reuse_existing_slate(tmp_path, "h1", p, ckpt_sha="ck_other", sg_perm_sha="dn1", reuse_existing=True)

    # Tampered parquet on disk -> False / FAIL-CLOSED
    pl.DataFrame({"qid": [1], "ik14": ["K1"], "fwd6v2_lce_bilat": [2.0]}).write_parquet(p)
    assert not _can_reuse_existing_slate(tmp_path, "h1", p, ckpt_sha="ck1", sg_perm_sha="dn1", reuse_existing=False)
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _can_reuse_existing_slate(tmp_path, "h1", p, ckpt_sha="ck1", sg_perm_sha="dn1", reuse_existing=True)


def test_merge_triple_input_provenance_fail_closed(tmp_path: Path) -> None:
    """P1 #2: Triple merge verifies live SHA-256 of every fwd6v2, su33, and sdelta input parquet."""
    import json

    from scripts.specworld.score_equal_stagea_fwd6v2 import (
        EXPECTED_SG_PERM_SHA256,
        _sha256_file,
        _verify_triple_input_provenance,
    )

    panels = ("sg_right", "sg_perm")
    fwd_dir = tmp_path / "fwd"
    su_dir = tmp_path / "su"
    sd_dir = tmp_path / "sd"
    (fwd_dir / "fwd6v2_scores").mkdir(parents=True)
    (su_dir / "su33_scores").mkdir(parents=True)
    sd_dir.mkdir(parents=True)

    fwd_h, su_h, sd_h = {}, {}, {}
    for p in panels:
        fp = fwd_dir / "fwd6v2_scores" / f"{p}.parquet"
        sp = su_dir / "su33_scores" / f"{p}.parquet"
        dp = sd_dir / f"{p}.parquet"
        pl.DataFrame({"qid": [1], "ik14": ["K1"], "fwd6v2_lce_bilat": [1.0]}).write_parquet(fp)
        pl.DataFrame({"qid": [1], "ik14": ["K1"], "su33_score": [1.0]}).write_parquet(sp)
        pl.DataFrame({"qid": [1], "ik14": ["K1"], "sdelta_score": [1.0]}).write_parquet(dp)
        fwd_h[p], su_h[p], sd_h[p] = _sha256_file(fp), _sha256_file(sp), _sha256_file(dp)

    (fwd_dir / "provenance.json").write_text(
        json.dumps({"sg_perm_donor_sha256": EXPECTED_SG_PERM_SHA256, "per_slate_sha256": fwd_h})
    )
    (su_dir / "su33_provenance.json").write_text(
        json.dumps({"specuni_ckpt_sha256": "su_ck", "parquet_sha256": su_h})
    )
    (su_dir / "provenance.json").write_text(
        json.dumps(
            {
                "specuni_provenance": {"specuni_ckpt_sha256": "su_ck", "parquet_sha256": su_h},
                "sdelta_sg_perm_provenance": {
                    "sdelta_scores_dir": str(sd_dir),
                    "sg_perm_donor_sha256": EXPECTED_SG_PERM_SHA256,
                    "sg_perm_parquet_sha256": sd_h["sg_perm"],
                },
            }
        )
    )
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": EXPECTED_SG_PERM_SHA256,
                "sg_perm_parquet_sha256": sd_h["sg_perm"],
                "sg_right_parquet_sha256": sd_h["sg_right"],
                "parquet_sha256": sd_h,
            }
        )
    )

    # All hashes match -> succeeds
    _verify_triple_input_provenance(fwd_dir, su_dir, panels=panels)

    # Tamper su33 parquet -> FAIL-CLOSED
    pl.DataFrame({"qid": [1], "ik14": ["K1"], "su33_score": [9.0]}).write_parquet(su_dir / "su33_scores" / "sg_perm.parquet")
    with pytest.raises(RuntimeError, match="FAIL-CLOSED su33_scores/sg_perm.parquet"):
        _verify_triple_input_provenance(fwd_dir, su_dir, panels=panels)


def test_substitute_fwd6v2_fail_closed_on_missing_stagea(tmp_path: Path) -> None:
    """P1 #3: `substitute_fwd6v2=True` raises ValueError if ANY Stage-A (~is_pass2) row lacks finite fwd6v2_*."""
    df = _make_synthetic_slate(n_q=2, n_db=3, n_nd=2, n_p2=2, seed=409)
    stagea = df.filter(~pl.col("is_pass2_c3"))

    # Case 1: Drop 1 Stage-A row from plug parquet -> null on Stage-A -> must raise ValueError!
    plug_missing = stagea.slice(0, stagea.height - 1).select(
        "qid",
        "ik14",
        pl.lit(5.0).alias("fwd6v2_lce_bilat"),
        pl.lit(0.75).alias("fwd6v2_explained"),
    )
    p_miss = tmp_path / "miss.parquet"
    plug_missing.write_parquet(p_miss)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, [p_miss], slim_engines=True, substitute_fwd6v2=True)

    # Case 2: NaN on 1 Stage-A row -> must raise ValueError!
    plug_nan = stagea.select(
        "qid",
        "ik14",
        pl.lit(5.0).alias("fwd6v2_lce_bilat"),
        pl.when(pl.int_range(0, pl.len()) == 0).then(pl.lit(float("nan"))).otherwise(0.75).alias("fwd6v2_explained"),
    )
    p_nan = tmp_path / "nan.parquet"
    plug_nan.write_parquet(p_nan)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, [p_nan], slim_engines=True, substitute_fwd6v2=True)


def test_merge_triple_requires_all_sdelta_slate_hashes(tmp_path: Path) -> None:
    """Round-2 P1 #1: Triple merge fails closed if sdelta_provenance.json omits any panel's parquet_sha256."""
    import json

    from scripts.specworld.score_equal_stagea_fwd6v2 import (
        EXPECTED_SG_PERM_SHA256,
        _sha256_file,
        _verify_triple_input_provenance,
    )

    panels = ("w1", "sg_right", "sg_perm")
    fwd_dir, su_dir, sd_dir = tmp_path / "fwd", tmp_path / "su", tmp_path / "sd"
    (fwd_dir / "fwd6v2_scores").mkdir(parents=True)
    (su_dir / "su33_scores").mkdir(parents=True)
    sd_dir.mkdir(parents=True)
    fwd_h, su_h, sd_h = {}, {}, {}
    for p in panels:
        fp, sp, dp = fwd_dir / "fwd6v2_scores" / f"{p}.parquet", su_dir / "su33_scores" / f"{p}.parquet", sd_dir / f"{p}.parquet"
        pl.DataFrame({"qid": [1], "ik14": ["K1"], "fwd6v2_lce_bilat": [1.0]}).write_parquet(fp)
        pl.DataFrame({"qid": [1], "ik14": ["K1"], "su33_score": [1.0]}).write_parquet(sp)
        pl.DataFrame({"qid": [1], "ik14": ["K1"], "sdelta_score": [1.0]}).write_parquet(dp)
        fwd_h[p], su_h[p], sd_h[p] = _sha256_file(fp), _sha256_file(sp), _sha256_file(dp)

    (fwd_dir / "provenance.json").write_text(json.dumps({"sg_perm_donor_sha256": EXPECTED_SG_PERM_SHA256, "per_slate_sha256": fwd_h}))
    (su_dir / "su33_provenance.json").write_text(json.dumps({"specuni_ckpt_sha256": "su_ck", "parquet_sha256": su_h}))
    (su_dir / "provenance.json").write_text(
        json.dumps(
            {
                "specuni_provenance": {"specuni_ckpt_sha256": "su_ck", "parquet_sha256": su_h},
                "sdelta_sg_perm_provenance": {
                    "sdelta_scores_dir": str(sd_dir),
                    "sg_perm_donor_sha256": EXPECTED_SG_PERM_SHA256,
                    "sg_perm_parquet_sha256": sd_h["sg_perm"],
                },
            }
        )
    )
    # Missing w1 from parquet_sha256 -> must fail closed!
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": EXPECTED_SG_PERM_SHA256,
                "sg_perm_parquet_sha256": sd_h["sg_perm"],
                "sg_right_parquet_sha256": sd_h["sg_right"],
                "parquet_sha256": {"sg_right": sd_h["sg_right"], "sg_perm": sd_h["sg_perm"]},
            }
        )
    )
    with pytest.raises(RuntimeError, match="FAIL-CLOSED sdelta_scores/w1.parquet"):
        _verify_triple_input_provenance(fwd_dir, su_dir, panels=panels)


def test_substitute_fwd6v2_fail_closed_on_missing_parquets(tmp_path: Path) -> None:
    """Round-2 P1 #2: `substitute_fwd6v2=True` raises ValueError when extra_physics_parquets is empty or missing."""
    df = _make_synthetic_slate(n_q=1, n_db=2, n_nd=1, n_p2=0, seed=411)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, None, slim_engines=True, substitute_fwd6v2=True)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, [], slim_engines=True, substitute_fwd6v2=True)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, [tmp_path / "does_not_exist.parquet"], slim_engines=True, substitute_fwd6v2=True)


def test_issue_top25_substitute_fwd6v2_fail_closed_without_sidecar() -> None:
    """Round-3 P1: `issue_top25` with `substitute_fwd6v2=True` fails closed on legacy-only df when no sidecar is passed."""
    df = _make_synthetic_slate(n_q=2, n_db=3, n_nd=2, n_p2=1, seed=413)
    feats = extract_clean_slim_features(df, slim_engines=True)
    issuer = _make_stub_issuer(feats)
    object.__setattr__(issuer, "cfg", CleanSlimIssuerConfig(slim_engines=True, substitute_fwd6v2=True))

    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        issuer.issue_top25(df, k=25, extra_physics_parquets=None)

    # Pre-attached finite fwd6v2_* on Stage-A rows succeeds without sidecar
    df_pre = df.with_columns(
        pl.when(~pl.col("is_pass2_c3")).then(pl.lit(7.5)).otherwise(pl.lit(None)).alias("fwd6v2_lce_bilat"),
        pl.when(~pl.col("is_pass2_c3")).then(pl.lit(0.85)).otherwise(pl.lit(None)).alias("fwd6v2_explained"),
    )
    iss, _, _, _ = issuer.issue_top25(df_pre, k=25, extra_physics_parquets=None)
    assert iss.height > 0


def test_substitute_fwd6v2_stagea_precedence_over_gc_v3_flag(tmp_path: Path) -> None:
    """Round-5 P1: `is_db=True, is_gc_v3=True` with null `fwd6v2_*` MUST fail closed (Stage-A beats Pass-2 flags)."""
    df = _make_synthetic_slate(n_q=1, n_db=2, n_nd=1, n_p2=1, seed=419).with_columns(
        pl.when(pl.col("is_db")).then(pl.lit(True)).otherwise(pl.col("is_gc_v3")).alias("is_gc_v3")
    )
    # Omit 1 DB row (which also has is_gc_v3=True) from plug parquet -> must raise ValueError!
    non_first = df.slice(1, df.height - 1).select(
        "qid",
        "ik14",
        pl.lit(6.0).alias("fwd6v2_lce_bilat"),
        pl.lit(0.80).alias("fwd6v2_explained"),
    )
    p = tmp_path / "plug_gc.parquet"
    non_first.write_parquet(p)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, [p], slim_engines=True, substitute_fwd6v2=True)


def test_e2e_eq_coalesce_and_substitute_invariants(tmp_path: Path) -> None:
    """Verify fail-closed `e2e_eq_mode` (`coalesce` & `substitute`):
    1. `coalesce` fills ONLY missing (`null`/`NaN`) `e2e_score`/`e2e_v2_score`, leaving finite DB scores untouched.
    2. `substitute` replaces Stage-A `e2e_score`/`e2e_v2_score` and clears Stage-A `e2e_tta_score`.
    3. Both modes fail closed on missing sidecars or any null/non-finite Stage-A row (even if `is_gc_v3=True`).
    4. `e2e_v10_eq_score`/`e2e_v2_eq_score` are NOT duplicated in `attached` extra physics columns.
    """
    df = _make_synthetic_slate(n_q=1, n_db=2, n_nd=2, n_p2=1, seed=423).with_columns(
        pl.when(pl.col("is_db")).then(pl.lit(3.25)).otherwise(pl.lit(None)).alias("e2e_score"),
        pl.when(pl.col("is_db")).then(pl.lit(2.75)).otherwise(pl.lit(float("nan"))).alias("e2e_v2_score"),
        pl.when(pl.col("is_db")).then(pl.lit(3.50)).otherwise(pl.lit(None)).alias("e2e_tta_score"),
    )
    plug = df.filter(~pl.col("is_pass2_c3")).select(
        "qid",
        "ik14",
        pl.lit(1.50).alias("e2e_v10_eq_score"),
        pl.lit(1.25).alias("e2e_v2_eq_score"),
    )
    p = tmp_path / "e2e_eq.parquet"
    plug.write_parquet(p)

    # 1. coalesce: preserves finite DB (3.25 / 2.75), fills non-DB Stage-A (1.50 / 1.25), drops temp cols
    out_c, att_c = attach_extra_physics_parquets(df, [p], slim_engines=True, e2e_eq_mode="coalesce")
    assert "e2e_v10_eq_score" not in out_c.columns and "e2e_v2_eq_score" not in out_c.columns
    assert att_c == ()
    db_rows = out_c.filter(pl.col("is_db"))
    nd_rows = out_c.filter((~pl.col("is_db")) & pl.col("is_stagea"))
    assert np.allclose(db_rows["e2e_score"].to_numpy(), 3.25)
    assert np.allclose(db_rows["e2e_v2_score"].to_numpy(), 2.75)
    assert np.allclose(nd_rows["e2e_score"].to_numpy(), 1.50)
    assert np.allclose(nd_rows["e2e_v2_score"].to_numpy(), 1.25)

    # 2. substitute: replaces ALL Stage-A (DB + non-DB) with 1.50 / 1.25 and clears Stage-A e2e_tta_score
    out_s, att_s = attach_extra_physics_parquets(df, [p], slim_engines=True, e2e_eq_mode="substitute")
    assert att_s == ()
    sa_s = out_s.filter(~pl.col("is_pass2_c3"))
    assert np.allclose(sa_s["e2e_score"].to_numpy(), 1.50)
    assert np.allclose(sa_s["e2e_v2_score"].to_numpy(), 1.25)
    assert int(sa_s["e2e_tta_score"].is_not_null().sum()) == 0

    # 2b. coalesce_anchored: shifts non-DB fill by median(old_db - new_db) = (3.25 - 1.50) = +1.75 -> 3.25
    out_a, att_a = attach_extra_physics_parquets(df, [p], slim_engines=True, e2e_eq_mode="coalesce_anchored")
    assert att_a == ()
    nd_a = out_a.filter((~pl.col("is_db")) & pl.col("is_stagea"))
    assert np.allclose(nd_a["e2e_score"].to_numpy(), 3.25)
    assert np.allclose(nd_a["e2e_v2_score"].to_numpy(), 2.75)

    # 2c. coalesce_sawri: fills ONLY is_wri_stagea rows (anchor-shifted), leaving missing SA_edit null!
    df_wri = df.with_columns(
        pl.when((~pl.col("is_db")) & pl.col("is_stagea") & (pl.col("metric_key").str.ends_with("_0")))
        .then(pl.lit(True))
        .otherwise(pl.lit(False))
        .alias("is_wri_stagea")
    )
    out_w, att_w = attach_extra_physics_parquets(df_wri, [p], slim_engines=True, e2e_eq_mode="coalesce_sawri")
    assert att_w == ()
    wri_w = out_w.filter(pl.col("is_wri_stagea"))
    ed_w = out_w.filter((~pl.col("is_db")) & pl.col("is_stagea") & (~pl.col("is_wri_stagea")))
    assert np.allclose(wri_w["e2e_score"].to_numpy(), 3.25)
    assert int(ed_w["e2e_score"].is_null().sum()) == ed_w.height

    # 3. fail-closed on missing parquet or missing Stage-A row
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, None, slim_engines=True, e2e_eq_mode="coalesce")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, [tmp_path / "missing.parquet"], slim_engines=True, e2e_eq_mode="coalesce")
    p_bad = tmp_path / "e2e_eq_bad.parquet"
    plug.slice(1, plug.height - 1).write_parquet(p_bad)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        attach_extra_physics_parquets(df, [p_bad], slim_engines=True, e2e_eq_mode="coalesce")


def test_coalesce_sawri_duplicate_db_anchor_zero_ulp_invariance(tmp_path: Path) -> None:
    """P1 #2 regression: repeating an identical DB row must have exact 0.0 ULP effect on `coalesce_sawri` filled scores."""
    df = _make_synthetic_slate(n_q=1, n_db=3, n_nd=1, n_p2=0, seed=431).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(pl.lit(10.0))
        .when(pl.col("metric_key") == "Q1_DB_1").then(pl.lit(2.0))
        .when(pl.col("metric_key") == "Q1_DB_2").then(pl.lit(1.0))
        .otherwise(pl.lit(None)).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(pl.lit(9.0))
        .when(pl.col("metric_key") == "Q1_DB_1").then(pl.lit(2.0))
        .when(pl.col("metric_key") == "Q1_DB_2").then(pl.lit(1.0))
        .otherwise(pl.lit(None)).alias("e2e_v2_score"),
        pl.when(~pl.col("is_db")).then(pl.lit(True)).otherwise(pl.lit(False)).alias("is_wri_stagea"),
    )
    plug = df.select(
        "qid",
        "ik14",
        pl.lit(0.0).alias("e2e_v10_eq_score"),
        pl.lit(0.0).alias("e2e_v2_eq_score"),
    )
    p = tmp_path / "e2e_eq_dup.parquet"
    plug.write_parquet(p)

    # Duplicate Q1_DB_0 three extra times: without canonical metric_key dedup, median shifts from 2.0 to 10.0!
    dup_db0 = df.filter(pl.col("metric_key") == "Q1_DB_0")
    df_dup = pl.concat([df, dup_db0, dup_db0, dup_db0], how="vertical")

    out_base, _ = attach_extra_physics_parquets(df, [p], slim_engines=True, e2e_eq_mode="coalesce_sawri")
    out_dup, _ = attach_extra_physics_parquets(df_dup, [p], slim_engines=True, e2e_eq_mode="coalesce_sawri")

    wri_base_v10 = float(out_base.filter(pl.col("is_wri_stagea"))["e2e_score"].item())
    wri_dup_v10 = float(out_dup.filter(pl.col("is_wri_stagea"))["e2e_score"].item())
    wri_base_v2 = float(out_base.filter(pl.col("is_wri_stagea"))["e2e_v2_score"].item())
    wri_dup_v2 = float(out_dup.filter(pl.col("is_wri_stagea"))["e2e_v2_score"].item())
    assert wri_base_v10 == 2.0 and wri_dup_v10 == wri_base_v10
    assert wri_base_v2 == 2.0 and wri_dup_v2 == wri_base_v2


def test_coalesce_sawri_missing_legacy_col_fills_only_sawri(tmp_path: Path) -> None:
    """P1 #2 regression: when legacy `e2e_score`/`e2e_v2_score` is absent, `coalesce_sawri` fills ONLY `SA_wri` rows."""
    df = _make_synthetic_slate(n_q=1, n_db=2, n_nd=2, n_p2=0, seed=433).drop(["e2e_score", "e2e_v2_score"]).with_columns(
        pl.when((~pl.col("is_db")) & (pl.col("metric_key").str.ends_with("_0")))
        .then(pl.lit(True))
        .otherwise(pl.lit(False))
        .alias("is_wri_stagea")
    )
    plug = df.select(
        "qid",
        "ik14",
        pl.lit(1.75).alias("e2e_v10_eq_score"),
        pl.lit(1.25).alias("e2e_v2_eq_score"),
    )
    p = tmp_path / "e2e_eq_nolg.parquet"
    plug.write_parquet(p)

    out, att = attach_extra_physics_parquets(df, [p], slim_engines=True, e2e_eq_mode="coalesce_sawri")
    assert att == ()
    wri = out.filter(pl.col("is_wri_stagea"))
    non_wri = out.filter(~pl.col("is_wri_stagea"))
    assert np.allclose(wri["e2e_score"].to_numpy(), 1.75)
    assert np.allclose(wri["e2e_v2_score"].to_numpy(), 1.25)
    assert int(non_wri["e2e_score"].is_null().sum()) == non_wri.height
    assert int(non_wri["e2e_v2_score"].is_null().sum()) == non_wri.height


def test_coalesce_sawri_strict_route_precedence_over_writer_flag(tmp_path: Path) -> None:
    """Round-2 P1 #3: DB or `is_edit_sa` rows carrying `is_wri_stagea=True` MUST NOT receive `coalesce_sawri` fill."""
    df = _make_synthetic_slate(n_q=1, n_db=2, n_nd=2, n_p2=0, seed=439).with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(pl.lit(4.0)).otherwise(pl.lit(None)).alias("e2e_score"),
        pl.when(pl.col("metric_key") == "Q1_DB_0").then(pl.lit(3.0)).otherwise(pl.lit(None)).alias("e2e_v2_score"),
        pl.lit(True).alias("is_wri_stagea"),
        pl.when(pl.col("metric_key") == "Q1_ND_0").then(pl.lit(True)).otherwise(pl.lit(False)).alias("is_edit_sa"),
        pl.lit(False).alias("is_edit_stagea"),
    )
    plug = df.select(
        "qid",
        "ik14",
        pl.lit(1.0).alias("e2e_v10_eq_score"),
        pl.lit(1.0).alias("e2e_v2_eq_score"),
    )
    p = tmp_path / "e2e_eq_prec.parquet"
    plug.write_parquet(p)

    out, _ = attach_extra_physics_parquets(df, [p], slim_engines=True, e2e_eq_mode="coalesce_sawri")
    # Q1_DB_1 (is_db=True, e2e_score=None, is_wri_stagea=True) and Q1_ND_0 (is_edit_sa=True) MUST stay null!
    assert out.filter(pl.col("metric_key") == "Q1_DB_1")["e2e_score"].item() is None
    assert out.filter(pl.col("metric_key") == "Q1_ND_0")["e2e_score"].item() is None
    # Q1_ND_1 (pure SA_wri: ~is_db & ~is_edit_sa & is_wri_stagea) MUST get anchor-shifted fill (1.0 + 3.0 = 4.0)!
    assert np.isclose(float(out.filter(pl.col("metric_key") == "Q1_ND_1")["e2e_score"].item()), 4.0)


def test_verify_e2e_eq_provenance_rejects_bad_max_scans_or_none_scan_sha(tmp_path: Path) -> None:
    """Round-2 P1 #2: `_verify_e2e_eq_provenance` rejects max_scans_per_bag <= 0 and None/empty scan-set SHA-256."""
    import json

    from scripts.specworld.train_eval_clean_slim_issuer import (
        _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
        _REGISTERED_SG_PERM_SHA256,
        _sha256_file,
        _verify_e2e_eq_provenance,
    )

    pq = tmp_path / "sg_perm.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["A"], "e2e_v10_eq_score": [1.0], "e2e_v2_eq_score": [1.0]}).write_parquet(pq)
    h = _sha256_file(pq)
    base_prov = {
        "sg_perm_donor_sha256": _REGISTERED_SG_PERM_SHA256,
        "max_scans_per_bag": 16,
        "sg_perm_packed_scan_set_sha256": _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
        "per_slate_sha256": {"sg_perm": h},
    }
    prov_p = tmp_path / "provenance.json"
    prov_p.write_text(json.dumps(base_prov))
    assert _verify_e2e_eq_provenance(tmp_path, panels=("sg_perm",))["max_scans_per_bag"] == 16

    for bad_patch in (
        {"max_scans_per_bag": 0},
        {"max_scans_per_bag": -1},
        {"max_scans_per_bag": None},
        {"sg_perm_packed_scan_set_sha256": None},
        {"sg_perm_packed_scan_set_sha256": ""},
        {"sg_perm_packed_scan_set_sha256": "None"},
    ):
        prov_p.write_text(json.dumps({**base_prov, **bad_patch}))
        with pytest.raises((RuntimeError, ValueError), match="FAIL-CLOSED"):
            _verify_e2e_eq_provenance(tmp_path, panels=("sg_perm",))


def test_score_equal_sawri_e2e_live_scan_set_sha_check(tmp_path: Path) -> None:
    """Round-2 P1 #1: `_verify_live_pack_scan_set_sha256` hashes live `queries.parquet` and fails closed on mismatch."""
    from scripts.specworld.score_equal_sawri_e2e import _scan_set_sha256, _verify_live_pack_scan_set_sha256

    qdf = pl.DataFrame({"qid": [1, 2], "spectra": [[10, 11], [20]]})
    qdf.write_parquet(tmp_path / "queries.parquet")
    live = _scan_set_sha256(qdf)
    assert _verify_live_pack_scan_set_sha256(tmp_path, {"packed_scan_set_sha256": live}, "sg_perm") == live

    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _verify_live_pack_scan_set_sha256(tmp_path, {"packed_scan_set_sha256": "0" * 64}, "sg_perm")


def test_score_equal_sawri_e2e_live_scan_set_rejects_missing_or_nonhex(tmp_path: Path) -> None:
    """Round-3 P1 #1: `_verify_live_pack_scan_set_sha256` fails closed on missing, None, or non-64-hex expected SHA."""
    from scripts.specworld.score_equal_sawri_e2e import _verify_live_pack_scan_set_sha256

    pl.DataFrame({"qid": [1], "spectra": [[10]]}).write_parquet(tmp_path / "queries.parquet")
    for bad_meta in ({}, {"packed_scan_set_sha256": None}, {"packed_scan_set_sha256": "not-a-hex-sha"}):
        with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
            _verify_live_pack_scan_set_sha256(tmp_path, bad_meta, "sg_perm")


def test_verify_e2e_eq_provenance_requires_64hex_and_verified_only(tmp_path: Path) -> None:
    """Round-3 P1 #2: require 64-hex SHA-256 and only return exact hash-verified canonical panel parquets."""
    import json

    from scripts.specworld.train_eval_clean_slim_issuer import (
        _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
        _REGISTERED_SG_PERM_SHA256,
        _sha256_file,
        _verified_e2e_eq_parquet,
        _verify_e2e_eq_provenance,
    )

    pq = tmp_path / "w1.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["A"], "e2e_v10_eq_score": [1.0], "e2e_v2_eq_score": [1.0]}).write_parquet(pq)
    # Create an unverified alias file in the same dir; _verified_e2e_eq_parquet MUST NOT return it!
    (tmp_path / "w1_enriched.parquet").write_bytes(b"unverified")
    h = _sha256_file(pq)
    base_prov = {
        "sg_perm_donor_sha256": _REGISTERED_SG_PERM_SHA256,
        "max_scans_per_bag": 16,
        "sg_perm_packed_scan_set_sha256": _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
        "per_slate_sha256": {"w1": h},
    }
    prov_p = tmp_path / "provenance.json"
    prov_p.write_text(json.dumps(base_prov))
    verified = _verify_e2e_eq_provenance(tmp_path, panels=("w1",))
    assert _verified_e2e_eq_parquet(verified, "w1") == [pq.resolve()]
    assert _verified_e2e_eq_parquet(verified, "c3np") == []

    # Reject non-64-hex sg_perm_packed_scan_set_sha256
    prov_p.write_text(json.dumps({**base_prov, "sg_perm_packed_scan_set_sha256": "short_not_hex"}))
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _verify_e2e_eq_provenance(tmp_path, panels=("w1",))


def test_coalesce_sawri_excludes_pass2_rows_with_writer_flag(tmp_path: Path) -> None:
    """Round-3 P1 #3: Pass-2 rows (`is_pass2_c3` / `is_gc_v3`) carrying `is_wri_stagea=True` never get `coalesce_sawri` fill."""
    df = _make_synthetic_slate(n_q=1, n_db=1, n_nd=1, n_p2=1, seed=443).with_columns(
        pl.when(pl.col("is_db")).then(pl.lit(4.0)).otherwise(pl.lit(None)).alias("e2e_score"),
        pl.when(pl.col("is_db")).then(pl.lit(3.0)).otherwise(pl.lit(None)).alias("e2e_v2_score"),
        pl.lit(True).alias("is_wri_stagea"),
        pl.lit(False).alias("is_edit_stagea"),
    )
    plug = df.select(
        "qid",
        "ik14",
        pl.lit(1.0).alias("e2e_v10_eq_score"),
        pl.lit(1.0).alias("e2e_v2_eq_score"),
    )
    p = tmp_path / "e2e_eq_p2.parquet"
    plug.write_parquet(p)

    out, _ = attach_extra_physics_parquets(df, [p], slim_engines=True, e2e_eq_mode="coalesce_sawri")
    # Pass-2 row with is_wri_stagea=True MUST remain null; Stage-A SA_wri row gets anchor-shifted fill (4.0)!
    assert out.filter(pl.col("is_pass2_c3"))["e2e_score"].item() is None
    assert np.isclose(float(out.filter((~pl.col("is_db")) & pl.col("is_stagea"))["e2e_score"].item()), 4.0)


def test_resolve_panel_plugin_parquets_rejects_unverified_e2e_aliases(tmp_path: Path) -> None:
    """Round-4 P1 #1: same-dir `--extra-physics-dir == --e2e-eq-dir` skips unverified aliases, and separate-dir unverified e2e_eq aliases fail closed."""
    import json

    from scripts.specworld.train_eval_clean_slim_issuer import (
        _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
        _REGISTERED_SG_PERM_SHA256,
        _resolve_panel_plugin_parquets,
        _sha256_file,
        _verify_e2e_eq_provenance,
    )

    eq_dir = tmp_path / "eq"
    eq_dir.mkdir()
    pq = eq_dir / "sg_perm.parquet"
    df_eq = pl.DataFrame({"qid": [1], "ik14": ["A"], "e2e_v10_eq_score": [1.0], "e2e_v2_eq_score": [1.0]})
    df_eq.write_parquet(pq)
    df_eq.write_parquet(eq_dir / "sg_perm_scores.parquet")
    (eq_dir / "provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": _REGISTERED_SG_PERM_SHA256,
                "max_scans_per_bag": 16,
                "sg_perm_packed_scan_set_sha256": _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
                "per_slate_sha256": {"sg_perm": _sha256_file(pq)},
            }
        )
    )
    prov = _verify_e2e_eq_provenance(eq_dir, panels=("sg_perm",))
    # Same directory: only the verified canonical parquet is returned (no sg_perm_scores.parquet!)
    assert _resolve_panel_plugin_parquets(
        eq_dir, eq_dir, prov, need_e2e_eq=True, panel_key="sg_perm", aliases=("sg_perm", "sg_perm_enriched")
    ) == [pq.resolve()]
    # Separate extra_phys_dir with an unverified e2e_*_eq_score file -> MUST fail closed!
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    df_eq.write_parquet(other_dir / "sg_perm_scores.parquet")
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _resolve_panel_plugin_parquets(
            other_dir, eq_dir, prov, need_e2e_eq=True, panel_key="sg_perm", aliases=("sg_perm",)
        )


def test_verify_e2e_eq_provenance_rejects_zero_scan_sha_and_live_pack_mismatch(tmp_path: Path) -> None:
    """Round-4 P1 #2: 64-zero scan-set SHA-256 and live `packs/sg_perm/queries.parquet` mismatch both fail closed."""
    import json

    from scripts.specworld.train_eval_clean_slim_issuer import (
        _REGISTERED_SG_PERM_SHA256,
        _sha256_file,
        _verify_e2e_eq_provenance,
    )

    exp_dir = tmp_path / "export"
    exp_dir.mkdir()
    pq = exp_dir / "sg_perm.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["A"], "e2e_v10_eq_score": [1.0], "e2e_v2_eq_score": [1.0]}).write_parquet(pq)
    base = {
        "sg_perm_donor_sha256": _REGISTERED_SG_PERM_SHA256,
        "max_scans_per_bag": 16,
        "sg_perm_packed_scan_set_sha256": "0" * 64,
        "per_slate_sha256": {"sg_perm": _sha256_file(pq)},
    }
    (exp_dir / "provenance.json").write_text(json.dumps(base))
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _verify_e2e_eq_provenance(exp_dir, panels=("sg_perm",))

    # With live packs/sg_perm/queries.parquet mismatched against registered cap-16 digest -> MUST fail closed!
    pack_sg = tmp_path / "packs/sg_perm"
    pack_sg.mkdir(parents=True)
    pl.DataFrame({"qid": [1], "spectra": [[10, 20]]}).write_parquet(pack_sg / "queries.parquet")
    (exp_dir / "provenance.json").write_text(json.dumps({**base, "sg_perm_packed_scan_set_sha256": "f" * 64}))
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _verify_e2e_eq_provenance(exp_dir, panels=("sg_perm",))


def test_coalesce_sawri_excludes_raw_pass2_even_when_is_stagea_true(tmp_path: Path) -> None:
    """Round-4 P1 #3: a row with `is_stagea=True, is_pass2=True, is_wri_sa=True` MUST NOT receive `coalesce_sawri` fill."""
    df = _make_synthetic_slate(n_q=1, n_db=1, n_nd=1, n_p2=0, seed=449).with_columns(
        pl.when(pl.col("is_db")).then(pl.lit(4.0)).otherwise(pl.lit(None)).alias("e2e_score"),
        pl.when(pl.col("is_db")).then(pl.lit(3.0)).otherwise(pl.lit(None)).alias("e2e_v2_score"),
        pl.lit(True).alias("is_stagea"),
        pl.when(~pl.col("is_db")).then(pl.lit(True)).otherwise(pl.lit(False)).alias("is_pass2"),
        pl.when(~pl.col("is_db")).then(pl.lit(True)).otherwise(pl.lit(False)).alias("is_wri_sa"),
        pl.lit(False).alias("is_edit_stagea"),
    )
    plug = df.select("qid", "ik14", pl.lit(1.0).alias("e2e_v10_eq_score"), pl.lit(1.0).alias("e2e_v2_eq_score"))
    p = tmp_path / "e2e_eq_rawp2.parquet"
    plug.write_parquet(p)

    out, _ = attach_extra_physics_parquets(df, [p], slim_engines=True, e2e_eq_mode="coalesce_sawri")
    assert out.filter(pl.col("is_pass2"))["e2e_score"].item() is None


def test_verify_e2e_eq_provenance_cap16_never_bypassed_by_tampered_live_pack(tmp_path: Path) -> None:
    """Round-5 P1 #1: `max_scans_per_bag == 16` ALWAYS enforces `_REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256`, even if a live pack matches a forged hash."""
    import json

    from scripts.specworld.train_eval_clean_slim_issuer import (
        _REGISTERED_SG_PERM_SHA256,
        _scan_set_sha256_file,
        _sha256_file,
        _verify_e2e_eq_provenance,
    )

    exp_dir = tmp_path / "export"
    exp_dir.mkdir()
    pq = exp_dir / "sg_perm.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["A"], "e2e_v10_eq_score": [1.0], "e2e_v2_eq_score": [1.0]}).write_parquet(pq)
    pack_sg = tmp_path / "packs/sg_perm"
    pack_sg.mkdir(parents=True)
    pl.DataFrame({"qid": [1], "spectra": [[10, 20]]}).write_parquet(pack_sg / "queries.parquet")
    forged_h = _scan_set_sha256_file(pack_sg / "queries.parquet")
    (exp_dir / "provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": _REGISTERED_SG_PERM_SHA256,
                "max_scans_per_bag": 16,
                "sg_perm_packed_scan_set_sha256": forged_h,
                "per_slate_sha256": {"sg_perm": _sha256_file(pq)},
            }
        )
    )
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _verify_e2e_eq_provenance(exp_dir, panels=("sg_perm",))


def test_resolve_panel_plugin_parquets_rejects_cross_panel_verified_alias(tmp_path: Path) -> None:
    """Round-5 P1 #2: verified parquet check is strictly per-panel so `sg_right.parquet` can NEVER be loaded as an alias for `sg_perm`."""
    import json

    from scripts.specworld.train_eval_clean_slim_issuer import (
        _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
        _REGISTERED_SG_PERM_SHA256,
        _resolve_panel_plugin_parquets,
        _sha256_file,
        _verify_e2e_eq_provenance,
    )

    eq_dir = tmp_path / "eq"
    eq_dir.mkdir()
    df_eq = pl.DataFrame({"qid": [1], "ik14": ["A"], "e2e_v10_eq_score": [1.0], "e2e_v2_eq_score": [1.0]})
    p_right = eq_dir / "sg_right.parquet"
    p_perm = eq_dir / "sg_perm.parquet"
    df_eq.write_parquet(p_right)
    df_eq.write_parquet(p_perm)
    (eq_dir / "provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": _REGISTERED_SG_PERM_SHA256,
                "max_scans_per_bag": 16,
                "sg_perm_packed_scan_set_sha256": _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256,
                "per_slate_sha256": {"sg_right": _sha256_file(p_right), "sg_perm": _sha256_file(p_perm)},
            }
        )
    )
    prov = _verify_e2e_eq_provenance(eq_dir, panels=("sg_right", "sg_perm"))

    # Symlink verified sg_right.parquet into a separate extra_phys_dir as sg_perm.parquet -> MUST fail closed!
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    (other_dir / "sg_perm.parquet").symlink_to(p_right)
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        _resolve_panel_plugin_parquets(
            other_dir, eq_dir, prov, need_e2e_eq=True, panel_key="sg_perm", aliases=("sg_perm",)
        )


def test_verify_e2e_eq_provenance_rejects_non16_max_scans(tmp_path: Path) -> None:
    """Round-6 P1: declaring `max_scans_per_bag=8` with matching live sidecar digest MUST raise ValueError."""
    import json

    from scripts.specworld.train_eval_clean_slim_issuer import (
        _REGISTERED_SG_PERM_SHA256,
        _scan_set_sha256_file,
        _sha256_file,
        _verify_e2e_eq_provenance,
    )

    exp_dir = tmp_path / "export"
    exp_dir.mkdir()
    pq = exp_dir / "sg_perm.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["A"], "e2e_v10_eq_score": [1.0], "e2e_v2_eq_score": [1.0]}).write_parquet(pq)
    pack_sg = tmp_path / "packs/sg_perm"
    pack_sg.mkdir(parents=True)
    pl.DataFrame({"qid": [1], "spectra": [[10, 20]]}).write_parquet(pack_sg / "queries.parquet")
    live_h = _scan_set_sha256_file(pack_sg / "queries.parquet")
    (exp_dir / "provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": _REGISTERED_SG_PERM_SHA256,
                "max_scans_per_bag": 8,
                "sg_perm_packed_scan_set_sha256": live_h,
                "per_slate_sha256": {"sg_perm": _sha256_file(pq)},
            }
        )
    )
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        _verify_e2e_eq_provenance(exp_dir, panels=("sg_perm",))




