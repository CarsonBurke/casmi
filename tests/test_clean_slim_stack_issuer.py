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
    attach_extra_physics_parquets,
    extract_clean_slim_features,
    flat_top_deadband,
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
    # Give Q1 a verified high-confidence C1 match (must block Pass-2 & promote to Rank 1!)
    # Give Q2 an unverified C1 match (n_matched=1 < 2: must NOT promote!)
    df = df.with_columns(
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(0.92).when(pl.col("metric_key") == "Q2_DB_2").then(0.95).otherwise(0.0).alias("c1_prob"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(3.0).when(pl.col("metric_key") == "Q2_DB_2").then(1.0).otherwise(0.0).alias("c1_max_n_matched"),
        pl.when(pl.col("metric_key") == "Q1_DB_3").then(True).when(pl.col("metric_key") == "Q2_DB_2").then(True).otherwise(False).alias("c1_verified"),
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
    assert "plug_su31_phys" in fg.sensor_names
    assert "ana_lib" not in fg.sensor_names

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
