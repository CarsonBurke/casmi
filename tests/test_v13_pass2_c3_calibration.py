"""Unit tests for v13 Pass-2 written-channel calibration and RAG-free DB-only C3 gating."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.absent import slotfill
from casmi.v8_unify import FORBIDDEN_FEATURE_TOKENS
from casmi.v8_unify.common_key import (
    DEFAULT_C3_GATE_DB_FEATURES,
    PASS2_ABSENCE_FEATURES,
    C3GateDBModel,
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    Pass2WrittenCalibration,
    dedupe_to_common_keys,
    is_common_key_bundle_path,
    score_common_key_bundle,
    score_pass1_c3_gate_db_prob,
)
from casmi.v8_unify.decision import (
    Arm1WithinFormulaModel,
    PurePhysicsModel,
    prepare_slot_fill_with_scored_slate,
)
from casmi.v10_native.specgen_serve import C3GateConfig, select_c3_gate_queries

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_base_bundle(
    *,
    pass2_cal: Pass2WrittenCalibration | None = None,
    c3_gate_db_model: C3GateDBModel | None = None,
) -> tuple[CommonKeyBundle, slotfill.Weights]:
    sf_w = slotfill.Weights.of(
        "test",
        ("s_gap", "f0_gap", "a_gap", "f0_missing"),
        np.array([0.8, 0.5, 0.3, -6.0]),
        np.zeros(4),
        np.ones(4),
        1.0,
        {},
    )
    phys = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        weights=(0.25, 0.25, 0.10, 0.40),
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
    )
    arm1 = Arm1WithinFormulaModel(
        w_c2_lo=0.25,
        w_c2_hi=1.20,
        alpha_q=0.9,
        w_s2_gap_z=0.5,
        gate_bias=0.0,
        gate_weights=(0.2, 0.2, 0.2, 0.2),
        w_phys=0.30,
        w_w5=0.0,
        extra_plugin_cols=("c1_prob",),
        extra_plugin_weights=(0.2,),
        physics_model=phys,
        cross_formula_member=False,
        additive_phys=True,
        score_written_hyp_phys=True,
        null_safe_f0=True,
        hyp_phys_weight=0.80,
    )
    nov = ConformalNoveltyModel(
        calibrators={},
        feature_names=("mem_ent", "c1_m1_prob"),
        p_absent_bias=0.0,
        p_absent_weights=(0.6, -1.2),
    )
    post = CommonKeyPosteriorModel(
        tau_m=1.2,
        gamma_m=0.8,
        tau_h=1.0,
        gamma_h=0.6,
        abs_feature_names=("novelty_logit", "h1_mbase_lvl", "h1_vs_mmax_s2_gated"),
        abs_bias=-0.5,
        abs_weights=(0.8, 1.2, 1.0),
        p_in_m=0.96,
        p_in_h=0.39,
        rag_free_novelty=True,
        pass2_calibration=pass2_cal,
    )
    bundle = CommonKeyBundle(
        version="test-v13-pass2cal",
        pure_physics=phys,
        arm1_within_formula=arm1,
        novelty_model=nov,
        common_key_posterior=post,
        slot_fill_weights_rel="test",
        c3_gate_db_model=c3_gate_db_model,
    )
    return bundle, sf_w


def _make_pass2_cal() -> Pass2WrittenCalibration:
    return Pass2WrittenCalibration(
        enabled=True,
        abs_feature_names=PASS2_ABSENCE_FEATURES,
        abs_bias=-1.4,
        abs_weights=(0.45, -0.10, -0.25, -0.30, -1.10, 0.45, 0.35, 0.40, 0.25),
        tau_h=1.0,
        gamma_h=0.6,
        p_in_h=0.65,
        w_fh_hyp=0.25,
        edit_align_slope=3.0,
        edit_align_offset=4.0,
    )


def _make_c3_gate_model() -> C3GateDBModel:
    return C3GateDBModel(
        feature_names=DEFAULT_C3_GATE_DB_FEATURES,
        bias=-1.2,
        weights=(0.95, -0.45, -1.25),
        min_prob=0.22,
        c1_exclude_prob=0.80,
    )


def _make_synthetic_slate(*, include_pass2: bool = True) -> pl.DataFrame:
    """Two queries:
    - qid=1: DB-absent C3-like (weak ambiguous DB members, strong Pass-2 written candidate).
    - qid=2: Confident C1/C2 DB-present (strong top DB member with high c1_prob, weak Pass-2 decoy).
    """
    rows = [
        # qid=1: ambiguous DB members
        {
            "qid": 1, "ik14": "DB1_A000000000", "smiles": "CCO", "formula": "C2H6O",
            "member": True, "written": False, "generated": False, "hyp": False,
            "pass2_written": False, "source": "db",
            "a": 0.1, "pmi": 0.0, "f0": 0.1, "s2": 0.2, "s": 0.2,
            "specuni_rag": 0.2, "specuni_norag": 0.1, "specuni_fwd": 0.1,
            "tc_v3_rag": 0.1, "tc_v3_norag": 0.1, "fwd5_bilat": 0.1, "fwd45_tta_ll": -2.0,
            "e2e_score": 0.1, "specuni_p_absent": 0.30, "fh_logp": -0.2, "c1_prob": 0.02,
        },
        {
            "qid": 1, "ik14": "DB1_B000000000", "smiles": "CCC", "formula": "C3H8",
            "member": True, "written": False, "generated": False, "hyp": False,
            "pass2_written": False, "source": "db",
            "a": 0.0, "pmi": 0.0, "f0": 0.0, "s2": 0.1, "s": 0.1,
            "specuni_rag": 0.1, "specuni_norag": 0.0, "specuni_fwd": 0.0,
            "tc_v3_rag": 0.0, "tc_v3_norag": 0.0, "fwd5_bilat": 0.0, "fwd45_tta_ll": -2.1,
            "e2e_score": 0.0, "specuni_p_absent": 0.30, "fh_logp": -0.3, "c1_prob": 0.01,
        },
        # qid=2: confident DB-present C1/C2
        {
            "qid": 2, "ik14": "DB2_A000000000", "smiles": "c1ccccc1O", "formula": "C6H6O",
            "member": True, "written": False, "generated": False, "hyp": False,
            "pass2_written": False, "source": "db",
            "a": 2.0, "pmi": 1.0, "f0": 2.5, "s2": 3.0, "s": 3.0,
            "specuni_rag": 4.2, "specuni_norag": 4.0, "specuni_fwd": 3.5,
            "tc_v3_rag": 3.8, "tc_v3_norag": 3.6, "fwd5_bilat": 3.5, "fwd45_tta_ll": -0.1,
            "e2e_score": 3.9, "specuni_p_absent": 0.05, "fh_logp": -0.02, "c1_prob": 0.92,
        },
        {
            "qid": 2, "ik14": "DB2_B000000000", "smiles": "c1ccccc1N", "formula": "C6H7N",
            "member": True, "written": False, "generated": False, "hyp": False,
            "pass2_written": False, "source": "db",
            "a": 0.1, "pmi": 0.0, "f0": 0.1, "s2": 0.2, "s": 0.2,
            "specuni_rag": 0.3, "specuni_norag": 0.2, "specuni_fwd": 0.2,
            "tc_v3_rag": 0.2, "tc_v3_norag": 0.2, "fwd5_bilat": 0.1, "fwd45_tta_ll": -2.5,
            "e2e_score": 0.2, "specuni_p_absent": 0.05, "fh_logp": -1.5, "c1_prob": 0.01,
        },
    ]
    if include_pass2:
        rows.extend(
            [
                # qid=1 Pass-2 written truth: NULL Stage-A f0/s2/a/pmi, crushes DB on physics!
                {
                    "qid": 1, "ik14": "P2_WIN_0000000", "smiles": "CC(=O)O", "formula": "C2H4O2",
                    "member": False, "written": True, "generated": True, "hyp": True,
                    "pass2_written": True, "source": "isorefine_v2",
                    "a": None, "pmi": None, "f0": None, "s2": None, "s": None,
                    "specuni_rag": 4.5, "specuni_norag": 4.4, "specuni_fwd": 4.2,
                    "tc_v3_rag": 3.9, "tc_v3_norag": 4.0, "fwd5_bilat": 4.1, "fwd45_tta_ll": -0.05,
                    "e2e_score": 4.0, "specuni_p_absent": 0.30, "fh_logp": -0.05, "c1_prob": 0.0,
                },
                # qid=1 Pass-2 written decoy: weaker than truth -> strong h1_margin_pq!
                {
                    "qid": 1, "ik14": "P2_DEC_0000000", "smiles": "COC=O", "formula": "C2H4O2",
                    "member": False, "written": True, "generated": True, "hyp": True,
                    "pass2_written": True, "source": "specgen_v4",
                    "a": None, "pmi": None, "f0": None, "s2": None, "s": None,
                    "specuni_rag": 0.2, "specuni_norag": 0.2, "specuni_fwd": 0.1,
                    "tc_v3_rag": 0.1, "tc_v3_norag": 0.1, "fwd5_bilat": 0.0, "fwd45_tta_ll": -2.2,
                    "e2e_score": 0.1, "specuni_p_absent": 0.30, "fh_logp": -0.05, "c1_prob": 0.0,
                },
                # qid=2 Pass-2 decoy on a confident C1/C2 query -> MUST NOT steal Rank 1
                {
                    "qid": 2, "ik14": "P2_C2_DEC00000", "smiles": "Oc1ccc(O)cc1", "formula": "C6H6O2",
                    "member": False, "written": True, "generated": True, "hyp": True,
                    "pass2_written": True, "source": "modular_np_v2",
                    "a": None, "pmi": None, "f0": None, "s2": None, "s": None,
                    "specuni_rag": 1.2, "specuni_norag": 1.0, "specuni_fwd": 1.0,
                    "tc_v3_rag": 1.0, "tc_v3_norag": 0.9, "fwd5_bilat": 0.8, "fwd45_tta_ll": -1.5,
                    "e2e_score": 1.0, "specuni_p_absent": 0.05, "fh_logp": -0.8, "c1_prob": 0.0,
                },
            ]
        )
    return pl.DataFrame(rows)


def test_pass2_calibration_roundtrip_and_zero_ulp_backward_compat(tmp_path: Path) -> None:
    """Bundle with pass2_calibration & c3_gate_db_model round-trips cleanly and stays 0.0 ULP on non-Pass-2 slates."""
    b_off, sf_w = _make_base_bundle(pass2_cal=None, c3_gate_db_model=None)
    b_on, _ = _make_base_bundle(pass2_cal=_make_pass2_cal(), c3_gate_db_model=_make_c3_gate_model())

    p = tmp_path / "bundle.json"
    b_on.save(p)
    assert is_common_key_bundle_path(p)
    b_loaded = CommonKeyBundle.load(p)
    assert b_loaded.common_key_posterior.pass2_calibration is not None
    assert b_loaded.c3_gate_db_model is not None
    assert b_loaded.common_key_posterior.pass2_calibration.to_dict() == b_on.common_key_posterior.pass2_calibration.to_dict()
    assert b_loaded.c3_gate_db_model.to_dict() == b_on.c3_gate_db_model.to_dict()

    slate_no_p2 = _make_synthetic_slate(include_pass2=False).drop("pass2_written")
    _, sc_off, qp_off, _, _ = score_common_key_bundle(slate_no_p2, b_off, sf_w, key_map={}, k=5, workers=1)
    _, sc_on, qp_on, _, _ = score_common_key_bundle(slate_no_p2, b_loaded, sf_w, key_map={}, k=5, workers=1)

    assert float(np.max(np.abs(sc_off - sc_on))) == 0.0
    for col in ("p_absent", "pi_slate", "p_outside_slate", "abs_logit"):
        assert float(np.max(np.abs(qp_off[col].to_numpy() - qp_on[col].to_numpy()))) == 0.0


def test_pass2_calibration_lifts_c3_winner_and_blocks_c2_theft() -> None:
    """With Pass-2 calibration, NULL-f0/s2 Pass-2 truth wins Rank 1 on C3 while C1/C2 DB keeps Rank 1."""
    b_off, sf_w = _make_base_bundle(pass2_cal=None)
    b_on, _ = _make_base_bundle(pass2_cal=_make_pass2_cal())
    slate = _make_synthetic_slate(include_pass2=True)

    top_off, _, qp_off, _, _ = score_common_key_bundle(slate, b_off, sf_w, key_map={}, k=5, workers=1)
    top_on, sc_on, qp_on, diag_on, _ = score_common_key_bundle(slate, b_on, sf_w, key_map={}, k=5, workers=1)

    assert np.isfinite(sc_on).all() and diag_on["nan_count"] == 0
    pi_q1_off = float(qp_off.filter(pl.col("qid") == 1)["pi_slate"][0])
    pi_q1_on = float(qp_on.filter(pl.col("qid") == 1)["pi_slate"][0])
    pi_q2_on = float(qp_on.filter(pl.col("qid") == 2)["pi_slate"][0])
    assert pi_q1_on > pi_q1_off + 0.30, f"expected big pi_slate lift on C3 qid=1: {pi_q1_off} -> {pi_q1_on}"
    assert pi_q2_on < 0.20, f"expected low pi_slate on confident C1/C2 qid=2: {pi_q2_on}"

    top1_q1_off = top_off.filter(pl.col("qid") == 1)["smiles"][0][0]
    top1_q1_on = top_on.filter(pl.col("qid") == 1)["smiles"][0][0]
    top1_q2_on = top_on.filter(pl.col("qid") == 2)["smiles"][0][0]
    assert top1_q1_off != "CC(=O)O", "baseline f0_missing penalty should crush Pass-2 winner"
    assert top1_q1_on == "CC(=O)O", "calibrated Pass-2 winner must take Rank 1 on C3 qid=1"
    assert top1_q2_on == "c1ccccc1O", "confident C1/C2 DB member must retain Rank 1 on qid=2"


def test_pass2_calibration_and_c3_gate_strict_zero_ulp_asymmetric_rag_free() -> None:
    """Single-row asymmetric spikes on specuni_rag/tc_v3_rag/e2e_score/specuni_p_absent (even with no release
    column and reversed resc_db row order!) give exact 0.0 ULP change in Pass-2 & Pass-1 C3 gate."""
    b_on, sf_w = _make_base_bundle(pass2_cal=_make_pass2_cal(), c3_gate_db_model=_make_c3_gate_model())
    slate_a = _make_synthetic_slate(include_pass2=True)
    # Spike ONLY ONE row per query (realistic quarantine=False library RAG decoy!)
    slate_b = slate_a.with_columns(
        pl.when(pl.col("ik14").is_in(["DB1_B000000000", "P2_DEC_0000000"]))
        .then(pl.col("specuni_rag") + 50.0)
        .otherwise(pl.col("specuni_rag"))
        .alias("specuni_rag"),
        pl.when(pl.col("ik14") == "DB1_B000000000")
        .then(pl.col("tc_v3_rag") - 30.0)
        .otherwise(pl.col("tc_v3_rag"))
        .alias("tc_v3_rag"),
        pl.when(pl.col("ik14") == "DB2_B000000000")
        .then(pl.col("e2e_score") + 99.0)
        .otherwise(pl.col("e2e_score"))
        .alias("e2e_score"),
        (1.0 - pl.col("specuni_p_absent")).alias("specuni_p_absent"),
    )

    _, _, qp_a, _, _ = score_common_key_bundle(slate_a, b_on, sf_w, key_map={}, k=5, workers=1)
    _, _, qp_b, _, _ = score_common_key_bundle(slate_b, b_on, sf_w, key_map={}, k=5, workers=1)
    for col in ("abs_logit", "p_absent", "p_outside_slate", "pi_slate", "h1_is_pass2_written"):
        a = qp_a[col].to_numpy().astype(np.float64)
        b = qp_b[col].to_numpy().astype(np.float64)
        assert float(np.max(np.abs(a - b))) == 0.0, f"Asymmetric RAG leak in Pass-2 column {col}"

    # Pass-1 RAG-free DB-only C3 gate scoring (also test missing `formula` column like H1 slot_fill.parquet!)
    db_a = slate_a.filter(pl.col("member")).drop("formula")
    db_b = slate_b.filter(pl.col("member")).drop("formula")
    km_shared: dict[str, str] = {}
    g_a = score_pass1_c3_gate_db_prob(db_a, db_a, b_on, sf_w, key_map=km_shared, workers=1)
    assert len(km_shared) >= 4, "score_pass1_c3_gate_db_prob must populate caller key_map in place"
    g_b = score_pass1_c3_gate_db_prob(db_b, db_b, b_on, sf_w, key_map=km_shared, workers=1)
    for col in ("p_absent_db", "db_gate_logit", "c1_m1_prob"):
        assert float(np.max(np.abs(g_a[col].to_numpy() - g_b[col].to_numpy()))) == 0.0, f"RAG leak in gate {col}"

    cfg = C3GateConfig(max_frac=0.67, min_db_prob=0.22, c1_exclude_prob=0.80)
    q_a, _, st_a = select_c3_gate_queries(
        db_a.join(g_a, on="qid", how="left"),
        cfg,
        all_qids=[1, 2, 3],
        db_prob_col="p_absent_db",
        c1_prob_col="c1_m1_prob",
    )
    q_b, _, _ = select_c3_gate_queries(
        db_b.join(g_b, on="qid", how="left"),
        cfg,
        all_qids=[1, 2, 3],
        db_prob_col="p_absent_db",
        c1_prob_col="c1_m1_prob",
    )
    assert st_a["gate_mode"] == "rag_free_db"
    assert q_a == q_b
    assert 3 in q_a and 2 not in q_a


def test_mixed_stage_a_edit_unscored_edit_and_empty_db_edge_cases() -> None:
    """Covers mixed Stage-A edits, unscored Stage-A edits, multi-route DB collisions, and empty-DB Pass-2."""
    b_on, sf_w = _make_base_bundle(pass2_cal=_make_pass2_cal())
    slate = pl.DataFrame(
        [
            # q1: weak Stage-A edit vs much stronger Pass-2 truth (+>1.33 sigma)
            {
                "qid": 1, "ik14": "Q1DB0000000000", "smiles": "CCO", "formula": "C2H6O",
                "member": True, "written": False, "generated": False, "hyp": False,
                "pass2_written": False, "source": "db",
                "a": 0.0, "pmi": 0.0, "f0": 0.0, "s2": 0.0, "s": 0.0,
                "specuni_rag": 0.1, "specuni_norag": 0.1, "specuni_fwd": 0.1,
                "tc_v3_rag": 0.1, "tc_v3_norag": 0.1, "fwd5_bilat": 0.1, "fwd45_tta_ll": -2.0,
                "fh_logp": -0.2, "c1_prob": 0.01,
            },
            {
                "qid": 1, "ik14": "Q1ED0000000000", "smiles": "CCCO", "formula": "C3H8O",
                "member": False, "written": False, "generated": False, "hyp": True,
                "pass2_written": False, "source": "edit",
                "a": 0.2, "pmi": 0.1, "f0": 0.2, "s2": 0.2, "s": 0.2,
                "specuni_rag": 0.1, "specuni_norag": 0.1, "specuni_fwd": 0.1,
                "tc_v3_rag": 0.1, "tc_v3_norag": 0.1, "fwd5_bilat": 0.1, "fwd45_tta_ll": -2.0,
                "fh_logp": -0.2, "c1_prob": 0.0,
            },
            {
                "qid": 1, "ik14": "Q1P20000000000", "smiles": "CC(=O)O", "formula": "C2H4O2",
                "member": False, "written": True, "generated": True, "hyp": True,
                "pass2_written": True, "source": "isorefine_v2",
                "a": None, "pmi": None, "f0": None, "s2": None, "s": None,
                "specuni_rag": 4.8, "specuni_norag": 4.8, "specuni_fwd": 4.6,
                "tc_v3_rag": 4.6, "tc_v3_norag": 4.6, "fwd5_bilat": 4.6, "fwd45_tta_ll": -0.05,
                "fh_logp": -0.05, "c1_prob": 0.0,
            },
            # q2: strong Stage-A edit vs mediocre Pass-2 written -> Stage-A edit stays h1!
            {
                "qid": 2, "ik14": "Q2DB0000000000", "smiles": "CCC", "formula": "C3H8",
                "member": True, "written": False, "generated": False, "hyp": False,
                "pass2_written": False, "source": "db",
                "a": 0.0, "pmi": 0.0, "f0": 0.0, "s2": 0.0, "s": 0.0,
                "specuni_rag": 0.1, "specuni_norag": 0.1, "specuni_fwd": 0.1,
                "tc_v3_rag": 0.1, "tc_v3_norag": 0.1, "fwd5_bilat": 0.1, "fwd45_tta_ll": -2.0,
                "fh_logp": -0.2, "c1_prob": 0.01,
            },
            {
                "qid": 2, "ik14": "Q2ED0000000000", "smiles": "c1ccccc1O", "formula": "C6H6O",
                "member": False, "written": False, "generated": False, "hyp": True,
                "pass2_written": False, "source": "edit",
                "a": 1.2, "pmi": 0.8, "f0": 1.8, "s2": 2.0, "s": 2.0,
                "specuni_rag": 3.5, "specuni_norag": 3.5, "specuni_fwd": 3.5,
                "tc_v3_rag": 3.5, "tc_v3_norag": 3.5, "fwd5_bilat": 3.5, "fwd45_tta_ll": -0.2,
                "fh_logp": -0.1, "c1_prob": 0.0,
            },
            {
                "qid": 2, "ik14": "Q2P20000000000", "smiles": "c1ccccc1N", "formula": "C6H7N",
                "member": False, "written": True, "generated": True, "hyp": True,
                "pass2_written": True, "source": "specgen_v4",
                "a": None, "pmi": None, "f0": None, "s2": None, "s": None,
                "specuni_rag": 1.5, "specuni_norag": 1.5, "specuni_fwd": 1.5,
                "tc_v3_rag": 1.5, "tc_v3_norag": 1.5, "fwd5_bilat": 1.5, "fwd45_tta_ll": -1.0,
                "fh_logp": -0.1, "c1_prob": 0.0,
            },
            # q3: unscored Stage-A edit (physics=None) MUST NOT block Pass-2 calibration!
            {
                "qid": 3, "ik14": "Q3DB0000000000", "smiles": "CCO", "formula": "C2H6O",
                "member": True, "written": False, "generated": False, "hyp": False,
                "pass2_written": False, "source": "db",
                "a": 0.0, "pmi": 0.0, "f0": 0.0, "s2": 0.0, "s": 0.0,
                "specuni_rag": 0.5, "specuni_norag": 0.5, "specuni_fwd": 0.5,
                "tc_v3_rag": 0.5, "tc_v3_norag": 0.5, "fwd5_bilat": 0.5, "fwd45_tta_ll": -1.5,
                "fh_logp": -0.2, "c1_prob": 0.01,
            },
            {
                "qid": 3, "ik14": "Q3ED_UNSCORED0", "smiles": "CCCO", "formula": "C3H8O",
                "member": False, "written": False, "generated": False, "hyp": True,
                "pass2_written": False, "source": "edit",
                "a": 0.0, "pmi": 0.0, "f0": 0.0, "s2": 0.0, "s": 0.0,
                "specuni_rag": None, "specuni_norag": None, "specuni_fwd": None,
                "tc_v3_rag": None, "tc_v3_norag": None, "fwd5_bilat": None, "fwd45_tta_ll": None,
                "fh_logp": -0.2, "c1_prob": 0.0,
            },
            {
                "qid": 3, "ik14": "Q3P2_WIN000000", "smiles": "CC(=O)O", "formula": "C2H4O2",
                "member": False, "written": True, "generated": True, "hyp": True,
                "pass2_written": True, "source": "isorefine_v2",
                "a": None, "pmi": None, "f0": None, "s2": None, "s": None,
                "specuni_rag": 2.5, "specuni_norag": 2.5, "specuni_fwd": 2.5,
                "tc_v3_rag": 2.5, "tc_v3_norag": 2.5, "fwd5_bilat": 2.5, "fwd45_tta_ll": -0.2,
                "fh_logp": -0.05, "c1_prob": 0.0,
            },
            # q4: empty-DB query with ONLY Pass-2 written row -> p_absent must be ~1.0 (never inverted!)
            {
                "qid": 4, "ik14": "Q4P2_ONLY00000", "smiles": "CC(=O)O", "formula": "C2H4O2",
                "member": False, "written": True, "generated": True, "hyp": True,
                "pass2_written": True, "source": "specgen_v4",
                "a": None, "pmi": None, "f0": None, "s2": None, "s": None,
                "specuni_rag": 3.0, "specuni_norag": 3.0, "specuni_fwd": 3.0,
                "tc_v3_rag": 3.0, "tc_v3_norag": 3.0, "fwd5_bilat": 3.0, "fwd45_tta_ll": -0.1,
                "fh_logp": -0.05, "c1_prob": 0.0,
            },
        ]
    )
    _, _, qp, _, _ = score_common_key_bundle(slate, b_on, sf_w, key_map={}, k=5, workers=1)
    assert bool(qp.filter(pl.col("qid") == 1)["h1_is_pass2_written"][0]) is True
    assert bool(qp.filter(pl.col("qid") == 2)["h1_is_pass2_written"][0]) is False
    assert bool(qp.filter(pl.col("qid") == 3)["h1_is_pass2_written"][0]) is True
    assert float(qp.filter(pl.col("qid") == 4)["p_absent"][0]) > 0.999
    assert float(qp.filter(pl.col("qid") == 4)["pi_slate"][0]) > 0.999


def test_dedupe_common_key_collision_and_append_rescued_pass2_tagging() -> None:
    """Tautomer collision between Pass-2 written and DB member/Stage-A edit/Stage-A written clears pass2_written,
    and prepare_slot_fill_with_scored_slate tags newly appended written rows with pass2_written=True."""
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1, 1, 1, 1],
            "ik14": [
                "MEM_A000000000", "P2_COLLIDE_MEM",
                "ED_A0000000000", "P2_COLLIDE_ED0",
                "SW_A0000000000", "P2_COLLIDE_SW0",
                "P2_A0000000000", "P2_B0000000000",
            ],
            "smiles": [
                "CCO", "OCC",
                "CC(=O)O", "OC(C)=O",
                "CCC(=O)O", "OC(=O)CC",
                "c1ccccc1", "C1=CC=CC=C1",
            ],
            "formula": ["C2H6O", "C2H6O", "C2H4O2", "C2H4O2", "C3H6O2", "C3H6O2", "C6H6", "C6H6"],
            "member": [True, False, False, False, False, False, False, False],
            "written": [False, True, False, True, True, True, True, True],
            "generated": [False, True, False, True, False, True, True, True],
            "pass2_written": [False, True, False, True, False, True, True, True],
            "source": ["db", "isorefine_v2", "edit", "specgen_v4", "stage_a_wr", "specgen_v4", "isorefine_v2", "modular_np_v2"],
            "a": [0.1, None, 0.2, None, 0.3, None, None, None],
            "pmi": [0.0, None, 0.1, None, 0.1, None, None, None],
            "f0": [0.5, None, 0.6, None, 0.7, None, None, None],
            "s2": [0.5, None, 0.7, None, 0.8, None, None, None],
        }
    )
    km = {
        "CCO": "CK_ETHANOL", "OCC": "CK_ETHANOL",
        "CC(=O)O": "CK_ACETIC", "OC(C)=O": "CK_ACETIC",
        "CCC(=O)O": "CK_PROPIONIC", "OC(=O)CC": "CK_PROPIONIC",
        "c1ccccc1": "CK_BENZENE", "C1=CC=CC=C1": "CK_BENZENE",
    }
    out, _ = dedupe_to_common_keys(df, key_map=km, workers=1)
    assert out.height == 4
    assert not bool(out.filter(pl.col("metric_key") == "CK_ETHANOL")["pass2_written"][0])
    assert not bool(out.filter(pl.col("metric_key") == "CK_ACETIC")["pass2_written"][0])
    assert not bool(out.filter(pl.col("metric_key") == "CK_PROPIONIC")["pass2_written"][0])
    assert bool(out.filter(pl.col("metric_key") == "CK_BENZENE")["pass2_written"][0])

    # prepare_slot_fill_with_scored_slate tags rescued Pass-2 written rows as pass2_written=True
    b_on, _ = _make_base_bundle(pass2_cal=_make_pass2_cal())
    full_slots = pl.DataFrame(
        {
            "qid": [1],
            "ik14": ["DB_A0000000000"],
            "smiles": ["CCO"],
            "formula": ["C2H6O"],
            "member": [True],
            "written": [False],
            "generated": [False],
            "a": [0.2],
            "pmi": [0.1],
            "f0": [0.5],
            "s2": [0.6],
            "s": [0.6],
            "fh_logp": [-0.1],
            "c1_prob": [0.02],
        }
    )
    scored_no_wr = full_slots.select("qid", "ik14", "smiles", "formula", "member", "written", "generated").with_columns(
        pl.lit(False).alias("hyp"),
        pl.lit(1.0).alias("specuni_rag"),
        pl.lit(1.0).alias("specuni_norag"),
        pl.lit(1.0).alias("specuni_fwd"),
        pl.lit(1.0).alias("tc_v3_rag"),
        pl.lit(1.0).alias("tc_v3_norag"),
        pl.lit(1.0).alias("fwd5_bilat"),
        pl.lit(-1.0).alias("fwd45_tta_ll"),
        pl.lit(1.0).alias("e2e_score"),
        pl.lit(-0.1).alias("fh_logp"),
        pl.lit(0.02).alias("c1_prob"),
    )
    prep_no_wr, _, _, n_resc_0, _ = prepare_slot_fill_with_scored_slate(
        full_slots, scored_no_wr, pure_physics=b_on.pure_physics, key_map={}, workers=1
    )
    assert n_resc_0 == 0
    assert "pass2_written" not in prep_no_wr.columns

    p2_row = pl.DataFrame(
        {
            "qid": [1],
            "ik14": ["P2_NEW00000000"],
            "smiles": ["CC(=O)O"],
            "formula": ["C2H4O2"],
            "member": [False],
            "written": [True],
            "generated": [True],
            "hyp": [True],
            "specuni_rag": [3.5],
            "specuni_norag": [3.5],
            "specuni_fwd": [3.5],
            "tc_v3_rag": [3.5],
            "tc_v3_norag": [3.5],
            "fwd5_bilat": [3.5],
            "fwd45_tta_ll": [-0.2],
            "e2e_score": [3.5],
            "fh_logp": [-0.1],
            "c1_prob": [0.0],
        }
    )
    prep_with_wr, _, _, n_resc_db_1, n_resc_wr_1 = prepare_slot_fill_with_scored_slate(
        full_slots,
        pl.concat([scored_no_wr, p2_row], how="vertical_relaxed"),
        pure_physics=b_on.pure_physics,
        key_map={},
        workers=1,
    )
    assert n_resc_db_1 == 0 and n_resc_wr_1 == 1
    assert "pass2_written" in prep_with_wr.columns
    assert bool(prep_with_wr.filter(pl.col("ik14") == "DB_A0000000000")["pass2_written"][0]) is False
    assert bool(prep_with_wr.filter(pl.col("ik14") == "P2_NEW00000000")["pass2_written"][0]) is True


def test_select_c3_gate_queries_null_specuni_sort_and_rag_free_c1_exclusion() -> None:
    """Legacy C3 gate must ignore NULL/NaN specuni_rag via nulls_last=True; RAG-free mode honors C1 exclusion."""
    slate_nulls = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2],
            "hyp": [False, False, False, False],
            "specuni_rag": [None, 3.8, float("nan"), 3.6],
            "specuni_p_absent": [0.10, 0.10, 0.12, 0.12],
        }
    )
    gated, gate_df, stats = select_c3_gate_queries(
        slate_nulls, C3GateConfig(max_frac=1.0), all_qids=[1, 2]
    )
    assert stats["gate_mode"] == "legacy_su"
    assert gated == [], f"NULL/NaN row must not poison m1_su to -10 and wrongly gate strong DB queries: {gate_df}"
    assert np.allclose(gate_df.sort("qid")["m1_su"].to_numpy(), [3.8, 3.6])

    slate_db = pl.DataFrame(
        {
            "qid": [1, 2, 3, 4],
            "hyp": [False, False, False, False],
            "p_absent_db": [0.85, 0.90, 0.60, 0.10],
            "c1_m1_prob": [0.05, 0.88, 0.10, 0.05],  # qid=2 is C1 -> excluded!
        }
    )
    cfg = C3GateConfig(max_frac=0.40, min_db_prob=0.22, c1_exclude_prob=0.80)
    gated_rf, df_rf, st_rf = select_c3_gate_queries(
        slate_db,
        cfg,
        all_qids=[1, 2, 3, 4, 5],
        db_prob_col="p_absent_db",
        c1_prob_col="c1_m1_prob",
    )
    assert st_rf["gate_mode"] == "rag_free_db"
    assert gated_rf == [1, 5]
    assert df_rf.filter(pl.col("qid") == 2)["gate_reason"][0] == "c1_excluded"
    assert df_rf.filter(pl.col("qid") == 5)["gate_reason"][0] == "empty_db"


def test_committed_v13_pass2cal_bundle_integrity() -> None:
    """Exported configs/v13_hyb_ep1_pass2cal_bundle.json loads cleanly with valid RAG-free weights."""
    bundle_path = REPO_ROOT / "configs/v13_hyb_ep1_pass2cal_bundle.json"
    if not bundle_path.is_file():
        pytest.skip("bundle not present")
    assert is_common_key_bundle_path(bundle_path)
    bundle = CommonKeyBundle.load(bundle_path)
    p2 = bundle.common_key_posterior.pass2_calibration
    g = bundle.c3_gate_db_model
    assert p2 is not None and g is not None
    assert p2.abs_feature_names == PASS2_ABSENCE_FEATURES
    assert g.feature_names == DEFAULT_C3_GATE_DB_FEATURES
    assert np.all(np.isfinite(np.asarray(p2.abs_weights, dtype=np.float64)))
    assert np.all(np.isfinite(np.asarray(g.weights, dtype=np.float64)))
    for feat in (*p2.abs_feature_names, *g.feature_names):
        low = feat.lower()
        assert not any(tok in low for tok in FORBIDDEN_FEATURE_TOKENS)
        assert "rag" not in low and "e2e" not in low and "specuni_p_absent" not in low
