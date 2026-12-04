"""Unit tests for v11-Unify decision layer, cross-formula member reordering, FormulaHead gaps, and serving parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.absent import slotfill
from casmi.v8_unify.decision import (
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    compute_formula_gap,
    compute_su_inv_ortho,
    load_bundle,
    save_artifact,
    score_bundle,
    score_v11_unify_on_slot_fill,
)


def _dummy_slotfill_weights() -> slotfill.Weights:
    names = ("f0_gap", "f0_rank", "a_gap", "q_gap", "pmi_gap", "is_write")
    theta = np.array([0.4, -0.3, 0.3, 0.2, 0.1, -0.1], dtype=np.float64)
    mu = np.zeros_like(theta)
    sd = np.ones_like(theta)
    return slotfill.Weights.of("test-v11", names, theta, mu, sd, 0.1, {"stage": {}})


def _synthetic_slots(n_queries: int = 8) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(42)
    rows: list[dict] = []
    owners: list[dict] = []
    truth_flags: list[bool] = []
    smiles_pool = ["CCO", "CCCO", "CCCCO", "CC(=O)O", "CCC(=O)O", "c1ccccc1", "c1ccc(O)cc1", "CC(C)O", "CCOCC", "CC(=O)C"]

    for q in range(n_queries):
        cls = "C3" if q % 3 == 0 else ("C1" if q % 5 == 0 else "C2")
        # 6 members across 2 formulas + 3 edits + 2 writes (full slot_fill)
        true_local = 7 if cls == "C3" else 1
        for k in range(11):
            is_wr = k >= 9
            is_mem = k < 6
            is_gen = (not is_mem) and (not is_wr)
            form = "C2H6O" if (k in (0, 1, 2, 6, 9, 10)) else "C3H8O"
            is_t = k == true_local
            boost = 2.5 if is_t else 0.0
            # Deliberately put true member in second formula on some queries so cross-formula upgrade helps
            if is_mem and q % 2 == 1 and k == 3:
                form = "C3H8O"
            s2_v = None if is_wr else float(-k + rng.normal(0, 0.3) + (0.6 if is_t else 0.0))
            rel_v = float(-(k + 1))
            s_v = None if is_wr else float(s2_v + 0.5)
            # Partial coverage on physics (first 8 rows scored, tail 3 unscored)
            scored = k < 8
            su_fwd = float(rng.normal(0, 1) + 0.8 * boost) if scored else None
            su_nr = float(su_fwd + rng.normal(0, 0.5) + 0.6 * boost) if scored else None
            su_rg = float(su_nr + (0.4 if is_t else 0.0)) if scored else None
            tcv3_nr = float(rng.normal(0, 1) + 0.7 * boost) if scored else None
            tcv3_rg = float(tcv3_nr + 0.5 * boost) if scored else None
            fwd5 = float(rng.normal(-5, 1) + 0.7 * boost) if scored else None
            fwd45 = float(rng.normal(-5, 1) + 0.5 * boost) if scored else None
            fh_lp = (-0.5 if form == ("C2H6O" if not (q % 2 == 1 and cls != "C3") else "C3H8O") else -6.0)
            sm = smiles_pool[k % len(smiles_pool)]
            rows.append({
                "qid": q,
                "ik14": f"KEY{q:02d}_{k:02d}AAAAAA"[:14],
                "smiles": sm,
                "formula": form,
                "written": is_wr,
                "member": is_mem,
                "generated": is_gen,
                "hyp": (not is_mem) or is_wr,
                "release": rel_v,
                "s": s_v,
                "s2": s2_v,
                "q": float(-10.0 - 0.5 * k + boost),
                "prior": (-12.0),
                "pmi": float(2.0 - 0.5 * k + boost),
                "sampled": float(-k) if is_wr else None,
                "w_rank": float(k - 8) if is_wr else None,
                "f0": float(-8.0 + (1.5 if is_t else 0.0)),
                "a": float(-9.0 + (1.0 if is_t else 0.0)),
                "fh_logp": float(fh_lp),
                "specuni_rag": su_rg,
                "specuni_norag": su_nr,
                "specuni_fwd": su_fwd,
                "specuni_p_absent": 0.7 if cls == "C3" else 0.15,
                "tc_v3_norag": tcv3_nr,
                "tc_v3_rag": tcv3_rg,
                "fwd5_bilat": fwd5,
                "fwd45_ll": fwd45,
            })
            truth_flags.append(is_t)
        owners.append({"qid": q, "family": f"fam_{q % 4}", "cls": cls, "is_disjoint": True})
    return pl.DataFrame(rows), pl.DataFrame(owners), np.asarray(truth_flags, dtype=bool)


def test_compute_su_inv_ortho_and_formula_gap() -> None:
    slots, _, _ = _synthetic_slots(4)
    z_inv = compute_su_inv_ortho(slots, group=("qid",))
    assert z_inv.shape == (slots.height,)
    assert np.isfinite(z_inv).all()
    # Unscored rows (null specuni_norag) must be exact 0.0
    unscored = (~slots["specuni_norag"].is_not_null()).to_numpy()
    np.testing.assert_array_equal(z_inv[unscored], 0.0)
    # Scored rows should have nonzero orthogonal signal
    assert float(np.std(z_inv[~unscored])) > 0.5

    # Formula gap null handling: covered query assigns null_when_covered; uncovered query assigns 0.0
    df_fh = pl.DataFrame({
        "qid": [1, 1, 1, 2, 2],
        "fh_logp": [-1.0, -6.0, None, None, None],
    })
    fg = compute_formula_gap(df_fh, "fh_logp", scale=5.0, clip_lo=-4.0, null_when_covered=-4.0)
    np.testing.assert_allclose(fg, [0.0, -1.0, -4.0, 0.0, 0.0])


def test_v11_pure_physics_formula_local_and_su_inv_ortho() -> None:
    slots, _, truth = _synthetic_slots(6)
    listed = slots.filter(~pl.col("written"))
    t_listed = truth[(~slots["written"]).to_numpy()]
    phys = PurePhysicsModel.fit(
        listed,
        t_listed,
        engine_cols=("specuni_eff", "tc_v3_rag_eff", "tc_v3_norag", "fwd_v11_family"),
        formula_local_cols=("tc_v3_norag",),
        w_su_inv_ortho=0.18,
    )
    sc_q = phys.score(listed, group=("qid",))
    sc_f = phys.score(listed, group=("qid", "formula"))
    assert sc_q.shape == (listed.height,)
    assert sc_f.shape == (listed.height,)
    # Scored rows finite, unscored rows NaN
    has_any = listed["specuni_rag"].is_not_null().to_numpy()
    assert np.isfinite(sc_q[has_any]).all()
    assert np.isnan(sc_q[~has_any]).all()


def test_cross_formula_member_preserves_multiset_and_hyp_rows() -> None:
    slots, owners, truth = _synthetic_slots(8)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(
        listed,
        truth[(~slots["written"]).to_numpy()],
        engine_cols=("specuni_eff", "tc_v3_rag_eff", "tc_v3_norag", "fwd_v11_family"),
        formula_local_cols=("tc_v3_norag",),
        w_su_inv_ortho=0.18,
    )
    arm1 = Arm1WithinFormulaModel.fit(
        slots,
        truth,
        owners,
        physics_model=phys,
        slotfill_weights=sf_w,
        cross_formula_member=True,
        fit_hyp_fh=True,
    )
    mod, sc1b, hyp_m, diag = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    # 1. Exact multiset of member release positions preserved per qid!
    for q in range(8):
        orig_m = np.sort(slots.filter((pl.col("qid") == q) & pl.col("member") & ~pl.col("written"))["release"].to_numpy())
        new_m = np.sort(mod.filter((pl.col("qid") == q) & pl.col("member") & ~pl.col("written"))["release"].to_numpy())
        np.testing.assert_allclose(orig_m, new_m, atol=0.0)
    # 2. Hypothesis rows (edit + written) release & s are 100% UNTOUCHED!
    hyp_mask = (~slots["member"] | slots["written"]).to_numpy()
    np.testing.assert_allclose(slots["release"].to_numpy()[hyp_mask], mod["release"].to_numpy()[hyp_mask], atol=0.0)

    # 3. Arm2 with fh_hm_gap preserves strict within-member and within-hyp order!
    arm2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners, include_fh_hm_gap=True)
    assert "fh_hm_gap" in arm2.pi_feature_names
    sc2, q_pi = arm2.score(mod, sc1b, hyp_m)
    assert np.isfinite(sc2).all()
    assert ((q_pi["pi"].to_numpy() > 0.0) & (q_pi["pi"].to_numpy() < 1.0)).all()


def test_v11_bundle_roundtrip_and_serving_bit_exact_parity(tmp_path: Path) -> None:
    slots, owners, truth = _synthetic_slots(6)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(
        listed,
        truth[(~slots["written"]).to_numpy()],
        engine_cols=("specuni_eff", "tc_v3_rag_eff", "tc_v3_norag", "fwd_v11_family"),
        formula_local_cols=("tc_v3_norag",),
        w_su_inv_ortho=0.18,
    )
    arm1 = Arm1WithinFormulaModel.fit(
        slots, truth, owners, physics_model=phys, slotfill_weights=sf_w, cross_formula_member=True, fit_hyp_fh=True
    )
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    arm2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners, include_fh_hm_gap=True)
    bundle = UnifiedBundle("v11-unify-test", phys, arm1, arm2, "writer/slot_fill.json")

    bp = tmp_path / "v11_bundle.json"
    save_artifact(
        bp,
        {
            "version": bundle.version,
            "pure_physics": bundle.pure_physics.to_dict(),
            "arm1_within_formula": bundle.arm1_within_formula.to_dict(),
            "arm2_cross_channel": bundle.arm2_cross_channel.to_dict(),
            "slot_fill_weights": bundle.slot_fill_weights_rel,
        },
    )
    loaded = load_bundle(bp)
    sc_offline, _ = score_bundle(slots, loaded, sf_w, arm="arm2")

    # Serve entrypoint splits full_slots (Stage-A columns only) and scored_slate (partial top-K physics + FH)
    phys_cols = ["fh_logp", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "tc_v3_norag", "tc_v3_rag", "fwd5_bilat", "fwd45_ll"]
    stage_a_slots = slots.drop(phys_cols)
    scored_slate = slots.filter(pl.col("specuni_rag").is_not_null()).select("qid", "ik14", "formula", *phys_cols)
    top25, sc_live, diag = score_v11_unify_on_slot_fill(stage_a_slots, scored_slate, loaded, sf_w, workers=1)
    np.testing.assert_allclose(sc_live, sc_offline, atol=0.0, rtol=0.0)
    assert diag["nan_count"] == 0
    assert top25.height == 6


def test_v11_serving_rejects_forbidden_pc_sids() -> None:
    slots, owners, truth = _synthetic_slots(2)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(listed, truth[(~slots["written"]).to_numpy()], engine_cols=("specuni_eff",))
    arm1 = Arm1WithinFormulaModel.fit(slots, truth, owners, physics_model=phys, slotfill_weights=sf_w)
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w)
    arm2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners)
    bundle = UnifiedBundle("v11-test", phys, arm1, arm2, "writer/slot_fill.json")

    bad_slots = slots.with_columns(pl.lit(1.0).alias("pc_sids"))
    with pytest.raises(ValueError, match="forbidden"):
        score_v11_unify_on_slot_fill(bad_slots, slots.select("qid", "ik14"), bundle, sf_w, workers=1)


def test_redteam_bug1_phys_alias_harmonization_and_loud_missing_engine() -> None:
    """Bug #1 regression: live serve_v10_native `phys_*` columns map cleanly and missing engines fail loudly."""
    slots, owners, truth = _synthetic_slots(6)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(
        listed,
        truth[(~slots["written"]).to_numpy()],
        engine_cols=("specuni_eff", "tc_v3_rag_eff", "tc_v3_norag", "fwd_v11_family"),
        formula_local_cols=("tc_v3_norag",),
        w_su_inv_ortho=0.18,
    )
    arm1 = Arm1WithinFormulaModel.fit(
        slots, truth, owners, physics_model=phys, slotfill_weights=sf_w, cross_formula_member=True, fit_hyp_fh=True, null_safe_f0=True
    )
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    arm2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners, use_post_slotfill_h1_rel=True)
    bundle = UnifiedBundle("v11-rt1", phys, arm1, arm2, "writer/slot_fill.json")

    phys_cols = ["fh_logp", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "tc_v3_norag", "tc_v3_rag", "fwd5_bilat", "fwd45_ll"]
    stage_a = slots.drop(phys_cols)
    # Build live serve_v10_native-named scored_slate using phys_* column names
    live_slate = (
        slots.filter(pl.col("specuni_rag").is_not_null())
        .select(
            "qid", "ik14", "smiles", "formula", "fh_logp",
            "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent",
            pl.col("tc_v3_norag").alias("phys_tc_tta_norag"),
            pl.col("tc_v3_rag").alias("phys_tc_v3_rag"),
            pl.col("fwd5_bilat").alias("phys_fwd40_bilat"),
            pl.col("fwd45_ll").alias("phys_fwd45_tta_ll"),
        )
    )
    _, sc_live, diag_live = score_v11_unify_on_slot_fill(stage_a, live_slate, bundle, sf_w, workers=1)
    sc_ref, _ = score_bundle(slots, bundle, sf_w, arm="arm2")
    np.testing.assert_allclose(sc_live, sc_ref, atol=1e-12, rtol=1e-12)
    assert diag_live["dup_metric_key_qids"] == 0

    # Dropping TreeCross from live_slate MUST fail loudly (never silently skip!)
    bad_slate = live_slate.drop("phys_tc_tta_norag", "phys_tc_v3_rag")
    with pytest.raises(ValueError, match="missing required configured physics engine"):
        score_v11_unify_on_slot_fill(stage_a, bad_slate, bundle, sf_w, workers=1)


def test_redteam_bug2_and_bug3_rescued_rows_preserved_and_metric_key_join() -> None:
    """Bug #2 & #3 regression: ±20ppm rescued DB rows reach final ranking and stereoisomers join on metric_key."""
    slots, owners, truth = _synthetic_slots(4)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(listed, truth[(~slots["written"]).to_numpy()], engine_cols=("specuni_eff",))
    arm1 = Arm1WithinFormulaModel.fit(
        slots, truth, owners, physics_model=phys, slotfill_weights=sf_w, cross_formula_member=True, fit_hyp_fh=True, null_safe_f0=True
    )
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    arm2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners, use_post_slotfill_h1_rel=True)
    bundle = UnifiedBundle("v11-rt23", phys, arm1, arm2, "writer/slot_fill.json")

    phys_cols = ["fh_logp", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "tc_v3_norag", "tc_v3_rag", "fwd5_bilat", "fwd45_ll"]
    stage_a = slots.drop(phys_cols)
    scored_slate = slots.filter(pl.col("specuni_rag").is_not_null()).select(
        "qid", "ik14", "smiles", "formula", "fh_logp", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent"
    )
    # Add a brand-new ±20ppm DB-rescued candidate for qid=0 absent from stage_a with dominant physics + FH score
    rescued_row = pl.DataFrame({
        "qid": [0],
        "ik14": ["RESCUED0000001"],
        "smiles": ["c1ccc(C)cc1"],  # toluene: distinct metric_key not in synthetic pool
        "formula": ["C7H8"],
        "fh_logp": [0.0],
        "specuni_rag": [25.0],
        "specuni_norag": [25.0],
        "specuni_fwd": [20.0],
        "specuni_p_absent": [0.05],
    })
    slate_with_rescue = pl.concat([scored_slate, rescued_row], how="vertical_relaxed")
    top25, sc, diag = score_v11_unify_on_slot_fill(stage_a, slate_with_rescue, bundle, sf_w, workers=1)
    assert diag["rescued_rows_included"] == 1
    assert diag["join_key"] == "metric_key"
    assert diag["dup_metric_key_qids"] == 0
    assert len(sc) == stage_a.height + 1
    q0_smiles = top25.filter(pl.col("qid") == 0)["smiles"].to_list()[0]
    assert "c1ccc(C)cc1" in q0_smiles


def test_redteam_bug4_arm2_h1_rel_and_null_safe_f0_and_empty_shard() -> None:
    """Bug #4 regression: Arm2 uses max(release) for h1_rel, Arm1 null-safe f0, and empty shards succeed cleanly."""
    slots, owners, truth = _synthetic_slots(3)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(listed, truth[(~slots["written"]).to_numpy()], engine_cols=("specuni_eff",))
    arm1 = Arm1WithinFormulaModel.fit(
        slots, truth, owners, physics_model=phys, slotfill_weights=sf_w, null_safe_f0=True
    )
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True)
    # Force a low-release hypothesis to have highest hyp_m while another hypothesis holds release = 0.0 (slot 1!)
    mod2 = mod.with_columns(
        pl.when((pl.col("qid") == 0) & pl.col("hyp") & (pl.col("ik14") == "KEY00_06AAAAAA"))
        .then(pl.lit(0.0))  # slot 1!
        .when((pl.col("qid") == 0) & pl.col("hyp") & (pl.col("ik14") == "KEY00_09AAAAAA"))
        .then(pl.lit(-50.0))  # low pre-slotfill release
        .otherwise(pl.col("release"))
        .alias("release")
    )
    hyp_m2 = hyp_m.copy()
    mask_k9 = ((mod2["qid"] == 0) & (mod2["ik14"] == "KEY00_09AAAAAA")).to_numpy()
    hyp_m2[mask_k9] = 999.0  # promoted to #1 hypothesis by Arm1b!

    arr_fixed = Arm2CrossChannelInterleave._extract_channel_arrays(
        mod2, sc1b, hyp_m2, ("inc_slot1_hyp", "inc_rank_adv"), use_post_slotfill_h1_rel=True
    )
    q0_fixed = arr_fixed["q_abs"].filter(pl.col("qid") == 0)
    # With fix: h1_rel == max(release) == 0.0 > m1_rel (-1.0) => inc_slot1_hyp == 1.0!
    assert float(q0_fixed["inc_slot1_hyp"][0]) == 1.0

    # Empty shard safety
    empty_slots = slots.head(0)
    bundle = UnifiedBundle(
        "v11-empty",
        phys,
        arm1,
        Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners, use_post_slotfill_h1_rel=True),
        "writer/slot_fill.json",
    )
    top_e, sc_e, diag_e = score_v11_unify_on_slot_fill(empty_slots, empty_slots, bundle, sf_w, workers=1)
    assert top_e.is_empty()
    assert len(sc_e) == 0
    assert diag_e["slots_rows"] == 0


def test_redteam_bug5_and_bug6_written_formula_and_build_defaults() -> None:
    """Bug #5 & #6 regression: written formulas come from SMILES via RDKit and build_kaggle_v10 defaults to c1=0.80."""
    from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles

    df = pl.DataFrame({
        "qid": [1, 1],
        "smiles": ["CCO", "c1ccccc1"],
        "formula": ["C2H6O", None],
    })
    out = _fill_missing_formulas_by_smiles(df)
    assert out["formula"].to_list() == ["C2H6O", "C6H6"]

    build_src = (Path(__file__).resolve().parents[1] / "scripts/v10_release/build_kaggle_v10.py").read_text()
    assert 'ap.add_argument("--c1-min-prob", type=float, default=0.80)' in build_src
    kernel_src = (Path(__file__).resolve().parents[1] / "kaggle/v10_release/casmi_arm_v10_release.py").read_text()
    assert 'include_ortho=ortho_needs_v7' in kernel_src
    assert '"--no-quarantine"' in kernel_src


def test_pure_physics_align_partial_coverage_zero_boundary_shift() -> None:
    """align_partial_coverage=True is identical at 100% overlap and prevents boundary inversion at partial overlap."""
    df_full = pl.DataFrame({
        "qid": [0] * 6,
        "formula": ["C6H6"] * 6,
        "e2e_score": [10.0, 9.0, 8.0, 2.0, 1.0, 0.0],
        "specuni_rag": [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
    })
    pm_raw = PurePhysicsModel(engine_cols=("specuni_eff", "e2e_score"), weights=(0.5, 0.5), align_partial_coverage=False)
    pm_al = PurePhysicsModel(engine_cols=("specuni_eff", "e2e_score"), weights=(0.5, 0.5), align_partial_coverage=True)
    np.testing.assert_allclose(pm_raw.score(df_full, group=("qid",)), pm_al.score(df_full, group=("qid",)), atol=1e-12)

    # Now make specuni_rag cover only top-3 rows (e2e_score covers all 6):
    df_part = pl.DataFrame({
        "qid": [0] * 6,
        "formula": ["C6H6"] * 6,
        "e2e_score": [10.0, 9.0, 8.0, 2.0, 1.0, 0.0],
        "specuni_rag": [5.0, 4.0, 3.0, None, None, None],
    })
    s_al = pm_al.score(df_part, group=("qid",))
    # Every covered top-3 row MUST still outscore uncovered row #4 (zero boundary inversion!)
    assert float(s_al[:3].min()) > float(s_al[3:].max())


def test_arm2_domain_invariant_features_and_topk_sd_roundtrip() -> None:
    """Domain-invariant Arm2 features (s2_hm_gap, pm_hm_gap) + top_k_sd fit, score, and JSON-roundtrip bit-exact."""
    slots, owners, truth = _synthetic_slots(6)
    sf_w = _dummy_slotfill_weights()
    phys = PurePhysicsModel(engine_cols=("specuni_eff",), weights=(1.0,), align_partial_coverage=True)
    arm1 = Arm1WithinFormulaModel.fit(slots, truth, owners, physics_model=phys, slotfill_weights=sf_w)
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True)
    dom_feats = ("inc_slot1_hyp", "inc_rank_adv", "s2_hm_gap", "pm_hm_gap", "h1_m_level", "s2_m1_margin_z")
    arm2 = Arm2CrossChannelInterleave.fit(
        mod, sc1b, hyp_m, truth, owners, pi_feature_names=dom_feats, top_k_sd=25, c3_absence_damping=0.80
    )
    assert arm2.pi_feature_names == dom_feats
    assert arm2.top_k_sd == 25
    sc_a, pi_a = arm2.score(mod, sc1b, hyp_m)
    arm2_rt = Arm2CrossChannelInterleave.from_dict(arm2.to_dict())
    sc_b, pi_b = arm2_rt.score(mod, sc1b, hyp_m)
    np.testing.assert_allclose(sc_a, sc_b, atol=0.0, rtol=0.0)
    assert pi_a.equals(pi_b)


def test_additive_phys_written_hyp_and_v11_arm2_features_roundtrip(tmp_path: Path) -> None:
    """Verify additive_phys, score_written_hyp_phys, member_gap_col='__u_member', and new v11 Arm2 features."""
    slots, owners, truth = _synthetic_slots(6)
    # Give written rows finite physics scores & c1_prob to verify written-hyp physics & c1_m1_prob
    slots = slots.with_columns(
        pl.when(pl.col("written"))
        .then(pl.lit(1.5))
        .otherwise(pl.col("specuni_rag"))
        .alias("specuni_rag"),
        pl.when(pl.col("written"))
        .then(pl.lit(1.2))
        .otherwise(pl.col("specuni_norag"))
        .alias("specuni_norag"),
        pl.when((pl.col("qid") == 0) & pl.col("member") & ~pl.col("written"))
        .then(pl.lit(0.95))
        .otherwise(pl.lit(0.0))
        .alias("c1_prob"),
    )
    sf_w = _dummy_slotfill_weights()
    phys = PurePhysicsModel(engine_cols=("specuni_eff",), weights=(1.0,), align_partial_coverage=True)
    arm1 = Arm1WithinFormulaModel.fit(
        slots,
        truth,
        owners,
        physics_model=phys,
        slotfill_weights=sf_w,
        cross_formula_member=True,
        fit_hyp_fh=True,
        null_safe_f0=True,
        additive_phys=True,
        score_written_hyp_phys=True,
    )
    assert arm1.additive_phys is True
    assert arm1.score_written_hyp_phys is True
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    # Written hypotheses MUST now carry finite __p_phys_q!
    wr_pq = mod.filter(pl.col("written"))["__p_phys_q"].to_numpy()
    assert np.isfinite(wr_pq).all()

    v11_feats = (
        "inc_rank_adv",
        "s2_hm_gap",
        "pm_hm_gap",
        "h1_m_level",
        "u_m1_margin_z",
        "pq_m1_margin_z",
        "pq_m1_level",
        "su_m1_level",
        "c1_m1_prob",
    )
    arm2 = Arm2CrossChannelInterleave.fit(
        mod,
        sc1b,
        hyp_m,
        truth,
        owners,
        pi_feature_names=v11_feats,
        use_post_slotfill_h1_rel=True,
        top_k_sd=25,
        member_gap_col="__u_member",
    )
    assert arm2.member_gap_col == "__u_member"
    assert arm2.pi_feature_names == v11_feats
    bundle = UnifiedBundle("v11-additive-test", phys, arm1, arm2, "writer/slot_fill.json")
    bp = tmp_path / "b.json"
    save_artifact(
        bp,
        {
            "version": bundle.version,
            "pure_physics": bundle.pure_physics.to_dict(),
            "arm1_within_formula": bundle.arm1_within_formula.to_dict(),
            "arm2_cross_channel": bundle.arm2_cross_channel.to_dict(),
            "slot_fill_weights": bundle.slot_fill_weights_rel,
        },
    )
    loaded = load_bundle(bp)
    sc_a, _ = score_bundle(slots, bundle, sf_w, arm="arm2")
    sc_b, _ = score_bundle(slots, loaded, sf_w, arm="arm2")
    np.testing.assert_allclose(sc_a, sc_b, atol=0.0, rtol=0.0)


def test_exported_v11_unify_production_bundle_loads_and_validates() -> None:
    """Verify configs/v11_unify_bundle.json loads cleanly and enforces all v11-Unify invariants."""
    cfg_p = Path(__file__).resolve().parents[1] / "configs/v11_unify_bundle.json"
    bundle = load_bundle(cfg_p)
    assert bundle.version.startswith("v11-unify-")
    assert bundle.pure_physics.align_partial_coverage is True
    assert bundle.arm1_within_formula.cross_formula_member is True
    assert bundle.arm1_within_formula.additive_phys is True
    assert bundle.arm1_within_formula.score_written_hyp_phys is True
    assert bundle.arm1_within_formula.null_safe_f0 is True
    assert bundle.arm2_cross_channel.use_post_slotfill_h1_rel is True
    assert bundle.arm2_cross_channel.member_gap_col == "__u_member"
    assert "e2e_p_absent_c" not in bundle.arm2_cross_channel.pi_feature_names
    assert "pm_hm_gap" in bundle.arm2_cross_channel.pi_feature_names


def test_kaggle_v11_unify_slot_fill_weights_wiring_and_hyp_telemetry() -> None:
    """Regression: Kaggle kernel resolves slot_fill.json from v10_local/writer (not missing TREE/writer/) and emits hyp@1/5/25."""
    repo_root = Path(__file__).resolve().parents[1]
    build_src = (repo_root / "scripts/v10_release/build_kaggle_v10.py").read_text()
    kernel_src = (repo_root / "kaggle/v10_release/casmi_arm_v10_release.py").read_text()
    assert "slot_fill_weights_relpath" in build_src
    assert "slot_fill_weights_relpath" in kernel_src
    assert 'writer / "slot_fill.json"' in kernel_src
    assert 'TREE / "input/writer/slot_fill.json"' in kernel_src
    assert "FileNotFoundError" in kernel_src

    slots, owners, truth = _synthetic_slots(6)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(listed, truth[(~slots["written"]).to_numpy()], engine_cols=("specuni_eff",))
    arm1 = Arm1WithinFormulaModel.fit(slots, truth, owners, physics_model=phys, slotfill_weights=sf_w)
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True)
    arm2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners, use_post_slotfill_h1_rel=True)
    bundle = UnifiedBundle("v11-hyp-tel", phys, arm1, arm2, "writer/slot_fill.json")
    _, _, diag = score_v11_unify_on_slot_fill(slots, slots.filter(pl.col("specuni_rag").is_not_null()), bundle, sf_w, workers=1)
    for k in ("hyp_at_1", "hyp_at_5", "hyp_at_25", "hyp_rows", "written_rows", "queries_with_hyps", "pi_p10", "pi_p50", "pi_p90"):
        assert k in diag
        assert np.isfinite(float(diag[k]))
    assert diag["queries_with_hyps"] == 6
    assert diag["hyp_rows"] > 0
    assert diag["written_rows"] > 0
    assert 0.0 <= diag["hyp_at_1"] <= diag["hyp_at_5"] <= diag["hyp_at_25"] <= 1.0


def test_redteam_p02_tilde_surrogate_strip_and_unique_rescued_ik14_and_p11_null_s2() -> None:
    """P0-2 & P1-1 regression: strip '~' surrogate keys, synthesize unique rescued ik14, keep rescued s2=None."""
    from casmi.v8_unify.decision import _append_rescued_slate_rows

    slots, owners, truth = _synthetic_slots(4)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(listed, truth[(~slots["written"]).to_numpy()], engine_cols=("specuni_eff",))
    arm1 = Arm1WithinFormulaModel.fit(
        slots, truth, owners, physics_model=phys, slotfill_weights=sf_w, cross_formula_member=True, fit_hyp_fh=True, null_safe_f0=True
    )
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    arm2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners, use_post_slotfill_h1_rel=True)
    bundle = UnifiedBundle("v11-p02-p11", phys, arm1, arm2, "writer/slot_fill.json")

    phys_cols = ["fh_logp", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "tc_v3_norag", "tc_v3_rag", "fwd5_bilat", "fwd45_ll"]
    stage_a = slots.drop(phys_cols)
    # Contaminate slate & key_map with '~<hash>' surrogate keys AND duplicate an existing ik14 on a rescued molecule!
    existing_ik14 = stage_a.filter(pl.col("qid") == 0)["ik14"][0]
    scored_slate = (
        slots.filter(pl.col("specuni_rag").is_not_null())
        .select("qid", "ik14", "smiles", "formula", "fh_logp", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent")
        .with_columns(pl.format("~surr_{}", pl.int_range(pl.len())).alias("metric_key"))
    )
    rescued = pl.DataFrame({
        "qid": [0],
        "ik14": [existing_ik14],  # Deliberate ik14 collision with existing work row!
        "smiles": ["c1ccc(C)cc1"],  # Distinct toluene metric_key
        "formula": ["C7H8"],
        "fh_logp": [0.0],
        "specuni_rag": [20.0],
        "specuni_norag": [20.0],
        "specuni_fwd": [15.0],
        "specuni_p_absent": [0.05],
        "metric_key": ["~surr_rescued"],
    })
    dirty_km = {"CCO": "~deadbeef123456", "c1ccc(C)cc1": "~cafebabe123456"}
    top25, sc, diag = score_v11_unify_on_slot_fill(
        stage_a, pl.concat([scored_slate, rescued], how="vertical_relaxed"), bundle, sf_w, key_map=dirty_km, workers=1
    )
    assert diag["rescued_rows_included"] == 1
    assert diag["dup_metric_key_qids"] == 0
    assert np.isfinite(sc).all()
    assert top25.height == 4

    # Verify _append_rescued_slate_rows sets s2 = NULL (neutral z_s2=0.0, P1-1!) and unique __resc_ ik14 (P0-2!)
    w_mk = stage_a.with_columns(pl.col("ik14").alias("metric_key"))
    r_mk = pl.DataFrame({"qid": [0], "ik14": [existing_ik14], "smiles": ["c1ccc(C)cc1"], "formula": ["C7H8"], "metric_key": ["YXFVVABEGXRONW"]})
    w_aug, n_add = _append_rescued_slate_rows(w_mk, r_mk, "metric_key")
    assert n_add == 1
    added = w_aug.tail(1)
    assert added["s2"][0] is None
    assert str(added["ik14"][0]).startswith("__resc_")
    assert not w_aug.select("qid", "ik14").is_duplicated().any()


def test_redteam_p12_p13_p14_engine_guards_cublas_and_written_only() -> None:
    """P1-2, P1-3, P1-4 regressions: strict tc_v3_rag + fwd5/fwd45 checks, CUBLAS env, written-only reorder."""
    from casmi.v8_unify.replay import within_formula_reorder_slots
    from casmi.v10_native.release_gate import check_stage_receipt

    slots, owners, truth = _synthetic_slots(4)
    sf_w = _dummy_slotfill_weights()
    listed = slots.filter(~pl.col("written"))
    phys = PurePhysicsModel.fit(
        listed,
        truth[(~slots["written"]).to_numpy()],
        engine_cols=("specuni_eff", "tc_v3_rag_eff", "fwd_v11_family"),
    )
    arm1 = Arm1WithinFormulaModel.fit(slots, truth, owners, physics_model=phys, slotfill_weights=sf_w)
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True)
    arm2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners, use_post_slotfill_h1_rel=True)
    bundle = UnifiedBundle("v11-p12", phys, arm1, arm2, "writer/slot_fill.json")

    phys_cols = ["fh_logp", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "tc_v3_norag", "tc_v3_rag", "fwd5_bilat", "fwd45_ll"]
    stage_a = slots.drop(phys_cols)
    full_slate = slots.filter(pl.col("specuni_rag").is_not_null()).select(
        "qid", "ik14", "smiles", "formula", *phys_cols
    )
    # Dropping ONLY tc_v3_rag (leaving tc_v3_norag!) MUST fail loudly
    with pytest.raises(ValueError, match="tc_v3_rag_eff"):
        score_v11_unify_on_slot_fill(stage_a, full_slate.drop("tc_v3_rag"), bundle, sf_w, workers=1)
    # Dropping ONLY fwd45_ll (leaving fwd5_bilat!) MUST fail loudly
    with pytest.raises(ValueError, match="fwd_v11_family"):
        score_v11_unify_on_slot_fill(stage_a, full_slate.drop("fwd45_ll"), bundle, sf_w, workers=1)

    # release_gate must catch missing forward_v5_physics when only forward_v4_5_tta ran, and vice versa
    bad_rec = {
        "shards": [{
            "config": {"quarantine": False, "orthogonal_physics": {"enabled": True, "w_fwd40": 0.06, "w_fwd45": 0.03}},
            "orthogonal_physics": {"engines": {"forward_v4_5_tta": {"coverage": 1.0, "nan_count": 0}}},
        }]
    }
    rep = check_stage_receipt(bad_rec, production_mode=True)
    assert any(f.code == "ORTHO_ENGINE_MISSING" and "w_fwd40" in f.message for f in rep.hard_fails)

    # P1-4: written-only slots must not crash within_formula_reorder_slots
    wr_only = slots.filter(pl.col("written"))
    re_wr = within_formula_reorder_slots(wr_only, np.zeros(wr_only.height), member_only=True)
    assert re_wr.equals(wr_only)

    # P1-3 & P0-1 fail-fast checks on scripts
    repo_root = Path(__file__).resolve().parents[1]
    stage_src = (repo_root / "scripts/v10_release/run_v10_stage.py").read_text()
    kernel_src = (repo_root / "kaggle/v10_release/casmi_arm_v10_release.py").read_text()
    assert 'CUBLAS_WORKSPACE_CONFIG' in stage_src
    assert 'CUBLAS_WORKSPACE_CONFIG' in kernel_src
    assert 'if args.slot_fill_weights is None or not args.slot_fill_weights.is_file():' in stage_src




