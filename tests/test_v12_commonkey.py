"""Unit tests for the zero-H2 Board-Matched Evaluation Gate and v12-CommonKey Bayesian Posterior Issuer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.absent import slotfill
from casmi.v8_unify.board_gate import (
    BoardGateConfig,
    check_retrodiction,
    compute_bmg_scalar,
    compute_board_w1_weights,
    evaluate_board_matched_gate,
)
from casmi.v8_unify.common_key import (
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    _compute_route_tables,
    dedupe_to_common_keys,
    extract_query_novelty_inputs,
    score_common_key_bundle,
)
from casmi.v8_unify.decision import Arm1WithinFormulaModel, PurePhysicsModel


def _synthetic_w1_owners_and_meta() -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = []
    meta = []
    qid = 1
    cells = [
        ("np", "C1", True, 6),
        ("pub", "C1", True, 4),
        ("pub", "C1", False, 4),
        ("e180", "C2", True, 8),
        ("np", "C2", True, 8),
        ("pub", "C2", True, 6),
        ("pub", "C2", False, 6),
        ("e180", "C3", True, 12),
        ("np", "C3", True, 8),
        ("pub", "C3", True, 6),
        ("pub", "C3", False, 6),
    ]
    for pool, cls, has_ce, cnt in cells:
        for i in range(cnt):
            rows.append({"qid": qid, "pool": pool, "cls": cls, "family": f"{pool}_{cls}_{i // 2}"})
            meta.append({
                "qid": qid,
                "pool": pool,
                "cls": cls,
                "has_ce": has_ce,
                "query_mass": 300.0 + 10.0 * (qid % 15),
                "median_peaks": 30.0 + (qid % 20),
                "scans": 3.0,
            })
            qid += 1
    return pl.DataFrame(rows), pl.DataFrame(meta)


def test_board_w1_weights_exact_population_and_class_targets() -> None:
    owners, meta = _synthetic_w1_owners_and_meta()
    cfg = BoardGateConfig()
    w = compute_board_w1_weights(owners, meta, cfg=cfg)
    assert np.isclose(w.sum(), 1.0, atol=1e-12)
    assert (w > 0).all()

    pools = owners["pool"].to_numpy()
    clss = owners["cls"].to_numpy()
    has_ce = meta["has_ce"].to_numpy()

    assert np.isclose(w[pools == "e180"].sum(), 0.14, atol=1e-9)
    assert np.isclose(w[pools == "np"].sum(), 0.44, atol=1e-9)
    assert np.isclose(w[pools == "pub"].sum(), 0.42, atol=1e-9)
    assert np.isclose(w[clss == "C1"].sum(), 0.18, atol=1e-9)
    assert np.isclose(w[clss == "C2"].sum(), 0.57, atol=1e-9)
    assert np.isclose(w[clss == "C3"].sum(), 0.25, atol=1e-9)

    # Verify pub CE-present share matches cfg.pub_ce_share inside each pub class cell
    for c in ("C1", "C2", "C3"):
        m_pub = (pools == "pub") & (clss == c)
        ce_share = w[m_pub & has_ce].sum() / w[m_pub].sum()
        assert np.isclose(ce_share, cfg.pub_ce_share, atol=1e-9)

    # Also test UInt32 qid and missing cell handling (zero SchemaError, weights still sum to 1)
    owners_u32 = owners.filter(pl.col("pool") != "e180").with_columns(pl.col("qid").cast(pl.UInt32))
    w_u32 = compute_board_w1_weights(owners_u32, meta, cfg=cfg)
    assert np.isclose(w_u32.sum(), 1.0, atol=1e-12)
    bmg_missing = compute_bmg_scalar(
        w1_rr=np.full(owners_u32.height, 0.7),
        w1_owners=owners_u32,
        h1_rr=np.full(5, 0.6),
        np500_rr=np.full(5, 0.8),
        protocol_meta=meta,
    )
    assert np.isfinite(bmg_missing["bmg"])
    assert np.isnan(bmg_missing["w1_c3_e180"])


def test_board_gate_bootstrap_and_retrodiction() -> None:
    owners, meta = _synthetic_w1_owners_and_meta()
    rng = np.random.default_rng(7)
    w1_base = rng.uniform(0.4, 0.8, owners.height)
    w1_arm = np.clip(w1_base + 0.05, 0.0, 1.0)
    h1_owners = pl.DataFrame({"qid": list(range(1, 21)), "family": [f"hf_{i // 2}" for i in range(20)]})
    np_owners = pl.DataFrame({"qid": list(range(1, 21)), "family": [f"nf_{i // 2}" for i in range(20)]})
    h1_base = rng.uniform(0.4, 0.7, 20)
    h1_arm = np.clip(h1_base + 0.06, 0.0, 1.0)
    np_base = rng.uniform(0.6, 0.9, 20)
    np_arm = np.clip(np_base + 0.03, 0.0, 1.0)

    rep_same = evaluate_board_matched_gate(
        w1_rr=w1_base,
        w1_owners=owners,
        h1_rr=h1_base,
        h1_owners=h1_owners,
        np500_rr=np_base,
        np500_owners=np_owners,
        protocol_meta=meta,
        baseline={"w1": w1_base, "h1": h1_base, "np500": np_base},
        draws=200,
    )
    assert abs(rep_same["paired_vs_base"]["bmg"]["delta"]) < 1e-12

    rep_better = evaluate_board_matched_gate(
        w1_rr=w1_arm,
        w1_owners=owners,
        h1_rr=h1_arm,
        h1_owners=h1_owners,
        np500_rr=np_arm,
        np500_owners=np_owners,
        swapguard={"perm_mrr": 0.08, "median_rho": 0.12},
        protocol_meta=meta,
        baseline={"w1": w1_base, "h1": h1_base, "np500": np_base},
        draws=200,
    )
    assert rep_better["swapguard_pass"] is True
    assert rep_better["paired_vs_base"]["bmg"]["delta"] > 0.02
    assert rep_better["paired_vs_base"]["bmg"]["p_better"] == 1.0
    assert "c3_25_xl_50" in rep_better["sensitivity"]

    s_a = compute_bmg_scalar(w1_rr=w1_arm, w1_owners=owners, h1_rr=h1_arm, np500_rr=np_arm, protocol_meta=meta)
    s_b = compute_bmg_scalar(w1_rr=w1_base, w1_owners=owners, h1_rr=h1_base, np500_rr=np_base, protocol_meta=meta)
    s_c = compute_bmg_scalar(
        w1_rr=np.clip(w1_base - 0.1, 0.0, 1.0),
        w1_owners=owners,
        h1_rr=np.clip(h1_base + 0.15, 0.0, 1.0),  # H1 inverted relative to LB!
        np500_rr=np.clip(np_base - 0.1, 0.0, 1.0),
        protocol_meta=meta,
    )
    retro = check_retrodiction(
        {"v8": s_a, "v7": s_b, "v10": s_c},
        {"v8": 0.526, "v7": 0.518, "v10": 0.492},
    )
    assert retro["exact_rank_match"] is True
    assert retro["concordant_pairs"] == 3
    assert retro["r2"] > 0.85


def test_dedupe_to_common_keys_merges_routes_and_rejects_pc_sids() -> None:
    df = pl.DataFrame({
        "qid": [1, 1, 1, 1],
        "ik14": ["AAAA", "AAAA", "BBBB", "CCCC"],
        "smiles": ["CCO", "CCO", "CCC", "CCN"],
        "metric_key": ["KEY_A", "KEY_A", "KEY_B", "~SURROGATE_C"],
        "member": [True, False, False, False],
        "written": [False, True, False, True],
        "generated": [False, True, True, True],
        "hyp": [False, True, True, True],
        "in_library": [True, False, False, False],
        "release": [1.0, 0.2, 0.5, 0.1],
        "specuni_norag": [0.4, 0.9, 0.7, 0.3],
        "w_rank": [10.0, 2.0, 5.0, 3.0],
    })
    km_in = {"CCN": "KEY_C_REAL"}
    merged, _ = dedupe_to_common_keys(df, key_map=km_in, workers=1)
    assert merged.height == 3
    assert not merged.select("qid", "metric_key").is_duplicated().any()

    row_a = merged.filter(pl.col("metric_key") == "KEY_A")
    assert row_a.height == 1
    assert bool(row_a["is_member"][0]) is True
    assert bool(row_a["is_written"][0]) is True
    assert int(row_a["n_routes_merged"][0]) == 2
    assert np.isclose(float(row_a["specuni_norag"][0]), 0.9)
    assert np.isclose(float(row_a["w_rank"][0]), 2.0)
    # Member's release must NOT be overwritten by a written row's release
    assert np.isclose(float(row_a["release"][0]), 1.0)

    # Surrogate `~` key replaced from key_map
    assert "KEY_C_REAL" in merged["metric_key"].to_list()

    # Null / empty metric_key rows with null/unparseable smiles must NOT silently collapse into one row
    df_null_mk = pl.DataFrame({
        "qid": [2, 2],
        "ik14": ["UNPARSE_1", "UNPARSE_2"],
        "smiles": [None, ""],
        "metric_key": [None, ""],
        "member": [True, True],
        "written": [False, False],
        "generated": [False, False],
        "hyp": [False, False],
        "in_library": [False, False],
        "release": [1.0, 0.5],
        "specuni_norag": [0.5, 0.4],
        "w_rank": [99.0, 99.0],
    })
    m_null, _ = dedupe_to_common_keys(df_null_mk, key_map={}, workers=1)
    assert m_null.height == 2
    assert set(m_null["metric_key"].to_list()) == {"UNPARSE_1", "UNPARSE_2"}

    # Empty DataFrame safety
    empty_m, _ = dedupe_to_common_keys(df.head(0), key_map=km_in, workers=1)
    assert empty_m.is_empty()
    assert "n_routes_merged" in empty_m.columns

    # Forbidden pc_sids must raise
    with pytest.raises(ValueError, match="forbidden"):
        dedupe_to_common_keys(df.with_columns(pl.lit(1).alias("pc_sids")))


def _synthetic_slot_table(n_q: int = 36) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, str]]:
    rng = np.random.default_rng(20261203)
    slot_rows = []
    owner_rows = []
    meta_rows = []
    truth_flags = []
    km: dict[str, str] = {}

    for q in range(1, n_q + 1):
        cls = "C3" if q % 3 == 0 else ("C1" if q % 6 == 1 else "C2")
        pool = "np" if q % 2 == 0 else "pub"
        is_c3 = cls == "C3"
        owner_rows.append({"qid": q, "pool": pool, "cls": cls, "family": f"fam_{q // 2}"})
        meta_rows.append({"qid": q, "pool": pool, "cls": cls, "has_ce": True, "query_mass": 320.0 + q, "median_peaks": 45.0, "scans": 3.0})

        # 5 DB members + 4 hypotheses (1 edit + 3 written), plus 1 multi-route duplicate on q==1
        for i in range(5):
            sm = f"C{'C' * (i + 1)}O"
            ik = f"M{q:03d}_{i:02d}"
            mk = f"MK_{ik}"
            km[sm] = mk
            is_true = (not is_c3) and (i == 0)
            bonus = 2.0 if is_true else (-0.6 if is_c3 else 0.0)
            s_val = float(2.0 - 0.5 * i + bonus + rng.normal(0, 0.15))
            slot_rows.append({
                "qid": q, "ik14": ik, "smiles": sm, "metric_key": mk,
                "written": False, "member": True, "generated": False, "hyp": False, "in_library": cls == "C1" and i == 0,
                "s": s_val, "s2": s_val, "q": s_val * 0.5, "prior": 0.1 * i, "pmi": s_val * 0.5 - 0.1 * i,
                "sampled": 0.0, "w_rank": 99.0, "release": s_val, "a": 0.8 if cls == "C1" and i == 0 else 0.1,
                "f0": -0.2 * (i // 3), "formula": f"C{6 + i // 3}H12O2", "served_formula": "C6H12O2",
                "fh_logp": -0.1 * (i // 3), "c1_prob": 0.92 if (cls == "C1" and i == 0) else 0.05,
                "specuni_rag": float(0.6 + 0.3 * bonus + rng.normal(0, 0.05)),
                "specuni_norag": float(0.5 + 0.3 * bonus + rng.normal(0, 0.05)),
                "specuni_fwd": float(0.5 + 0.25 * bonus + rng.normal(0, 0.05)),
                "e2e_score": float(0.5 + 0.3 * bonus + rng.normal(0, 0.05)),
                "tc_v3_rag": float(0.5 + 0.3 * bonus + rng.normal(0, 0.05)),
                "tc_v3_norag": float(0.4 + 0.25 * bonus + rng.normal(0, 0.05)),
                "fwd5_bilat": float(0.5 + 0.25 * bonus + rng.normal(0, 0.05)),
                "fwd45_tta_ll": float(-5.0 + 0.5 * bonus + rng.normal(0, 0.1)),
                "fwd45_stock_ll": float(-5.0 + 0.5 * bonus + rng.normal(0, 0.1)),
            })
            truth_flags.append(is_true)

        for j in range(4):
            is_wr = j > 0
            sm = f"N{'C' * (j + 1)}O"
            ik = f"H{q:03d}_{j:02d}"
            mk = f"MK_{ik}"
            km[sm] = mk
            is_true = is_c3 and (j == 0)
            bonus = 2.5 if is_true else (-0.8 if not is_c3 else -0.2)
            s_val = float(1.5 - 0.5 * j + bonus + rng.normal(0, 0.15))
            slot_rows.append({
                "qid": q, "ik14": ik, "smiles": sm, "metric_key": mk,
                "written": is_wr, "member": False, "generated": True, "hyp": True, "in_library": False,
                "s": s_val, "s2": s_val, "q": s_val * 0.4, "prior": 0.2, "pmi": s_val * 0.4 - 0.2,
                "sampled": 1.0 if is_wr else 0.0, "w_rank": float(j + 1), "release": s_val - 0.5, "a": 0.2,
                "f0": 0.0, "formula": "C6H12O2", "served_formula": "C6H12O2",
                "fh_logp": 0.0, "c1_prob": 0.02,
                "specuni_rag": float(0.6 + 0.35 * bonus + rng.normal(0, 0.05)),
                "specuni_norag": float(0.5 + 0.35 * bonus + rng.normal(0, 0.05)),
                "specuni_fwd": float(0.5 + 0.30 * bonus + rng.normal(0, 0.05)),
                "e2e_score": float(0.5 + 0.35 * bonus + rng.normal(0, 0.05)),
                "tc_v3_rag": float(0.5 + 0.35 * bonus + rng.normal(0, 0.05)),
                "tc_v3_norag": float(0.4 + 0.30 * bonus + rng.normal(0, 0.05)),
                "fwd5_bilat": float(0.5 + 0.30 * bonus + rng.normal(0, 0.05)),
                "fwd45_tta_ll": float(-5.0 + 0.5 * bonus + rng.normal(0, 0.1)),
                "fwd45_stock_ll": float(-5.0 + 0.5 * bonus + rng.normal(0, 0.1)),
            })
            truth_flags.append(is_true)

    return (
        pl.DataFrame(slot_rows),
        pl.DataFrame(owner_rows),
        pl.DataFrame(meta_rows),
        np.array(truth_flags, dtype=bool),
        km,
    )


def test_conformal_novelty_and_common_key_bundle_roundtrip(tmp_path: Path) -> None:
    slots, owners, meta, truth_mask, km = _synthetic_slot_table(n_q=36)
    common_df, km = dedupe_to_common_keys(slots, key_map=km, workers=1)
    assert common_df.height == slots.height

    phys = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        weights=(0.25, 0.25, 0.10, 0.40),
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
    )
    sf_w = slotfill.Weights.of(
        "test",
        ("s_gap", "f0_gap", "a_gap"),
        np.array([0.8, 0.5, 0.3]),
        np.zeros(3),
        np.ones(3),
        1.0,
        {},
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

    nov, post = CommonKeyPosteriorModel.fit(
        common_df,
        truth_mask,
        owners,
        arm1,
        sf_w,
        query_meta=meta,
        protocol_meta=meta,
        c3_slate_prior=0.12,
    )
    # Conformal novelty model serialization & NaN resilience
    q_in = extract_query_novelty_inputs(
        common_df,
        p_phys_joint=np.zeros(common_df.height),
        u_member=common_df["release"].to_numpy(),
        query_meta=meta,
    ).with_columns(pl.when(pl.col("qid") == 1).then(float("nan")).otherwise(pl.col("best_su_norag")).alias("best_su_norag"))
    nov_rt = ConformalNoveltyModel.from_dict(nov.to_dict())
    f1 = nov.featurize(q_in)
    f2 = nov_rt.featurize(q_in)
    assert np.allclose(f1["novelty_logit"].to_numpy(), f2["novelty_logit"].to_numpy(), atol=1e-12)
    assert np.isfinite(f1["p_absent_conformal"].to_numpy()).all()

    bundle = CommonKeyBundle(
        version="test-v12",
        pure_physics=phys,
        arm1_within_formula=arm1,
        novelty_model=nov,
        common_key_posterior=post,
        slot_fill_weights_rel="test",
    )
    b_path = tmp_path / "bundle.json"
    bundle.save(b_path)
    loaded = CommonKeyBundle.load(b_path)

    top1, sc1, qp1, diag1, _ = score_common_key_bundle(slots, bundle, sf_w, query_meta=meta, key_map=km, k=5, workers=1)
    top2, sc2, qp2, diag2, _ = score_common_key_bundle(slots, loaded, sf_w, query_meta=meta, key_map=km, k=5, workers=1)

    assert np.allclose(sc1, sc2, atol=1e-12)
    assert top1.equals(top2)
    assert diag1["dup_metric_key_qids"] == 0
    assert diag1["nan_count"] == 0
    assert diag2["dup_metric_key_qids"] == 0
    assert ((qp1["p_absent"].to_numpy() > 0.0) & (qp1["p_absent"].to_numpy() < 1.0)).all()
    assert ((qp1["p_outside_slate"].to_numpy() >= 0.0) & (qp1["p_outside_slate"].to_numpy() <= 1.0)).all()
    assert ((qp1["pi_slate"].to_numpy() > 0.0) & (qp1["pi_slate"].to_numpy() < 1.0)).all()

    # C3 queries must get meaningfully higher P_abs & P_outside_slate than C1/C2 queries on synthetic fixture
    q_chk = owners.select("qid", "cls").join(qp1.select("qid", "p_absent", "p_outside_slate"), on="qid", how="left")
    c3_pabs = float(q_chk.filter(pl.col("cls") == "C3")["p_absent"].mean())
    db_pabs = float(q_chk.filter(pl.col("cls") != "C3")["p_absent"].mean())
    assert c3_pabs > db_pabs + 0.15

    # Law of Total Probability sum invariant: sum_{k in slate} P(k|S) + P_outside(S) == 1.0 when n_m, n_h <= k_norm
    prob_sum_q = (
        common_df.select("qid")
        .with_columns(pl.Series("p", np.exp(sc1)))
        .group_by("qid")
        .agg(pl.col("p").sum().alias("p_in_sum"))
        .join(qp1.select("qid", "p_outside_slate"), on="qid", how="left")
    )
    total_mass = prob_sum_q["p_in_sum"].to_numpy() + prob_sum_q["p_outside_slate"].to_numpy()
    assert np.allclose(total_mass, 1.0, atol=1e-5)

    # Multi-route merge test: duplicate key appearing as both member and written must retain non-NaN hypothesis rank,
    # strictly exceed both single-route components via logaddexp, and preserve exact Law-of-Total-Probability sum == 1.0!
    dup_row = slots.filter((pl.col("qid") == 1) & (pl.col("ik14") == "M001_00")).with_columns(
        pl.lit(False).alias("member"), pl.lit(True).alias("written"), pl.lit(True).alias("hyp")
    )
    slots_multi = pl.concat([slots, dup_row])
    top_m, sc_m, qp_m, diag_m, _ = score_common_key_bundle(slots_multi, loaded, sf_w, query_meta=meta, key_map=km, k=5, workers=1)
    assert diag_m["dup_metric_key_qids"] == 0
    assert diag_m["common_key_rows"] == slots.height
    assert top_m.height == owners.height
    common_multi, _ = dedupe_to_common_keys(slots_multi, key_map=km, workers=1)
    _, rdict_m, _ = _compute_route_tables(common_multi, loaded.arm1_within_formula, sf_w, query_meta=meta)
    multi_m001_idx = int(np.flatnonzero((common_multi["qid"].to_numpy() == 1) & (common_multi["ik14"].to_numpy() == "M001_00"))[0])
    assert bool(rdict_m["is_m"][multi_m001_idx]) and bool(rdict_m["is_h"][multi_m001_idx])
    assert int(rdict_m["rk_h"][multi_m001_idx]) <= 5  # NOT dead-last NaN!
    assert float(rdict_m["ut_h"][multi_m001_idx]) > -8.0
    # Verify exact Law of Total Probability sum == 1.0 even with multi-route key merged via logaddexp
    prob_sum_m = (
        common_multi.select("qid")
        .with_columns(pl.Series("p", np.exp(sc_m)))
        .group_by("qid")
        .agg(pl.col("p").sum().alias("p_in_sum"))
        .join(qp_m.select("qid", "p_outside_slate"), on="qid", how="left")
    )
    assert np.allclose(prob_sum_m["p_in_sum"].to_numpy() + prob_sum_m["p_outside_slate"].to_numpy(), 1.0, atol=1e-5)

    # Empty-member query and empty-hypothesis query edge cases (zero NaNs, route masses zeroed cleanly)
    slots_no_hyp = slots.filter((pl.col("qid") == 1) & pl.col("member"))
    _, sc_nh, qp_nh, diag_nh, _ = score_common_key_bundle(slots_no_hyp, loaded, sf_w, query_meta=meta, key_map=km, k=5, workers=1)
    assert np.isfinite(sc_nh).all() and diag_nh["nan_count"] == 0
    assert float(qp_nh["pi_slate"][0]) < 1e-5

    slots_no_mem = slots.filter((pl.col("qid") == 3) & (~pl.col("member")))
    _, sc_nm, qp_nm, diag_nm, _ = score_common_key_bundle(slots_no_mem, loaded, sf_w, query_meta=meta, key_map=km, k=5, workers=1)
    assert np.isfinite(sc_nm).all() and diag_nm["nan_count"] == 0
    assert float(qp_nm["pi_slate"][0]) > 1.0 - 1e-5

    # Empty input safety
    top_e, sc_e, qp_e, diag_e, _ = score_common_key_bundle(slots.head(0), loaded, sf_w, query_meta=meta, key_map=km, k=5, workers=1)
    assert top_e.is_empty() and len(sc_e) == 0 and qp_e.is_empty() and diag_e["nan_count"] == 0
