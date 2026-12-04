"""Unit tests for the zero-H2 Board-Matched Evaluation Gate and v12-CommonKey Bayesian Posterior Issuer."""

from __future__ import annotations

import sys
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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
    km_in = {"CCO": "KEY_A", "CCC": "KEY_B", "CCN": "KEY_C_REAL"}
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
    assert float(qp_nh.filter(pl.col("qid") == 1)["pi_slate"][0]) < 1e-5

    slots_no_mem = slots.filter((pl.col("qid") == 3) & (~pl.col("member")))
    _, sc_nm, qp_nm, diag_nm, _ = score_common_key_bundle(slots_no_mem, loaded, sf_w, query_meta=meta, key_map=km, k=5, workers=1)
    assert np.isfinite(sc_nm).all() and diag_nm["nan_count"] == 0
    assert float(qp_nm.filter(pl.col("qid") == 3)["pi_slate"][0]) > 1.0 - 1e-5

    # Empty input safety: query_meta=None -> empty q_pred; query_meta=meta -> preserves empty-slate queries with p_outside=1.0
    top_e, sc_e, qp_e, diag_e, _ = score_common_key_bundle(slots.head(0), loaded, sf_w, query_meta=None, key_map=km, k=5, workers=1)
    assert top_e.is_empty() and len(sc_e) == 0 and qp_e.is_empty() and diag_e["nan_count"] == 0
    top_em, sc_em, qp_em, diag_em, _ = score_common_key_bundle(slots.head(0), loaded, sf_w, query_meta=meta, key_map=km, k=5, workers=1)
    assert top_em.is_empty() and len(sc_em) == 0 and qp_em.height == meta.height and diag_em["nan_count"] == 0
    assert np.allclose(qp_em["p_outside_slate"].to_numpy(), 1.0, atol=1e-12)


# ---- Codex-Retainer Group A Regression Tests (P1-A1..P1-A2, P2-A1..P2-A6) ----


def _make_fitted_commonkey_bundle() -> tuple[CommonKeyBundle, slotfill.Weights, pl.DataFrame, pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, str]]:
    slots, owners, meta, truth_mask, km = _synthetic_slot_table(n_q=36)
    common_df, km = dedupe_to_common_keys(slots, key_map=km, workers=1)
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
        common_df, truth_mask, owners, arm1, sf_w, query_meta=meta, protocol_meta=meta, c3_slate_prior=0.12
    )
    bundle = CommonKeyBundle(
        version="test-v12-sweep1",
        pure_physics=phys,
        arm1_within_formula=arm1,
        novelty_model=nov,
        common_key_posterior=post,
        slot_fill_weights_rel="test",
    )
    return bundle, sf_w, slots, owners, meta, truth_mask, km


def test_p1_a1_commonkey_native_kaggle_slate_and_slot_fill_join_preserves_null_s2() -> None:
    """P1-A1: CommonKey must score default native Kaggle slates (stripped s2/s, live phys_* cols)
    AND join scored_slate onto full_slots while preserving genuine rescue s2=NULL rows cleanly."""
    from casmi.v8_unify.common_key import score_common_key_on_slot_fill
    from casmi.v8_unify.decision import prepare_slot_fill_with_scored_slate
    from casmi.v10_native.serve import sanitize_v10_slots

    bundle, sf_w, slots, _, meta, _, km = _make_fitted_commonkey_bundle()

    # 1. Default native Kaggle slate: sanitize_v10_slots(keep_s2=False) strips s2 & s,
    #    and live engines emit phys_* column names (phys_e2e_tta, phys_tc_tta_norag, phys_fwd40_bilat, phys_fwd45_tta).
    q1 = slots.filter(pl.col("qid") == 1)
    native = sanitize_v10_slots(q1, keep_s2=False).drop(
        ["tc_v3_rag", "tc_v3_norag", "fwd5_bilat", "fwd45_tta_ll", "fwd45_stock_ll"], strict=False
    ).with_columns(
        pl.Series("phys_e2e_tta", q1["e2e_score"].to_numpy()),
        pl.Series("phys_tc_v3_rag", q1["tc_v3_rag"].to_numpy()),
        pl.Series("phys_tc_tta_norag", q1["tc_v3_norag"].to_numpy()),
        pl.Series("phys_fwd40_bilat", q1["fwd5_bilat"].to_numpy()),
        pl.Series("phys_fwd45_tta", q1["fwd45_tta_ll"].to_numpy()),
    )
    assert "s2" not in native.columns and "s" not in native.columns
    top_nat, sc_nat, qp_nat, diag_nat, _ = score_common_key_bundle(
        native, bundle, sf_w, query_meta=meta.filter(pl.col("qid") == 1), key_map=km, k=5, workers=1
    )
    assert top_nat.height == 1 and len(top_nat["smiles"][0]) == 5
    assert np.isfinite(sc_nat).all() and diag_nat["nan_count"] == 0 and diag_nat["dup_metric_key_qids"] == 0
    assert float(qp_nat["p_absent"][0]) > 0.0

    # 2. Full slot_fill + live scored_slate join with a FormulaHead-rescued DB row (absent from full_slots -> s2=NULL)
    full_slots_q1 = q1.drop(
        ["specuni_rag", "specuni_norag", "specuni_fwd", "e2e_score", "tc_v3_rag", "tc_v3_norag", "fwd5_bilat", "fwd45_tta_ll", "fwd45_stock_ll"]
    )
    rescue_row = pl.DataFrame({
        "qid": [1],
        "ik14": ["RESCUE_DB_0001"],
        "smiles": ["c1ccccc1O"],
        "formula": ["C6H6O"],
        "member": [True],
        "written": [False],
        "generated": [False],
        "hyp": [False],
        "specuni_rag": [4.0],
        "specuni_norag": [4.0],
        "specuni_fwd": [3.8],
        "phys_e2e_tta": [4.0],
        "phys_tc_v3_rag": [4.0],
        "phys_tc_tta_norag": [3.8],
        "phys_fwd40_bilat": [4.0],
        "phys_fwd45_tta": [-1.0],
        "fh_logp": [-0.05],
        "fh_prob": [0.95],
        "c1_prob": [0.05],
    })
    slate_q1 = pl.concat(
        [
            native.select(
                "qid", "ik14", "smiles", "formula", "member", "written", "generated", "hyp",
                "specuni_rag", "specuni_norag", "specuni_fwd",
                "phys_e2e_tta", "phys_tc_v3_rag", "phys_tc_tta_norag", "phys_fwd40_bilat", "phys_fwd45_tta",
                "fh_logp", pl.lit(0.5).alias("fh_prob"), "c1_prob",
            ),
            rescue_row,
        ],
        how="vertical_relaxed",
    )
    prep_work, _, _, n_resc_prep, _ = prepare_slot_fill_with_scored_slate(
        full_slots_q1,
        slate_q1,
        pure_physics=bundle.pure_physics,
        key_map=km,
        workers=1,
        strict_required_engines=True,
    )
    assert n_resc_prep == 1
    assert prep_work.filter(pl.col("smiles") == "c1ccccc1O")["s2"][0] is None
    assert prep_work.filter(pl.col("smiles") == "CCO")["s2"][0] is not None

    top_sf, sc_sf, _, diag_sf, _ = score_common_key_on_slot_fill(
        full_slots_q1,
        slate_q1,
        bundle,
        sf_w,
        query_meta=meta.filter(pl.col("qid") == 1),
        key_map=km,
        k=10,
        workers=1,
        strict_required_engines=True,
    )
    assert diag_sf["rescued_rows_included"] == 1
    assert diag_sf["dup_metric_key_qids"] == 0 and diag_sf["nan_count"] == 0
    assert np.isfinite(sc_sf).all()
    assert "c1ccccc1O" in top_sf["smiles"][0].to_list()

    # 3. Native slate with ONLY live phys_* columns (no release/s2/s) ranks higher physics #1 (never collapses to ik14)
    phys_only = pl.DataFrame({
        "qid": [1, 1],
        "ik14": ["AAA_LOW", "ZZZ_HIGH"],
        "smiles": ["CCO", "c1ccccc1O"],
        "formula": ["C2H6O", "C6H6O"],
        "member": [True, True],
        "written": [False, False],
        "phys_e2e_tta": [0.1, 5.0],
        "phys_tc_v3_rag": [0.1, 5.0],
        "phys_fwd40_bilat": [0.1, 5.0],
        "phys_fwd45_tta": [-5.0, -0.1],
    })
    top_po, sc_po, _, diag_po, _ = score_common_key_bundle(
        phys_only, bundle, sf_w, query_meta=meta.filter(pl.col("qid") == 1), key_map={}, k=5, workers=1
    )
    assert np.isfinite(sc_po).all() and diag_po["nan_count"] == 0
    assert top_po["smiles"][0][0] == "c1ccccc1O"


def test_p1_a2_fit_eval_refuses_export_when_no_arm_passes_gates(tmp_path: Path) -> None:
    """P1-A2: fit_eval_v12_commonkey must raise and NEVER overwrite bundle_out when NO arm passes all gates."""
    from scripts.v12_commonkey.fit_eval_v12_commonkey import _select_and_export_winner

    bundle, *_ = _make_fitted_commonkey_bundle()
    out_p = tmp_path / "existing_bundle.json"
    sentinel = '{"sentinel": "must_not_overwrite"}\n'
    out_p.write_text(sentinel)

    failing_results = {
        "arm_sg_fail": {
            "scalars": {"bmg": 0.90, "h1": 0.70, "np500": 0.90},
            "kill_gates": {
                "beat_v11_bmg": True,
                "h1_ge_0610": True,
                "np500_ge_0845": True,
                "w1_c2_ge_0855": True,
                "w1_c3_np_ge_0740": True,
                "w1_c1_ge_0820": True,
                "swapguard_pass": False,
                "h1_pi_gt50_cut_50pct": True,
                "ALL_PASS": False,
            },
        },
        "arm_h1_fail": {
            "scalars": {"bmg": 0.88, "h1": 0.6099, "np500": 0.90},
            "kill_gates": {
                "beat_v11_bmg": True,
                "h1_ge_0610": False,
                "np500_ge_0845": True,
                "w1_c2_ge_0855": True,
                "w1_c3_np_ge_0740": True,
                "w1_c1_ge_0820": True,
                "swapguard_pass": True,
                "h1_pi_gt50_cut_50pct": True,
                "ALL_PASS": False,
            },
        },
    }
    with pytest.raises(RuntimeError, match="NO arm passed"):
        _select_and_export_winner(failing_results, {"arm_sg_fail": bundle, "arm_h1_fail": bundle}, out_p)
    assert out_p.read_text() == sentinel


def test_p2_a1_dedupe_resolves_canonical_metric_key_and_is_order_independent() -> None:
    """P2-A1: Resolve canonical metric_key BEFORE dedup even when stale/raw metric_key is present,
    and select representatives deterministically via (route_prio, release/score desc, s2 desc nulls_last, ik14 asc, smiles asc)."""
    # Real keto-enol tautomer pair: CC(=O)C and CC(O)=C share canonical metric_key CSCPPACGZOOCGX
    df_taut = pl.DataFrame({
        "qid": [1, 1],
        "ik14": ["CSCPPACGZOOCGX", "NARVIWMVBMUEOG"],
        "smiles": ["CC(=O)C", "CC(O)=C"],
        "metric_key": ["CSCPPACGZOOCGX", "NARVIWMVBMUEOG"],  # Non-tilde stale raw ik14!
        "member": [True, False],
        "written": [False, True],
        "release": [1.0, 2.0],
        "s2": [0.8, 0.9],
        "specuni_norag": [0.4, 0.9],
    })
    merged_t, _ = dedupe_to_common_keys(df_taut, key_map={}, workers=1)
    assert merged_t.height == 1
    assert merged_t["metric_key"][0] == "CSCPPACGZOOCGX"
    assert bool(merged_t["is_member"][0]) and bool(merged_t["is_written"][0])
    assert int(merged_t["n_routes_merged"][0]) == 2
    assert np.isclose(float(merged_t["specuni_norag"][0]), 0.9)

    # Permutation invariance with tied release/route_prio broken by s2 desc nulls_last, ik14 asc, smiles asc
    df_tie = pl.DataFrame({
        "qid": [1, 1, 1, 1],
        "ik14": ["SAMEIK14", "SAMEIK14", "SAMEIK14", "SAMEIK14"],
        "smiles": ["C[C@H](O)F", "C[C@@H](O)F", "CC(O)F", "C[C@H](O)F"],
        "member": [True, True, True, True],
        "written": [False, False, False, False],
        "release": [1.0, 1.0, 1.0, 1.0],
        "score": [2.0, 2.0, 2.0, 2.0],
        "s2": [None, 0.5, 0.5, 0.2],
    })
    km_same = {s: "SHARED_MK_0001" for s in df_tie["smiles"].to_list()}
    m_fwd, _ = dedupe_to_common_keys(df_tie, key_map=km_same, workers=1)
    m_rev, _ = dedupe_to_common_keys(df_tie.reverse(), key_map=km_same, workers=1)
    assert m_fwd.equals(m_rev)
    # Highest finite s2 (0.5), then smiles asc ("CC(O)F" < "C[C@@H](O)F")!
    assert m_fwd["smiles"][0] == "CC(O)F"
    assert np.isclose(float(m_fwd["s2"][0]), 0.5)


def test_p2_a2_null_route_flags_and_query_meta_only_empty_slates() -> None:
    """P2-A2: Normalize null route flags on BOTH duplicate & no-duplicate paths, and preserve query_meta-only empty slates."""
    df_nodup = pl.DataFrame({
        "qid": [1, 1],
        "ik14": ["K1", "K2"],
        "smiles": ["CCO", "CCC"],
        "member": [True, None],
        "written": [None, None],
        "hyp": [None, None],
        "generated": [None, None],
        "release": [1.0, 0.5],
    })
    m_nd, _ = dedupe_to_common_keys(df_nodup, key_map={"CCO": "MK1", "CCC": "MK2"}, workers=1)
    for c in ("written", "member", "hyp", "generated", "is_member", "is_edit", "is_written"):
        assert m_nd[c].null_count() == 0
    assert m_nd["member"].to_list() == [True, False]
    assert m_nd["written"].to_list() == [False, False]
    assert m_nd["hyp"].to_list() == [False, True]

    # Duplicate path also normalizes null flags
    df_dup = pl.concat([df_nodup, df_nodup.head(1).with_columns(pl.lit(None, dtype=pl.Boolean).alias("member"))])
    m_d, _ = dedupe_to_common_keys(df_dup, key_map={"CCO": "MK1", "CCC": "MK2"}, workers=1)
    for c in ("written", "member", "hyp", "generated", "is_member", "is_edit", "is_written"):
        assert m_d[c].null_count() == 0

    # Query present ONLY in query_meta (empty slate) -> preserved with p_outside_slate == 1.0
    bundle, sf_w, slots, _, meta, _, km = _make_fitted_commonkey_bundle()
    q1_slots = slots.filter(pl.col("qid") == 1)
    meta_with_empty = pl.concat([
        meta.filter(pl.col("qid") == 1),
        pl.DataFrame({"qid": [999], "pool": ["np"], "cls": ["C3"], "has_ce": [True], "query_mass": [410.0], "median_peaks": [35.0], "scans": [2.0]}),
    ])
    _, _, qp, _, _ = score_common_key_bundle(q1_slots, bundle, sf_w, query_meta=meta_with_empty, key_map=km, k=5, workers=1)
    assert set(qp["qid"].to_list()) == {1, 999}
    empty_row = qp.filter(pl.col("qid") == 999)
    assert float(empty_row["n_members"][0]) == 0.0
    assert float(empty_row["n_hyps"][0]) == 0.0
    assert np.isclose(float(empty_row["p_outside_slate"][0]), 1.0, atol=1e-12)


def test_p2_a3_posterior_mass_normalization_strictly_sums_to_one_above_k_norm() -> None:
    """P2-A3: Route probabilities and total posterior mass must sum strictly to 1.0 even when n_m, n_h > k_norm=25."""
    from casmi.v8_unify.common_key import _normalized_route_logp

    n_m, n_h = 40, 35
    qids = np.ones(n_m + n_h, dtype=np.int64)
    is_m = np.array([True] * n_m + [False] * n_h)
    is_h = ~is_m
    ut = np.linspace(0.0, -3.0, n_m + n_h)
    rk_m = np.concatenate([np.arange(1, n_m + 1), np.full(n_h, 9999)])
    rk_h = np.concatenate([np.full(n_m, 9999), np.arange(1, n_h + 1)])
    lr_m = np.log(np.maximum(rk_m, 1))
    lr_h = np.log(np.maximum(rk_h, 1))

    lp_m = _normalized_route_logp(qids, is_m, ut, lr_m, rk_m, tau=1.0, gamma=0.4, k_norm=25)
    lp_h = _normalized_route_logp(qids, is_h, ut, lr_h, rk_h, tau=1.0, gamma=0.8, k_norm=25)
    assert np.isclose(float(np.exp(lp_m[is_m]).sum()), 1.0, atol=1e-12)
    assert np.isclose(float(np.exp(lp_h[is_h]).sum()), 1.0, atol=1e-12)

    # End-to-end Law of Total Probability sum == 1.0 with > 25 rows per route!
    bundle, sf_w, slots, _, meta, _, _ = _make_fitted_commonkey_bundle()
    base_m = slots.filter((pl.col("qid") == 1) & pl.col("member")).head(1)
    base_h = slots.filter((pl.col("qid") == 1) & (~pl.col("member"))).head(1)
    big_rows = []
    km_big: dict[str, str] = {}
    for i in range(35):
        sm = f"C{'C' * (i % 10 + 1)}O"
        mk = f"BIG_M_{i:03d}"
        km_big[f"{sm}_{i}"] = mk
        big_rows.append(base_m.with_columns(pl.lit(f"IK_M_{i:03d}").alias("ik14"), pl.lit(mk).alias("metric_key"), pl.lit(sm).alias("smiles"), pl.lit(float(5.0 - 0.1 * i)).alias("release")))
    for j in range(30):
        sm = f"N{'C' * (j % 10 + 1)}O"
        mk = f"BIG_H_{j:03d}"
        big_rows.append(base_h.with_columns(pl.lit(f"IK_H_{j:03d}").alias("ik14"), pl.lit(mk).alias("metric_key"), pl.lit(sm).alias("smiles"), pl.lit(float(3.0 - 0.1 * j)).alias("release")))
    # Use unique fake smiles in key_map so all 65 rows stay distinct after dedup
    big_df = pl.concat(big_rows).with_columns(
        pl.concat_str([pl.lit("SM_"), pl.col("metric_key")]).alias("smiles")
    )
    km_uniq = {f"SM_{mk}": mk for mk in big_df["metric_key"].to_list()}
    _, sc_big, qp_big, _, _ = score_common_key_bundle(
        big_df, bundle, sf_w, query_meta=meta.filter(pl.col("qid") == 1), key_map=km_uniq, k=25, workers=1
    )
    total_mass = float(np.exp(sc_big).sum()) + float(qp_big["p_outside_slate"][0])
    assert np.isclose(total_mass, 1.0, atol=1e-6), f"Posterior mass violated Law of Total Probability: {total_mass}"


def test_p2_a4_novelty_route_fit_excludes_c2_owner_events() -> None:
    """P2-A4: Novelty-route conditional fit must filter by owner event (cls == 'C3') so C2 truths NEVER train (tau_h, gamma_h)."""
    from casmi.v8_unify.common_key import _fit_conditional_route

    # 4 queries: q=1,2 are C2 (DB-present); q=3,4 are C3 (true absent)
    owners = pl.DataFrame({
        "qid": [1, 2, 3, 4],
        "pool": ["np", "pub", "np", "pub"],
        "cls": ["C2", "C2", "C3", "C3"],
        "family": ["f1", "f2", "f3", "f4"],
    })
    # For C3 (q=3,4): rank 1 is truth (ut_h=0.0, rk_h=1), rank 2 is decoy (ut_h=-2.0, rk_h=2).
    # For C2 (q=1,2): truth is at rank 2 (ut_h=-4.0, rk_h=2) on hypothesis route (adversarial!).
    qid = np.array([1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    truth = np.array([False, True, False, True, True, False, True, False], dtype=bool)
    ut_h = np.array([0.0, -4.0, 0.0, -4.0, 0.0, -2.0, 0.0, -2.0], dtype=np.float64)
    rk_h = np.array([1, 2, 1, 2, 1, 2, 1, 2], dtype=np.int32)
    lr_h = np.log(rk_h.astype(np.float64))

    rdict_with_c2_h = {
        "qid": qid,
        "is_m": np.array([True, True, True, True, False, False, False, False]),
        "is_h": np.ones(8, dtype=bool),  # C2 rows ALSO eligible on hypothesis route!
        "ut_m": ut_h,
        "lr_m": lr_h,
        "rk_m": rk_h,
        "ut_h": ut_h,
        "lr_h": lr_h,
        "rk_h": rk_h,
    }
    rdict_c3_only_h = {
        **rdict_with_c2_h,
        "is_h": np.array([False, False, False, False, True, True, True, True]),
    }
    tau_a, gamma_a = _fit_conditional_route(rdict_with_c2_h, truth, owners, is_member_route=False)
    tau_b, gamma_b = _fit_conditional_route(rdict_c3_only_h, truth, owners, is_member_route=False)
    assert np.isclose(tau_a, tau_b, atol=1e-12)
    assert np.isclose(gamma_a, gamma_b, atol=1e-12)


def test_p2_a5_conformal_novelty_ties_and_heldout_family_residuals() -> None:
    """P2-A5: Ties count in conformal upper tail (>=) and held-out family residuals are used during fit."""
    from casmi.v8_unify.common_key import ConformalCalibrator

    # 1. Exact tie test: all calibration quantiles == 0.0, test point z == 0.0 -> p_val == 1.0 (NOT ~0.0098!)
    cal = ConformalCalibrator(
        col="best_su_norag",
        sign=-1.0,
        beta=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        resid_sd=0.1,
        calib_quantiles=tuple([0.0] * 101),
    )
    q_exact = pl.DataFrame({"qid": [1], "best_su_norag": [1.0], "query_mass": [300.0], "median_peaks": [30.0], "scans": [2.0], "n_members": [10.0], "n_formulas": [2.0]})
    X_ctx = np.array([[1.0, np.log(300.0), np.log1p(30.0), np.log1p(2.0), np.log1p(10.0), np.log1p(2.0)]])
    z, cdf = cal.transform(q_exact, X_ctx)
    p_val = 1.0 - float(cdf[0])
    assert np.isclose(float(z[0]), 0.0, atol=1e-12)
    assert np.isclose(p_val, 1.0, atol=1e-12), f"Exact match got anomalous conformal p_val={p_val}"

    # 2. Held-out family residual calibration test: constant exact C2 signal -> held-out exact match gets p_val == 1.0
    owners = pl.DataFrame({
        "qid": list(range(1, 31)),
        "pool": ["np"] * 15 + ["pub"] * 15,
        "cls": ["C2"] * 24 + ["C3"] * 6,
        "family": [f"fam_{i // 3}" for i in range(30)],
    })
    q_nov = pl.DataFrame({
        "qid": list(range(1, 31)),
        "best_su_norag": [0.8] * 24 + [0.1] * 6,
        "query_mass": [300.0 + i for i in range(30)],
        "median_peaks": [40.0] * 30,
        "scans": [3.0] * 30,
        "n_members": [20.0] * 30,
        "n_formulas": [4.0] * 30,
    })
    nov = ConformalNoveltyModel.fit(
        q_nov,
        owners,
        signals=(("best_su_norag", -1.0),),
        feature_names=("conf_best_su_norag",),
    )
    f_out = nov.featurize(q_nov.filter(pl.col("qid") == 1))
    assert float(f_out["conf_p_best_su_norag"][0]) > 0.5, f"Exact match got too-small p={f_out['conf_p_best_su_norag'][0]}"


def test_p2_a6_board_gate_poststrat_bootstrap_and_full_precision_gates() -> None:
    """P2-A6: Reapply fixed board cell weights on EVERY bootstrap draw (zero pool/CE mixture drift)
    and use full-precision floats for kill-gate comparisons."""
    from scripts.v12_commonkey.fit_eval_v12_commonkey import _check_kill_gates

    # 1. Zero mixture drift under family resampling when every (pool, cls, has_ce) subcell has constant delta
    #    (different across pools/CE, zero variance within each subcell; 30 families per subcell so every draw hits all subcells)
    rows, meta = [], []
    base_vals, arm_vals = [], []
    subcell_deltas = {
        ("np", "C1", True): 0.01,
        ("pub", "C1", True): 0.09,
        ("pub", "C1", False): -0.05,
        ("e180", "C2", True): -0.08,
        ("np", "C2", True): 0.04,
        ("pub", "C2", True): 0.12,
        ("pub", "C2", False): -0.06,
        ("e180", "C3", True): -0.10,
        ("np", "C3", True): 0.07,
        ("pub", "C3", True): 0.15,
        ("pub", "C3", False): -0.04,
    }
    qid = 1
    for (pool, cls, has_ce), delta in subcell_deltas.items():
        for i in range(30):
            rows.append({"qid": qid, "pool": pool, "cls": cls, "family": f"{pool}_{cls}_{int(has_ce)}_{i}"})
            meta.append({"qid": qid, "pool": pool, "cls": cls, "has_ce": has_ce})
            base_vals.append(0.5)
            arm_vals.append(0.5 + delta)
            qid += 1
    owners = pl.DataFrame(rows)
    meta_df = pl.DataFrame(meta)
    w1_base = np.array(base_vals, dtype=np.float64)
    w1_arm = np.array(arm_vals, dtype=np.float64)
    h1_o = pl.DataFrame({"qid": list(range(1, 21)), "family": [f"h_{i}" for i in range(20)]})
    np_o = pl.DataFrame({"qid": list(range(1, 21)), "family": [f"n_{i}" for i in range(20)]})
    h1_b, h1_a = np.full(20, 0.5), np.full(20, 0.55)
    np_b, np_a = np.full(20, 0.6), np.full(20, 0.63)

    rep = evaluate_board_matched_gate(
        w1_rr=w1_arm,
        w1_owners=owners,
        h1_rr=h1_a,
        h1_owners=h1_o,
        np500_rr=np_a,
        np500_owners=np_o,
        protocol_meta=meta_df,
        baseline={"w1": w1_base, "h1": h1_b, "np500": np_b},
        draws=200,
    )
    bmg_boot = rep["paired_vs_base"]["bmg"]
    w1b_boot = rep["paired_vs_base"]["w1_board_weighted"]
    assert abs(bmg_boot["ci95"][1] - bmg_boot["ci95"][0]) < 1e-12, f"Pool/CE mixture drifted in BMG bootstrap: {bmg_boot}"
    assert abs(w1b_boot["ci95"][1] - w1b_boot["ci95"][0]) < 1e-12, f"Pool/CE mixture drifted in W1-board bootstrap: {w1b_boot}"

    # 2. Full-precision gate decisions (no 5-decimal rounding distortion!)
    sc_just_below = {
        "bmg": 0.700003,
        "h1": 0.609996,  # rounds to 0.61000 at 5 decimals, but strictly < 0.610!
        "np500": 0.850,
        "w1_c2": 0.860,
        "w1_c3_np": 0.750,
        "w1_c1": 0.825,
    }
    g = _check_kill_gates(sc_just_below, v11_bmg=0.700000, v8_w1_c1=0.825, sg={"gate_pass": True}, h1_pi_slate_gt50=0.05, v11_h1_pi_gt50=0.20)
    assert g["beat_v11_bmg"] is True
    assert g["h1_ge_0610"] is False
    assert g["ALL_PASS"] is False
