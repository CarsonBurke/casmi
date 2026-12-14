from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from casmi.pipeline.crossfit import analog_engine, analog_neural, analog_score, c1_gate, entropy


def test_score_pairs_v3_metrics_distinguish_diagnostic_mismatch():
    mz = np.array(
        [
            100.0, 150.0, 200.0, 250.0, 300.0,
            100.0, 150.0, 200.0, 250.0, 300.0,
            100.0, 150.0, 200.0, 260.0, 300.0,
        ],
        dtype=np.float64,
    )
    inten = np.array(
        [
            0.05, 0.20, 0.80, 1.00, 0.10,
            0.05, 0.20, 0.80, 1.00, 0.10,
            0.05, 0.20, 0.80, 1.00, 0.10,
        ],
        dtype=np.float64,
    )
    off = np.array([0, 5, 10, 15], dtype=np.int64)
    pmz = np.array([300.0, 300.0, 300.0], dtype=np.float64)
    qs = np.array([0, 0], dtype=np.int64)
    rs = np.array([1, 2], dtype=np.int64)

    s_all, s_noprec, nf_d, s_mc, nf_nl, s_lc, min_expl, max_unm = entropy.score_pairs_v3(
        qs, rs, mz, inten, off, pmz, 0.015, 25.0
    )

    assert s_all[0] == pytest.approx(1.0, abs=1e-6)
    assert s_lc[0] == pytest.approx(1.0, abs=1e-6)
    assert min_expl[0] == pytest.approx(1.0, abs=1e-6)
    assert max_unm[0] == pytest.approx(0.0, abs=1e-6)
    assert nf_d[0] == 4
    assert nf_nl[0] == 4

    assert s_lc[1] < s_lc[0]
    assert min_expl[1] < min_expl[0]
    assert max_unm[1] == pytest.approx(1.0, abs=1e-6)
    assert s_mc[1] < s_mc[0]


def test_c1_gate_v5_roundtrip_and_iso_struct_coupling(tmp_path):
    n = 60
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, len(c1_gate.FEATURE_NAMES_V5)))
    y = (x[:, 0] + x[:, 3] > 0.0).astype(np.float64)
    g = c1_gate.fit_c1_gate(
        x,
        y,
        feature_names=c1_gate.FEATURE_NAMES_V5,
        schema_version=c1_gate.C1_GATE_SCHEMA_V5,
        rank_aware=True,
        nonneg_features=("same_adduct", "s_logcos", "min_expl_int"),
        nonpos_features=("max_unm_int", "pmz_err_ppm_excess"),
    )
    g = c1_gate.C1Gate(
        **{
            **g.__dict__,
            "iso_w_pos": 1.0,
            "iso_w_neg": 0.4,
            "iso_w_hit_gap": 0.6,
            "neural_min_bitp": 0.85,
        }
    )
    assert g.is_v5
    assert g.uses_iso_struct

    p = tmp_path / "c1_v5.json"
    g.save(p)
    g2 = c1_gate.C1Gate.load(p)
    assert g2.is_v5
    assert g2.uses_iso_struct
    assert g2.iso_w_pos == pytest.approx(1.0)
    assert g2.iso_w_neg == pytest.approx(0.4)
    assert g2.iso_w_hit_gap == pytest.approx(0.6)
    assert g2.neural_min_bitp == pytest.approx(0.85)

    hits = [
        {
            "key": "K_WRONG",
            "s1": 0.90,
            "modcos_nl": 0.92,
            "s_noprec": 0.90,
            "n_frag_nl": 8,
            "pmz_err_ppm": 1.0,
            "n_ge70": 1,
            "s2": 0.85,
            "margin": 0.05,
            "same_adduct": 1,
            "bitp_cos": 0.95,
        },
        {
            "key": "K_TRUE",
            "s1": 0.85,
            "modcos_nl": 0.88,
            "s_noprec": 0.85,
            "n_frag_nl": 8,
            "pmz_err_ppm": 1.0,
            "n_ge70": 1,
            "s2": 0.90,
            "margin": -0.05,
            "same_adduct": 1,
            "bitp_cos": 0.95,
        },
    ]
    enriched = c1_gate.attach_iso_struct_features(
        hits,
        cat_keys=["K_WRONG", "K_TRUE", "K_OTHER"],
        cat_iso=np.array([-1.0, 2.0, 0.0], dtype=np.float64),
    )
    assert enriched[0]["iso_margin"] == pytest.approx(-3.0)
    assert enriched[0]["iso_hit_gap"] == pytest.approx(-3.0)
    assert enriched[1]["iso_margin"] == pytest.approx(2.0)
    assert enriched[1]["iso_hit_gap"] == pytest.approx(0.0)
    assert enriched[0]["has_iso_struct"] == 1.0

    p_wrong = g2.predict_prob(enriched[0])
    p_true = g2.predict_prob(enriched[1])
    assert p_true > p_wrong


def test_c1_neural_plan_includes_s1_and_preserves_negative_bitp():
    dummy_lib = SimpleNamespace(
        n=10,
        pol=np.ones(10, dtype=np.int8),
        adduct=["[M+H]+"] * 10,
    )
    hits_by_q = {
        "m0": [
            {"key": "K1", "s1": 0.65, "s_noprec": 0.10, "modcos_nl": 0.10, "rank_score": 0.50, "ref_rows": [5]},
            {"key": "K2", "s1": 0.80, "s_noprec": 0.70, "modcos_nl": 0.75, "rank_score": 0.45, "ref_rows": [6]},
        ]
    }
    bag_list, pairs, uniq = c1_gate._collect_c1_neural_ref_plan(
        dummy_lib, hits_by_q, eligible_mids=None, max_hits=8, min_classical_sim=0.40, max_scans=3
    )
    assert len(bag_list) == 2
    assert len(pairs) == 2
    assert set(uniq) == {5, 6}

    out = c1_gate._apply_c1_neural_results(
        hits_by_q,
        sum_bp={("m0", 0): -0.25, ("m0", 1): 0.90},
        sum_bq={("m0", 0): -0.10, ("m0", 1): 0.85},
        cnt_pair={("m0", 0): 1, ("m0", 1): 1},
        rerank_w=0.30,
    )
    by_k = {h["key"]: h for h in out["m0"]}
    assert by_k["K1"]["bitp_cos"] == pytest.approx(-0.25)
    assert by_k["K1"]["bitq_pearson"] == pytest.approx(-0.10)
    assert out["m0"][0]["key"] == "K2"


def test_analog_v3_cross_adduct_stage1_and_360da_window():
    m_ref = 300.1
    m_q = 624.2056
    pmz_ref_na = m_ref + 22.989218
    pmz_q_h = m_q + 1.007276466812

    ref_frags = np.array([110.05, 145.08, 180.11, 215.14], dtype=np.float64)
    ref_int = np.array([0.5, 0.8, 1.0, 0.6], dtype=np.float32)
    q_frags = np.array([110.05, 145.08, 180.11, 215.14, 434.1556, 469.1856, 504.2156], dtype=np.float64)
    q_int = np.array([0.4, 0.7, 1.0, 0.5, 0.6, 0.9, 0.8], dtype=np.float32)

    idx_arr, _ = analog_engine._pack_coalesced_coo(
        ref_frags,
        ref_int,
        np.array([0, len(ref_frags)], dtype=np.int64),
        np.array([pmz_ref_na], dtype=np.float64),
        True,
        np.array([m_ref], dtype=np.float64),
        1.0,
    )
    expected_proton_nls = (m_ref + 1.007276466812) - ref_frags
    expected_bins = np.floor(expected_proton_nls / analog_engine.BIN_WIDTH + 0.5).astype(np.int64)
    nl_cols = set(idx_arr[1].tolist())
    assert all(int(b) in nl_cols for b in expected_bins)

    pmz_ref_formate = m_ref + 44.998201
    idx_neg, _ = analog_engine._pack_coalesced_coo(
        ref_frags,
        ref_int,
        np.array([0, len(ref_frags)], dtype=np.int64),
        np.array([pmz_ref_formate], dtype=np.float64),
        True,
        np.array([m_ref], dtype=np.float64),
        -1.0,
    )
    expected_deprot_nls = (m_ref - 1.007276466812) - ref_frags
    expected_neg_bins = np.floor(expected_deprot_nls / analog_engine.BIN_WIDTH + 0.5).astype(np.int64)
    neg_cols = set(idx_neg[1].tolist())
    assert all(int(b) in neg_cols for b in expected_neg_bins)

    for nl_flag, ps in ((False, 1.0), (True, 1.0), (True, -1.0)):
        coo = analog_engine._build_sparse_coo(
            ref_frags.astype(np.float32),
            ref_int,
            np.array([0, len(ref_frags)], dtype=np.int64),
            np.array([pmz_ref_na if ps > 0 else pmz_ref_formate], dtype=np.float64),
            neutral_loss=nl_flag,
            device=torch.device("cpu"),
            nm=np.array([m_ref], dtype=np.float64),
            pol_sign=ps,
        )
        csr = analog_engine._build_sparse_csr(
            ref_frags.astype(np.float32),
            ref_int,
            np.array([0, len(ref_frags)], dtype=np.int64),
            np.array([pmz_ref_na if ps > 0 else pmz_ref_formate], dtype=np.float64),
            neutral_loss=nl_flag,
            device=torch.device("cpu"),
            nm=np.array([m_ref], dtype=np.float64),
            pol_sign=ps,
        )
        assert csr.layout == torch.sparse_csr
        assert csr.crow_indices().dtype == torch.int32
        assert csr.col_indices().dtype == torch.int32
        q_dense = torch.ones((analog_engine.N_BINS, 2), dtype=torch.float32)
        torch.testing.assert_close(torch.sparse.mm(csr, q_dense), torch.sparse.mm(coo, q_dense), atol=1e-6, rtol=0.0)

    a_w = entropy.weight(q_int.astype(np.float64))
    b_w = entropy.weight(ref_int.astype(np.float64))
    raw_s, _, _, n_unsh, n_sh = analog_engine.modified_entropy_pair(
        q_frags, a_w, ref_frags, b_w, m_q - m_ref, 0.015
    )
    assert raw_s > 0.5
    assert n_unsh + n_sh >= 4
    assert abs(m_q - m_ref) > 300.0
    assert abs(m_q - m_ref) <= 360.0


def test_analog_score_smooth_fcons_and_isomer_dual_bonus():
    ref_f = np.zeros((1, 16), dtype=np.int16)
    ref_f[0, :4] = [15, 20, 2, 4]
    cand_f = ref_f.copy()

    f_at_24 = float(analog_score.formula_consistency_matrix(cand_f, ref_f, np.array([0.024]))[0, 0])
    f_at_26 = float(analog_score.formula_consistency_matrix(cand_f, ref_f, np.array([0.026]))[0, 0])
    assert abs(f_at_24 - f_at_26) < 0.12

    tani = np.array([[0.85]], dtype=np.float32)
    f_cons = np.array([[1.0]], dtype=np.float32)
    s_iso = analog_score.neighbor_propagation_scores(
        tani,
        tani,
        f_cons,
        ["C1"],
        ["R1"],
        sim_joint=np.array([0.80], dtype=np.float32),
        sim_unsh=np.array([0.80], dtype=np.float32),
        sim_sh=np.array([0.0], dtype=np.float32),
        n_unsh=np.array([7], dtype=np.int32),
        n_sh=np.array([0], dtype=np.int32),
        is_plaus=np.array([1], dtype=np.int8),
        n_spec_hits=np.array([2], dtype=np.int32),
        delta_mass=np.array([0.001], dtype=np.float64),
    )["joint_chem"]
    s_no_dm = analog_score.neighbor_propagation_scores(
        tani,
        tani,
        f_cons,
        ["C1"],
        ["R1"],
        sim_joint=np.array([0.80], dtype=np.float32),
        sim_unsh=np.array([0.80], dtype=np.float32),
        sim_sh=np.array([0.0], dtype=np.float32),
        n_unsh=np.array([7], dtype=np.int32),
        n_sh=np.array([0], dtype=np.int32),
        is_plaus=np.array([1], dtype=np.int8),
        n_spec_hits=np.array([2], dtype=np.int32),
        delta_mass=None,
    )["joint_chem"]
    assert s_iso[0] > s_no_dm[0]


def test_bag_analog_bank_svd_identity_and_leak_free_masking(tmp_path):
    torch.manual_seed(42)
    d_in, d_hid, d_bits = 16, 32, 128
    model = SimpleNamespace(
        bit_head=nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_bits),
        )
    )
    u_k, v_s_k, bias = analog_neural.svd_projection_from_bag_model(model, dim=d_hid)

    x_h = torch.randn(5, d_hid)
    last_lin = model.bit_head[-1]
    bq = last_lin(x_h)

    lhs = analog_neural.project_bit_query(bq, u_k, bias)
    rhs_raw = x_h.detach().numpy() @ v_s_k
    rhs = rhs_raw / np.linalg.norm(rhs_raw, axis=1, keepdims=True)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-4, atol=1e-4)

    embs = rhs.astype(np.float16)
    keys = np.array(["K0", "K1", "K2", "K3", "K4"], dtype=object)
    smis = np.array(["C", "CC", "CCC", "CCCC", "CCCCC"], dtype=object)
    nms = np.array([200.0, 214.0, 500.0, 620.0, 200.0], dtype=np.float64)
    rids = [np.array([10]), np.array([11]), np.array([12]), np.array([13]), np.array([14])]

    bh_digest = analog_neural.bit_head_digest(model)
    assert len(bh_digest) == 64
    model_other = SimpleNamespace(
        bit_head=nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_bits),
        )
    )
    assert analog_neural.bit_head_digest(model_other) != bh_digest

    aliases = [["K0", "ALT_K0"], ["K1", "ALT_K1"], ["K2"], ["K3"], ["K4"]]
    bank = analog_neural.BagAnalogBank(
        embs,
        keys,
        smis,
        nms,
        rids,
        u_k,
        bias,
        device="cpu",
        bit_head_digest=bh_digest,
        alias_keys=aliases,
        held_fold=0,
        fold_generation="s2",
    )
    assert bank.embeddings_t is None
    bank_dir = tmp_path / "bank"
    bank.save(bank_dir)
    bank2 = analog_neural.BagAnalogBank.load(bank_dir, device="cpu")
    assert bank2.bit_head_digest == bh_digest
    assert bank2.held_fold == 0
    assert bank2.fold_generation == "s2"
    assert bank2.embeddings_t is None

    res = bank2.search_bit_queries(
        ["m0"],
        {"m0": bq[0]},
        {"m0": 200.0},
        removed_rows=np.array([10], dtype=np.int64),
        removed_keys={"K4", "ALT_K1"},
        top_k=5,
        analog_win=360.0,
        min_cos=-1.0,
    )
    hit_keys = [h["ref_key"] for h in res.get("m0", [])]
    assert "K0" not in hit_keys
    assert "K1" not in hit_keys
    assert "K4" not in hit_keys
    assert "K3" not in hit_keys
    assert "K2" in hit_keys

    res_pm = bank2.search_bit_queries(
        ["m0"],
        {"m0": bq[0]},
        {"m0": 200.0},
        per_mol_removed_keys={"m0": {"ALT_K0", "ALT_K1"}},
        top_k=5,
        analog_win=360.0,
        min_cos=-1.0,
    )
    hit_keys_pm = [h["ref_key"] for h in res_pm.get("m0", [])]
    assert "K0" not in hit_keys_pm
    assert "K1" not in hit_keys_pm
    assert "K2" in hit_keys_pm


def test_fuse_bayes_log_odds_properties():
    from casmi.pipeline.crossfit import pipeline_cfg

    cfg = pipeline_cfg.PipelineConfig(
        c1_mode="bayes_log_odds",
        c1_neural_temp=0.5,
        c1_log_odds_weight=1.5,
        c1_log_odds_bias=0.0,
        c1_log_odds_gap_scale=1.5,
        c1_log_odds_cap=12.0,
    )
    assert cfg.c1_mode == "bayes_log_odds"

    gate = c1_gate.C1Gate(
        feature_names=("s1",),
        mean=(0.5,),
        spread=(0.1,),
        weight=(1.0,),
        bias=0.0,
        min_s1=0.0,
        neural_temp=0.5,
        max_lib_prob=0.98,
        absent_floor=0.35,
        schema_version=c1_gate.C1_GATE_SCHEMA_V5,
        rank_aware=True,
    )

    def _mk_hit(key: str, smi: str, s1: float) -> dict:
        return {
            "key": key,
            "smiles": smi,
            "s1": s1,
            "s_noprec": s1,
            "modcos_nl": s1,
            "n_frag": 8,
            "same_adduct": 1.0,
            "pmz_err_ppm": 1.0,
            "n_ge70": 1,
            "n_comp_ge70": 0,
            "gap_to_best": 0.0,
            "margin": 0.1,
            "frac_scans_ge50": 1.0,
        }

    cat_keys = ["TRUTH", "REGIO_FP", *[f"BG{i}" for i in range(100)]]
    cat_scores = np.array([10.0, 5.0, *([0.0] * 100)], dtype=np.float64)
    med_fp = [_mk_hit("REGIO_FP", "CC", 0.58)]
    p_fp = gate.predict_prob(med_fp[0])
    assert 0.60 < p_fp < 0.75

    fused_old = c1_gate.fuse_bayes(cat_keys, cat_scores, med_fp, gate, mode="bayes_odds", eps_cat=0.25)
    fused_new = c1_gate.fuse_bayes(
        cat_keys,
        cat_scores,
        med_fp,
        gate,
        mode="bayes_log_odds",
        log_odds_weight=1.5,
        log_odds_bias=0.0,
        log_odds_gap_scale=1.5,
        log_odds_cap=12.0,
    )
    assert fused_old[0][0] == "REGIO_FP"
    assert fused_new[0][0] == "TRUTH"

    sub50_fp = [_mk_hit("REGIO_FP", "CC", 0.45)]
    assert gate.predict_prob(sub50_fp[0]) < 0.50
    fused_sub = c1_gate.fuse_bayes(cat_keys, np.array([10.0, 9.9, *([0.0] * 100)]), sub50_fp, gate, mode="bayes_log_odds")
    assert fused_sub[0][0] == "TRUTH"

    strong_c1 = [_mk_hit("REGIO_FP", "CC", 0.90)]
    assert gate.predict_prob(strong_c1[0]) > 0.95
    fused_strong = c1_gate.fuse_bayes(cat_keys, cat_scores, strong_c1, gate, mode="bayes_log_odds")
    assert fused_strong[0][0] == "REGIO_FP"

    ab_hits = [
        _mk_hit("ABSENT_TRUTH", "CCC", 0.62),
        _mk_hit("REGIO_FP", "CC", 0.54),
    ]
    fused_ab = c1_gate.fuse_bayes(cat_keys, cat_scores, ab_hits, gate, mode="bayes_log_odds")
    assert fused_ab[0][0] == "ABSENT_TRUTH"

    assert cfg.use_c1_open_ext is False

    weak_abs = [_mk_hit("WEAK_ABS", "CCCC", 0.45)]
    gate_weak = c1_gate.C1Gate(
        feature_names=("s1",),
        mean=(0.5,),
        spread=(0.1,),
        weight=(1.0,),
        bias=0.0,
        min_s1=0.0,
        neural_temp=0.5,
        max_lib_prob=0.98,
        absent_floor=0.35,
        schema_version=c1_gate.C1_GATE_SCHEMA_V5,
        rank_aware=True,
    )
    assert 0.35 < gate_weak.predict_prob(weak_abs[0]) < 0.42
    strong_cat_scores = np.array([16.0, *([0.0] * 100)], dtype=np.float64)
    strong_cat_keys = ["TRUTH", *[f"BG{i}" for i in range(100)]]
    fused_no_dil = c1_gate.fuse_bayes(strong_cat_keys, strong_cat_scores, weak_abs, gate_weak, mode="bayes_log_odds")
    assert fused_no_dil[0][0] == "TRUTH"
    assert fused_no_dil[0][2] > 0.55

    nan_keys = ["NAN_K", "TRUTH", "OTHER"]
    nan_scores = np.array([float("nan"), 10.0, 2.0], dtype=np.float64)
    fused_nan = c1_gate.fuse_bayes(nan_keys, nan_scores, [], gate, mode="bayes_log_odds")
    assert fused_nan[0][0] == "TRUTH"
    assert all(k != "NAN_K" for k, _, _ in fused_nan)
