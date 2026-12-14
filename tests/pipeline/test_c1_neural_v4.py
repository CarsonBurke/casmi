from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.core import chem as core_chem
from casmi.core.chem import PROTON, metric_key
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.pipeline.crossfit import c1_gate, inference, pipeline_cfg


def _load_fit_c1_gate_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts/crossfit/fit_c1_gate.py"
    spec = importlib.util.spec_from_file_location("fit_c1_gate_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_bag_model(*, seed: int = 7, count_bits: bool = False) -> BagModel:
    torch.manual_seed(seed)
    cfg = BagConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        ffn_mult=2,
        d_embed=32,
        dropout=0.0,
        n_fourier=8,
        n_adducts=6,
        multi=True,
        mol_hidden=32,
        graph_d=16,
        graph_layers=1,
        graph_heads=2,
        cross_layers=0,
        bits=True,
        formula=False,
        use_ret=False,
        count_bits=count_bits,
    )
    model = BagModel(cfg)
    model.eval()
    return model


def test_multi_adduct_non_dilution_bag_median_ppm_and_s_noprec_rank_blend(tmp_path):
    m0 = c1_gate.formula_mass("C10H14N2")
    pmz_h = m0 + PROTON
    pmz_na = m0 + 22.989218
    pmz_k = m0 + 38.963158
    frag_mzs = [65.0 + 4.0 * k for k in range(16)]
    frag_its = [0.25 + 0.05 * k for k in range(16)]

    train_p = tmp_path / "train.parquet"
    pl.DataFrame({
        "inchikey14": ["TRUTHIK0000001"],
        "normalized_smiles": ["CN1CCC[C@H]1c2cccnc2"],
        "molecular_formula": ["C10H14N2"],
        "precursor_mz": [pmz_h],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+H]+"],
        "ms2_mzs": [frag_mzs + [pmz_h]],
        "ms2_normalized_intensities": [frag_its + [0.3]],
    }).write_parquet(train_p)
    lib = c1_gate.LibraryIndex(train_p)
    own_map = {"TRUTHIK0000001": "KEY_TRUTH"}

    q_multi = pl.DataFrame({
        "molecule_id": ["BAG_MULTI"] * 4,
        "precursor_mz": [pmz_h, pmz_h, pmz_na, pmz_k],
        "ionization_mode": ["POSITIVE"] * 4,
        "adduct": ["[M+H]+", "[M+H]+", "[M+Na]+", "[M+K]+"],
        "ms2_mzs": [
            frag_mzs + [pmz_h],
            frag_mzs + [pmz_h],
            [52.1, 77.2, 91.3, 115.4],
            [55.3, 81.4, 99.5, 121.6],
        ],
        "ms2_normalized_intensities": [
            frag_its + [0.4],
            frag_its + [0.4],
            [0.3, 0.7, 0.9, 1.0],
            [0.4, 0.6, 0.8, 1.0],
        ],
    })
    h_multi = c1_gate.search_library(q_multi, lib, own_map=own_map, hidden_electron_shift=False, top_k=5, rank_mode="v2")["BAG_MULTI"][0]
    assert h_multi["frac_scans_ge50"] == 1.0
    assert h_multi["modcos_nl_mean"] > 0.99
    assert h_multi["s_noprec_mean"] > 0.99
    assert h_multi["ref_rows"] == [0]

    q_missing_add = pl.DataFrame({
        "molecule_id": ["BAG_NOADD", "BAG_NOADD"],
        "precursor_mz": [pmz_h, pmz_h],
        "ionization_mode": ["POSITIVE", "POSITIVE"],
        "adduct": [None, None],
        "ms2_mzs": [frag_mzs, [52.1, 77.2, 91.3]],
        "ms2_normalized_intensities": [frag_its, [0.4, 0.7, 1.0]],
    })
    h_noadd = c1_gate.search_library(q_missing_add, lib, own_map=own_map, hidden_electron_shift=False, top_k=5, rank_mode="v2")["BAG_NOADD"][0]
    assert abs(h_noadd["frac_scans_ge50"] - 0.5) < 1e-12

    drift_12ppm = m0 * 12e-6
    agg_ppm = c1_gate._score_bag_hits(
        [0, 1, 2],
        [0, 0, 0],
        np.array([0.85, 0.86, 0.98], dtype=np.float64),
        np.array([0.82, 0.84, 0.96], dtype=np.float64),
        np.array([12, 12, 16], dtype=np.int32),
        np.array([0.82, 0.84, 0.96], dtype=np.float64),
        np.array([12, 12, 16], dtype=np.int32),
        {0: True, 1: True, 2: True},
        ["BAG_PPM"] * 3,
        ["[M+H]+"] * 3,
        np.array([m0, m0 + m0 * 0.2e-6, m0 + drift_12ppm], dtype=np.float64),
        lib,
        own_map,
    )
    rec_ppm = agg_ppm["BAG_PPM"]["KEY_TRUTH"]
    assert rec_ppm["qi"] == 2
    assert rec_ppm["pmz_err_ppm"] < 0.5
    fm_ppm = c1_gate._feature_map({**rec_ppm, "margin": 0.2, "n_ge70": 1}, is_v3=True)
    assert fm_ppm["pmz_err_ppm_excess"] == 0.0

    train_p2 = tmp_path / "train2.parquet"
    pl.DataFrame({
        "inchikey14": ["CAND_HI_SN0001", "CAND_LO_SN0001", "CAND_XADD00001"],
        "normalized_smiles": ["CCO", "CCC", "CCCC"],
        "molecular_formula": ["C10H14N2"] * 3,
        "precursor_mz": [pmz_h, pmz_h, pmz_h],
        "ionization_mode": ["POSITIVE"] * 3,
        "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
        "ms2_mzs": [frag_mzs] * 3,
        "ms2_normalized_intensities": [frag_its] * 3,
    }).write_parquet(train_p2)
    lib2 = c1_gate.LibraryIndex(train_p2)
    agg_rk = c1_gate._score_bag_hits(
        [0, 0, 1],
        [0, 1, 2],
        np.array([0.90, 0.90, 0.0], dtype=np.float64),
        np.array([0.90, 0.50, 0.0], dtype=np.float64),
        np.array([15, 10, 0], dtype=np.int32),
        np.array([0.90, 0.90, 0.96], dtype=np.float64),
        np.array([15, 15, 16], dtype=np.int32),
        {0: True, 1: True},
        ["BAG_RK", "BAG_RK"],
        ["[M+H]+", "[M+Na]+"],
        np.array([m0, m0], dtype=np.float64),
        lib2,
        None,
    )
    rk_hi = agg_rk["BAG_RK"]["CAND_HI_SN0001"]["rank_score"]
    rk_lo = agg_rk["BAG_RK"]["CAND_LO_SN0001"]["rank_score"]
    rk_xadd = agg_rk["BAG_RK"]["CAND_XADD00001"]["rank_score"]
    assert rk_hi > rk_lo + 0.08
    assert rk_xadd > 0.85


def test_compute_c1_neural_similarities_math_masking_nan_safety_and_rerank(tmp_path):
    m0 = c1_gate.formula_mass("C10H14N2")
    pmz_h = m0 + PROTON
    frag_a = [65.0, 85.0, 105.0, 125.0, 145.0]
    frag_b = [70.0, 90.0, 110.0, 130.0, 150.0]
    frag_its = [0.2, 0.5, 0.8, 0.9, 1.0]

    train_p = tmp_path / "train.parquet"
    pl.DataFrame({
        "inchikey14": ["MOL_A000000001", "MOL_A000000001", "MOL_B000000001", "MOL_C000000001"],
        "normalized_smiles": ["CN1CCC[C@H]1c2cccnc2", "CN1CCC[C@H]1c2cccnc2", "Cc1ccc(NC(=O)C)cc1", "CC(=O)Nc1ccccc1C"],
        "molecular_formula": ["C10H14N2"] * 4,
        "precursor_mz": [pmz_h] * 4,
        "ionization_mode": ["POSITIVE"] * 4,
        "adduct": ["[M+H]+"] * 4,
        "ms2_mzs": [frag_a, [99.9, 111.1, 122.2], frag_b, frag_a],
        "ms2_normalized_intensities": [frag_its, [0.5, 0.8, 1.0], frag_its, frag_its],
    }).write_parquet(train_p)
    lib = c1_gate.LibraryIndex(train_p)

    q_df = pl.DataFrame({
        "molecule_id": ["Q1"],
        "precursor_mz": [pmz_h],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+H]+"],
        "ms2_mzs": [frag_a],
        "ms2_normalized_intensities": [frag_its],
    })
    hits = c1_gate.search_library(
        q_df,
        lib,
        removed_rows=np.array([1], dtype=np.int64),
        per_mol_removed_keys={"Q1": {"MOL_C000000001"}},
        hidden_electron_shift=False,
        top_k=5,
        rank_mode="v2",
    )
    assert all(h["ik14"] != "MOL_C000000001" for h in hits["Q1"])
    assert hits["Q1"][0]["ik14"] == "MOL_A000000001"
    assert hits["Q1"][0]["ref_rows"] == [0]

    q_bits_vec = np.array([2.0, -1.0, 0.5, 3.0, -2.0, 1.5], dtype=np.float32)
    q_bitq_vec = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
    r0_bits_vec = np.array([1.8, -0.9, 0.4, 2.8, -1.9, 1.4], dtype=np.float32)
    r0_bitq_vec = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=np.float32)
    r2_bits_vec = np.array([-2.0, 2.0, -2.0, -2.0, 2.0, -2.0], dtype=np.float32)
    r2_bitq_vec = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)

    seen_ref_precursors: list[np.ndarray] = []

    def _fake_ref_encoder(model, ref_spectra, ref_scans, ref_mass, dev, *, batch_size, amp_dtype):
        seen_ref_precursors.append(ref_scans.copy())
        out_b = []
        out_q = []
        for row_idx in range(len(ref_scans)):
            slot0 = int(ref_scans[row_idx, 0])
            first_mz = float(ref_spectra.mz[slot0, 0])
            if abs(first_mz - 65.0) < 0.5:
                out_b.append(r0_bits_vec)
                out_q.append(r0_bitq_vec)
            else:
                out_b.append(r2_bits_vec)
                out_q.append(r2_bitq_vec)
        return np.stack(out_b, axis=0), np.stack(out_q, axis=0)

    c1_hits_rerank = {
        "Q1": [
            {
                "key": "MOL_B",
                "s1": 0.80,
                "s_noprec": 0.80,
                "modcos_nl": 0.80,
                "rank_score": 0.80,
                "ref_rows": [2],
            },
            {
                "key": "MOL_A",
                "s1": 0.78,
                "s_noprec": 0.78,
                "modcos_nl": 0.78,
                "rank_score": 0.78,
                "ref_rows": [0],
            },
            {
                "key": "MOL_LOW",
                "s1": 0.30,
                "s_noprec": 0.30,
                "modcos_nl": 0.30,
                "rank_score": 0.30,
                "ref_rows": [0],
            },
        ]
    }
    adducts_test = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+H-H2O]+"]
    c1_gate.compute_c1_neural_similarities(
        [object()],
        {"Q1": q_bits_vec},
        {"Q1": q_bitq_vec},
        lib,
        c1_hits_rerank,
        torch.device("cpu"),
        max_hits=8,
        min_classical_sim=0.40,
        adduct_names=adducts_test,
        rerank_w=0.30,
        ref_encoder=_fake_ref_encoder,
    )
    assert len(seen_ref_precursors) == 1
    assert c1_hits_rerank["Q1"][0]["key"] == "MOL_A"
    assert c1_hits_rerank["Q1"][1]["key"] == "MOL_B"
    assert c1_hits_rerank["Q1"][0]["gap_to_best"] == 0.0
    assert c1_hits_rerank["Q1"][0]["margin"] > 0.0
    assert c1_hits_rerank["Q1"][1]["gap_to_best"] > 0.0
    assert c1_hits_rerank["Q1"][2]["bitp_cos"] == 0.0
    assert c1_hits_rerank["Q1"][2]["bitq_pearson"] == 0.0

    pq = 1.0 / (1.0 + np.exp(-q_bits_vec))
    pr = 1.0 / (1.0 + np.exp(-r0_bits_vec))
    exp_bp = float(np.dot(pq, pr) / (np.linalg.norm(pq) * np.linalg.norm(pr)))
    assert abs(c1_hits_rerank["Q1"][0]["bitp_cos"] - exp_bp) < 1e-6
    assert abs(c1_hits_rerank["Q1"][0]["bitq_pearson"] - 1.0) < 1e-6
    assert abs(c1_hits_rerank["Q1"][1]["bitq_pearson"] - (-1.0)) < 1e-6

    nan_hits = {
        "Q_NAN": [
            {"key": "MOL_A", "s1": 0.85, "s_noprec": 0.85, "modcos_nl": 0.85, "rank_score": 0.85, "ref_rows": [0]}
        ]
    }
    c1_gate.compute_c1_neural_similarities(
        [object()],
        {"Q_NAN": np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)},
        {"Q_NAN": np.ones(6, dtype=np.float32)},
        lib,
        nan_hits,
        torch.device("cpu"),
        adduct_names=adducts_test,
        ref_encoder=_fake_ref_encoder,
    )
    assert nan_hits["Q_NAN"][0]["bitp_cos"] == 0.0
    assert nan_hits["Q_NAN"][0]["bitq_pearson"] == 0.0

    tiny_m1 = _tiny_bag_model(seed=11, count_bits=False)
    tiny_m2 = _tiny_bag_model(seed=19, count_bits=True)
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+H-H2O]+"]
    q_sp, q_neut = inference._pack_bag_scans(q_df, adducts, max_peaks=96, above_precursor_da=2.5, shift_pos=False)
    q_scans = np.full((1, 7), -1, dtype=np.int32)
    q_scans[0, 0] = 0
    hits_real = c1_gate.search_library(q_df, lib, hidden_electron_shift=False, top_k=5, rank_mode="v2")
    c1_gate.score_c1_neural_from_query_spectra(
        [tiny_m1, tiny_m2],
        q_sp,
        {"Q1": q_scans[0]},
        {"Q1": float(q_neut[0])},
        lib,
        hits_real,
        torch.device("cpu"),
        adduct_names=adducts,
        rerank_w=0.30,
    )
    assert hits_real["Q1"][0]["bitp_cos"] > 0.999
    assert hits_real["Q1"][0]["bitq_pearson"] > 0.999


def test_c1_gate_v4_features_roundtrip_and_v3_v1_backward_compat(tmp_path):
    d4 = len(c1_gate.FEATURE_NAMES_V4)
    w4 = tuple([0.0] * len(c1_gate.FEATURE_NAMES_V3) + [1.5, 0.8, 2.0])
    g_v4 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V4,
        mean=(0.5,) * d4,
        spread=(0.25,) * d4,
        weight=w4,
        bias=-1.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V4,
        rank_aware=True,
        neural_rerank_w=0.30,
    )
    assert g_v4.is_v3
    assert g_v4.is_v4
    assert g_v4.needs_neural_c1

    p_v4 = tmp_path / "c1_gate_v4.json"
    g_v4.save(p_v4)
    g_v4_rt = c1_gate.C1Gate.load(p_v4)
    assert g_v4_rt == g_v4
    assert g_v4_rt.neural_rerank_w == pytest.approx(0.30)

    base_hit = {
        "s1": 0.90,
        "s1_mean": 0.90,
        "margin": 0.15,
        "s_noprec": 0.88,
        "s_noprec_mean": 0.88,
        "modcos_nl": 0.90,
        "modcos_nl_mean": 0.90,
        "frac_scans_ge50": 1.0,
        "n_matched_frag": 20,
        "same_adduct": 1.0,
        "pmz_err_ppm": 0.5,
        "n_ge70": 1,
        "gap_to_best": 0.0,
        "rank_score": 0.90,
    }
    fv_hi = g_v4_rt.feature_vector({**base_hit, "bitp_cos": 0.95, "bitq_pearson": 0.80})
    fv_lo = g_v4_rt.feature_vector({**base_hit, "bitp_cos": 0.60, "bitq_pearson": 0.20})
    assert fv_hi[-3] == pytest.approx(0.95)
    assert fv_hi[-2] == pytest.approx(0.80)
    assert fv_hi[-1] == pytest.approx(0.10)
    assert fv_lo[-1] == pytest.approx(0.0)
    assert g_v4_rt.predict_prob({**base_hit, "bitp_cos": 0.95, "bitq_pearson": 0.80}) > g_v4_rt.predict_prob(
        {**base_hit, "bitp_cos": 0.60, "bitq_pearson": 0.20}
    )

    d3 = len(c1_gate.FEATURE_NAMES_V3)
    v3_payload = {
        "feature_names": list(c1_gate.FEATURE_NAMES_V3),
        "mean": [0.5] * d3,
        "spread": [0.25] * d3,
        "weight": [0.2] * d3,
        "bias": -2.0,
        "schema_version": c1_gate.C1_GATE_SCHEMA_V3,
        "rank_aware": True,
        "cal_scale": 1.0,
        "cal_bias": 0.0,
    }
    p_v3 = tmp_path / "c1_gate_v3.json"
    p_v3.write_text(json.dumps(v3_payload), encoding="utf-8")
    g_v3 = c1_gate.C1Gate.load(p_v3)
    assert g_v3.is_v3
    assert not g_v3.is_v4
    assert not g_v3.needs_neural_c1
    assert "neural_rerank_w" not in g_v3.to_dict()
    assert np.isfinite(g_v3.predict_prob(base_hit))

    cfg = pipeline_cfg.PipelineConfig(use_c1_gate=True, c1_neural_rerank_w=0.25)
    assert pipeline_cfg.PipelineConfig.from_dict(cfg.to_dict()) == cfg
    legacy_cfg = {k: v for k, v in cfg.to_dict().items() if k != "c1_neural_rerank_w"}
    assert pipeline_cfg.PipelineConfig.from_dict(legacy_cfg).c1_neural_rerank_w is None


def test_fuse_bayes_c1_only_keys_no_eps_cat_slash_and_absent_floor():
    n_f = len(c1_gate.FEATURE_NAMES_V3)
    gate = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.0,) * n_f,
        spread=(1.0,) * n_f,
        weight=(10.0,) + (0.0,) * (n_f - 1),
        bias=-8.5,
        min_s1=0.45,
        neural_temp=1.0,
        absent_floor=0.35,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
    )
    cat_keys = ["CAT_NP1", "CAT_NP2", "CAT_NP3", "CAT_LOW", "C1_AB"]
    cat_scores = np.array([5.0, 4.5, 4.0, 0.0, 0.0], dtype=np.float64)

    hit_ab = [
        {
            "key": "C1_AB",
            "smiles": "CCO",
            "s1": 0.90,
            "s1_mean": 0.90,
            "margin": 0.30,
            "s_noprec": 0.90,
            "s_noprec_mean": 0.90,
            "modcos_nl": 0.90,
            "modcos_nl_mean": 0.90,
            "frac_scans_ge50": 1.0,
            "n_matched_frag": 20,
            "same_adduct": 1.0,
            "pmz_err_ppm": 0.5,
            "n_ge70": 1,
            "gap_to_best": 0.0,
            "rank_score": 0.90,
        }
    ]
    slashed = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(
        cat_keys,
        cat_scores,
        hit_ab,
        gate,
        mode="bayes_odds",
        eps_cat=0.25,
        scored_in_slate=True,
        c1_only_keys=None,
    ))
    unslashed = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(
        cat_keys,
        cat_scores,
        hit_ab,
        gate,
        mode="bayes_odds",
        eps_cat=0.25,
        scored_in_slate=True,
        c1_only_keys={"C1_AB"},
    ))
    assert slashed["C1_AB"] < 0.25
    assert unslashed["C1_AB"] > 0.60
    assert max(unslashed, key=unslashed.get) == "C1_AB"

    hit_cat_low = [{**hit_ab[0], "key": "CAT_LOW"}]
    cat_low_res = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(
        cat_keys,
        cat_scores,
        hit_cat_low,
        gate,
        mode="bayes_odds",
        eps_cat=0.25,
        scored_in_slate=True,
        c1_only_keys={"C1_AB"},
    ))
    assert cat_low_res["CAT_LOW"] < 0.25

    hit_uninj_low = [{**hit_ab[0], "key": "UNINJ_LOW", "s1": 0.70, "s_noprec": 0.70, "modcos_nl": 0.70}]
    assert 0.0 < gate.predict_prob(hit_uninj_low[0]) < gate.absent_floor
    dropped = [k for k, _, _ in c1_gate.fuse_bayes(cat_keys[:3], cat_scores[:3], hit_uninj_low, gate, scored_in_slate=False)]
    assert "UNINJ_LOW" not in dropped

    hit_inj_low = [{**hit_ab[0], "key": "C1_AB", "s1": 0.70, "s_noprec": 0.70, "modcos_nl": 0.70}]
    assert 0.0 < gate.predict_prob(hit_inj_low[0]) < gate.absent_floor
    no_lib = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(cat_keys, cat_scores, [], gate, mode="bayes_odds", eps_cat=0.25))
    inj_low_res = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(
        cat_keys,
        cat_scores,
        hit_inj_low,
        gate,
        mode="bayes_odds",
        eps_cat=0.25,
        scored_in_slate=True,
        c1_only_keys={"C1_AB"},
    ))
    assert inj_low_res["C1_AB"] == pytest.approx(no_lib["C1_AB"], abs=1e-12)


def test_stage_release_c1_v4_neural_validation_and_rerank_override(tmp_path: Path):
    spec = importlib.util.spec_from_file_location(
        "stage_release_c1v4_test", Path(__file__).resolve().parents[2] / "scripts/kaggle/stage_release.py"
    )
    assert spec is not None and spec.loader is not None
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)

    gate_p = tmp_path / "c1_gate.json"
    n_f = len(c1_gate.FEATURE_NAMES_V4)
    c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V4,
        mean=(0.0,) * n_f,
        spread=(1.0,) * n_f,
        weight=(0.0,) * n_f,
        bias=0.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V4,
        rank_aware=True,
        neural_rerank_w=0.30,
    ).save(gate_p)
    scorer_p = tmp_path / "scorer.pt"
    scorer_p.write_bytes(b"scorer")
    bag_p = tmp_path / "bag_model.pt"
    bag_p.write_bytes(b"bag")

    cfg_cf = pipeline_cfg.PipelineConfig(stage1_kind="crossfit", use_c1_gate=True)
    with pytest.raises(ValueError, match="neural C1 features"):
        sr._validate_pipeline_artifacts(cfg_cf, {"scorer.pt": scorer_p, "c1_gate.json": gate_p})

    cfg_bag = pipeline_cfg.PipelineConfig(stage1_kind="bag", use_c1_gate=True)
    sr._validate_pipeline_artifacts(cfg_bag, {"bag_model.pt": bag_p, "c1_gate.json": gate_p})
    cfg_ov, changed = sr._apply_pipeline_ckpt_overrides(
        cfg_bag, (), (), "", pipeline_overrides={"c1_neural_rerank_w": 0.25}
    )
    assert changed is True
    assert cfg_ov.c1_neural_rerank_w == pytest.approx(0.25)


def test_fit_c1_gate_bag_normalized_weights_invariant_to_rank_cap_and_v4_fit():
    mod = _load_fit_c1_gate_module()

    pos_rows = [{"molecule_id": f"C1_TP_{i}", "rank": 0} for i in range(50)]
    c1_neg_r1 = [{"molecule_id": f"C1_FP_{i}", "rank": 0} for i in range(10)]
    c1_neg_r5 = list(c1_neg_r1) + [
        {"molecule_id": f"C1_TP_{i}", "rank": r} for i in range(50) for r in range(1, 5)
    ] + [
        {"molecule_id": f"C1_FP_{i}", "rank": r} for i in range(10) for r in range(1, 5)
    ]
    all_neg_r1 = [{"molecule_id": f"NONC1_{i}", "rank": 0} for i in range(200)]
    all_neg_r5 = [
        {"molecule_id": f"NONC1_{i}", "rank": r}
        for i in range(200)
        for r in range(1 if i < 50 else 5)
    ]

    wp1, wnc1, wna1 = mod.compute_bag_normalized_weights(
        pl.DataFrame(pos_rows),
        pl.DataFrame(c1_neg_r1),
        pl.DataFrame(all_neg_r1),
        n_c1_tot=60,
        n_all_tot=260,
        target_c1_prior=0.17,
    )
    wp5, wnc5, wna5 = mod.compute_bag_normalized_weights(
        pl.DataFrame(pos_rows),
        pl.DataFrame(c1_neg_r5),
        pl.DataFrame(all_neg_r5),
        n_c1_tot=60,
        n_all_tot=260,
        target_c1_prior=0.17,
    )
    rate_r1 = float(wp1.sum() / (wp1.sum() + wnc1.sum() + wna1.sum()))
    rate_r5 = float(wp5.sum() / (wp5.sum() + wnc5.sum() + wna5.sum()))
    assert abs(rate_r1 - rate_r5) < 1e-12

    per_bag_w: dict[str, float] = {}
    for row, w in zip(all_neg_r5, wna5.tolist(), strict=True):
        per_bag_w[row["molecule_id"]] = per_bag_w.get(row["molecule_id"], 0.0) + w
    assert abs(per_bag_w["NONC1_0"] - per_bag_w["NONC1_100"]) < 1e-12

    rng = np.random.default_rng(123)
    ann_rows = []
    cls_rows = []
    all_rows = []
    for i in range(120):
        fold_i = i % 3
        is_c1 = i < 48
        mid = f"M{i:03d}"
        tr_k = f"KEY_TRUTH_{i:03d}"
        ann_rows.append({
            "bag": i,
            "molecule_id": mid,
            "class": 1 if is_c1 else 2,
            "kind": "np" if (i % 2 == 0) else "other",
            "absent": False,
            "tims": True,
            "fold": fold_i,
            "buffer": False,
            "cluster": i,
            "population": None,
            "key": tr_k,
        })
        if is_c1:
            cls_rows.append({
                "batch": 0,
                "molecule_id": mid,
                "rank": 0,
                "key": tr_k,
                "ik14": tr_k,
                "smiles": "CCO",
                "s1": float(rng.uniform(0.84, 0.98)),
                "s1_mean": float(rng.uniform(0.80, 0.96)),
                "s2": 0.65,
                "margin": float(rng.uniform(0.15, 0.35)),
                "s_noprec": float(rng.uniform(0.82, 0.96)),
                "s_noprec_mean": float(rng.uniform(0.78, 0.95)),
                "s_noprec_margin": float(rng.uniform(0.12, 0.32)),
                "modcos_nl": float(rng.uniform(0.84, 0.98)),
                "modcos_nl_mean": float(rng.uniform(0.80, 0.96)),
                "frac_scans_ge50": 1.0,
                "n_matched_frag": int(rng.integers(14, 35)),
                "n_frag": 20,
                "same_adduct": 1.0,
                "pmz_err_ppm": float(rng.uniform(0.1, 1.5)),
                "n_ge50": 2,
                "n_ge70": 1,
                "n_ge80": 1,
                "gap_to_best": 0.0,
                "rank_score": float(rng.uniform(0.85, 0.98)),
                "bitp_cos": float(rng.uniform(0.88, 0.99)),
                "bitq_pearson": float(rng.uniform(0.80, 0.97)),
            })
            for r in range(1, 5):
                cls_rows.append({
                    "batch": 0,
                    "molecule_id": mid,
                    "rank": r,
                    "key": f"DEC_{i}_{r}",
                    "ik14": f"DEC_{i}_{r}",
                    "smiles": "CCC",
                    "s1": float(rng.uniform(0.50, 0.85)),
                    "s1_mean": float(rng.uniform(0.45, 0.80)),
                    "s2": 0.90,
                    "margin": -0.15,
                    "s_noprec": float(rng.uniform(0.48, 0.84)),
                    "s_noprec_mean": float(rng.uniform(0.45, 0.78)),
                    "s_noprec_margin": -0.15,
                    "modcos_nl": float(rng.uniform(0.50, 0.86)),
                    "modcos_nl_mean": float(rng.uniform(0.45, 0.80)),
                    "frac_scans_ge50": 0.5,
                    "n_matched_frag": 6,
                    "n_frag": 6,
                    "same_adduct": 1.0,
                    "pmz_err_ppm": float(rng.uniform(1.0, 8.0)),
                    "n_ge50": 3,
                    "n_ge70": 2,
                    "n_ge80": 1,
                    "gap_to_best": 0.15,
                    "rank_score": 0.65,
                    "bitp_cos": float(rng.uniform(0.35, 0.72)),
                    "bitq_pearson": float(rng.uniform(0.10, 0.55)),
                })
        for r in range(5):
            all_rows.append({
                "batch": 0,
                "molecule_id": mid,
                "rank": r,
                "key": f"FP_{i}_{r}",
                "ik14": f"FP_{i}_{r}",
                "smiles": "CCCC",
                "s1": float(rng.uniform(0.55, 0.86)),
                "s1_mean": float(rng.uniform(0.50, 0.82)),
                "s2": 0.70,
                "margin": float(rng.uniform(-0.10, 0.08)),
                "s_noprec": float(rng.uniform(0.52, 0.85)),
                "s_noprec_mean": float(rng.uniform(0.48, 0.80)),
                "s_noprec_margin": float(rng.uniform(-0.10, 0.08)),
                "modcos_nl": float(rng.uniform(0.55, 0.88)),
                "modcos_nl_mean": float(rng.uniform(0.50, 0.82)),
                "frac_scans_ge50": float(rng.uniform(0.3, 0.8)),
                "n_matched_frag": int(rng.integers(3, 12)),
                "n_frag": 8,
                "same_adduct": 1.0,
                "pmz_err_ppm": float(rng.uniform(0.5, 9.0)),
                "n_ge50": 4,
                "n_ge70": 2,
                "n_ge80": 1,
                "gap_to_best": 0.0 if r == 0 else 0.12,
                "rank_score": 0.75 if r == 0 else 0.63,
                "bitp_cos": float(rng.uniform(0.30, 0.74)),
                "bitq_pearson": float(rng.uniform(0.05, 0.55)),
            })

    ann_df = pl.DataFrame(ann_rows)
    df_cls = pl.DataFrame(cls_rows, schema=mod.LIB_FEATURE_SCHEMA)
    df_all = pl.DataFrame(all_rows, schema=mod.LIB_FEATURE_SCHEMA)
    gate_v4, diag_v4 = mod.fit_gate_on_fit_folds(
        ann_df,
        df_cls,
        df_all,
        held_fold=0,
        v4=True,
        top_train_rank=5,
        neural_rerank_w=0.30,
    )
    assert gate_v4.schema_version == c1_gate.C1_GATE_SCHEMA_V4
    assert gate_v4.is_v4
    assert gate_v4.neural_rerank_w == pytest.approx(0.30)
    assert gate_v4.weight[gate_v4.feature_names.index("bitp_cos")] >= 0.0
    assert gate_v4.weight[gate_v4.feature_names.index("bitq_pearson")] >= 0.0
    assert diag_v4["auc_bag"] > 0.90
    assert diag_v4["auc_hit_hard_mc80"] > 0.90
    assert diag_v4["val_tims_c1_tp_med_p"] > 0.50
    assert diag_v4["val_fp_r0_ge50"] < 0.20


def test_inference_v4_neural_staging_fusion_and_zero_disk_metric_keys(tmp_path, monkeypatch):
    def _forbid_metric_keys(*args, **kwargs):
        raise AssertionError("disk-writing MetricKeys() must never be called during serving")

    monkeypatch.setattr(core_chem, "MetricKeys", _forbid_metric_keys)

    m0 = c1_gate.formula_mass("C10H14N2")
    pmz_h = m0 + PROTON
    frag_true = [65.0, 85.0, 105.0, 125.0, 145.0]
    frag_its = [0.25, 0.5, 0.75, 0.9, 1.0]
    smi_cat1 = "Cc1ccc(NC(=O)C)cc1"
    smi_cat2 = "CC(=O)Nc1ccccc1C"
    smi_ab = "CN1CCC[C@H]1c2cccnc2"
    mk_cat1 = str(metric_key(smi_cat1))
    mk_cat2 = str(metric_key(smi_cat2))
    mk_ab = str(metric_key(smi_ab))

    train_p = tmp_path / "train.parquet"
    pl.DataFrame({
        "inchikey14": [mk_ab],
        "normalized_smiles": [smi_ab],
        "molecular_formula": ["C10H14N2"],
        "precursor_mz": [pmz_h],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+H]+"],
        "ms2_mzs": [frag_true],
        "ms2_normalized_intensities": [frag_its],
    }).write_parquet(train_p)
    c1_lib = c1_gate.LibraryIndex(train_p)

    bag_m = _tiny_bag_model(seed=5, count_bits=False)
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+H-H2O]+"]
    ext_smis = [smi_cat1, smi_cat2]
    ext_keys = [mk_cat1, mk_cat2]
    fake_cat = SimpleNamespace(n=0, x=2, prior=None, group_mass=None, group_off=None)

    import casmi.models.inverse.bag.serve as bag_serve
    import casmi.models.inverse.bag.smiles_score as bag_smi_score

    class _FakeEngine:
        def __init__(self, model, mols, spectra, dev):
            self.pool = SimpleNamespace(shutdown=lambda wait=True: None)
            self.amp_dtype = torch.float32

    monkeypatch.setattr(bag_serve, "ServeEngine", _FakeEngine)
    monkeypatch.setattr(
        bag_serve,
        "score_queries",
        lambda engine, cat, scans, mass, **kw: (
            [np.array([0, 1], dtype=np.int64)],
            [np.array([5.0, 4.5], dtype=np.float64)],
            [np.array([0.0, 0.0], dtype=np.float64)],
            [np.array([0.0, 0.0], dtype=np.float64)],
        ),
    )
    monkeypatch.setattr(
        bag_smi_score,
        "score_smiles_candidates",
        lambda model, sp, sc, ms, sl, dev, **kw: (
            [np.full(len(s), 0.0, dtype=np.float64) for s in sl],
            [np.zeros(len(s), dtype=np.float64) for s in sl],
        ),
    )

    seen_fuse_calls: list[dict] = []
    orig_fuse = c1_gate.fuse_bayes

    def _spy_fuse(*args, **kwargs):
        seen_fuse_calls.append(dict(kwargs))
        return orig_fuse(*args, **kwargs)

    monkeypatch.setattr(c1_gate, "fuse_bayes", _spy_fuse)

    seen_neural_calls: list[dict] = []
    orig_neural = c1_gate.score_c1_neural_from_query_spectra

    def _spy_neural(*args, **kwargs):
        seen_neural_calls.append(dict(kwargs))
        return orig_neural(*args, **kwargs)

    monkeypatch.setattr(c1_gate, "score_c1_neural_from_query_spectra", _spy_neural)

    d4 = len(c1_gate.FEATURE_NAMES_V4)
    w4 = tuple([0.0] * len(c1_gate.FEATURE_NAMES_V3) + [6.0, 2.0, 2.0])
    gate_v4 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V4,
        mean=(0.5,) * d4,
        spread=(0.25,) * d4,
        weight=w4,
        bias=-10.0,
        min_s1=0.45,
        neural_temp=1.0,
        absent_floor=0.15,
        schema_version=c1_gate.C1_GATE_SCHEMA_V4,
        rank_aware=True,
        neural_rerank_w=0.30,
    )

    assets = inference.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=fake_cat,
        store_smi=None,
        ext_smi=ext_smis,
        ext_keys=ext_keys,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=SimpleNamespace(),
        c1_gate_model=gate_v4,
        c1_lib=c1_lib,
    )
    cfg = pipeline_cfg.PipelineConfig(
        stage1_kind="bag",
        use_c1_gate=True,
        c1_mode="bayes_odds",
        c1_eps_cat=0.25,
        c1_inject_in_slate=True,
        c1_slate_min_sim=0.45,
        c1_neural_rerank_w=0.30,
        hidden_electron_shift="false",
    )
    q_df = pl.DataFrame([{
        "molecule_id": "Q_AB",
        "precursor_mz": pmz_h,
        "adduct": "[M+H]+",
        "ionization_mode": "positive",
        "ms2_mzs": frag_true,
        "ms2_normalized_intensities": frag_its,
        "collision_energy_ev": 20.0,
    }])
    res = inference.predict_dataframe(q_df, assets, cfg, strict=True, return_intermediates=True)
    assert res.report["has_c1_neural"] is True
    assert len(seen_neural_calls) == 1
    assert seen_neural_calls[0]["stage_gpu"] is False
    assert len(seen_fuse_calls) == 1
    assert seen_fuse_calls[0]["scored_in_slate"] is True
    assert seen_fuse_calls[0]["c1_only_keys"] == {mk_ab}
    assert res.intermediates["Q_AB"]["c1_hits"][0]["bitp_cos"] > 0.999
    assert res.intermediates["Q_AB"]["c1_hits"][0]["bitq_pearson"] > 0.999
    assert res.ranked_keys["Q_AB"][0] == mk_ab

    d3 = len(c1_gate.FEATURE_NAMES_V3)
    gate_v3 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.5,) * d3,
        spread=(0.25,) * d3,
        weight=(0.0,) * d3,
        bias=2.0,
        min_s1=0.45,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
    )
    assets_v3 = inference.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=fake_cat,
        store_smi=None,
        ext_smi=ext_smis,
        ext_keys=ext_keys,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=SimpleNamespace(),
        c1_gate_model=gate_v3,
        c1_lib=c1_lib,
    )
    seen_neural_calls.clear()
    res_v3 = inference.predict_dataframe(q_df, assets_v3, cfg, strict=True, return_intermediates=True)
    assert res_v3.report["has_c1_neural"] is False
    assert len(seen_neural_calls) == 0


def test_redteam_oof_fit_folds_quantiles_and_cli_guard(monkeypatch):
    mod = _load_fit_c1_gate_module()

    parsed = mod.parse_bag_ckpt_by_fold(["0=/tmp/f0.pt", "1=/tmp/f1.pt"])
    assert parsed == {0: Path("/tmp/f0.pt"), 1: Path("/tmp/f1.pt")}
    with pytest.raises(ValueError, match="FOLD=PATH"):
        mod.parse_bag_ckpt_by_fold(["bad_entry"])
    with pytest.raises(ValueError, match="duplicate fold"):
        mod.parse_bag_ckpt_by_fold(["1=/tmp/a.pt", "1=/tmp/b.pt"])

    rng = np.random.default_rng(77)
    ann_rows = []
    cls_rows = []
    all_rows = []
    for i in range(150):
        fold_i = i % 3
        is_c1 = (i % 5) < 2
        mid = f"M{i:03d}"
        tr_k = f"KEY_{i:03d}"
        ann_rows.append({
            "bag": i,
            "molecule_id": mid,
            "class": 1 if is_c1 else 2,
            "kind": "np",
            "absent": False,
            "tims": True,
            "fold": fold_i,
            "buffer": False,
            "cluster": i,
            "population": None,
            "key": tr_k,
        })
        fp_bitp = 0.99 if fold_i == 2 else float(rng.uniform(0.30, 0.65))
        tp_bitp = float(rng.uniform(0.88, 0.98))
        if is_c1:
            cls_rows.append({
                "batch": 0,
                "molecule_id": mid,
                "rank": 0,
                "key": tr_k,
                "ik14": tr_k,
                "smiles": "CCO",
                "s1": 0.90,
                "s1_mean": 0.88,
                "s2": 0.60,
                "margin": 0.25,
                "s_noprec": 0.88,
                "s_noprec_mean": 0.86,
                "s_noprec_margin": 0.25,
                "modcos_nl": 0.90,
                "modcos_nl_mean": 0.88,
                "frac_scans_ge50": 1.0,
                "n_matched_frag": 20,
                "n_frag": 20,
                "same_adduct": 1.0,
                "pmz_err_ppm": 0.5,
                "n_ge50": 1,
                "n_ge70": 1,
                "n_ge80": 1,
                "gap_to_best": 0.0,
                "rank_score": 0.90,
                "bitp_cos": tp_bitp,
                "bitq_pearson": float(rng.uniform(0.80, 0.96)),
            })
        all_rows.append({
            "batch": 0,
            "molecule_id": mid,
            "rank": 0,
            "key": f"FP_{i}",
            "ik14": f"FP_{i}",
            "smiles": "CCC",
            "s1": 0.85,
            "s1_mean": 0.82,
            "s2": 0.70,
            "margin": 0.05,
            "s_noprec": 0.84,
            "s_noprec_mean": 0.80,
            "s_noprec_margin": 0.05,
            "modcos_nl": 0.86,
            "modcos_nl_mean": 0.82,
            "frac_scans_ge50": 0.7,
            "n_matched_frag": 10,
            "n_frag": 10,
            "same_adduct": 1.0,
            "pmz_err_ppm": 2.0,
            "n_ge50": 2,
            "n_ge70": 2,
            "n_ge80": 1,
            "gap_to_best": 0.0,
            "rank_score": 0.85,
            "bitp_cos": fp_bitp,
            "bitq_pearson": 0.95 if fold_i == 2 else float(rng.uniform(0.10, 0.50)),
        })

    ann_df = pl.DataFrame(ann_rows)
    df_cls = pl.DataFrame(cls_rows, schema=mod.LIB_FEATURE_SCHEMA)
    df_all = pl.DataFrame(all_rows, schema=mod.LIB_FEATURE_SCHEMA)

    gate_oof, diag_oof = mod.fit_gate_on_fit_folds(
        ann_df,
        df_cls,
        df_all,
        held_fold=0,
        v4=True,
        top_train_rank=5,
        neural_rerank_w=0.30,
        oof_fit_folds=[0, 1],
    )
    assert diag_oof["oof_fit_folds"] == [1]
    assert diag_oof["fit_folds_used"] == [1]
    assert diag_oof["fit_bitp_cos_fp"]["q90"] < 0.70
    assert diag_oof["val_bitp_cos_fp"]["q90"] < 0.70
    assert diag_oof["fit_bitp_cos_tp"]["med"] > 0.85
    assert diag_oof["val_bitp_cos_tp"]["med"] > 0.85
    assert diag_oof["fit_bitq_pearson_tp"]["n"] > 0
    assert diag_oof["val_bitq_pearson_fp"]["n"] > 0
    assert gate_oof.weight[gate_oof.feature_names.index("bitp_cos")] > 0.0

    with pytest.raises(ValueError, match="no fit folds"):
        mod.fit_gate_on_fit_folds(
            ann_df,
            df_cls,
            df_all,
            held_fold=0,
            v4=True,
            oof_fit_folds=[0],
        )

    monkeypatch.setattr("sys.argv", ["fit_c1_gate.py", "--v4", "--bag-ckpt", "/tmp/only_f0.pt"])
    with pytest.raises(ValueError, match="in-sample"):
        mod.main()


def test_redteam_c1_only_keys_excludes_in_catalogue_rerank_inheritance_and_absent_floor(tmp_path, monkeypatch):
    m0 = c1_gate.formula_mass("C10H14N2")
    pmz_h = m0 + PROTON
    frag_true = [65.0, 85.0, 105.0, 125.0, 145.0]
    frag_its = [0.25, 0.5, 0.75, 0.9, 1.0]
    smi_cat_top = "Cc1ccc(NC(=O)C)cc1"
    smi_cat_missed = "CC(=O)Nc1ccccc1C"
    smi_ab = "CN1CCC[C@H]1c2cccnc2"
    mk_cat_top = str(metric_key(smi_cat_top))
    mk_cat_missed = str(metric_key(smi_cat_missed))
    mk_ab = str(metric_key(smi_ab))

    train_p = tmp_path / "train.parquet"
    pl.DataFrame({
        "inchikey14": [mk_cat_missed, mk_ab],
        "normalized_smiles": [smi_cat_missed, smi_ab],
        "molecular_formula": ["C10H14N2", "C10H14N2"],
        "precursor_mz": [pmz_h, pmz_h],
        "ionization_mode": ["POSITIVE", "POSITIVE"],
        "adduct": ["[M+H]+", "[M+H]+"],
        "ms2_mzs": [frag_true, frag_true],
        "ms2_normalized_intensities": [frag_its, frag_its],
    }).write_parquet(train_p)
    c1_lib = c1_gate.LibraryIndex(train_p)

    bag_m = _tiny_bag_model(seed=13, count_bits=False)
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+H-H2O]+"]
    ext_smis = [smi_cat_top, smi_cat_missed]
    ext_keys = [mk_cat_top, mk_cat_missed]
    fake_cat = SimpleNamespace(n=0, x=2, prior=None, group_mass=None, group_off=None)

    import casmi.models.inverse.bag.serve as bag_serve
    import casmi.models.inverse.bag.smiles_score as bag_smi_score

    class _FakeEngine:
        def __init__(self, model, mols, spectra, dev):
            self.pool = SimpleNamespace(shutdown=lambda wait=True: None)
            self.amp_dtype = torch.float32

    monkeypatch.setattr(bag_serve, "ServeEngine", _FakeEngine)
    monkeypatch.setattr(
        bag_serve,
        "score_queries",
        lambda engine, cat, scans, mass, **kw: (
            [np.array([0], dtype=np.int64)],
            [np.array([5.0], dtype=np.float64)],
            [np.array([0.0], dtype=np.float64)],
            [np.array([0.0], dtype=np.float64)],
        ),
    )
    monkeypatch.setattr(
        bag_smi_score,
        "score_smiles_candidates",
        lambda model, sp, sc, ms, sl, dev, **kw: (
            [np.full(len(s), 0.0, dtype=np.float64) for s in sl],
            [np.zeros(len(s), dtype=np.float64) for s in sl],
        ),
    )

    seen_fuse_calls: list[dict] = []
    orig_fuse = c1_gate.fuse_bayes

    def _spy_fuse(*args, **kwargs):
        seen_fuse_calls.append(dict(kwargs))
        return orig_fuse(*args, **kwargs)

    monkeypatch.setattr(c1_gate, "fuse_bayes", _spy_fuse)

    seen_rerank_w: list[float] = []
    orig_neural = c1_gate.score_c1_neural_from_query_spectra

    def _spy_neural(*args, **kwargs):
        seen_rerank_w.append(float(kwargs["rerank_w"]))
        return orig_neural(*args, **kwargs)

    monkeypatch.setattr(c1_gate, "score_c1_neural_from_query_spectra", _spy_neural)

    d4 = len(c1_gate.FEATURE_NAMES_V4)
    gate_v4 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V4,
        mean=(0.5,) * d4,
        spread=(0.25,) * d4,
        weight=tuple([0.0] * len(c1_gate.FEATURE_NAMES_V3) + [4.0, 2.0, 2.0]),
        bias=-6.0,
        min_s1=0.45,
        absent_floor=0.35,
        schema_version=c1_gate.C1_GATE_SCHEMA_V4,
        rank_aware=True,
        neural_rerank_w=0.42,
    )
    assets = inference.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=fake_cat,
        store_smi=None,
        ext_smi=ext_smis,
        ext_keys=ext_keys,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=SimpleNamespace(),
        c1_gate_model=gate_v4,
        c1_lib=c1_lib,
    )
    cfg_inherit = pipeline_cfg.PipelineConfig(
        stage1_kind="bag",
        use_c1_gate=True,
        c1_mode="bayes_odds",
        c1_eps_cat=0.25,
        c1_inject_in_slate=True,
        c1_slate_min_sim=0.45,
        c1_neural_rerank_w=None,
        hidden_electron_shift="false",
    )
    q_df = pl.DataFrame([{
        "molecule_id": "Q0",
        "precursor_mz": pmz_h,
        "adduct": "[M+H]+",
        "ionization_mode": "positive",
        "ms2_mzs": frag_true,
        "ms2_normalized_intensities": frag_its,
        "collision_energy_ev": 20.0,
    }])
    inference.predict_dataframe(q_df, assets, cfg_inherit, strict=True)
    assert seen_rerank_w == [pytest.approx(0.42)]
    assert seen_fuse_calls[-1]["c1_only_keys"] == {mk_ab}
    assert mk_cat_missed not in seen_fuse_calls[-1]["c1_only_keys"]

    cfg_override_zero = pipeline_cfg.PipelineConfig(
        stage1_kind="bag",
        use_c1_gate=True,
        c1_mode="bayes_odds",
        c1_eps_cat=0.25,
        c1_inject_in_slate=True,
        c1_slate_min_sim=0.45,
        c1_neural_rerank_w=0.0,
        hidden_electron_shift="false",
    )
    inference.predict_dataframe(q_df, assets, cfg_override_zero, strict=True)
    assert seen_rerank_w[-1] == pytest.approx(0.0)

    n_f = len(c1_gate.FEATURE_NAMES_V3)
    g_floor = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.0,) * n_f,
        spread=(1.0,) * n_f,
        weight=(10.0,) + (0.0,) * (n_f - 1),
        bias=-8.5,
        min_s1=0.45,
        absent_floor=0.35,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
    )
    h_inj = {
        "key": "INJ_HIT",
        "smiles": "CCO",
        "s1": 0.90,
        "s1_mean": 0.90,
        "margin": 0.2,
        "s_noprec": 0.90,
        "s_noprec_mean": 0.90,
        "modcos_nl": 0.90,
        "modcos_nl_mean": 0.90,
        "frac_scans_ge50": 1.0,
        "n_matched_frag": 20,
        "same_adduct": 1.0,
        "pmz_err_ppm": 0.5,
        "n_ge70": 1,
        "gap_to_best": 0.0,
        "rank_score": 0.90,
    }
    h_uninj = {**h_inj, "key": "UNINJ_HIT2", "s1": 0.70, "s_noprec": 0.70, "modcos_nl": 0.70, "rank_score": 0.70}
    assert 0.0 < g_floor.predict_prob(h_uninj) < g_floor.absent_floor
    fused_keys = [
        k
        for k, _, _ in c1_gate.fuse_bayes(
            ["CAT1", "INJ_HIT"],
            np.array([3.0, 0.5]),
            [h_inj, h_uninj],
            g_floor,
            mode="bayes_odds",
            eps_cat=0.25,
            scored_in_slate=True,
            c1_only_keys={"INJ_HIT"},
        )
    ]
    assert "INJ_HIT" in fused_keys
    assert "UNINJ_HIT2" not in fused_keys

    assets_cf = inference.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=fake_cat,
        store_smi=None,
        ext_smi=ext_smis,
        ext_keys=ext_keys,
        c1_gate_model=gate_v4,
        c1_lib=c1_lib,
    )
    cfg_cf = pipeline_cfg.PipelineConfig(
        stage1_kind="crossfit",
        use_c1_gate=True,
        hidden_electron_shift="false",
    )
    with pytest.raises(ValueError, match="stage1_kind='bag'"):
        inference.predict_dataframe(q_df, assets_cf, cfg_cf, strict=True)


def test_redteam_chunked_streaming_parity_canonical_dedup_adduct_guard_and_invalid_slot(tmp_path):
    m0 = c1_gate.formula_mass("C10H14N2")
    pmz_h = m0 + PROTON
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+H-H2O]+"]
    train_p = tmp_path / "train.parquet"
    pl.DataFrame({
        "inchikey14": [f"IKM{i:011d}" for i in range(6)],
        "normalized_smiles": ["CN1CCC[C@H]1c2cccnc2"] * 6,
        "molecular_formula": ["C10H14N2"] * 6,
        "precursor_mz": [pmz_h] * 6,
        "ionization_mode": ["POSITIVE"] * 6,
        "adduct": ["[M+H]+"] * 6,
        "ms2_mzs": [[65.0 + i * 3.0, 85.0 + i * 3.0, 105.0 + i * 3.0, 125.0 + i * 3.0] for i in range(6)],
        "ms2_normalized_intensities": [[0.25, 0.5, 0.8, 1.0]] * 6,
    }).write_parquet(train_p)
    lib = c1_gate.LibraryIndex(train_p)
    lib.mass[5] = float("nan")
    lib.precursor[5] = float("nan")

    bag_m = _tiny_bag_model(seed=29, count_bits=False)
    q_df = pl.DataFrame({
        "molecule_id": ["Q0", "Q1", "Q2"],
        "precursor_mz": [pmz_h] * 3,
        "ionization_mode": ["POSITIVE"] * 3,
        "adduct": ["[M+H]+"] * 3,
        "ms2_mzs": [
            [65.0, 85.0, 105.0, 125.0],
            [68.0, 88.0, 108.0, 128.0],
            [71.0, 91.0, 111.0, 131.0],
        ],
        "ms2_normalized_intensities": [[0.25, 0.5, 0.8, 1.0]] * 3,
    })
    q_sp, q_neut = inference._pack_bag_scans(q_df, adducts, max_peaks=96, above_precursor_da=2.5, shift_pos=False)
    q_scans_by_mid = {f"Q{i}": np.array([i, -1, -1, -1, -1, -1, -1], dtype=np.int32) for i in range(3)}
    q_mass_by_mid = {f"Q{i}": float(q_neut[i]) for i in range(3)}

    def _mk_hits_dict() -> dict[str, list[dict]]:
        return {
            "Q0": [
                {"key": "A", "s1": 0.90, "s_noprec": 0.90, "modcos_nl": 0.90, "rank_score": 0.90, "ref_rows": [2, 0, 5]},
                {"key": "B", "s1": 0.80, "s_noprec": 0.80, "modcos_nl": 0.80, "rank_score": 0.80, "ref_rows": [1]},
                {"key": "C", "s1": 0.75, "s_noprec": 0.75, "modcos_nl": 0.75, "rank_score": 0.75, "ref_rows": [3]},
            ],
            "Q1": [
                {"key": "A2", "s1": 0.88, "s_noprec": 0.88, "modcos_nl": 0.88, "rank_score": 0.88, "ref_rows": [0, 2, 5]},
                {"key": "D", "s1": 0.78, "s_noprec": 0.78, "modcos_nl": 0.78, "rank_score": 0.78, "ref_rows": [4]},
            ],
            "Q2": [
                {"key": "E", "s1": 0.85, "s_noprec": 0.85, "modcos_nl": 0.85, "rank_score": 0.85, "ref_rows": [2]},
                {"key": "BAD", "s1": 0.82, "s_noprec": 0.82, "modcos_nl": 0.82, "rank_score": 0.82, "ref_rows": [5]},
            ],
        }

    plan_bags, _, _ = c1_gate._collect_c1_neural_ref_plan(
        lib,
        _mk_hits_dict(),
        eligible_mids={"Q0", "Q1", "Q2"},
        max_hits=8,
        min_classical_sim=0.40,
    )
    assert plan_bags.count((0, 2, 5)) == 1
    assert len(plan_bags) == 6

    hits_full = _mk_hits_dict()
    hits_chunked = _mk_hits_dict()
    c1_gate.score_c1_neural_from_query_spectra(
        [bag_m],
        q_sp,
        q_scans_by_mid,
        q_mass_by_mid,
        lib,
        hits_full,
        torch.device("cpu"),
        adduct_names=adducts,
        ref_chunk_size=1024,
        rerank_w=0.30,
    )
    c1_gate.score_c1_neural_from_query_spectra(
        [bag_m],
        q_sp,
        q_scans_by_mid,
        q_mass_by_mid,
        lib,
        hits_chunked,
        torch.device("cpu"),
        adduct_names=adducts,
        ref_chunk_size=2,
        rerank_w=0.30,
    )
    for mid in ("Q0", "Q1", "Q2"):
        assert len(hits_full[mid]) == len(hits_chunked[mid])
        for hf, hc in zip(hits_full[mid], hits_chunked[mid], strict=True):
            assert hf["key"] == hc["key"]
            assert abs(hf["bitp_cos"] - hc["bitp_cos"]) < 1e-5
            assert abs(hf["bitq_pearson"] - hc["bitq_pearson"]) < 1e-5
            assert abs(hf["rank_score"] - hc["rank_score"]) < 1e-5
    bad_hit = next(h for h in hits_chunked["Q2"] if h["key"] == "BAD")
    assert bad_hit["bitp_cos"] == 0.0
    assert bad_hit["bitq_pearson"] == 0.0

    q_bits_all, q_bitq_all = c1_gate.encode_bag_units_bits(
        bag_m,
        q_sp,
        np.stack([q_scans_by_mid[f"Q{i}"] for i in range(3)], axis=0),
        np.array([q_mass_by_mid[f"Q{i}"] for i in range(3)], dtype=np.float64),
        torch.device("cpu"),
    )
    qb_map = {f"Q{i}": q_bits_all[i] for i in range(3)}
    qq_map = {f"Q{i}": q_bitq_all[i] for i in range(3)}

    def _det_ref_enc(model, ref_spectra, ref_scans, ref_mass, dev, *, batch_size, amp_dtype):
        dim_e = q_bits_all.shape[1]
        out_b = np.zeros((len(ref_scans), dim_e), dtype=np.float32)
        out_q = np.zeros((len(ref_scans), dim_e), dtype=np.float32)
        for j in range(len(ref_scans)):
            s0 = int(ref_scans[j, 0])
            base_v = float(ref_spectra.mz[s0, 0])
            out_b[j] = np.sin(np.arange(dim_e, dtype=np.float32) * 0.01 + base_v)
            out_q[j] = np.cos(np.arange(dim_e, dtype=np.float32) * 0.01 + base_v)
        return out_b, out_q

    hits_c1 = _mk_hits_dict()
    hits_c2 = _mk_hits_dict()
    c1_gate.compute_c1_neural_similarities(
        [bag_m],
        qb_map,
        qq_map,
        lib,
        hits_c1,
        torch.device("cpu"),
        adduct_names=adducts,
        ref_chunk_size=1024,
        rerank_w=0.30,
        ref_encoder=_det_ref_enc,
    )
    c1_gate.compute_c1_neural_similarities(
        [bag_m],
        qb_map,
        qq_map,
        lib,
        hits_c2,
        torch.device("cpu"),
        adduct_names=adducts,
        ref_chunk_size=2,
        rerank_w=0.30,
        ref_encoder=_det_ref_enc,
    )
    for mid in ("Q0", "Q1", "Q2"):
        for h1, h2 in zip(hits_c1[mid], hits_c2[mid], strict=True):
            assert h1["bitp_cos"] == h2["bitp_cos"]
            assert h1["bitq_pearson"] == h2["bitq_pearson"]

    with pytest.raises(ValueError, match="adduct_names"):
        c1_gate.compute_c1_neural_similarities(
            [bag_m],
            qb_map,
            qq_map,
            lib,
            _mk_hits_dict(),
            torch.device("cpu"),
            adduct_names=None,
        )
    with pytest.raises(ValueError, match="adduct_names"):
        c1_gate.compute_c1_neural_similarities(
            [bag_m],
            qb_map,
            qq_map,
            lib,
            _mk_hits_dict(),
            torch.device("cpu"),
            adduct_names=[],
        )
    sp_no_names = SimpleNamespace()
    with pytest.raises(ValueError, match="adduct_names"):
        c1_gate.score_c1_neural_from_query_spectra(
            [bag_m],
            sp_no_names,
            q_scans_by_mid,
            q_mass_by_mid,
            lib,
            _mk_hits_dict(),
            torch.device("cpu"),
            adduct_names=None,
        )
