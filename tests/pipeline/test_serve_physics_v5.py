from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import PROTON, metric_key
from casmi.models.inverse.bag import serve as bag_serve
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.pipeline.crossfit import catalogue
from casmi.pipeline.crossfit import inference as cf_inf
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig
from casmi.pipeline.crossfit.serve import _load_smiles_lookup
from casmi.pipeline.crossfit.serve_physics import (
    ISO_M1_C13_DA,
    ISO_M2_BR_DA,
    ISO_M2_HAL_DA,
    build_fallback_hypotheses,
    detect_isotope_precursor_hints,
    filter_fallback_candidate_rows,
)
from tests.pipeline.test_unified_ensemble import _build_full_bag_static, _make_tiny_bag_model


def test_soft_mass_term_preserves_core_and_bounds_20ppm_tail() -> None:
    mcfg = BagConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_mult=2, d_embed=16, dropout=0.0, use_ret=False,
        n_fourier=8, n_adducts=2, mol_hidden=32, graph_d=32, graph_layers=1, graph_heads=2,
        cross_layers=0, bits=False, formula=True,
    )
    bm = BagModel(mcfg).eval()
    with torch.no_grad():
        bm.mass_weight.fill_(float(np.log(0.29)))
        pp = torch.tensor([0.0, 1.0, 2.0, 15.0, 20.0, 25.0], dtype=torch.float32)
        raw = bag_serve._stage1_mass_term(bm, pp, mass_soft_ppm=0.0)
        soft = bag_serve._stage1_mass_term(bm, pp, mass_soft_ppm=5.0)
    assert float(raw[0]) == 0.0 and float(soft[0]) == 0.0
    assert float(soft[1]) == pytest.approx(float(raw[1]), abs=0.05)
    assert float(soft[2]) == pytest.approx(float(raw[2]), abs=0.20)
    assert float(raw[4]) < -100.0
    assert -25.0 < float(soft[4]) < -15.0
    assert float(soft[4]) > float(soft[5])

    mcfg_t = BagConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_mult=2, d_embed=16, dropout=0.0, use_ret=False,
        n_fourier=8, n_adducts=2, mol_hidden=32, graph_d=32, graph_layers=1, graph_heads=2,
        cross_layers=0, bits=False, formula=True, mass_student_t=True,
    )
    bm_t = BagModel(mcfg_t).eval()
    with torch.no_grad():
        assert torch.allclose(
            bag_serve._stage1_mass_term(bm_t, pp, mass_soft_ppm=5.0),
            bm_t.mass_term(pp),
        )


def test_detect_isotope_hints_and_fallback_filters(tmp_path: Path) -> None:
    pmz_br2 = 403.9170
    m2_h, m1_h = detect_isotope_precursor_hints(
        [pmz_br2],
        [[120.0, pmz_br2 - ISO_M2_BR_DA, pmz_br2, pmz_br2 + ISO_M2_BR_DA]],
        [[0.5, 0.376, 1.0, 0.449]],
        402.9097,
    )
    assert m2_h is True and m1_h is False

    pmz_heavy = 720.45
    m2_h2, m1_h2 = detect_isotope_precursor_hints(
        [pmz_heavy],
        [[200.0, pmz_heavy - ISO_M1_C13_DA, pmz_heavy]],
        [[0.4, 0.45, 1.0]],
        719.44,
    )
    assert m2_h2 is False and m1_h2 is True

    m2_c, m1_c = detect_isotope_precursor_hints(
        [350.15],
        [[100.0, 200.0, 350.15, 351.153]],
        [[0.5, 0.8, 1.0, 0.22]],
        349.14,
    )
    assert m2_c is False and m1_c is False

    hyps = build_fallback_hypotheses(
        710.0, ["[M+H]+"], has_m2_hint=True, has_m1_hint=False, poor_mono_fit=True
    )
    tags = [h[0] for h in hyps]
    assert tags == ["m2_hal", "m1_c13", "salt_hcl", "cat_as_m_plus"]
    assert hyps[0][4] is True and hyps[1][4] is False
    assert hyps[3][1] == 0.0 and hyps[3][3] == "[M]+"

    smis = [
        "c1cc(Br)c(Br)cc1",
        "c1cc(Cl)c(Cl)cc1",
        "c1cc(Cl)ccc1",
        "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
        "CCCCCC",
    ]
    static_root = tmp_path / "static_fb_filt"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    try:
        all_r = np.arange(len(smis), dtype=np.int64)
        hal_r = filter_fallback_candidate_rows(all_r, cat, mols, store_smi, ext_smi, "hal")
        c35_r = filter_fallback_candidate_rows(all_r, cat, mols, store_smi, ext_smi, "c35")
        hal_smis = cf_inf._decode_row_smiles(hal_r, np.zeros(len(hal_r), np.bool_), store_smi, ext_smi)
        c35_smis = cf_inf._decode_row_smiles(c35_r, np.zeros(len(c35_r), np.bool_), store_smi, ext_smi)
        assert len(hal_r) == 2
        assert all(("Br" in s or s.count("Cl") >= 2) for s in hal_smis)
        assert len(c35_r) == 1 and c35_smis[0].count("C") >= 35
    finally:
        mols.close()


def test_end_to_end_br2_m2_isotope_fallback_rescues_truth_and_guards_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smi_br2 = "Brc1ccc(Br)cc1"
    m_br2 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_br2)))
    smi_decoy = "CCCCCCCCCCCCCCCCO"
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_br2"
    store_d, cat_d = _build_full_bag_static(static_root, [smi_br2, smi_decoy])
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    bag_m, _ = _make_tiny_bag_model(11, adducts)

    def _fake_sq(engine, cat_arg, scans, mass_arr, **kw):
        n_q = len(mass_arr)
        return (
            [np.array([1], dtype=np.int64) for _ in range(n_q)],
            [np.array([0.5], dtype=np.float64) for _ in range(n_q)],
            [np.array([0.0], dtype=np.float64) for _ in range(n_q)],
            [np.array([0.0], dtype=np.float64) for _ in range(n_q)],
        )

    monkeypatch.setattr(bag_serve, "score_queries", _fake_sq)
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score_raw_bags_candidates"])
    seen_iso_pmz: list[tuple[float, list[str]]] = []

    def _fake_iso(model, raw_bags, smis_list, device, **kw):
        out = []
        for rb, sl in zip(raw_bags, smis_list, strict=True):
            pmz_v = float(rb[0]["precursor_mz"])
            seen_iso_pmz.append((pmz_v, list(sl)))
            sc = np.array([8.0 if "Br" in s else -1.0 for s in sl], dtype=np.float64)
            exp = np.array([0.85 if "Br" in s else 0.10 for s in sl], dtype=np.float64)
            out.append({"score": sc, "valid": np.ones(len(sl), np.bool_), "ll_gen": sc, "explained": exp})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso)

    class _FakeIsoModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = type("C", (), {"eval_max_peaks": 64, "pre_denoise_abc_iso": False})()

    pmz_obs = m_br2 + ISO_M2_BR_DA + PROTON
    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q_BR2",
                "precursor_mz": pmz_obs,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [155.0, pmz_obs - ISO_M2_BR_DA, pmz_obs, pmz_obs + ISO_M2_BR_DA],
                "ms2_normalized_intensities": [0.4, 0.38, 1.0, 0.45],
            }
        ]
    )
    assets = cf_inf.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=mols,
        isophys_model=_FakeIsoModel(),
        iso_models=(_FakeIsoModel(),),
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_c1_gate=False,
        hidden_electron_shift="false",
        online_ppm_calibration="off",
        isotope_salt_fallback=True,
        w_iso=1.0,
    )
    try:
        res = cf_inf.predict_dataframe(df_q, assets, cfg, strict=True)
        assert res.report["n_isotope_salt_fallback_accepted"] == 1
        assert res.ranked_keys["Q_BR2"][0] == str(metric_key(smi_br2))
        assert len(seen_iso_pmz) == 2
        assert seen_iso_pmz[1][0] == pytest.approx(pmz_obs - ISO_M2_HAL_DA, abs=1e-4)
    finally:
        mols.close()


def test_select_iso_topk_reserves_pre_spec_analog_and_pure_s1() -> None:
    n_c = 120
    s1 = np.linspace(5.0, 0.0, n_c)
    cross = np.zeros(n_c)
    cross[0] = -10.0
    base_sc = s1 + 0.85 * cross
    prior = np.zeros(n_c)
    prior[60:120] = 20.0
    an = np.zeros(n_c)
    an[55] = 0.9

    sel = cf_inf._select_iso_topk(
        base_sc,
        prior,
        w_bag=0.25,
        alpha_prior=0.25,
        iso_topk=64,
        both_top=True,
        pre_frac=0.60,
        an_scores=an,
        w_an=6.0,
        an_topk_reserve=8,
        s1_scores=s1,
        s1_topk_reserve=8,
    )
    sel_set = set(sel.tolist())
    assert len(sel) == 64
    assert 55 in sel_set
    assert 0 in sel_set
    assert 1 in sel_set and 15 in sel_set
    assert 60 in sel_set and 80 in sel_set


def test_cation_filter_keeps_nitro_cation_and_drops_neutral_zwitterion(tmp_path: Path) -> None:
    smis = [
        "[O-][N+](=O)c1ccc([N+](C)(C)C)cc1",
        "[O-][N+](=O)c1ccccc1",
        "C[N+](C)(C)CC(=O)O",
        "CC(=O)O",
    ]
    static_root = tmp_path / "static_cat_filt"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    try:
        all_r = np.arange(len(smis), dtype=np.int64)
        cat_r = filter_fallback_candidate_rows(all_r, cat, mols, store_smi, ext_smi, "cation")
        kept = cf_inf._decode_row_smiles(cat_r, np.zeros(len(cat_r), np.bool_), store_smi, ext_smi)
        assert len(cat_r) == 2
        assert all(Chem.GetFormalCharge(Chem.MolFromSmiles(s)) > 0 for s in kept)
        assert any("-" in s for s in kept)
    finally:
        mols.close()


def test_isotope_fallback_rejects_empty_mono_c3_and_r_slate_inflated_fp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smi_br2 = "Brc1ccc(Br)cc1"
    m_br2 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_br2)))
    smi_decoy = "CCCCCCCCCCCCCCCCO"
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_fb_guard"
    store_d, cat_d = _build_full_bag_static(static_root, [smi_br2, smi_decoy])
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    bag_m, _ = _make_tiny_bag_model(13, adducts)

    class _FakeIsoModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = type("C", (), {"eval_max_peaks": 64, "pre_denoise_abc_iso": False})()

    pmz_obs = m_br2 + ISO_M2_BR_DA + PROTON
    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q_GUARD",
                "precursor_mz": pmz_obs,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [155.0, pmz_obs - ISO_M2_BR_DA, pmz_obs, pmz_obs + ISO_M2_BR_DA],
                "ms2_normalized_intensities": [0.4, 0.38, 1.0, 0.45],
            }
        ]
    )
    assets = cf_inf.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=mols,
        isophys_model=_FakeIsoModel(),
        iso_models=(_FakeIsoModel(),),
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_c1_gate=False,
        hidden_electron_shift="false",
        online_ppm_calibration="off",
        isotope_salt_fallback=True,
        w_iso=1.0,
    )
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score_raw_bags_candidates"])
    try:
        def _fake_sq_empty(engine, cat_arg, scans, mass_arr, **kw):
            n_q = len(mass_arr)
            return (
                [np.zeros(0, dtype=np.int64) for _ in range(n_q)],
                [np.zeros(0, dtype=np.float64) for _ in range(n_q)],
                [np.zeros(0, dtype=np.float64) for _ in range(n_q)],
                [np.zeros(0, dtype=np.float64) for _ in range(n_q)],
            )

        def _fake_iso_poor(model, raw_bags, smis_list, device, **kw):
            return [
                {
                    "score": np.full(len(sl), 2.0, dtype=np.float64),
                    "valid": np.ones(len(sl), np.bool_),
                    "ll_gen": np.full(len(sl), -2.5, dtype=np.float64),
                    "explained": np.full(len(sl), 0.12, dtype=np.float64),
                }
                for sl in smis_list
            ]

        monkeypatch.setattr(bag_serve, "score_queries", _fake_sq_empty)
        monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso_poor)
        res_empty = cf_inf.predict_dataframe(df_q, assets, cfg, strict=True)
        assert res_empty.report["n_isotope_salt_fallback_accepted"] == 0

        def _fake_sq_mono(engine, cat_arg, scans, mass_arr, **kw):
            n_q = len(mass_arr)
            return (
                [np.array([1], dtype=np.int64) for _ in range(n_q)],
                [np.array([0.5], dtype=np.float64) for _ in range(n_q)],
                [np.array([0.0], dtype=np.float64) for _ in range(n_q)],
                [np.array([0.0], dtype=np.float64) for _ in range(n_q)],
            )

        def _fake_iso_rslate_fp(model, raw_bags, smis_list, device, **kw):
            out = []
            for sl in smis_list:
                is_fb = any("Br" in s for s in sl)
                sc = np.full(len(sl), 6.0 if is_fb else 1.0, dtype=np.float64)
                ll = np.full(len(sl), -0.8 if is_fb else 0.5, dtype=np.float64)
                exp = np.full(len(sl), 0.50, dtype=np.float64)
                out.append({"score": sc, "valid": np.ones(len(sl), np.bool_), "ll_gen": ll, "explained": exp})
            return out

        monkeypatch.setattr(bag_serve, "score_queries", _fake_sq_mono)
        monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso_rslate_fp)
        res_fp = cf_inf.predict_dataframe(df_q, assets, cfg, strict=True)
        assert res_fp.report["n_isotope_salt_fallback_accepted"] == 0

        def _fake_iso_nan_ll(model, raw_bags, smis_list, device, **kw):
            out = []
            for sl in smis_list:
                is_fb = any("Br" in s for s in sl)
                sc = np.full(len(sl), 9.0 if is_fb else 1.0, dtype=np.float64)
                ll = np.full(len(sl), float("nan") if is_fb else 0.5, dtype=np.float64)
                exp = np.full(len(sl), float("nan") if is_fb else 0.50, dtype=np.float64)
                out.append({"score": sc, "valid": np.ones(len(sl), np.bool_), "ll_gen": ll, "explained": exp})
            return out

        monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso_nan_ll)
        res_nan = cf_inf.predict_dataframe(df_q, assets, cfg, strict=True)
        assert res_nan.report["n_isotope_salt_fallback_accepted"] == 0
    finally:
        mols.close()


def test_smiles_score_mass_soft_ppm_and_embed_rows_over128_words() -> None:
    from casmi.models.inverse.bag import smiles_score as sm_score

    adducts = ["[M+H]+", "[M-H]-"]
    mcfg = BagConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_mult=2, d_embed=16, dropout=0.0, use_ret=True,
        n_fourier=8, n_adducts=len(adducts), mol_hidden=32, graph_d=32, graph_layers=1, graph_heads=2,
        cross_layers=0, bits=True, formula=True,
    )
    bm = BagModel(mcfg).eval()
    with torch.no_grad():
        bm.mass_weight.fill_(float(np.log(0.30)))

    smi_small = "CCO"
    smi_big = "C" * 135
    m_small = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_small)))
    q_mass = np.array([m_small * (1.0 + 20e-6)], dtype=np.float64)
    df_sp = pl.DataFrame(
        [
            {
                "precursor_mz": float(q_mass[0] + PROTON),
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "collision_energy": 20.0,
                "ms2_mzs": [31.0, 45.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    )
    sp, _ = cf_inf._pack_bag_scans(df_sp, adducts, max_peaks=64, above_precursor_da=2.5, shift_pos=np.zeros(1, dtype=np.bool_))
    scans = np.full((1, 7), -1, dtype=np.int32)
    scans[0, 0] = 0

    s1_hard, _, r_hard = sm_score.score_smiles_candidates(
        bm, sp, scans, q_mass, [[smi_small]], torch.device("cpu"), workers=1, score_cross=False, return_rich=True, mass_soft_ppm=0.0
    )
    s1_soft, _, r_soft = sm_score.score_smiles_candidates(
        bm, sp, scans, q_mass, [[smi_small]], torch.device("cpu"), workers=1, score_cross=False, return_rich=True, mass_soft_ppm=5.0
    )
    assert float(s1_soft[0][0]) - float(s1_hard[0][0]) > 80.0
    assert float(r_soft[0]["s1_terms"][0, 3]) - float(r_hard[0]["s1_terms"][0, 3]) > 80.0

    mem = sm_score.InMemoryMolecules.from_smiles([smi_small, smi_big], workers=1, need_graphs=True)
    assert bool(mem.has_graph[0]) is True
    assert bool(mem.has_graph[1]) is False
    eng = bag_serve.ServeEngine(bm, mem, sp, torch.device("cpu"), eval_units=2, eval_rows=4, cross_units=1, cross_mols=8, cross_graph_rows=8)
    try:
        ids = np.array([0, 1], dtype=np.int64)
        _, words = eng.embed_rows(ids)
        w_big = words[1].cpu().numpy()
        w_ref = eng._words_chunk(np.array([1], dtype=np.int64))[0]
        assert np.any(w_big != 0)
        assert np.array_equal(w_big, w_ref)
    finally:
        eng.pool.shutdown(wait=True)


def test_score_candidate_rows_both_top_retains_pure_spectral(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smis = [f"C{'C' * (i + 2)}O" for i in range(10)]
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_bt"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    bag_m, _ = _make_tiny_bag_model(17, adducts)
    df_sp = pl.DataFrame(
        [
            {
                "precursor_mz": float(100.0 + PROTON),
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "collision_energy": 20.0,
                "ms2_mzs": [45.0, 59.0],
                "ms2_normalized_intensities": [0.6, 1.0],
            }
        ]
    )
    sp, _ = cf_inf._pack_bag_scans(df_sp, adducts, max_peaks=64, above_precursor_da=2.5, shift_pos=np.zeros(1, dtype=np.bool_))
    scans = np.full((1, 7), -1, dtype=np.int32)
    scans[0, 0] = 0
    s1_vals = torch.tensor([10.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)

    def _fake_s1_chunk(model, u, emb_r, words_r, mass_t, row_mass_t, formula_ll, f_of_t, pc_t, pu_t, **kw):
        return s1_vals[pc_t]

    monkeypatch.setattr(bag_serve, "_stage1_chunk", _fake_s1_chunk)
    prior_m = {"mean": [0.0], "spread": [1.0], "weight": [1.0]}
    cat.prior = np.array([[0.0], [0.0], [50.0], [49.0], [48.0], [47.0], [46.0], [45.0], [44.0], [43.0]], dtype=np.float32)
    try:
        rows_out, _, _, _ = bag_serve.score_candidate_rows(
            [bag_m],
            mols,
            sp,
            cat,
            scans,
            np.array([100.0], dtype=np.float64),
            [np.arange(10, dtype=np.int64)],
            torch.device("cpu"),
            prior_model=prior_m,
            alpha_prior=1.0,
            both_top=True,
            topk=4,
        )
        sel_set = set(rows_out[0].tolist())
        assert len(rows_out[0]) == 4
        assert 0 in sel_set and 1 in sel_set
        assert 2 in sel_set and 3 in sel_set
    finally:
        mols.close()


def test_load_assets_allows_extra_ms2_without_ext_lib_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from casmi.pipeline.crossfit import c1_gate

    bundle_dir = tmp_path / "bundle"
    art_dir = bundle_dir / "artifacts"
    art_dir.mkdir(parents=True)
    static_root = tmp_path / "static"
    comp_dir = static_root / "competition"
    comp_dir.mkdir(parents=True)

    train_p = comp_dir / "train.parquet"
    pl.DataFrame(
        [
            {
                "molecule_id": "T1",
                "inchikey14": "LFQSCWFLJHTTHZ",
                "normalized_smiles": "CCO",
                "molecular_formula": "C2H6O",
                "precursor_mz": 47.04914,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Orbitrap",
                "collision_energy": 20.0,
                "ms2_mzs": [31.018, 45.033],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    ).write_parquet(train_p)

    extra_p = art_dir / "open_ext_v4_ms2_hr.parquet"
    pl.DataFrame(
        [
            {
                "smiles": "CCCO",
                "key": "BDERNNXPQDOCVR",
                "adduct": "[M+H]+",
                "mode": "positive",
                "precursor_mz": 61.06479,
                "mass": 60.057515,
                "formula": "C3H8O",
                "ms2_mzs": [43.054, 61.064],
                "ms2_normalized_intensities": [0.8, 1.0],
            }
        ]
    ).write_parquet(extra_p)

    gate = c1_gate.C1Gate(
        feature_names=("s1",),
        mean=(0.5,),
        spread=(0.1,),
        weight=(1.0,),
        bias=0.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V5,
        rank_aware=True,
    )
    gate.save(art_dir / "c1_gate.json")

    smis = ["CCO", "CCCO"]
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    _, bag_ckpt = _make_tiny_bag_model(23, ["[M+H]+", "[M-H]-"])
    torch.save(bag_ckpt, art_dir / "bag_f0.pt")

    cfg = PipelineConfig(
        stage1_kind="bag",
        bag_ckpts=("bag_f0.pt",),
        use_c1_gate=True,
        use_c1_extlib=True,
        use_c1_massbank2026=False,
        use_c1_open_ext=True,
        use_analog=False,
        use_isophys=False,
        use_c3=False,
        hidden_electron_shift="false",
    )
    assets = cf_inf.InferenceAssets.load(bundle_dir, static_root, cfg, device_name="cpu")
    try:
        assert assets.c1_lib is not None
        assert assets.c1_lib.n_extra >= 1
        assert assets.has_c1_extlib is True
    finally:
        if assets.bag_mols is not None:
            assets.bag_mols.close()


def test_fuse_bayes_log_odds_c1_only_keys_skips_present_boost_and_honors_absent_floor() -> None:
    from casmi.pipeline.crossfit import c1_gate

    gate = c1_gate.C1Gate(
        feature_names=("s1",),
        mean=(0.5,),
        spread=(0.1,),
        weight=(10.0,),
        bias=-3.0,
        min_s1=0.0,
        neural_temp=1.0,
        max_lib_prob=0.98,
        absent_floor=0.35,
        schema_version=c1_gate.C1_GATE_SCHEMA_V5,
        rank_aware=True,
    )
    cat_keys = ["CAT_TOP", "CAT_2", "C1_AB"]
    cat_scores = np.array([5.0, 4.5, 0.0], dtype=np.float64)

    def _mk_h(s1_v: float) -> dict:
        return {
            "key": "C1_AB",
            "smiles": "CCO",
            "s1": s1_v,
            "s_noprec": s1_v,
            "modcos_nl": s1_v,
            "n_frag": 8,
            "same_adduct": 1.0,
            "pmz_err_ppm": 1.0,
            "n_ge70": 1,
            "n_comp_ge70": 0,
            "gap_to_best": 0.0,
            "margin": 0.2,
            "frac_scans_ge50": 1.0,
        }

    strong_ab = [_mk_h(0.90)]
    assert gate.predict_prob(strong_ab[0]) > 0.80
    res_ab = dict(
        (k, sc)
        for k, _, sc in c1_gate.fuse_bayes(
            cat_keys,
            cat_scores,
            strong_ab,
            gate,
            mode="bayes_log_odds",
            c1_only_keys={"C1_AB"},
        )
    )
    assert max(res_ab, key=res_ab.get) == "C1_AB"
    assert res_ab["C1_AB"] > 0.80

    weak_ab = [_mk_h(0.52)]
    p_weak = gate.predict_prob(weak_ab[0])
    assert 0.0 < p_weak < gate.absent_floor
    no_lib = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(cat_keys, cat_scores, [], gate, mode="bayes_log_odds"))
    res_weak = dict(
        (k, sc)
        for k, _, sc in c1_gate.fuse_bayes(
            cat_keys,
            cat_scores,
            weak_ab,
            gate,
            mode="bayes_log_odds",
            c1_only_keys={"C1_AB"},
        )
    )
    assert res_weak["C1_AB"] == pytest.approx(no_lib["C1_AB"], abs=1e-12)


def test_p0_charged_alt_mass_exact_h_and_isophys_adduct_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from casmi.core.chem import MONOISOTOPIC
    from casmi.pipeline.crossfit.serve_physics import reconcile_bag_neutral_mass

    h_mass = float(MONOISOTOPIC["H"])
    smi_cat = "C[N+](C)(C)CC(=O)O"
    smi_zwit = "C[N+](C)(C)CC(=O)[O-]"
    smi_an = "CC(=O)[O-]"
    smi_acid = "CC(=O)O"
    m_cat = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_cat)))
    m_zwit = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_zwit)))
    m_an = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_an)))
    m_acid = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_acid)))

    pm_p, alts_p, _ = reconcile_bag_neutral_mass([m_cat], ["[M]+"], ["positive"], [10])
    assert len(alts_p) == 1
    assert abs(alts_p[0] - (pm_p - h_mass)) < 1e-9
    assert abs(alts_p[0] - m_zwit) / m_zwit * 1e6 < 0.05

    pm_m, alts_m, _ = reconcile_bag_neutral_mass([m_an], ["[M]-"], ["negative"], [10])
    assert len(alts_m) == 1
    assert abs(alts_m[0] - (pm_m + h_mass)) < 1e-9
    assert abs(alts_m[0] - m_acid) / m_acid * 1e6 < 0.05

    adducts = ["[M+H]+", "[M-H]-", "[M]+", "[M]-"]
    static_root = tmp_path / "static_chg_iso"
    store_d, cat_d = _build_full_bag_static(static_root, [smi_zwit, smi_acid])
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, _ = _load_smiles_lookup(store_d, cat)
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    bag_m, _ = _make_tiny_bag_model(31, adducts)

    def _fake_sq(engine, cat_arg, scans, mass_arr, **kw):
        return (
            [np.array([1, int(cat.n)], dtype=np.int64), np.array([0, int(cat.n) + 1], dtype=np.int64)],
            [np.array([1.0, 1.0], dtype=np.float64), np.array([1.0, 1.0], dtype=np.float64)],
            [np.array([0.0, 0.0], dtype=np.float64), np.array([0.0, 0.0], dtype=np.float64)],
            [np.array([0.0, 0.0], dtype=np.float64), np.array([0.0, 0.0], dtype=np.float64)],
        )

    monkeypatch.setattr(bag_serve, "score_queries", _fake_sq)
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score_raw_bags_candidates"])
    seen_calls: list[tuple[str, list[str]]] = []

    def _fake_iso(model, raw_bags, smis_list, device, **kw):
        out = []
        for rb, sl in zip(raw_bags, smis_list, strict=True):
            add_v = str(rb[0]["adduct"])
            seen_calls.append((add_v, list(sl)))
            sc = np.ones(len(sl), dtype=np.float64)
            out.append({"score": sc, "valid": np.ones(len(sl), np.bool_), "ll_gen": sc, "explained": np.full(len(sl), 0.6)})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso)

    class _FakeIsoModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = type("C", (), {"eval_max_peaks": 64, "pre_denoise_abc_iso": False})()

    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q_POS_CHG",
                "precursor_mz": m_cat,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [58.065, m_cat],
                "ms2_normalized_intensities": [0.7, 1.0],
            },
            {
                "molecule_id": "Q_NEG_CHG",
                "precursor_mz": m_an,
                "adduct": "[M-H]-",
                "ionization_mode": "negative",
                "ms2_mzs": [41.003, m_an],
                "ms2_normalized_intensities": [0.6, 1.0],
            },
        ]
    )
    assets = cf_inf.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=[smi_cat, smi_an],
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=mols,
        isophys_model=_FakeIsoModel(),
        iso_models=(_FakeIsoModel(),),
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_c1_gate=False,
        hidden_electron_shift="false",
        online_ppm_calibration="off",
        isotope_salt_fallback=False,
        w_iso=1.0,
    )
    try:
        cf_inf.predict_dataframe(df_q, assets, cfg, strict=True)
        assert ("[M]+", [smi_cat]) in seen_calls
        assert ("[M+H]+", [smi_zwit]) in seen_calls
        assert ("[M]-", [smi_an]) in seen_calls
        assert ("[M-H]-", [smi_acid]) in seen_calls

        seen_calls.clear()
        df_m_ion = pl.DataFrame(
            [
                {
                    "molecule_id": "Q_M_PLUS",
                    "precursor_mz": m_cat,
                    "adduct": "[M]+",
                    "ionization_mode": "positive",
                    "ms2_mzs": [58.065, m_cat],
                    "ms2_normalized_intensities": [0.7, 1.0],
                },
                {
                    "molecule_id": "Q_M_MINUS",
                    "precursor_mz": m_an,
                    "adduct": "[M]-",
                    "ionization_mode": "negative",
                    "ms2_mzs": [41.003, m_an],
                    "ms2_normalized_intensities": [0.6, 1.0],
                },
            ]
        )
        cf_inf.predict_dataframe(df_m_ion, assets, cfg, strict=True)
        assert ("[M]+", [smi_cat]) in seen_calls
        assert ("[M+H]+", [smi_zwit]) in seen_calls
        assert ("[M]-", [smi_an]) in seen_calls
        assert ("[M-H]-", [smi_acid]) in seen_calls
    finally:
        mols.close()


def test_p0_merge_multi_hypothesis_results_preserves_winning_bag_rich() -> None:
    groups = [[0, 1], [2]]
    rows_exp = [
        np.array([10, 20], dtype=np.int64),
        np.array([20, 30], dtype=np.int64),
        np.array([40], dtype=np.int64),
    ]
    s1_exp = [
        np.array([5.0, 2.0], dtype=np.float64),
        np.array([6.0, 4.0], dtype=np.float64),
        np.array([3.0], dtype=np.float64),
    ]
    x_exp = [
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
    ]
    pr_exp = [np.zeros_like(a) for a in s1_exp]
    rich_exp = [
        {"ppm": np.array([1.0, 99.0], dtype=np.float32), "s1_terms": np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)},
        {"ppm": np.array([0.5, 1.5], dtype=np.float32), "s1_terms": np.array([[3.0, 1.0], [4.0, 1.0]], dtype=np.float32)},
        {"ppm": np.array([2.0], dtype=np.float32), "s1_terms": np.array([[5.0, 2.0]], dtype=np.float32)},
    ]
    out_r, out_s1, out_x, out_pr, out_rich = bag_serve._merge_multi_hypothesis_results(
        groups,
        rows_exp,
        s1_exp,
        x_exp,
        pr_exp,
        alpha_prior=0.0,
        w_cross=1.0,
        both_top=False,
        topk=10,
        rich_exp=rich_exp,
    )
    assert out_rich[0] is not None and out_rich[1] is not None
    assert out_r[0].tolist() == [20, 10, 30]
    assert np.allclose(out_rich[0]["ppm"], np.array([0.5, 1.0, 1.5], dtype=np.float32))
    assert np.allclose(out_rich[0]["s1_terms"], np.array([[3.0, 1.0], [1.0, 0.0], [4.0, 1.0]], dtype=np.float32))
    assert np.allclose(out_rich[1]["ppm"], np.array([2.0], dtype=np.float32))
