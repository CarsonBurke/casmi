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
    assert tags == ["m2_hal", "m1_c13", "salt_hcl", "cat_plus_h"]
    assert hyps[0][4] is True and hyps[1][4] is False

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
