from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import PROTON, metric_key
from casmi.models.inverse.bag import serve as bag_serve
from casmi.models.isophys import score as iso_score
from casmi.pipeline.crossfit import analog_score, catalogue
from casmi.pipeline.crossfit import inference as cf_inf
from casmi.pipeline.crossfit.inference import InferenceAssets, predict_dataframe
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig
from casmi.pipeline.crossfit.serve import _load_smiles_lookup
from tests.pipeline.test_unified_ensemble import (
    _build_full_bag_static,
    _make_tiny_bag_model,
    _make_tiny_isophys_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mk(smi: str) -> str:
    val = metric_key(smi)
    return val.decode("utf-8") if isinstance(val, bytes) else str(val)


def test_select_iso_topk_analog_boost_and_reserve() -> None:
    base_sc = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0], dtype=np.float64)
    prior_sc = np.zeros(8, dtype=np.float64)

    sel_default = cf_inf._select_iso_topk(
        base_sc, prior_sc, w_bag=1.0, alpha_prior=0.0, iso_topk=3, both_top=False
    )
    assert sel_default.tolist() == [0, 1, 2]

    an_sc = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.40, 0.85], dtype=np.float64)
    sel_reserve_w0 = cf_inf._select_iso_topk(
        base_sc,
        prior_sc,
        w_bag=1.0,
        alpha_prior=0.0,
        iso_topk=3,
        both_top=False,
        an_scores=an_sc,
        w_an=0.0,
        an_topk_reserve=1,
    )
    assert 7 in sel_reserve_w0.tolist()
    assert set(sel_reserve_w0.tolist()) == {0, 1, 7}

    sel_boost = cf_inf._select_iso_topk(
        base_sc,
        prior_sc,
        w_bag=1.0,
        alpha_prior=0.0,
        iso_topk=3,
        both_top=False,
        an_scores=an_sc,
        w_an=15.0,
        an_topk_reserve=2,
    )
    assert sel_boost[0] == 7
    assert set(sel_boost.tolist()) == {0, 6, 7}

    prior_big = np.array([0.0, 0.0, 100.0, 99.0, 98.0, 97.0, 0.0, 0.0], dtype=np.float64)
    sel_both = cf_inf._select_iso_topk(
        base_sc,
        prior_big,
        w_bag=1.0,
        alpha_prior=1.0,
        iso_topk=5,
        both_top=True,
        pre_frac=0.5,
        an_scores=an_sc,
        w_an=5.0,
        an_topk_reserve=1,
    )
    assert len(sel_both) == 5
    assert 7 in sel_both.tolist()
    assert 0 in sel_both.tolist()
    assert 2 in sel_both.tolist()

    an_nan = np.array([float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85], dtype=np.float64)
    sel_nan = cf_inf._select_iso_topk(
        base_sc,
        prior_sc,
        w_bag=1.0,
        alpha_prior=0.0,
        iso_topk=3,
        both_top=False,
        an_scores=an_nan,
        w_an=15.0,
        an_topk_reserve=1,
    )
    assert sel_nan.tolist() == [7, 0, 1]


def test_analog_runs_before_isophys_and_prevents_false_c3_trigger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smis_cat = ["CCCCCO", "CCCC(C)O", "CCC(C)CO", "CC(C)CCO", "CCC(O)CC", "CC(C)(C)CO"]
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static"
    store_d, cat_d = _build_full_bag_static(static_root, smis_cat)
    bag_m, _ = _make_tiny_bag_model(13, adducts)
    iso_m, _ = _make_tiny_isophys_model(17)

    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    smis_ord = cf_inf._decode_row_smiles(
        np.arange(len(smis_cat), dtype=np.int64),
        np.zeros(len(smis_cat), dtype=np.bool_),
        store_smi,
        ext_smi,
    )
    bag_mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")

    def _fake_score_queries(engine, cat_arg, scans, mass, **kw):
        n_q = len(mass)
        rows = np.arange(len(smis_ord), dtype=np.int64)
        s1 = np.array([5.0, 4.5, 4.0, 3.5, 3.0, 2.0], dtype=np.float64)
        cr = np.zeros(len(smis_ord), dtype=np.float64)
        pr = np.zeros(len(smis_ord), dtype=np.float64)
        return [rows] * n_q, [s1] * n_q, [cr] * n_q, [pr] * n_q

    monkeypatch.setattr(bag_serve, "score_queries", _fake_score_queries)

    call_order: list[str] = []
    ref_smi = "CCCCCC(C)O"
    ref_key = _mk(ref_smi)

    class _FakeAnalogIndex:
        def __init__(self) -> None:
            self.ref_smiles = {ref_key: ref_smi}
            self.n_ext_reps = 0

        def search_batch(self, q_df, rem_rows, **kw):
            call_order.append("analog_search")
            return [
                {
                    "molecule_id": "Q0",
                    "ref_key": ref_key,
                    "ref_ik14": ref_key,
                    "sim_joint": 0.92,
                    "sim_unshifted": 0.85,
                    "sim_shifted": 0.80,
                    "n_unshifted": 4,
                    "n_shifted": 3,
                    "delta_mass": 14.01565,
                    "is_plausible_edit": True,
                    "n_spec_hits": 2,
                }
            ]

        def release_coo(self) -> None:
            call_order.append("analog_release_coo")

    target_smi = smis_ord[5]
    target_key = _mk(target_smi)

    def _fake_neighbor_prop(t_m2, t_multi, f_cons, c_keys, r_keys, *args, **kw):
        call_order.append("analog_prop")
        jc = np.array([1.20 if k == target_key else 0.0 for k in c_keys], dtype=np.float32)
        t1 = np.array([0.85 if k == target_key else 0.12 for k in c_keys], dtype=np.float32)
        return {"joint_chem": jc, "top1_tanimoto": t1}

    monkeypatch.setattr(analog_score, "neighbor_propagation_scores", _fake_neighbor_prop)

    seen_iso_smis: list[list[str]] = []

    def _fake_iso_score(model, raw_bags, iso_smis, device, **kw):
        call_order.append("isophys")
        seen_iso_smis.extend(iso_smis)
        out = []
        for sl in iso_smis:
            ll = np.array([2.5 if s == target_smi else 0.4 for s in sl], dtype=np.float32)
            bil = np.array([0.6 if s == target_smi else 0.1 for s in sl], dtype=np.float32)
            sl_r = np.array([0.4 if s == target_smi else -0.1 for s in sl], dtype=np.float32)
            exp = np.array([0.82 if s == target_smi else 0.35 for s in sl], dtype=np.float32)
            out.append(
                {
                    "score": ll + bil + sl_r,
                    "ll_gen": ll,
                    "r_bilat": bil,
                    "r_slate": sl_r,
                    "explained": exp,
                    "valid": np.ones(len(sl), dtype=np.bool_),
                }
            )
        return out

    monkeypatch.setattr(iso_score, "score_raw_bags_candidates", _fake_iso_score)

    seen_c3: dict[str, object] = {}

    class _SpyOnlineC3:
        def generate_and_score(self, mids, q_scans, q_mass, **kw):
            call_order.append("c3_online")
            seen_c3["cat_top1_ll_gen"] = dict(kw["cat_top1_ll_gen_by_mid"])
            seen_c3["cat_top1_iso"] = dict(kw["cat_top1_iso_by_mid"])
            seen_c3["cat_top_smis"] = dict(kw["cat_top_smis_by_mid"])
            return {}, {"n_queries": len(mids)}

    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis_ord[0])))
    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m0 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [31.02, 43.02, 57.07, 71.08],
                "ms2_normalized_intensities": [0.3, 0.7, 1.0, 0.5],
                "collision_energy_ev": 20.0,
            }
        ]
    )

    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=bag_mols,
        isophys_model=iso_m,
        iso_models=(iso_m,),
        analog_index=_FakeAnalogIndex(),
        c3_online_engine=_SpyOnlineC3(),
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_analog=True,
        w_bag=1.0,
        w_iso=1.0,
        w_an=10.0,
        iso_topk=3,
        c3_mode="online",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )

    res = predict_dataframe(df_q, assets, cfg, strict=True, return_c3_oof=True)
    assert call_order == ["analog_search", "analog_release_coo", "analog_prop", "isophys", "c3_online"]
    assert len(seen_iso_smis) == 1
    assert len(seen_iso_smis[0]) == 3
    assert target_smi in seen_iso_smis[0]

    assert res.ranked_smiles["Q0"][0] == target_smi
    assert res.ranked_keys["Q0"][0] == target_key
    assert seen_c3["cat_top_smis"]["Q0"][0] == target_smi
    assert seen_c3["cat_top1_ll_gen"]["Q0"] == pytest.approx(2.5)
    assert seen_c3["cat_top1_iso"]["Q0"] == pytest.approx(3.5)

    assert res.c3_oof_rows is not None and len(res.c3_oof_rows) == 1
    row = res.c3_oof_rows[0]
    assert row["cat_keys"][0] == target_key
    assert row["cat_top1_ll_gen"] == pytest.approx(2.5)
    assert row["cat_iso_ll_gen"][0] == pytest.approx(2.5)
    assert row["cat_iso_bilat"][0] == pytest.approx(0.6)
    assert row["cat_iso_slate"][0] == pytest.approx(0.4)
    assert row["cat_iso_explained"][0] == pytest.approx(0.82)
    assert row["cat_an_tan"][0] == pytest.approx(0.85)

    unselected_pos = [idx for idx, k in enumerate(row["cat_keys"]) if k not in {_mk(s) for s in seen_iso_smis[0]}]
    assert len(unselected_pos) > 0
    for u_idx in unselected_pos:
        assert row["cat_iso_ll_gen"][u_idx] == pytest.approx(0.4 - 2.0, abs=1e-5)
        assert row["cat_iso_bilat"][u_idx] == pytest.approx(0.0, abs=1e-5)
        assert row["cat_iso_slate"][u_idx] == pytest.approx(0.0, abs=1e-5)
        assert row["cat_iso_explained"][u_idx] == pytest.approx(0.0, abs=1e-5)

    seen_iso_smis.clear()
    cfg_w_an_zero = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_analog=True,
        w_bag=1.0,
        w_iso=1.0,
        w_an=0.0,
        iso_topk=3,
        hidden_electron_shift="false",
    )
    predict_dataframe(df_q, assets, cfg_w_an_zero, strict=True)
    assert len(seen_iso_smis) == 1
    assert target_smi not in seen_iso_smis[0]
    assert set(seen_iso_smis[0]) == {smis_ord[0], smis_ord[1], smis_ord[2]}
    bag_mols.close()


def test_component_fusion_bit_exact_default_and_margin_damped_prior() -> None:
    cfg_default = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_analog=True,
        w_bag=1.3,
        w_iso=4.0,
        w_an=8.5,
        alpha_prior=1.7,
    )
    assert cfg_default.w_iso_ll_gen is None
    assert cfg_default.w_iso_bilat is None
    assert cfg_default.w_iso_slate is None
    assert cfg_default.prior_margin_scale == 0.0
    assert cfg_default.has_iso_component_weights() is False

    base_i = np.array([1.23456789, -0.45678912, 3.14159265, 0.00012345], dtype=np.float64)
    prior_i = np.array([0.85, 2.35, -0.42, 1.11], dtype=np.float64)
    ll_i = np.array([1.2, -0.5, 0.9, -2.5], dtype=np.float64)
    bil_i = np.array([0.4, 0.1, -0.2, 0.0], dtype=np.float64)
    sl_i = np.array([0.3, -0.1, 0.2, 0.0], dtype=np.float64)
    iso_i = np.array([1.9, -0.5, 0.9, -2.5], dtype=np.float64)
    iso_valid = np.array([True, True, True, False], dtype=np.bool_)
    an_i = np.array([0.11, 0.0, 0.55, 0.02], dtype=np.float64)
    keys = ["K0", "K1", "K2", "K3"]

    expected = (
        cfg_default.w_bag * base_i
        + cfg_default.alpha_prior * prior_i
        + cfg_default.w_iso * iso_i
        + cfg_default.w_an * an_i
    )
    got = cf_inf._compute_candidate_scores(
        cfg_default,
        base_i,
        prior_i,
        iso_i,
        an_i,
        has_iso_i=True,
        has_an_i=True,
        cand_iso_ll_gen_i=ll_i,
        cand_iso_bilat_i=bil_i,
        cand_iso_slate_i=sl_i,
        cand_iso_valid_i=iso_valid,
        cat_keys=keys,
    )
    assert np.array_equal(got, expected)

    cfg_parity = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_analog=True,
        w_bag=1.3,
        w_iso=4.0,
        w_iso_ll_gen=4.0,
        w_iso_bilat=4.0,
        w_iso_slate=4.0,
        w_an=8.5,
        alpha_prior=1.7,
    )
    got_parity = cf_inf._compute_candidate_scores(
        cfg_parity,
        base_i,
        prior_i,
        iso_i,
        an_i,
        has_iso_i=True,
        has_an_i=True,
        cand_iso_ll_gen_i=ll_i,
        cand_iso_bilat_i=bil_i,
        cand_iso_slate_i=sl_i,
        cand_iso_valid_i=iso_valid,
        cat_keys=keys,
    )
    assert np.allclose(got_parity, expected, rtol=0.0, atol=1e-12)

    cfg_comp = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        w_bag=1.0,
        w_iso=4.0,
        w_iso_ll_gen=2.0,
        w_iso_bilat=0.5,
        w_iso_slate=None,
        alpha_prior=0.0,
    )
    assert cfg_comp.has_iso_component_weights() is True
    got_comp = cf_inf._compute_candidate_scores(
        cfg_comp,
        base_i,
        prior_i,
        iso_i,
        an_i,
        has_iso_i=True,
        has_an_i=False,
        cand_iso_ll_gen_i=ll_i,
        cand_iso_bilat_i=bil_i,
        cand_iso_slate_i=sl_i,
        cand_iso_valid_i=iso_valid,
        cat_keys=keys,
    )
    valid_terms = 2.0 * ll_i[:3] + 0.5 * bil_i[:3] + 4.0 * sl_i[:3]
    unselected_fill = float(np.min(valid_terms)) - 2.0 * 4.0
    exp_comp = base_i + np.array([valid_terms[0], valid_terms[1], valid_terms[2], unselected_fill], dtype=np.float64)
    assert np.allclose(got_comp, exp_comp, rtol=0.0, atol=1e-12)

    cfg_zero_comp = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        w_bag=1.0,
        w_iso=4.0,
        w_iso_ll_gen=0.0,
        w_iso_bilat=0.0,
        w_iso_slate=0.0,
        alpha_prior=0.0,
    )
    got_zero = cf_inf._compute_candidate_scores(
        cfg_zero_comp,
        base_i,
        prior_i,
        iso_i,
        an_i,
        has_iso_i=True,
        has_an_i=False,
        cand_iso_ll_gen_i=ll_i,
        cand_iso_bilat_i=bil_i,
        cand_iso_slate_i=sl_i,
        cand_iso_valid_i=iso_valid,
        cat_keys=keys,
    )
    assert np.allclose(got_zero, base_i, rtol=0.0, atol=1e-12)

    cfg_damp = PipelineConfig(
        stage1_kind="bag",
        use_isophys=False,
        w_bag=1.0,
        alpha_prior=2.0,
        prior_margin_scale=2.0,
    )
    tied_base = np.array([5.0, 5.0, 1.0], dtype=np.float64)
    prior_t = np.array([0.0, 3.0, 10.0], dtype=np.float64)
    z3 = np.zeros(3, dtype=np.float64)
    sc_tied = cf_inf._compute_candidate_scores(
        cfg_damp,
        tied_base,
        prior_t,
        z3,
        z3,
        has_iso_i=False,
        has_an_i=False,
        cat_keys=["A", "B", "C"],
    )
    assert np.allclose(sc_tied, tied_base + 2.0 * prior_t)

    confident_base = np.array([11.0, 5.0, 1.0], dtype=np.float64)
    prior_c = np.array([0.0, 4.0, 0.0], dtype=np.float64)
    sc_static = cf_inf._compute_candidate_scores(
        PipelineConfig(stage1_kind="bag", w_bag=1.0, alpha_prior=2.0, prior_margin_scale=0.0),
        confident_base,
        prior_c,
        z3,
        z3,
        has_iso_i=False,
        has_an_i=False,
        cat_keys=["A", "B", "C"],
    )
    assert int(np.argmax(sc_static)) == 1

    sc_conf = cf_inf._compute_candidate_scores(
        cfg_damp,
        confident_base,
        prior_c,
        z3,
        z3,
        has_iso_i=False,
        has_an_i=False,
        cat_keys=["A", "B", "C"],
    )
    expected_eff_alpha = 2.0 / (1.0 + 6.0 / 2.0)
    assert np.allclose(sc_conf, confident_base + expected_eff_alpha * prior_c)
    assert int(np.argmax(sc_conf)) == 0

    dup_base = np.array([11.0, 11.0, 5.0], dtype=np.float64)
    dup_prior = np.array([0.0, 0.0, 4.0], dtype=np.float64)
    sc_dup = cf_inf._compute_candidate_scores(
        cfg_damp,
        dup_base,
        dup_prior,
        z3,
        z3,
        has_iso_i=False,
        has_an_i=False,
        cat_keys=["A", "A", "B"],
    )
    assert np.allclose(sc_dup, dup_base + expected_eff_alpha * dup_prior)
    assert int(np.argmax(sc_dup)) == 0

    nan_base = np.array([11.0, 5.0, float("nan")], dtype=np.float64)
    nan_prior = np.array([0.0, 4.0, 1.0], dtype=np.float64)
    sc_nan_k = cf_inf._compute_candidate_scores(
        cfg_damp,
        nan_base,
        nan_prior,
        z3,
        z3,
        has_iso_i=False,
        has_an_i=False,
        cat_keys=["A", "B", "C"],
    )
    assert np.allclose(sc_nan_k[:2], nan_base[:2] + expected_eff_alpha * nan_prior[:2])
    sc_nan_nok = cf_inf._compute_candidate_scores(
        cfg_damp,
        nan_base,
        nan_prior,
        z3,
        z3,
        has_iso_i=False,
        has_an_i=False,
        cat_keys=None,
    )
    assert np.allclose(sc_nan_nok[:2], nan_base[:2] + expected_eff_alpha * nan_prior[:2])


def test_pipeline_cfg_and_stage_release_overrides(tmp_path: Path) -> None:
    base_cfg = PipelineConfig()
    legacy = {
        k: v
        for k, v in base_cfg.to_dict().items()
        if k not in ("w_iso_ll_gen", "w_iso_bilat", "w_iso_slate", "prior_margin_scale")
    }
    restored = PipelineConfig.from_dict(legacy)
    assert restored == base_cfg

    for bad_kw in (
        {"w_iso_ll_gen": float("nan")},
        {"w_iso_bilat": float("inf")},
        {"w_iso_slate": True},
        {"prior_margin_scale": -0.1},
        {"prior_margin_scale": float("nan")},
        {"prior_margin_scale": True},
    ):
        with pytest.raises(ValueError):
            PipelineConfig(**bad_kw)

    adducts = ["[M+H]+", "[M-H]-"]
    _, bag_payload = _make_tiny_bag_model(21, adducts)
    _, iso_payload = _make_tiny_isophys_model(23)
    src_dir = tmp_path / "src_arts"
    src_dir.mkdir()
    bag_p = src_dir / "bag.pt"
    iso_p = src_dir / "iso.pt"
    cfg_p = src_dir / "cfg.json"
    torch.save(bag_payload, bag_p)
    torch.save(iso_payload, iso_p)
    PipelineConfig(stage1_kind="bag", use_isophys=True, w_iso=4.0, hidden_electron_shift="false").save(cfg_p)

    out_default = tmp_path / "bundle_default"
    proc_def = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/kaggle/stage_release.py"),
            "--out",
            str(out_default),
            "--name",
            "t-def",
            "--pipeline-config",
            str(cfg_p),
            "--bag-ckpts",
            str(bag_p),
            "--iso-ckpts",
            str(iso_p),
            "--live-tree",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_def.returncode == 0, f"{proc_def.stdout}\n{proc_def.stderr}"
    cfg_def = PipelineConfig.load(out_default / "artifacts" / PIPELINE_CONFIG_NAME)
    assert cfg_def.w_iso_ll_gen is None
    assert cfg_def.w_iso_bilat is None
    assert cfg_def.w_iso_slate is None
    assert cfg_def.prior_margin_scale == 0.0

    out_ov = tmp_path / "bundle_ov"
    proc_ov = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/kaggle/stage_release.py"),
            "--out",
            str(out_ov),
            "--name",
            "t-ov",
            "--pipeline-config",
            str(cfg_p),
            "--bag-ckpts",
            str(bag_p),
            "--iso-ckpts",
            str(iso_p),
            "--w-iso-ll-gen",
            "2.5",
            "--w-iso-bilat",
            "1.25",
            "--w-iso-slate",
            "0.75",
            "--prior-margin-scale",
            "3.5",
            "--live-tree",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ov.returncode == 0, f"{proc_ov.stdout}\n{proc_ov.stderr}"
    cfg_ov = PipelineConfig.load(out_ov / "artifacts" / PIPELINE_CONFIG_NAME)
    assert cfg_ov.w_iso_ll_gen == pytest.approx(2.5)
    assert cfg_ov.w_iso_bilat == pytest.approx(1.25)
    assert cfg_ov.w_iso_slate == pytest.approx(0.75)
    assert cfg_ov.prior_margin_scale == pytest.approx(3.5)


def test_c3_oof_dump_additive_columns_and_fit_c3_gate_v2_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eval_mod = _load_script("eval_unified_bundle_an_iso_test", "scripts/crossfit/eval_unified_bundle.py")
    fit_mod = _load_script("fit_c3_gate_v2_an_iso_test", "scripts/crossfit/fit_c3_gate_v2.py")

    smis_cat = ["CCCCO", "CC(C)CO", "CCC(C)O", "CCOCC"]
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static"
    store_d, cat_d = _build_full_bag_static(static_root, smis_cat)
    bag_m, _ = _make_tiny_bag_model(31, adducts)
    iso_m, _ = _make_tiny_isophys_model(37)

    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    smis_ord = cf_inf._decode_row_smiles(
        np.arange(len(smis_cat), dtype=np.int64),
        np.zeros(len(smis_cat), dtype=np.bool_),
        store_smi,
        ext_smi,
    )
    bag_mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")

    def _fake_score_queries(engine, cat_arg, scans, mass, **kw):
        n_q = len(mass)
        rows = np.arange(len(smis_ord), dtype=np.int64)
        s1 = np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float64)
        cr = np.zeros(len(smis_ord), dtype=np.float64)
        pr = np.array([0.2, 0.1, 0.0, -0.1], dtype=np.float64)
        return [rows] * n_q, [s1] * n_q, [cr] * n_q, [pr] * n_q

    monkeypatch.setattr(bag_serve, "score_queries", _fake_score_queries)

    ref_smi = "CCCCCO"
    ref_key = _mk(ref_smi)

    class _FakeAnalogIdx:
        def __init__(self) -> None:
            self.ref_smiles = {ref_key: ref_smi}
            self.n_ext_reps = 0

        def search_batch(self, q_df, rem_rows, **kw):
            return [
                {
                    "molecule_id": "Q0",
                    "ref_key": ref_key,
                    "ref_ik14": ref_key,
                    "sim_joint": 0.88,
                    "sim_unshifted": 0.80,
                    "sim_shifted": 0.70,
                    "n_unshifted": 3,
                    "n_shifted": 2,
                    "delta_mass": 14.01565,
                    "is_plausible_edit": True,
                    "n_spec_hits": 1,
                }
            ]

    key0 = _mk(smis_ord[0])
    key1 = _mk(smis_ord[1])
    monkeypatch.setattr(
        analog_score,
        "neighbor_propagation_scores",
        lambda t_m2, t_multi, f_cons, c_keys, r_keys, *a, **kw: {
            "joint_chem": np.array([0.45 if k == key0 else 0.15 for k in c_keys], dtype=np.float32),
            "top1_tanimoto": np.array([0.91 if k == key0 else (0.55 if k == key1 else 0.20) for k in c_keys], dtype=np.float32),
        },
    )

    def _fake_iso(model, raw_bags, iso_smis, device, **kw):
        out = []
        for sl in iso_smis:
            ll = np.array([1.7 if s == smis_ord[0] else 0.3 for s in sl], dtype=np.float32)
            bil = np.array([0.45 if s == smis_ord[0] else -0.15 for s in sl], dtype=np.float32)
            sl_r = np.array([0.25 if s == smis_ord[0] else 0.05 for s in sl], dtype=np.float32)
            exp = np.array([0.78 if s == smis_ord[0] else 0.31 for s in sl], dtype=np.float32)
            out.append(
                {
                    "score": ll + bil + sl_r,
                    "ll_gen": ll,
                    "r_bilat": bil,
                    "r_slate": sl_r,
                    "explained": exp,
                    "valid": np.ones(len(sl), dtype=np.bool_),
                }
            )
        return out

    monkeypatch.setattr(iso_score, "score_raw_bags_candidates", _fake_iso)

    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis_ord[0])))
    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m0 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [31.02, 43.02, 57.07],
                "ms2_normalized_intensities": [0.4, 0.8, 1.0],
                "collision_energy_ev": 20.0,
            }
        ]
    )
    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=bag_mols,
        isophys_model=iso_m,
        iso_models=(iso_m,),
        analog_index=_FakeAnalogIdx(),
        c3_candidates={
            "Q0": [{"smiles": "CCOC(C)C", "s1": 3.0, "cross": 0.1, "iso": 1.2, "ll_gen": 0.9, "an": 0.1, "iso_valid": True}]
        },
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_analog=True,
        w_bag=1.0,
        w_iso=1.0,
        w_an=2.0,
        c3_mode="static",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )

    res = predict_dataframe(df_q, assets, cfg, strict=True, return_c3_oof=True)
    assert res.c3_oof_rows is not None and len(res.c3_oof_rows) == 1

    bags_meta = pl.DataFrame(
        {
            "bag": pl.Series([0], dtype=pl.UInt32),
            "molecule_id": ["Q0"],
            "key": [key0],
            "cluster": pl.Series([10], dtype=pl.UInt32),
            "class": pl.Series([2], dtype=pl.Int8),
            "cell": ["present|np|orbitrap"],
            "domain": ["orbitrap"],
        }
    )
    oof_df, _ = eval_mod.c3_oof_rows_to_frame(
        res.c3_oof_rows,
        bags_meta,
        bench="panel",
        arm="class",
        assets=None,
        use_fine=False,
    )
    for col in ("cat_iso_ll_gen", "cat_iso_bilat", "cat_iso_slate", "cat_iso_explained", "cat_an_tan"):
        assert col in oof_df.columns
    row0 = oof_df.row(0, named=True)
    n_k = len(row0["cat_keys"])
    assert n_k == 4
    assert row0["cat_keys"][0] == key0
    assert len(row0["cat_iso_ll_gen"]) == n_k
    assert len(row0["cat_iso_bilat"]) == n_k
    assert len(row0["cat_iso_slate"]) == n_k
    assert len(row0["cat_iso_explained"]) == n_k
    assert len(row0["cat_an_tan"]) == n_k
    assert row0["cat_iso_ll_gen"][0] == pytest.approx(1.7, abs=1e-5)
    assert row0["cat_iso_bilat"][0] == pytest.approx(0.45, abs=1e-5)
    assert row0["cat_iso_slate"][0] == pytest.approx(0.25, abs=1e-5)
    assert row0["cat_iso_explained"][0] == pytest.approx(0.78, abs=1e-5)
    assert row0["cat_an_tan"][0] == pytest.approx(0.91, abs=1e-5)

    oof_p = tmp_path / "c3_oof_additive.parquet"
    oof_df.write_parquet(oof_p)
    loaded = fit_mod.load_oof_queries([oof_p])
    assert len(loaded) == 1
    assert loaded[0].molecule_id == "Q0"
    assert loaded[0].cat_keys[0] == key0
    assert loaded[0].cat_top1_ll_gen == pytest.approx(1.7, abs=1e-5)

    cfg_comp_e2e = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_analog=True,
        w_bag=1.0,
        w_iso=1.0,
        w_iso_ll_gen=0.0,
        w_iso_bilat=-10.0,
        w_iso_slate=0.0,
        w_an=0.0,
        alpha_prior=10.0,
        prior_margin_scale=1.0,
        hidden_electron_shift="false",
    )
    res_comp = predict_dataframe(df_q, assets, cfg_comp_e2e, strict=True, return_intermediates=True)
    assert res_comp.intermediates is not None
    inter = res_comp.intermediates["Q0"]
    sc_by_k = dict(zip(inter["cand_keys"], inter["cand_scores"], strict=True))
    assert res_comp.ranked_keys["Q0"][0] == key1
    assert sc_by_k[key1] > sc_by_k[key0]
    bag_mols.close()


def test_analog_top1_tanimoto_withhold_own() -> None:
    t_m2 = np.array([[1.0, 0.72, 0.30], [0.61, 1.0, 0.25]], dtype=np.float32)
    t_multi = np.array([[1.0, 0.78, 0.35], [0.64, 1.0, 0.28]], dtype=np.float32)
    f_cons = np.ones((2, 3), dtype=np.float32)
    c_keys = ["K_SELF", "K_OTHER"]
    r_keys = ["K_SELF", "K_OTHER", "K_THIRD"]
    sim_j = np.array([0.95, 0.80, 0.60], dtype=np.float32)
    sim_u = np.array([0.90, 0.75, 0.55], dtype=np.float32)
    sim_s = np.array([0.85, 0.70, 0.50], dtype=np.float32)
    n_u = np.array([5, 4, 3], dtype=np.int32)
    n_s = np.array([4, 3, 2], dtype=np.int32)
    plaus = np.array([True, True, False], dtype=np.bool_)
    hits = np.array([2, 1, 1], dtype=np.int32)

    res_keep = analog_score.neighbor_propagation_scores(
        t_m2, t_multi, f_cons, c_keys, r_keys, sim_j, sim_u, sim_s, n_u, n_s, plaus, hits, withhold_own=False
    )
    assert res_keep["top1_tanimoto"][0] == pytest.approx(1.0)
    assert res_keep["top1_tanimoto"][1] == pytest.approx(0.64)

    res_withhold = analog_score.neighbor_propagation_scores(
        t_m2, t_multi, f_cons, c_keys, r_keys, sim_j, sim_u, sim_s, n_u, n_s, plaus, hits, withhold_own=True
    )
    assert res_withhold["top1_tanimoto"][0] == pytest.approx(0.78)
    assert res_withhold["top1_tanimoto"][1] == pytest.approx(0.64)

    res_only_self = analog_score.neighbor_propagation_scores(
        np.array([[1.0]], dtype=np.float32),
        np.array([[1.0]], dtype=np.float32),
        np.array([[1.0]], dtype=np.float32),
        ["K_SELF"],
        ["K_SELF"],
        np.array([0.95], dtype=np.float32),
        np.array([0.90], dtype=np.float32),
        np.array([0.85], dtype=np.float32),
        np.array([5], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([True], dtype=np.bool_),
        np.array([1], dtype=np.int32),
        withhold_own=True,
    )
    assert res_only_self["top1_tanimoto"][0] == pytest.approx(0.0)


def test_zero_comments_and_docstrings_in_edited_files() -> None:
    targets = [
        REPO_ROOT / "src/casmi/pipeline/crossfit/pipeline_cfg.py",
        REPO_ROOT / "src/casmi/pipeline/crossfit/inference.py",
        REPO_ROOT / "src/casmi/pipeline/crossfit/analog_score.py",
        REPO_ROOT / "scripts/kaggle/stage_release.py",
        REPO_ROOT / "scripts/crossfit/eval_unified_bundle.py",
        REPO_ROOT / "tests/pipeline/test_serve_analog_before_iso.py",
    ]
    for path in targets:
        src = path.read_text(encoding="utf-8")
        with path.open("rb") as fh:
            comments = [tok for tok in tokenize.tokenize(fh.readline) if tok.type == tokenize.COMMENT]
        assert comments == [], f"comments found in {path}: {comments[:5]}"
        tree = ast.parse(src, filename=str(path))
        doc_nodes = []
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and ast.get_docstring(node, clean=False) is not None
            ):
                doc_nodes.append(getattr(node, "name", "<module>"))
        assert doc_nodes == [], f"docstrings found in {path}: {doc_nodes}"
