from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import ELECTRON, PROTON, metric_key, parse_adduct
from casmi.models.inverse.bag import serve as bag_serve
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.isophys import analog as iso_analog
from casmi.models.isophys import score as iso_score
from casmi.pipeline.crossfit import c1_gate, c3_gate, catalogue
from casmi.pipeline.crossfit import inference as cf_inf
from casmi.pipeline.crossfit.inference import (
    InferenceAssets,
    ReferenceMask,
    _pack_bag_scans,
    _pack_crossfit_scans,
    predict_dataframe,
)
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig
from casmi.pipeline.crossfit.serve import _load_smiles_lookup
from scripts.kaggle.stage_release import MANIFEST_NAME, stage_release
from tests.pipeline.test_unified_ensemble import (
    _build_full_bag_static,
    _make_tiny_bag_model,
    _make_tiny_isophys_model,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_minimal_isophys_analog_index(path: Path) -> iso_analog.AnalogIndex:
    idx = iso_analog.AnalogIndex(
        schema=iso_analog.ANALOG_INDEX_SCHEMA,
        mol_id=np.array([10, 20], dtype=np.int64),
        pol=np.array([1, -1], dtype=np.int8),
        adduct_id=np.array([0, 1], dtype=np.int32),
        pmz=np.array([101.05, 99.05], dtype=np.float64),
        mass=np.array([100.05, 100.05], dtype=np.float64),
        ik14_hash=np.array([123, 456], dtype=np.uint64),
        cluster=np.array([1, 2], dtype=np.int64),
        skel=np.array([7, 8], dtype=np.uint64),
        fp_u64=np.zeros((2, 32), dtype=np.uint64),
        fp_bits=np.array([1, 1], dtype=np.int16),
        ref_mz=np.zeros((2, iso_analog.REF_MAX_PEAKS), dtype=np.float32),
        ref_w=np.zeros((2, iso_analog.REF_MAX_PEAKS), dtype=np.float16),
        wl2_hashes=np.array([11, 22], dtype=np.uint64),
        wl2_off=np.array([0, 1, 2], dtype=np.int64),
        pos_indices=np.array([0], dtype=np.int32),
        neg_indices=np.array([1], dtype=np.int32),
    )
    idx.save(path)
    return idx


def _make_tiny_bag_with_cfg(seed: int, adduct_names: list[str], **overrides) -> tuple[BagModel, dict]:
    torch.manual_seed(seed)
    cfg = BagConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        d_embed=16,
        dropout=0.0,
        use_ret=False,
        n_fourier=8,
        n_adducts=len(adduct_names),
        mol_hidden=32,
        graph_d=32,
        graph_layers=1,
        graph_heads=2,
        cross_layers=1,
        cross_heads=2,
        cross_tokens=16,
        fragment_cuts=0,
        bits=True,
        formula=True,
        **overrides,
    )
    model = BagModel(cfg).eval()
    payload = {
        "config": {"model": asdict(cfg)},
        "model": model.state_dict(),
        "adduct_names": list(adduct_names),
    }
    return model, payload


def test_decode_row_keys_never_falls_back_to_raw_ik14_on_unique_tautomer(tmp_path: Path) -> None:
    enol = "CC(O)=CC(=O)C"
    normal = "CCCO"
    ext_s = "c1ccccc1"
    raw_enol_ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    canon_enol_mk = str(metric_key(enol))
    assert raw_enol_ik14 != canon_enol_mk

    store_d, cat_d = _build_full_bag_static(tmp_path / "taut", [enol, normal])
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    smis_ord = cf_inf._decode_row_smiles(
        np.array([0, 1], dtype=np.int64),
        np.array([False, False], dtype=np.bool_),
        store_smi,
        ext_smi,
    )
    enol_idx = smis_ord.index(enol)
    other_idx = 1 - enol_idx

    raw_iks = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14].encode("ascii") for s in smis_ord]
    np.save(store_d / "ik14.npy", np.asarray(raw_iks, dtype="|S14"))
    np.save(store_d / "key_rows.npy", np.array([other_idx], dtype=np.int64))
    np.save(store_d / "key.npy", np.asarray([str(metric_key(smis_ord[other_idx])).encode("ascii")], dtype="|S14"))

    s_ik, s_kr, s_k, _ = cf_inf._load_store_key_lookup(store_d, cat)
    assert s_ik is not None and s_kr is not None and s_k is not None
    assert s_ik[enol_idx].decode("ascii") == raw_enol_ik14

    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        store_ik14=s_ik,
        store_key_rows=s_kr,
        store_key=s_k,
        ext_keys=[str(metric_key(ext_s))],
    )
    decoded = cf_inf._decode_row_keys(
        np.array([enol_idx, other_idx, 0], dtype=np.int64),
        np.array([False, False, True], dtype=np.bool_),
        [enol, smis_ord[other_idx], ext_s],
        assets,
    )
    assert decoded[0] == canon_enol_mk
    assert decoded[0] != raw_enol_ik14
    assert decoded[1] == str(metric_key(smis_ord[other_idx]))
    assert decoded[2] == str(metric_key(ext_s))


def test_w_cross_post_and_iso_pre_frac_config_and_selection() -> None:
    default_cfg = PipelineConfig()
    assert default_cfg.w_cross == 1.0
    assert default_cfg.w_cross_post is None
    assert default_cfg.effective_w_cross_post() == 1.0
    assert default_cfg.iso_pre_frac == 0.75

    legacy = {
        k: v
        for k, v in default_cfg.to_dict().items()
        if k not in ("w_cross_post", "iso_pre_frac")
    }
    restored = PipelineConfig.from_dict(legacy)
    assert restored.w_cross_post is None
    assert restored.effective_w_cross_post() == 1.0
    assert restored.iso_pre_frac == 0.75

    custom = PipelineConfig(w_cross=0.30, w_cross_post=0.05, iso_pre_frac=0.75)
    assert custom.effective_w_cross_post() == pytest.approx(0.05)
    assert PipelineConfig.from_dict(custom.to_dict()) == custom

    for bad_kw in (
        {"w_cross_post": float("nan")},
        {"w_cross_post": float("inf")},
        {"w_cross_post": True},
        {"iso_pre_frac": -0.01},
        {"iso_pre_frac": 1.01},
        {"iso_pre_frac": True},
    ):
        with pytest.raises(ValueError):
            PipelineConfig(**bad_kw)

    base_sc = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 20.0, 19.0, 18.0, 17.0], dtype=np.float64)
    prior_sc = np.array([100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    sel_75 = cf_inf._select_iso_topk(
        base_sc, prior_sc, w_bag=1.0, alpha_prior=1.0, iso_topk=8, both_top=True, pre_frac=0.75
    )
    assert set(sel_75.tolist()) == {0, 1, 2, 3, 4, 5, 6, 7}
    sel_50 = cf_inf._select_iso_topk(
        base_sc, prior_sc, w_bag=1.0, alpha_prior=1.0, iso_topk=8, both_top=True, pre_frac=0.50
    )
    assert set(sel_50.tolist()) == {0, 1, 2, 3, 6, 7, 8, 9}


def test_w_cross_decoupling_consistency_across_c1_slate_fusion_online_c3_and_splice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smis_cat = ["CCCCO", "CC(C)CO", "CCC(C)O", "CCOCC"]
    smi_c1 = "CC(C)(C)O"
    smi_c3 = "CCOC(C)C"
    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis_cat[0])))
    adducts = ["[M+H]+", "[M-H]-"]

    static_root = tmp_path / "static"
    store_d, cat_d = _build_full_bag_static(static_root, smis_cat)
    bag_m, bag_payload = _make_tiny_bag_model(7, adducts)
    iso_m, iso_payload = _make_tiny_isophys_model(11)

    bundle = tmp_path / "bundle"
    art = bundle / "artifacts"
    art.mkdir(parents=True)
    torch.save(bag_payload, art / "bag_model.pt")
    torch.save(iso_payload, art / "isophys.pt")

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
        s1 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cr = np.array([10.0, -1.0, -2.0, -3.0], dtype=np.float64)
        pr = np.zeros(len(smis_ord), dtype=np.float64)
        return [rows] * n_q, [s1] * n_q, [cr] * n_q, [pr] * n_q

    monkeypatch.setattr(bag_serve, "score_queries", _fake_score_queries)

    bag_smi_mod = __import__("casmi.models.inverse.bag.smiles_score", fromlist=["score_smiles_candidates"])

    def _fake_score_smiles(model, spectra, scans, mass, smis_list, device, **kw):
        assert kw.get("score_cross") is True
        return [np.array([0.0], dtype=np.float64) for _ in smis_list], [
            np.array([10.0], dtype=np.float64) for _ in smis_list
        ]

    monkeypatch.setattr(bag_smi_mod, "score_smiles_candidates", _fake_score_smiles)

    seen_iso_inputs: list[list[str]] = []

    def _fake_iso_score(model, raw_bags, iso_smis, device, **kw):
        seen_iso_inputs.extend(iso_smis)
        out = []
        for sl in iso_smis:
            sc_arr = np.zeros(len(sl), dtype=np.float32)
            for j, s in enumerate(sl):
                if s == smis_ord[1]:
                    sc_arr[j] = 2.0
                elif s == smi_c1:
                    sc_arr[j] = 0.0
                else:
                    sc_arr[j] = 0.0
            out.append({"score": sc_arr, "valid": np.ones(len(sl), dtype=np.bool_), "ll_gen": sc_arr})
        return out

    monkeypatch.setattr(iso_score, "score_raw_bags_candidates", _fake_iso_score)

    seen_select_base: list[np.ndarray] = []
    orig_select = cf_inf._select_iso_topk

    def _spy_select(base_sc, prior_sc, **kw):
        seen_select_base.append(np.asarray(base_sc, dtype=np.float64).copy())
        return orig_select(base_sc, prior_sc, **kw)

    monkeypatch.setattr(cf_inf, "_select_iso_topk", _spy_select)

    mk_c1 = str(metric_key(smi_c1))
    monkeypatch.setattr(
        cf_inf,
        "_search_c1_masked",
        lambda *a, **kw: {
            "Q0": [
                {
                    "key": mk_c1,
                    "ik14": mk_c1,
                    "smiles": smi_c1,
                    "s1": 0.60,
                    "s_noprec": 0.60,
                    "modcos_nl": 0.60,
                    "rank_score": 0.60,
                    "s2": 0.0,
                    "margin": 0.60,
                    "s_noprec_margin": 0.60,
                    "gap_to_best": 0.0,
                    "n_ge50": 1,
                    "n_ge70": 0,
                    "n_ge80": 0,
                }
            ]
        },
    )

    d_v3 = len(c1_gate.FEATURE_NAMES_V3)
    gate_v3 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.5,) * d_v3,
        spread=(0.25,) * d_v3,
        weight=(0.0,) * d_v3,
        bias=-10.0,
        min_s1=0.95,
        absent_floor=0.15,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
    )

    seen_c3_online: dict[str, object] = {}

    class _SpyOnlineC3:
        def generate_and_score(self, mids, q_scans, q_mass, **kw):
            seen_c3_online["cat_top_smis"] = dict(kw["cat_top_smis_by_mid"])
            seen_c3_online["cat_top1_iso"] = dict(kw["cat_top1_iso_by_mid"])
            return {}, {"n_queries": len(mids)}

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
        c1_gate_model=gate_v3,
        c1_lib=SimpleNamespace(n_extra=0),
        c3_online_engine=_SpyOnlineC3(),
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_c1_gate=True,
        c1_inject_in_slate=True,
        c1_slate_min_sim=0.45,
        c3_mode="online",
        c3_interleave="bayesian",
        w_bag=1.0,
        w_cross=1.0,
        w_cross_post=0.05,
        w_iso=1.0,
        iso_topk=4,
        iso_pre_frac=0.75,
        hidden_electron_shift="false",
    )
    res = predict_dataframe(df_q, assets, cfg, strict=True, return_intermediates=True)
    assert len(seen_select_base) == 1
    assert seen_select_base[0][0] == pytest.approx(10.0)
    assert seen_select_base[0][1] == pytest.approx(-1.0)
    assert seen_select_base[0][-1] == pytest.approx(10.0)

    inter = res.intermediates["Q0"]
    score_by_key = dict(zip(inter["cand_keys"], inter["cand_scores"], strict=True))
    assert score_by_key[str(metric_key(smis_ord[0]))] == pytest.approx(0.5)
    assert score_by_key[str(metric_key(smis_ord[1]))] == pytest.approx(1.95)
    assert score_by_key[mk_c1] == pytest.approx(0.5)
    assert res.ranked_smiles["Q0"][0] == smis_ord[1]

    assert seen_c3_online["cat_top_smis"]["Q0"][0] == smis_ord[1]
    assert seen_c3_online["cat_top1_iso"]["Q0"] == pytest.approx(2.0)

    seen_splice_kw: list[dict] = []
    orig_splice = c3_gate.splice_c3_post_fusion

    def _spy_splice(*args, **kw):
        seen_splice_kw.append(dict(kw))
        return orig_splice(*args, **kw)

    monkeypatch.setattr(c3_gate, "splice_c3_post_fusion", _spy_splice)

    assets_splice = InferenceAssets(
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
        c3_candidates={
            "Q0": [{"smiles": smi_c3, "s1": 0.0, "cross": 10.0, "iso": 0.0, "an": 0.0, "iso_valid": True}]
        },
    )
    cfg_splice_iso = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_c3=True,
        c3_interleave="splice",
        w_bag=1.0,
        w_cross=1.0,
        w_cross_post=0.05,
        w_iso=1.0,
        iso_topk=4,
        hidden_electron_shift="false",
    )
    predict_dataframe(df_q, assets_splice, cfg_splice_iso, strict=True)
    assert len(seen_splice_kw) == 1
    assert seen_splice_kw[0]["w_cross"] == pytest.approx(0.05)

    seen_splice_kw.clear()
    cfg_splice_no_iso = PipelineConfig(
        stage1_kind="bag",
        use_isophys=False,
        use_c3=True,
        c3_interleave="splice",
        w_bag=1.0,
        w_cross=1.0,
        w_cross_post=0.05,
        w_iso=1.0,
        hidden_electron_shift="false",
    )
    res_no_iso = predict_dataframe(df_q, assets_splice, cfg_splice_no_iso, strict=True, return_intermediates=True)
    assert len(seen_splice_kw) == 1
    assert seen_splice_kw[0]["w_cross"] == pytest.approx(1.0)
    assert res_no_iso.ranked_smiles["Q0"][0] == smis_ord[0]
    bag_mols.close()


def test_isophys_analog_idx_stage_load_and_leak_safe_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smis = ["CCCCO", "CC(C)CO"]
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static"
    _build_full_bag_static(static_root, smis)
    _, bag_payload = _make_tiny_bag_model(3, adducts)
    _, iso_payload = _make_tiny_isophys_model(5)

    src_dir = tmp_path / "src_arts"
    src_dir.mkdir()
    bag_p = src_dir / "bag.pt"
    iso_p = src_dir / "iso.pt"
    iso_an_p = src_dir / "my_analog.npz"
    cfg_p = src_dir / "cfg.json"
    torch.save(bag_payload, bag_p)
    torch.save(iso_payload, iso_p)
    _make_minimal_isophys_analog_index(iso_an_p)
    PipelineConfig(stage1_kind="bag", use_isophys=True, hidden_electron_shift="false").save(cfg_p)

    out_bundle = tmp_path / "staged_bundle"
    cmd = [
        sys.executable,
        str(ROOT / "scripts/kaggle/stage_release.py"),
        "--out",
        str(out_bundle),
        "--name",
        "test-iso-an-cli",
        "--pipeline-config",
        str(cfg_p),
        "--bag-ckpts",
        str(bag_p),
        "--iso-ckpts",
        str(iso_p),
        "--isophys-analog-idx",
        str(iso_an_p),
        "--w-cross",
        "0.30",
        "--w-cross-post",
        "0.05",
        "--iso-topk",
        "96",
        "--iso-pre-frac",
        "0.75",
        "--ppm",
        "15.0",
        "--topk",
        "128",
        "--c1-absent-floor",
        "0.15",
        "--c1-neural-temp",
        "0.25",
        "--w-bag",
        "1.0",
        "--w-iso",
        "4.0",
        "--w-an",
        "12.0",
        "--alpha-prior",
        "0.0",
        "--live-tree",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stage_release failed:\n{proc.stdout}\n{proc.stderr}"

    manifest = json.loads((out_bundle / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert "artifacts/isophys_analog_idx.npz" in manifest["files"]
    staged_cfg = PipelineConfig.load(out_bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    assert staged_cfg.w_cross == pytest.approx(0.30)
    assert staged_cfg.w_cross_post == pytest.approx(0.05)
    assert staged_cfg.iso_topk == 96
    assert staged_cfg.iso_pre_frac == pytest.approx(0.75)
    assert staged_cfg.ppm == pytest.approx(15.0)
    assert staged_cfg.topk == 128
    assert staged_cfg.c1_absent_floor == pytest.approx(0.15)
    assert staged_cfg.c1_neural_temp == pytest.approx(0.25)
    assert staged_cfg.w_bag == pytest.approx(1.0)
    assert staged_cfg.w_iso == pytest.approx(4.0)
    assert staged_cfg.w_an == pytest.approx(12.0)

    cfg_no_iso_p = src_dir / "cfg_no_iso.json"
    PipelineConfig(stage1_kind="bag", use_isophys=False).save(cfg_no_iso_p)
    with pytest.raises(ValueError, match="isophys_analog_idx cannot be staged"):
        stage_release(
            out_dir=tmp_path / "bad_bundle",
            name="bad-iso-an",
            artifacts={},
            pipeline_config=cfg_no_iso_p,
            bag_ckpts=[bag_p],
            isophys_analog_idx=iso_an_p,
            repo=ROOT,
            live_tree=True,
        )

    assets = InferenceAssets.load(out_bundle, static_root, staged_cfg, device_name="cpu", strict=True)
    assert isinstance(assets.isophys_analog_index, iso_analog.AnalogIndex)
    assert len(assets.isophys_analog_index.mol_id) == 2

    seen_iso_kw: dict[str, object] = {}

    def _spy_iso(model, raw_bags, iso_smis, device, analog_index=None, **kw):
        seen_iso_kw["analog_index"] = analog_index
        seen_iso_kw.update(kw)
        return [{"score": np.zeros(len(sl), dtype=np.float32), "valid": np.ones(len(sl), dtype=np.bool_)} for sl in iso_smis]

    monkeypatch.setattr(iso_score, "score_raw_bags_candidates", _spy_iso)

    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis[0])))
    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m0 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [31.02, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": 20.0,
            }
        ]
    )
    res_unmasked = predict_dataframe(df_q, assets, staged_cfg, strict=True)
    assert res_unmasked.report["has_isophys_analog"] is True
    assert seen_iso_kw["analog_index"] is assets.isophys_analog_index

    seen_iso_kw.clear()
    predict_dataframe(df_q, assets, staged_cfg, mask=ReferenceMask(removed_keys={str(metric_key(smis[0]))}), strict=True)
    assert seen_iso_kw.get("analog_index") is None

    (out_bundle / "artifacts/isophys_analog_idx.npz").unlink()
    assets_old = InferenceAssets.load(out_bundle, static_root, staged_cfg, device_name="cpu", strict=True)
    assert assets_old.isophys_analog_index is None
    assets.bag_mols.close()
    assets_old.bag_mols.close()


def test_bag_ensemble_cross_pack_groups_splits_on_raw_iso_m2_and_peak_iso(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adducts = ["[M+H]+", "[M-H]-"]
    m_plain, _ = _make_tiny_bag_with_cfg(1, adducts, raw_iso_m2=False, peak_iso=False)
    m_m2, _ = _make_tiny_bag_with_cfg(2, adducts, raw_iso_m2=True, peak_iso=False)
    m_piso, _ = _make_tiny_bag_with_cfg(3, adducts, raw_iso_m2=False, peak_iso=True)

    assert bag_serve._cross_pack_key(m_plain) != bag_serve._cross_pack_key(m_m2)
    assert bag_serve._cross_pack_key(m_plain) != bag_serve._cross_pack_key(m_piso)
    assert bag_serve._cross_pack_key(m_m2) != bag_serve._cross_pack_key(m_piso)

    smis = ["CCCCO", "CC(C)CO"]
    static_root = tmp_path / "static_ens"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis[0])))
    df = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m0 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [31.02, 43.02, m0 + PROTON, m0 + PROTON + 1.00335],
                "ms2_normalized_intensities": [0.4, 0.8, 1.0, 0.05],
                "collision_energy_ev": 20.0,
            }
        ]
    )
    spectra, neutral = _pack_bag_scans(df, adducts, max_peaks=32, above_precursor_da=2.5)
    scans = np.full((1, 7), -1, dtype=np.int32)
    scans[0, 0] = 0
    mass = np.array([neutral[0]], dtype=np.float64)

    packed_flags: list[bool] = []
    orig_pack = bag_serve.ServeEngine._pack_cross_items

    def _spy_pack(self, sc, ms, cands):
        packed_flags.append(bool(self.raw_iso_m2))
        return orig_pack(self, sc, ms, cands)

    monkeypatch.setattr(bag_serve.ServeEngine, "_pack_cross_items", _spy_pack)

    bag_serve.score_queries_ensemble(
        [m_plain, m_m2], mols, spectra, cat, scans, mass, torch.device("cpu"), ppm=15.0, topk=8
    )
    assert packed_flags == [False, True]

    packed_flags.clear()
    m_plain2, _ = _make_tiny_bag_with_cfg(4, adducts, raw_iso_m2=False, peak_iso=False)
    bag_serve.score_queries_ensemble(
        [m_plain, m_plain2], mols, spectra, cat, scans, mass, torch.device("cpu"), ppm=15.0, topk=8
    )
    assert packed_flags == [False]
    mols.close()


def test_prior_json_precedence_and_c1_injected_catalogue_prior_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smis_store = ["CCCCO", "CC(C)CO"]
    smi_ext = "CCC(C)O"
    smi_ooc = "CCCCCCC(=O)O"
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_pr"
    store_d, cat_d = _build_full_bag_static(static_root, smis_store, prior_bias=0.0)
    cat_tmp = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    s_smi_tmp, e_smi_tmp = _load_smiles_lookup(store_d, cat_tmp)
    smis_ord_init = cf_inf._decode_row_smiles(
        np.arange(len(smis_store), dtype=np.int64),
        np.zeros(len(smis_store), dtype=np.bool_),
        s_smi_tmp,
        e_smi_tmp,
    )
    np.save(
        store_d / "ik14.npy",
        np.asarray(
            [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14].encode("ascii") for s in smis_ord_init],
            dtype="|S14",
        ),
    )

    n_feat = len(catalogue.PRIOR)
    prior_store = np.zeros((len(smis_store) + 1, n_feat), dtype=np.float16)
    prior_store[0, 0] = 0.0
    prior_store[1, 0] = 5.0
    prior_store[2, 0] = 7.0
    np.save(cat_d / "prior.npy", prior_store)

    m_ext = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_ext)))
    mk_ext = str(metric_key(smi_ext))
    np.save(cat_d / "ext_fp.npy", np.zeros((1, 32), dtype=np.uint64))
    np.save(cat_d / "ext_formula.npy", np.zeros((1, 16), dtype=np.int16))
    np.save(cat_d / "ext_mass.npy", np.array([m_ext], dtype=np.float64))
    np.save(cat_d / "ext_ok.npy", np.array([True], dtype=bool))
    pl.DataFrame(
        {
            "metric_key": [mk_ext],
            "ik14": [mk_ext],
            "smiles": [smi_ext],
            "formula": ["C4H10O"],
            "charge": [0],
            "primary_source": ["coconut_2026"],
        }
    ).write_parquet(cat_d / "ext.parquet")
    (cat_d / "manifest.json").write_text(
        json.dumps(
            {
                "store_build": "synth-ens-1",
                "store_rows": len(smis_store),
                "extension_rows": 1,
                "prior": list(catalogue.PRIOR),
            }
        ),
        encoding="utf-8",
    )

    embedded_prior = {
        "mean": [0.0] * n_feat,
        "spread": [1.0] * n_feat,
        "weight": [99.0] + [0.0] * (n_feat - 1),
        "prior_names": list(catalogue.PRIOR),
    }
    explicit_prior = {
        "mean": [0.0] * n_feat,
        "spread": [1.0] * n_feat,
        "weight": [2.0] + [0.0] * (n_feat - 1),
        "prior_names": list(catalogue.PRIOR),
    }

    _, bag_payload = _make_tiny_bag_model(9, adducts)
    bag_payload["prior"] = embedded_prior

    bundle = tmp_path / "bundle_pr"
    art = bundle / "artifacts"
    art.mkdir(parents=True)
    torch.save(bag_payload, art / "bag_model.pt")
    (art / "prior_f0.json").write_text(json.dumps(explicit_prior), encoding="utf-8")

    cfg_pr = PipelineConfig(stage1_kind="bag", alpha_prior=1.0, hidden_electron_shift="false")
    assets_exp = InferenceAssets.load(bundle, static_root, cfg_pr, device_name="cpu", strict=True)
    assert assets_exp.bag_prior is not None
    assert assets_exp.bag_prior["weight"][0] == pytest.approx(2.0)

    (art / "prior_f0.json").unlink()
    assets_emb = InferenceAssets.load(bundle, static_root, cfg_pr, device_name="cpu", strict=True)
    assert assets_emb.bag_prior is not None
    assert assets_emb.bag_prior["weight"][0] == pytest.approx(99.0)
    assets_emb.bag_mols.close()

    smis_ord = cf_inf._decode_row_smiles(
        np.arange(len(smis_store), dtype=np.int64),
        np.zeros(len(smis_store), dtype=np.bool_),
        assets_exp.store_smi,
        assets_exp.ext_smi,
    )
    smi_in_store_not_top = smis_ord[1]
    mk_in_store = str(metric_key(smi_in_store_not_top))
    mk_ooc = str(metric_key(smi_ooc))

    def _fake_score_queries(engine, cat_arg, scans, mass, **kw):
        return (
            [np.array([0], dtype=np.int64)],
            [np.array([1.0], dtype=np.float64)],
            [np.array([0.0], dtype=np.float64)],
            [np.array([0.0], dtype=np.float64)],
        )

    monkeypatch.setattr(bag_serve, "score_queries", _fake_score_queries)
    bag_smi_mod = __import__("casmi.models.inverse.bag.smiles_score", fromlist=["score_smiles_candidates"])
    monkeypatch.setattr(
        bag_smi_mod,
        "score_smiles_candidates",
        lambda model, sp, sc, ms, sl, dev, **kw: (
            [np.zeros(len(s), dtype=np.float64) for s in sl],
            [np.zeros(len(s), dtype=np.float64) for s in sl],
        ),
    )

    monkeypatch.setattr(
        cf_inf,
        "_search_c1_masked",
        lambda *a, **kw: {
            "Q0": [
                {
                    "key": mk_in_store,
                    "ik14": mk_in_store,
                    "smiles": smi_in_store_not_top,
                    "s1": 0.65,
                    "s_noprec": 0.65,
                    "modcos_nl": 0.65,
                    "rank_score": 0.65,
                    "s2": 0.60,
                    "margin": 0.05,
                    "s_noprec_margin": 0.05,
                    "gap_to_best": 0.0,
                    "n_ge50": 3,
                    "n_ge70": 0,
                    "n_ge80": 0,
                },
                {
                    "key": mk_ext,
                    "ik14": mk_ext,
                    "smiles": smi_ext,
                    "s1": 0.62,
                    "s_noprec": 0.62,
                    "modcos_nl": 0.62,
                    "rank_score": 0.62,
                    "s2": 0.65,
                    "margin": -0.03,
                    "s_noprec_margin": -0.03,
                    "gap_to_best": 0.03,
                    "n_ge50": 3,
                    "n_ge70": 0,
                    "n_ge80": 0,
                },
                {
                    "key": mk_ooc,
                    "ik14": mk_ooc,
                    "smiles": smi_ooc,
                    "s1": 0.60,
                    "s_noprec": 0.60,
                    "modcos_nl": 0.60,
                    "rank_score": 0.60,
                    "s2": 0.65,
                    "margin": -0.05,
                    "s_noprec_margin": -0.05,
                    "gap_to_best": 0.05,
                    "n_ge50": 3,
                    "n_ge70": 0,
                    "n_ge80": 0,
                },
            ]
        },
    )

    d_v3 = len(c1_gate.FEATURE_NAMES_V3)
    assets_exp.c1_gate_model = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.5,) * d_v3,
        spread=(0.25,) * d_v3,
        weight=(0.0,) * d_v3,
        bias=-10.0,
        min_s1=0.95,
        absent_floor=0.15,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
    )
    assets_exp.c1_lib = SimpleNamespace(n_extra=0)

    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis_ord[0])))
    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m0 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [31.02, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": 20.0,
            }
        ]
    )
    cfg_inj = PipelineConfig(
        stage1_kind="bag",
        alpha_prior=1.0,
        use_c1_gate=True,
        c1_inject_in_slate=True,
        c1_slate_min_sim=0.45,
        hidden_electron_shift="false",
    )
    res = predict_dataframe(df_q, assets_exp, cfg_inj, strict=True, return_intermediates=True)
    score_by_key = dict(
        zip(res.intermediates["Q0"]["cand_keys"], res.intermediates["Q0"]["cand_scores"], strict=True)
    )
    assert score_by_key[mk_in_store] == pytest.approx(10.0)
    assert score_by_key[mk_ext] == pytest.approx(14.0)
    assert score_by_key[mk_ooc] == pytest.approx(0.0)
    assets_exp.bag_mols.close()


def test_polarity_adduct_consistency_on_malformed_scans() -> None:
    m_neut = 200.0
    pmz_mh = parse_adduct("[M+H]+").ion_mz(m_neut)
    pmz_mna = parse_adduct("[M+Na]+").ion_mz(m_neut)
    pmz_m_h = parse_adduct("[M-H]-").ion_mz(m_neut)
    df_bad = pl.DataFrame(
        [
            {
                "molecule_id": "B0",
                "precursor_mz": pmz_mh,
                "adduct": "[M+H]+",
                "ionization_mode": "negative",
                "ms2_mzs": [50.0, 100.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": 20.0,
            },
            {
                "molecule_id": "B1",
                "precursor_mz": pmz_mna,
                "adduct": "[M+Na]+",
                "ionization_mode": "negative",
                "ms2_mzs": [50.0, 100.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": 20.0,
            },
            {
                "molecule_id": "B2",
                "precursor_mz": pmz_m_h,
                "adduct": "[M-H]-",
                "ionization_mode": "positive",
                "ms2_mzs": [50.0, 100.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": 20.0,
            },
        ]
    )
    adducts = ["[M+H]+", "[M-H]-"]
    spec_bag, neut_bag = _pack_bag_scans(df_bad, adducts, max_peaks=32, above_precursor_da=2.5, shift_pos=False)
    assert spec_bag.positive.tolist() == [True, True, False]
    assert spec_bag.adduct.tolist() == [0, 0, 1]
    assert neut_bag[0] == pytest.approx(m_neut, abs=1e-6)
    assert neut_bag[1] == pytest.approx(m_neut, abs=1e-6)
    assert neut_bag[2] == pytest.approx(m_neut, abs=1e-6)

    spec_shift, neut_shift = _pack_bag_scans(df_bad, adducts, max_peaks=32, above_precursor_da=2.5, shift_pos=True)
    assert spec_shift.precursor[0] == pytest.approx(pmz_mh - ELECTRON, abs=1e-9)
    assert spec_shift.precursor[1] == pytest.approx(pmz_mna - ELECTRON, abs=1e-9)
    assert spec_shift.precursor[2] == pytest.approx(pmz_m_h, abs=1e-9)
    assert neut_shift[0] == pytest.approx(m_neut - ELECTRON, abs=1e-6)
    assert neut_shift[2] == pytest.approx(m_neut, abs=1e-6)

    packed_cf, neut_cf = _pack_crossfit_scans(
        df_bad, {"[M+H]+": 6, "[M-H]-": 19}, max_peaks=32, above_precursor_da=2.5, shift_pos=True
    )
    assert packed_cf["adduct"].tolist() == [6, 6, 19]
    assert packed_cf["precursor"][0] == pytest.approx(pmz_mh - ELECTRON, abs=1e-9)
    assert packed_cf["precursor"][1] == pytest.approx(pmz_mna - ELECTRON, abs=1e-9)
    assert packed_cf["precursor"][2] == pytest.approx(pmz_m_h, abs=1e-9)
    assert neut_cf[2] == pytest.approx(m_neut, abs=1e-6)


def test_resolve_scan_adduct_pol_unparseable_suffix_never_contradicts() -> None:
    pol1, _, _, pa1, is_pos1 = cf_inf._resolve_scan_adduct_pol("positive", "[M+?]-")
    assert pa1 is None
    assert pol1 == -1 and is_pos1 is False

    pol2, _, _, pa2, is_pos2 = cf_inf._resolve_scan_adduct_pol("negative", "[M+?]+")
    assert pa2 is None
    assert pol2 == 1 and is_pos2 is True

    pol3, _, _, pa3, is_pos3 = cf_inf._resolve_scan_adduct_pol("negative", "UNKNOWN")
    assert pa3 is None
    assert pol3 == -1 and is_pos3 is False

    pol4, _, _, pa4, is_pos4 = cf_inf._resolve_scan_adduct_pol("positive", "UNKNOWN")
    assert pa4 is None
    assert pol4 == 1 and is_pos4 is True

    df_unp = pl.DataFrame(
        [
            {
                "molecule_id": "U0",
                "precursor_mz": 200.0,
                "adduct": "[M+?]-",
                "ionization_mode": "positive",
                "ms2_mzs": [50.0, 100.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": 20.0,
            },
            {
                "molecule_id": "U1",
                "precursor_mz": 200.0,
                "adduct": "[M+?]+",
                "ionization_mode": "negative",
                "ms2_mzs": [50.0, 100.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": 20.0,
            },
        ]
    )
    spec_bag, _ = _pack_bag_scans(df_unp, ["[M+H]+", "[M-H]-"], max_peaks=32, above_precursor_da=2.5, shift_pos=True)
    assert spec_bag.positive.tolist() == [False, True]
    assert spec_bag.adduct.tolist() == [1, 0]
    assert spec_bag.precursor[0] == pytest.approx(200.0, abs=1e-9)
    assert spec_bag.precursor[1] == pytest.approx(200.0 - ELECTRON, abs=1e-9)


def test_decode_row_keys_batch_matches_single_and_parallel_path(tmp_path: Path) -> None:
    enol = "CC(O)=CC(=O)C"
    many_smis = [enol] + [f"{'C' * n}O" for n in range(1, 36)] + [f"{'C' * n}N" for n in range(1, 36)]
    ext_s = "c1ccccc1"
    store_d, cat_d = _build_full_bag_static(tmp_path / "batch_keys", many_smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    n_s = len(many_smis)
    smis_ord = cf_inf._decode_row_smiles(
        np.arange(n_s, dtype=np.int64), np.zeros(n_s, dtype=np.bool_), store_smi, ext_smi
    )
    hit_row = 0 if smis_ord[0] != enol else 1
    hit_key = str(metric_key(smis_ord[hit_row]))
    np.save(store_d / "key_rows.npy", np.array([hit_row], dtype=np.int64))
    np.save(store_d / "key.npy", np.asarray([hit_key.encode("ascii")], dtype="|S14"))
    s_ik, s_kr, s_k, _ = cf_inf._load_store_key_lookup(store_d, cat)

    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        store_ik14=s_ik,
        store_key_rows=s_kr,
        store_key=s_k,
        ext_keys=[str(metric_key(ext_s))],
    )

    mid = n_s // 2
    rows_q0 = np.concatenate([np.arange(mid, dtype=np.int64), np.array([0], dtype=np.int64)])
    ext_q0 = np.concatenate([np.zeros(mid, dtype=np.bool_), np.array([True], dtype=np.bool_)])
    smis_q0 = smis_ord[:mid] + [ext_s]
    rows_q1 = np.arange(mid, n_s, dtype=np.int64)
    ext_q1 = np.zeros(n_s - mid, dtype=np.bool_)
    smis_q1 = smis_ord[mid:]

    cf_inf._METRIC_KEY_CACHE.clear()
    batch_res = cf_inf._decode_row_keys_batch(
        [rows_q0, rows_q1], [ext_q0, ext_q1], [smis_q0, smis_q1], assets, workers=2
    )
    cf_inf._METRIC_KEY_CACHE.clear()
    single_q0 = cf_inf._decode_row_keys(rows_q0, ext_q0, smis_q0, assets)
    single_q1 = cf_inf._decode_row_keys(rows_q1, ext_q1, smis_q1, assets)
    assert batch_res == [single_q0, single_q1]
    enol_pos = smis_ord.index(enol)
    enol_flat = batch_res[0][enol_pos] if enol_pos < mid else batch_res[1][enol_pos - mid]
    assert enol_flat == str(metric_key(enol))


def test_lookup_catalogue_row_bounds_and_multicharge_mass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enol = "CC(O)=CC(=O)C"
    keto = "CC(=O)CC(=O)C"
    dication = "[NH3+]CC[NH3+]"
    store_d, cat_d = _build_full_bag_static(tmp_path / "lkp_small", [enol, dication])
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    smis_ord = cf_inf._decode_row_smiles(
        np.array([0, 1], dtype=np.int64), np.array([False, False], dtype=np.bool_), store_smi, ext_smi
    )
    enol_idx = smis_ord.index(enol)
    dicat_idx = smis_ord.index(dication)
    raw_iks = np.asarray(
        [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14].encode("ascii") for s in smis_ord], dtype="|S14"
    )
    cfg = PipelineConfig(stage1_kind="bag", alpha_prior=1.0)

    assets_no_ik = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        store_ik14=None,
    )
    mk_calls = 0

    def _fail_mk(s: str) -> str:
        nonlocal mk_calls
        mk_calls += 1
        return str(metric_key(s))

    monkeypatch.setattr(cf_inf, "_cached_metric_key", _fail_mk)
    assert cf_inf._lookup_catalogue_row_for_smiles(keto, str(metric_key(keto)), float("nan"), assets_no_ik, cfg, {}) == -1
    assert mk_calls == 0

    assets_with_ik = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        store_ik14=raw_iks,
    )
    assert cf_inf._lookup_catalogue_row_for_smiles(keto, str(metric_key(keto)), float("nan"), assets_with_ik, cfg, {}) == enol_idx
    assert mk_calls > 0

    cat_big = SimpleNamespace(
        n=40,
        x=0,
        group_mass=np.array([cat.group_mass[enol_idx]], dtype=np.float64),
        group_off=np.array([0, 40], dtype=np.int64),
        group_formula=cat.group_formula[enol_idx : enol_idx + 1],
        ident=np.arange(40, dtype=np.int64),
    )
    assets_big = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat_big,
        store_smi=store_smi,
        ext_smi=[],
        store_ik14=np.asarray([b"ZZZZZZZZZZZZZZ"] * 40, dtype="|S14"),
    )
    mk_calls = 0
    assert cf_inf._lookup_catalogue_row_for_smiles(keto, str(metric_key(keto)), float("nan"), assets_big, cfg, {}) == -1
    assert mk_calls == 0

    m_neutral_dicat = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(dication))) + 2.0 * ELECTRON
    cat_dicat = SimpleNamespace(
        n=2,
        x=0,
        group_mass=np.array([cat.group_mass[0], m_neutral_dicat], dtype=np.float64)
        if dicat_idx == 1
        else np.array([m_neutral_dicat, cat.group_mass[1]], dtype=np.float64),
        group_off=cat.group_off,
        group_formula=cat.group_formula,
        ident=cat.ident,
    )
    assets_dicat = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat_dicat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        store_ik14=raw_iks,
    )
    assert (
        cf_inf._lookup_catalogue_row_for_smiles(
            dication, str(metric_key(dication)), float("nan"), assets_dicat, cfg, {}
        )
        == dicat_idx
    )


def test_stage_release_validation_mmap_overrides_and_extra_priors(tmp_path: Path) -> None:
    smis = ["CCCCO", "CC(C)CO"]
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_sr"
    _build_full_bag_static(static_root, smis)
    _, bag_payload = _make_tiny_bag_model(13, adducts)
    _, iso_payload = _make_tiny_isophys_model(17)

    src = tmp_path / "src_sr"
    src.mkdir()
    bag_p = src / "bag.pt"
    iso_p = src / "iso.pt"
    torch.save(bag_payload, bag_p)
    torch.save(iso_payload, iso_p)

    iso_an_npz = src / "an.npz"
    idx_obj = _make_minimal_isophys_analog_index(iso_an_npz)
    iso_an_mmap = idx_obj.ensure_mmap(iso_an_npz)

    bad_mmap = src / "bad.mmap"
    bad_mmap.mkdir()
    (bad_mmap / "schema.txt").write_text(iso_analog.ANALOG_INDEX_SCHEMA + "\n", encoding="utf-8")

    cfg_iso_p = src / "cfg_iso.json"
    PipelineConfig(stage1_kind="bag", use_isophys=True, hidden_electron_shift="false").save(cfg_iso_p)

    with pytest.raises(FileNotFoundError, match="missing required file"):
        stage_release(
            out_dir=tmp_path / "out_bad_mmap",
            name="bad-mmap",
            artifacts={},
            pipeline_config=cfg_iso_p,
            bag_ckpts=[bag_p],
            iso_ckpts=[iso_p],
            isophys_analog_idx=bad_mmap,
            repo=ROOT,
            live_tree=True,
        )

    with pytest.raises(ValueError, match="duplicate isophys_analog_idx"):
        stage_release(
            out_dir=tmp_path / "out_dup_an",
            name="dup-an",
            artifacts={"isophys_analog_idx.mmap": iso_an_mmap},
            pipeline_config=cfg_iso_p,
            bag_ckpts=[bag_p],
            iso_ckpts=[iso_p],
            isophys_analog_idx=iso_an_npz,
            repo=ROOT,
            live_tree=True,
        )

    out_mmap = tmp_path / "out_mmap"
    stage_release(
        out_dir=out_mmap,
        name="good-mmap",
        artifacts={},
        pipeline_config=cfg_iso_p,
        bag_ckpts=[bag_p],
        iso_ckpts=[iso_p],
        isophys_analog_idx=iso_an_mmap,
        repo=ROOT,
        live_tree=True,
    )
    staged_cfg_mmap = PipelineConfig.load(out_mmap / "artifacts" / PIPELINE_CONFIG_NAME)
    assets_mmap = InferenceAssets.load(out_mmap, static_root, staged_cfg_mmap, device_name="cpu", strict=True)
    assert isinstance(assets_mmap.isophys_analog_index, iso_analog.AnalogIndex)
    assets_mmap.bag_mols.close()

    with pytest.raises(ValueError, match="iso_ckpts cannot be staged"):
        stage_release(
            out_dir=tmp_path / "out_ov_bad",
            name="ov-bad",
            artifacts={},
            pipeline_config=cfg_iso_p,
            bag_ckpts=[bag_p],
            iso_ckpts=[iso_p],
            pipeline_overrides={"use_isophys": False},
            repo=ROOT,
            live_tree=True,
        )

    cfg_no_iso_p = src / "cfg_no_iso.json"
    PipelineConfig(stage1_kind="bag", use_isophys=False, hidden_electron_shift="false").save(cfg_no_iso_p)
    out_ov_ok = tmp_path / "out_ov_ok"
    stage_release(
        out_dir=out_ov_ok,
        name="ov-ok",
        artifacts={},
        pipeline_config=cfg_no_iso_p,
        bag_ckpts=[bag_p],
        iso_ckpts=[iso_p],
        isophys_analog_idx=iso_an_npz,
        pipeline_overrides={"use_isophys": True},
        repo=ROOT,
        live_tree=True,
    )
    assert PipelineConfig.load(out_ov_ok / "artifacts" / PIPELINE_CONFIG_NAME).use_isophys is True

    n_feat = len(catalogue.PRIOR)
    pr_payload = json.dumps(
        {
            "mean": [0.0] * n_feat,
            "spread": [1.0] * n_feat,
            "weight": [1.0] * n_feat,
            "prior_names": list(catalogue.PRIOR),
        }
    )
    pr_a = src / "prior_a.json"
    pr_b = src / "prior_b.json"
    pr_a.write_text(pr_payload, encoding="utf-8")
    pr_b.write_text(pr_payload, encoding="utf-8")
    cfg_pr_p = src / "cfg_pr.json"
    PipelineConfig(stage1_kind="bag", alpha_prior=0.5, hidden_electron_shift="false").save(cfg_pr_p)

    with pytest.raises(ValueError, match=r"prior_f0\.json"):
        stage_release(
            out_dir=tmp_path / "out_two_priors",
            name="two-priors",
            artifacts={"prior_a.json": pr_a, "prior_b.json": pr_b},
            pipeline_config=cfg_pr_p,
            bag_ckpts=[bag_p],
            repo=ROOT,
            live_tree=True,
        )

    out_one_prior = tmp_path / "out_one_prior"
    stage_release(
        out_dir=out_one_prior,
        name="one-prior",
        artifacts={"prior_cal.json": pr_a},
        pipeline_config=cfg_pr_p,
        bag_ckpts=[bag_p],
        repo=ROOT,
        live_tree=True,
    )
    assets_one_pr = InferenceAssets.load(
        out_one_prior,
        static_root,
        PipelineConfig.load(out_one_prior / "artifacts" / PIPELINE_CONFIG_NAME),
        device_name="cpu",
        strict=True,
    )
    assert assets_one_pr.bag_prior is not None
    assets_one_pr.bag_mols.close()


def test_iso_max_scans_config_decoupling_and_stage_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default_cfg = PipelineConfig()
    assert default_cfg.max_scans == 7
    assert default_cfg.iso_max_scans is None
    assert default_cfg.effective_iso_max_scans() == 7

    legacy = {k: v for k, v in default_cfg.to_dict().items() if k != "iso_max_scans"}
    restored = PipelineConfig.from_dict(legacy)
    assert restored.iso_max_scans is None
    assert restored.effective_iso_max_scans() == 7

    custom_cfg = PipelineConfig(stage1_kind="bag", max_scans=7, iso_max_scans=16)
    assert custom_cfg.effective_iso_max_scans() == 16
    assert PipelineConfig.from_dict(custom_cfg.to_dict()) == custom_cfg

    for bad_val in (0, -3, True, 1.5, "16"):
        with pytest.raises(ValueError):
            PipelineConfig(iso_max_scans=bad_val)

    smis = ["CCCCO", "CC(C)CO"]
    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis[0])))
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    bag_m, bag_payload = _make_tiny_bag_model(13, adducts)
    iso_m, iso_payload = _make_tiny_isophys_model(17)

    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    bag_mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")

    rows = []
    for k in range(12):
        is_pos = k < 6
        rows.append(
            {
                "molecule_id": "Q12",
                "precursor_mz": m0 + PROTON if is_pos else m0 - PROTON,
                "adduct": "[M+H]+" if is_pos else "[M-H]-",
                "ionization_mode": "positive" if is_pos else "negative",
                "ms2_mzs": [31.02 + 0.1 * k, 43.02, 57.07],
                "ms2_normalized_intensities": [0.4, 0.8, 1.0],
                "collision_energy_ev": 10.0 + 10.0 * (k % 6),
            }
        )
    df_q = pl.DataFrame(rows)

    seen_bag_scans: list[np.ndarray] = []

    def _fake_score_queries(engine, cat_arg, scans, mass, **kw):
        seen_bag_scans.append(np.asarray(scans, dtype=np.int32).copy())
        n_q = len(mass)
        cand_rows = np.arange(len(smis), dtype=np.int64)
        s1 = np.array([1.0, 0.5], dtype=np.float64)
        cr = np.zeros(len(smis), dtype=np.float64)
        pr = np.zeros(len(smis), dtype=np.float64)
        return [cand_rows] * n_q, [s1] * n_q, [cr] * n_q, [pr] * n_q

    monkeypatch.setattr(bag_serve, "score_queries", _fake_score_queries)

    seen_iso_scan_counts: list[int] = []

    def _fake_iso_score(model, raw_bags, iso_smis, device, **kw):
        seen_iso_scan_counts.extend(len(rb) for rb in raw_bags)
        return [
            {"score": np.zeros(len(sl), dtype=np.float32), "valid": np.ones(len(sl), dtype=np.bool_)}
            for sl in iso_smis
        ]

    monkeypatch.setattr(iso_score, "score_raw_bags_candidates", _fake_iso_score)

    seen_c3_scan_counts: list[int] = []

    class _SpyOnlineC3:
        def generate_and_score(self, mids, q_scans, q_mass, **kw):
            seen_c3_scan_counts.extend(len(q_scans[m]) for m in mids)
            return {}, {"n_queries": len(mids)}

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
        c3_online_engine=_SpyOnlineC3(),
    )

    cfg_default = PipelineConfig(
        stage1_kind="bag",
        max_scans=7,
        iso_max_scans=None,
        use_isophys=True,
        c3_mode="online",
        hidden_electron_shift="false",
    )
    predict_dataframe(df_q, assets, cfg_default, strict=True)
    assert seen_bag_scans[-1].shape == (1, 7)
    assert int((seen_bag_scans[-1][0] >= 0).sum()) == 7
    assert seen_iso_scan_counts == [7]
    assert seen_c3_scan_counts == [7]

    seen_bag_scans.clear()
    seen_iso_scan_counts.clear()
    seen_c3_scan_counts.clear()
    cfg_decoupled = PipelineConfig(
        stage1_kind="bag",
        max_scans=7,
        iso_max_scans=16,
        use_isophys=True,
        c3_mode="online",
        hidden_electron_shift="false",
    )
    predict_dataframe(df_q, assets, cfg_decoupled, strict=True)
    assert seen_bag_scans[-1].shape == (1, 7)
    assert int((seen_bag_scans[-1][0] >= 0).sum()) == 7
    assert seen_iso_scan_counts == [12]
    assert seen_c3_scan_counts == [12]

    seen_bag_scans.clear()
    seen_c3_scan_counts.clear()
    cfg_c3_only = PipelineConfig(
        stage1_kind="bag",
        max_scans=7,
        iso_max_scans=16,
        use_isophys=False,
        c3_mode="online",
        hidden_electron_shift="false",
    )
    predict_dataframe(df_q, assets, cfg_c3_only, strict=True)
    assert seen_bag_scans[-1].shape == (1, 7)
    assert int((seen_bag_scans[-1][0] >= 0).sum()) == 7
    assert seen_c3_scan_counts == [12]

    bag_mols.close()

    src_dir = tmp_path / "stage_src"
    src_dir.mkdir()
    bag_p = src_dir / "bag.pt"
    iso_p = src_dir / "iso.pt"
    cfg_p = src_dir / "cfg.json"
    torch.save(bag_payload, bag_p)
    torch.save(iso_payload, iso_p)
    PipelineConfig(stage1_kind="bag", use_isophys=True, hidden_electron_shift="false").save(cfg_p)

    out_bundle = tmp_path / "staged_iso_scans"
    cmd = [
        sys.executable,
        str(ROOT / "scripts/kaggle/stage_release.py"),
        "--out",
        str(out_bundle),
        "--name",
        "test-iso-max-scans",
        "--pipeline-config",
        str(cfg_p),
        "--bag-ckpts",
        str(bag_p),
        "--iso-ckpts",
        str(iso_p),
        "--iso-max-scans",
        "16",
        "--live-tree",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stage_release failed:\n{proc.stdout}\n{proc.stderr}"
    staged_cfg = PipelineConfig.load(out_bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    assert staged_cfg.max_scans == 7
    assert staged_cfg.iso_max_scans == 16
    assert staged_cfg.effective_iso_max_scans() == 16
