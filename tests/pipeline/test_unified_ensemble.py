from __future__ import annotations

import contextlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import PROTON, formula_vector, metric_key, parse_formula
from casmi.models.inverse.bag import serve as bag_serve
from casmi.models.inverse.bag import smiles_score as bag_smi_score
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.isophys import score as iso_score
from casmi.models.isophys.config import IsoPhysConfig
from casmi.models.isophys.model import IsoPhysModel
from casmi.models.writer import decode as writer_decode
from casmi.models.writer.model import AnalogWriter, WriterConfig
from casmi.models.writer.vocab import Vocab
from casmi.pipeline.crossfit import c3_online, c3_site_score, catalogue, scorer
from casmi.pipeline.crossfit import inference as cf_inf
from casmi.pipeline.crossfit.inference import InferenceAssets, _pack_bag_scans, predict_dataframe
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig
from scripts.kaggle.stage_release import stage_release

ROOT = Path(__file__).resolve().parents[2]


def _pack_m2(smi: str) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    return np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)


def _build_full_bag_static(
    root: Path,
    smis: list[str],
    masses: list[float] | None = None,
    *,
    build_name: str = "synth-ens-1",
    prior_bias: float = 0.0,
) -> tuple[Path, Path]:
    store = root / "casmi-isomers-index"
    cat_dir = root / "crossfit/catalogue"
    shard_root = root / "inverse_shards"
    shard0 = shard_root / "shard-000"
    store.mkdir(parents=True, exist_ok=True)
    cat_dir.mkdir(parents=True, exist_ok=True)
    shard0.mkdir(parents=True, exist_ok=True)

    n = len(smis)
    if masses is None:
        raw_masses = [float(Descriptors.ExactMolWt(Chem.MolFromSmiles(s))) for s in smis]
    else:
        raw_masses = [float(m) for m in masses]

    order = sorted(range(n), key=lambda i: (raw_masses[i], i))
    smis_o = [smis[i] for i in order]
    masses_o = np.asarray([raw_masses[i] for i in order], dtype=np.float64)
    forms_o = np.vstack(
        [
            formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)))).astype(np.int16)
            for s in smis_o
        ]
    )
    fp_arr = np.vstack([_pack_m2(s) for s in smis_o]).astype(np.uint64)
    raw_b = [s.encode("ascii") for s in smis_o]
    s_off = np.r_[0, np.cumsum([len(x) for x in raw_b])].astype(np.int64)
    s_heap = np.frombuffer(b"".join(raw_b), dtype=np.uint8)

    np.save(store / "fp.npy", fp_arr)
    np.save(store / "ident.npy", np.arange(n, dtype=np.uint64))
    np.save(store / "group_off.npy", np.arange(n + 1, dtype=np.int64))
    np.save(store / "group_mass.npy", masses_o)
    np.save(store / "group_formula.npy", forms_o)
    np.save(store / "smiles_heap.npy", s_heap)
    np.save(store / "smiles_off.npy", s_off)
    np.save(store / "db_row.npy", np.arange(n, dtype=np.int64))
    (store / "meta.json").write_text(json.dumps({"build": build_name, "rows": n}), encoding="utf-8")

    mem = bag_smi_score.InMemoryMolecules.from_smiles(smis_o, workers=1, need_graphs=True)
    np.save(shard0 / "fp_off.npy", mem._fp_off.astype(np.int64))
    np.save(shard0 / "fp_idx.npy", mem._fp_idx.astype(np.uint16))
    np.save(shard0 / "fp_val.npy", mem._fp_val.astype(np.uint8))
    np.save(shard0 / "graph_off.npy", mem._g_off.astype(np.int64))
    np.save(shard0 / "graph_idx.npy", mem._g_data.astype(np.uint8))
    (shard_root / "casmi-inverse-catalogue.json").write_text(json.dumps({"shards": 1}), encoding="utf-8")

    prior = np.full((n, len(catalogue.PRIOR)), prior_bias, dtype=np.float16)
    np.save(cat_dir / "prior.npy", prior)
    np.save(cat_dir / "ext_fp.npy", np.zeros((0, 32), dtype=np.uint64))
    np.save(cat_dir / "ext_formula.npy", np.zeros((0, 16), dtype=np.int16))
    np.save(cat_dir / "ext_mass.npy", np.zeros((0,), dtype=np.float64))
    np.save(cat_dir / "ext_ok.npy", np.zeros((0,), dtype=bool))
    pl.DataFrame(
        {"metric_key": [], "ik14": [], "smiles": [], "formula": [], "charge": [], "primary_source": []},
        schema={
            "metric_key": pl.String,
            "ik14": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "charge": pl.Int64,
            "primary_source": pl.String,
        },
    ).write_parquet(cat_dir / "ext.parquet")
    (cat_dir / "manifest.json").write_text(
        json.dumps({"store_build": build_name, "store_rows": n, "extension_rows": 0, "prior": list(catalogue.PRIOR)}),
        encoding="utf-8",
    )
    return store, cat_dir


def _make_tiny_bag_model(seed: int, adduct_names: list[str]) -> tuple[BagModel, dict]:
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
    )
    model = BagModel(cfg).eval()
    payload = {
        "config": {"model": asdict(cfg)},
        "model": model.state_dict(),
        "adduct_names": list(adduct_names),
    }
    return model, payload


def _make_tiny_isophys_model(seed: int) -> tuple[IsoPhysModel, dict]:
    torch.manual_seed(seed)
    cfg = IsoPhysConfig(
        d_model=64,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        dropout=0.0,
        attn_pool_heads=2,
        d_pair=64,
        frag_layers=1,
        frag_heads=4,
        noise_dim=32,
        noise_layers=1,
        noise_ffn=2,
        bilat_enabled=True,
        bilat_d=64,
        bilat_layers=1,
        bilat_heads=4,
        bilat_ffn_mult=2,
        bilat_dropout=0.0,
        bilat_p_obs=32,
        bilat_analog=False,
        eval_max_peaks=32,
    )
    model = IsoPhysModel(cfg).eval()
    payload = {
        "config": asdict(cfg),
        "model": model.state_dict(),
    }
    return model, payload


def _make_tiny_writer_checkpoint(
    path: Path,
    *,
    seed: int = 13,
    adduct_names: list[str] | None = None,
    context: int = 0,
) -> WriterConfig:
    torch.manual_seed(seed)
    vocab = Vocab.default()
    adds = adduct_names or ["[M+H]+", "[M-H]-"]
    cfg = WriterConfig(
        vocab=len(vocab),
        pad=vocab.pad,
        adducts=len(adds),
        d=32,
        enc_layers=1,
        dec_layers=1,
        heads=2,
        ffn_mult=2,
        spectra=2,
        peaks=16,
        context=context,
        context_layers=1,
        max_len=24,
        annotated=False,
    )
    model = AnalogWriter(cfg, vocab).eval()
    torch.save(
        {
            "config": asdict(cfg),
            "model": model.state_dict(),
            "ema_model": model.state_dict(),
            "vocab": vocab.tokens,
            "adduct_names": list(adds),
        },
        path,
    )
    return cfg


def _write_tiny_scorer(path: Path) -> None:
    torch.manual_seed(7)
    cfg = scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32, frequencies=8, dropout=0.0)
    model = scorer.Scorer(cfg)
    torch.save(
        {
            "config": model.describe(),
            "model": model.state_dict(),
            "adduct_vocab": {"[M+H]+": 6, "[M-H]-": 19},
            "prior_names": list(catalogue.PRIOR),
            "prior": scorer.Prior(len(catalogue.PRIOR)).state_dict(),
        },
        path,
    )


def test_adaptive_ppm_fallback_crossfit_and_bag(tmp_path: Path) -> None:
    dense_smis = [
        "CCCCCCC",
        "CCCCC(C)C",
        "CCCC(C)CC",
        "CCC(C)(C)CC",
        "CC(C)C(C)CC",
        "CCCC(C)(C)C",
        "CC(C)CC(C)C",
        "CCC(CC)CC",
        "CCCCCCO",
        "CCCCC(C)O",
    ]
    dense_far = ["CCCCCC=O", "CCCCC(=O)C"]
    sparse_near = ["CCCCCCCCO", "CCCCCCC(C)O"]
    sparse_far = ["CCCCCCCC=O", "CCCCCCC(=O)C", "CCCCCC(=O)CC"]
    empty_narrow_far = ["CCCCCCCCCCO", "CCCCCCCCC(C)O"]

    m_dense = 100.0
    m_sparse = 150.0
    m_empty = 200.0

    smis = dense_smis + dense_far + sparse_near + sparse_far + empty_narrow_far
    masses = (
        [m_dense * (1.0 + (i - 4.5) * 0.5e-6) for i in range(len(dense_smis))]
        + [m_dense * (1.0 + 30e-6), m_dense * (1.0 - 30e-6)]
        + [m_sparse * (1.0 + 1e-6), m_sparse * (1.0 - 1e-6)]
        + [m_sparse * (1.0 + 25e-6), m_sparse * (1.0 - 25e-6), m_sparse * (1.0 + 35e-6)]
        + [m_empty * (1.0 + 28e-6), m_empty * (1.0 - 28e-6)]
    )

    static = tmp_path / "static"
    _build_full_bag_static(static, smis, masses)

    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_DENSE",
                "precursor_mz": m_dense + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [43.05, 57.07, 71.08],
                "ms2_normalized_intensities": [0.4, 0.8, 1.0],
                "collision_energy_ev": 20.0,
            },
            {
                "molecule_id": "Q_SPARSE",
                "precursor_mz": m_sparse + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [43.05, 57.07, 85.10],
                "ms2_normalized_intensities": [0.3, 0.7, 1.0],
                "collision_energy_ev": 20.0,
            },
            {
                "molecule_id": "Q_EMPTY_NARROW",
                "precursor_mz": m_empty + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [57.07, 71.08, 99.11],
                "ms2_normalized_intensities": [0.5, 0.8, 1.0],
                "collision_energy_ev": 20.0,
            },
        ]
    )

    dense_far_keys = {str(metric_key(s)) for s in dense_far}
    sparse_far_keys = {str(metric_key(s)) for s in sparse_far}
    empty_far_keys = {str(metric_key(s)) for s in empty_narrow_far}

    cf_bundle = tmp_path / "cf_bundle"
    (cf_bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(cf_bundle / "artifacts/scorer.pt")
    cf_cfg = PipelineConfig(
        stage1_kind="crossfit",
        ppm=10.0,
        ppm_fallback=45.0,
        ppm_fallback_min_cands=8,
        topk=64,
        hidden_electron_shift="false",
    )
    cf_assets = InferenceAssets.load(cf_bundle, static, cf_cfg, device_name="cpu", strict=True)
    cf_res = predict_dataframe(q_df, cf_assets, cf_cfg, strict=True, return_intermediates=True)
    assert cf_res.intermediates is not None
    assert cf_res.report["ppm"] == 10.0
    assert cf_res.report["ppm_fallback"] == 45.0

    cf_dense_ks = set(cf_res.intermediates["Q_DENSE"]["cand_keys"])
    cf_sparse_ks = set(cf_res.intermediates["Q_SPARSE"]["cand_keys"])
    cf_empty_ks = set(cf_res.intermediates["Q_EMPTY_NARROW"]["cand_keys"])
    assert len(cf_dense_ks) == len(dense_smis)
    assert cf_dense_ks.isdisjoint(dense_far_keys)
    assert sparse_far_keys <= cf_sparse_ks
    assert empty_far_keys <= cf_empty_ks

    cf_no_fb_cfg = PipelineConfig(
        stage1_kind="crossfit",
        ppm=10.0,
        ppm_fallback=10.0,
        ppm_fallback_min_cands=8,
        topk=64,
        hidden_electron_shift="false",
    )
    cf_no_fb = predict_dataframe(q_df, cf_assets, cf_no_fb_cfg, strict=True, return_intermediates=True)
    assert cf_no_fb.intermediates is not None
    assert set(cf_no_fb.intermediates["Q_SPARSE"]["cand_keys"]).isdisjoint(sparse_far_keys)
    assert cf_no_fb.intermediates["Q_EMPTY_NARROW"]["cand_keys"] == []

    adduct_names = ["[M+H]+", "[M-H]-"]
    bag_bundle = tmp_path / "bag_bundle"
    (bag_bundle / "artifacts").mkdir(parents=True)
    _, p0 = _make_tiny_bag_model(101, adduct_names)
    _, p1 = _make_tiny_bag_model(202, adduct_names)
    torch.save(p0, bag_bundle / "artifacts/bag_f0.pt")
    torch.save(p1, bag_bundle / "artifacts/bag_f1.pt")

    for ckpts in (("bag_f0.pt",), ("bag_f0.pt", "bag_f1.pt")):
        bag_cfg = PipelineConfig(
            stage1_kind="bag",
            bag_ckpts=ckpts,
            ppm=10.0,
            ppm_fallback=45.0,
            ppm_fallback_min_cands=8,
            topk=64,
            hidden_electron_shift="false",
        )
        bag_assets = InferenceAssets.load(bag_bundle, static, bag_cfg, device_name="cpu", strict=True)
        bag_res = predict_dataframe(q_df, bag_assets, bag_cfg, strict=True, return_intermediates=True)
        assert bag_res.intermediates is not None
        assert bag_res.report["n_bag_models"] == len(ckpts)
        b_dense_ks = set(bag_res.intermediates["Q_DENSE"]["cand_keys"])
        b_sparse_ks = set(bag_res.intermediates["Q_SPARSE"]["cand_keys"])
        b_empty_ks = set(bag_res.intermediates["Q_EMPTY_NARROW"]["cand_keys"])
        assert len(b_dense_ks) == len(dense_smis)
        assert b_dense_ks.isdisjoint(dense_far_keys)
        assert sparse_far_keys <= b_sparse_ks
        assert empty_far_keys <= b_empty_ks


def test_bag_score_queries_ensemble_equivalence_and_staging(tmp_path: Path, monkeypatch) -> None:
    adduct_names = ["[M+H]+", "[M-H]-"]
    smis = [
        "CCCCO",
        "CCC(C)O",
        "CC(C)CO",
        "CC(C)(C)O",
        "CCOCC",
        "CCCOC",
        "CC(C)OC",
        "CCCO",
        "CC(C)O",
        "CCOC",
    ]
    static = tmp_path / "static_bag_ens"
    store_dir, cat_dir = _build_full_bag_static(static, smis)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    mols = bag_serve.ShardMolecules(cat, store_dir / "db_row.npy", static / "inverse_shards")

    m0, _ = _make_tiny_bag_model(11, adduct_names)
    m1, _ = _make_tiny_bag_model(29, adduct_names)

    m_c4 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    m_c3 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    df = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m_c4 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 41.04, 57.07, 73.06],
                "ms2_normalized_intensities": [0.3, 0.5, 0.9, 1.0],
                "collision_energy_ev": 20.0,
            },
            {
                "molecule_id": "Q1",
                "precursor_mz": m_c3 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 31.02, 43.02, 59.05],
                "ms2_normalized_intensities": [0.2, 0.6, 0.8, 1.0],
                "collision_energy_ev": 20.0,
            },
        ]
    )
    spectra, _ = _pack_bag_scans(df, adduct_names, max_peaks=96, above_precursor_da=2.5)
    scans = np.array([[0, -1, -1, -1, -1, -1, -1], [1, -1, -1, -1, -1, -1, -1]], dtype=np.int32)
    mass = np.array([m_c4, m_c3], dtype=np.float64)
    dev = torch.device("cpu")

    eng0 = bag_serve.ServeEngine(m0, mols, spectra, dev)
    eng1 = bag_serve.ServeEngine(m1, mols, spectra, dev)
    try:
        r0, s1_0, x_0, pr_0 = bag_serve.score_queries(eng0, cat, scans, mass, ppm=15.0, topk=32)
        r1, s1_1, x_1, pr_1 = bag_serve.score_queries(eng1, cat, scans, mass, ppm=15.0, topk=32)
    finally:
        eng0.pool.shutdown(wait=True)
        eng1.pool.shutdown(wait=True)

    stage_events: list[tuple[str, int]] = []
    active_models: set[int] = set()
    max_concurrent = 0
    orig_stage = bag_serve._staged_bag_model

    @contextlib.contextmanager
    def _spy_stage(model, d, flag):
        nonlocal max_concurrent
        mid_obj = id(model)
        active_models.add(mid_obj)
        max_concurrent = max(max_concurrent, len(active_models))
        stage_events.append(("enter", mid_obj))
        try:
            with orig_stage(model, d, flag):
                yield
        finally:
            active_models.discard(mid_obj)
            stage_events.append(("exit", mid_obj))

    monkeypatch.setattr(bag_serve, "_staged_bag_model", _spy_stage)
    re, s1_e, x_e, pr_e = bag_serve.score_queries_ensemble(
        [m0, m1], mols, spectra, cat, scans, mass, dev, ppm=15.0, topk=32, stage_gpu=True
    )
    assert max_concurrent == 1
    assert len(stage_events) >= 8

    for q_i in range(2):
        map0_s1 = dict(zip(r0[q_i].tolist(), s1_0[q_i].tolist(), strict=True))
        map1_s1 = dict(zip(r1[q_i].tolist(), s1_1[q_i].tolist(), strict=True))
        map0_x = dict(zip(r0[q_i].tolist(), x_0[q_i].tolist(), strict=True))
        map1_x = dict(zip(r1[q_i].tolist(), x_1[q_i].tolist(), strict=True))
        assert set(re[q_i].tolist()) == set(r0[q_i].tolist()) == set(r1[q_i].tolist())
        exp_s1 = np.array([0.5 * (map0_s1[r] + map1_s1[r]) for r in re[q_i].tolist()], dtype=np.float64)
        exp_x = np.array([0.5 * (map0_x[r] + map1_x[r]) for r in re[q_i].tolist()], dtype=np.float64)
        np.testing.assert_allclose(s1_e[q_i], exp_s1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(x_e[q_i], exp_x, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(pr_e[q_i], np.zeros_like(pr_e[q_i]))

    re_k2, s1_k2, _, _ = bag_serve.score_queries_ensemble(
        [m0, m1], mols, spectra, cat, scans, mass, dev, ppm=15.0, topk=2, stage_gpu=False
    )
    full_avg_0 = {r: 0.5 * (dict(zip(r0[0].tolist(), s1_0[0].tolist(), strict=True))[r] + dict(zip(r1[0].tolist(), s1_1[0].tolist(), strict=True))[r]) for r in r0[0].tolist()}
    expected_top2 = sorted(full_avg_0.keys(), key=lambda r: -full_avg_0[r])[:2]
    assert set(re_k2[0].tolist()) == set(expected_top2)
    assert len(s1_k2[0]) == 2

    from_smi_calls = 0
    orig_from_smis = bag_smi_score.InMemoryMolecules.from_smiles

    def _spy_from_smis(cls, smiles_list, workers=4, *, need_graphs=True):
        nonlocal from_smi_calls
        from_smi_calls += 1
        return orig_from_smis(smiles_list, workers=workers, need_graphs=need_graphs)

    monkeypatch.setattr(bag_smi_score.InMemoryMolecules, "from_smiles", classmethod(_spy_from_smis))
    smi_batches = [["CCCCO", "CCC(C)O", "CC(C)CO"], ["CCCO", "CC(C)O"]]
    es1, ex = bag_smi_score.score_smiles_candidates_ensemble(
        [m0, m1], spectra, scans, mass, smi_batches, dev, workers=1, score_cross=True, stage_gpu=False
    )
    assert from_smi_calls == 1
    s1_a, x_a = bag_smi_score.score_smiles_candidates(m0, spectra, scans, mass, smi_batches, dev, workers=1, score_cross=True)
    s1_b, x_b = bag_smi_score.score_smiles_candidates(m1, spectra, scans, mass, smi_batches, dev, workers=1, score_cross=True)
    for q_i in range(2):
        np.testing.assert_allclose(es1[q_i], 0.5 * (s1_a[q_i] + s1_b[q_i]), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ex[q_i], 0.5 * (x_a[q_i] + x_b[q_i]), rtol=1e-5, atol=1e-5)

    cuda_log: list[str] = []

    class _DummyCudaObj:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def to(self, target_dev):
            cuda_log.append(f"{self.tag}:{target_dev.type}")
            return self

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cuda_log.append("empty_cache"))
    d0, d1 = _DummyCudaObj("m0"), _DummyCudaObj("m1")
    with orig_stage(d0, torch.device("cuda"), True):
        cuda_log.append("run:m0")
    with orig_stage(d1, torch.device("cuda"), True):
        cuda_log.append("run:m1")
    assert cuda_log == [
        "m0:cuda",
        "run:m0",
        "m0:cpu",
        "empty_cache",
        "m1:cuda",
        "run:m1",
        "m1:cpu",
        "empty_cache",
    ]

    m_bad, _ = _make_tiny_bag_model(99, ["[M+H]+", "[M-H]-", "[M+Na]+"])
    with pytest.raises(ValueError, match="n_adducts mismatch"):
        bag_serve.score_queries_ensemble([m0, m_bad], mols, spectra, cat, scans, mass, dev, ppm=15.0)


def test_smiles_score_single_parse_parity_and_ensemble_u_precomputed(monkeypatch) -> None:
    from casmi.core.graph_records import encode as encode_graph_ref
    from casmi.models.inverse.fingerprint import fingerprint as fp_ref

    test_smis = [
        "CCO",
        "c1ccccc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "O=c1cc(-c2ccccc2)oc2cc(OC3OCC(O)C(O)C3O)c(O)c(O)c12",
        "[NH4+]",
        "C[C@H](O)C(=O)O",
        "B(O)(O)c1ccccc1",
        "C[Se]C",
        "C" * 130,
        "",
        "invalid_smiles_xyz",
    ]
    parse_calls: list[str] = []
    orig_parse = bag_smi_score.Chem.MolFromSmiles

    def _spy_parse(s, *args, **kwargs):
        parse_calls.append(str(s))
        return orig_parse(s, *args, **kwargs)

    monkeypatch.setattr(bag_smi_score.Chem, "MolFromSmiles", _spy_parse)
    morgan, fp_off, fp_idx, fp_val, g_off, g_data, forms, masses, charges, valid, has_graph = bag_smi_score._encode_chunk(
        test_smis, need_graphs=True
    )
    monkeypatch.setattr(bag_smi_score.Chem, "MolFromSmiles", orig_parse)
    assert len(parse_calls) == sum(1 for s in test_smis if s)

    for i, smi in enumerate(test_smis):
        mol = orig_parse(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            assert not valid[i]
            assert fp_off[i + 1] == fp_off[i]
            assert g_off[i + 1] == g_off[i]
            continue
        ref_fi, ref_fv = fp_ref(smi)
        ref_g = np.asarray(encode_graph_ref(smi), dtype=np.uint8)
        np.testing.assert_array_equal(fp_idx[fp_off[i] : fp_off[i + 1]], ref_fi)
        np.testing.assert_array_equal(fp_val[fp_off[i] : fp_off[i + 1]], ref_fv)
        np.testing.assert_array_equal(g_data[g_off[i] : g_off[i + 1]], ref_g)

    adduct_names = ["[M+H]+", "[M-H]-"]
    m0, _ = _make_tiny_bag_model(13, adduct_names)
    m1, _ = _make_tiny_bag_model(37, adduct_names)
    m_c4 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    m_c3 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    df = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m_c4 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 41.04, 57.07, 73.06],
                "ms2_normalized_intensities": [0.3, 0.5, 0.9, 1.0],
                "collision_energy_ev": 20.0,
            },
            {
                "molecule_id": "Q1",
                "precursor_mz": m_c3 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 31.02, 43.02, 59.05],
                "ms2_normalized_intensities": [0.2, 0.6, 0.8, 1.0],
                "collision_energy_ev": 20.0,
            },
        ]
    )
    spectra, _ = _pack_bag_scans(df, adduct_names, max_peaks=96, above_precursor_da=2.5)
    scans = np.array([[0, -1, -1, -1, -1, -1, -1], [1, -1, -1, -1, -1, -1, -1]], dtype=np.int32)
    mass = np.array([m_c4, m_c3], dtype=np.float64)
    dev = torch.device("cpu")
    smi_batches = [["CCCCO", "CCC(C)O", "CC(C)CO"], ["CCCO", "CC(C)O"]]

    ref_s1, ref_x = bag_smi_score.score_smiles_candidates_ensemble(
        [m0, m1], spectra, scans, mass, smi_batches, dev, workers=1, score_cross=True, stage_gpu=False
    )
    dummy_mem = bag_smi_score.InMemoryMolecules.from_smiles(["CCO"], workers=1, need_graphs=False)
    u_pre: list[dict[str, torch.Tensor | np.ndarray]] = []
    for idx_m, bm in enumerate([m0, m1]):
        eng = bag_serve.ServeEngine(bm, dummy_mem, spectra, dev, eval_units=2, eval_rows=4)
        try:
            u_m = eng.encode_units(scans, mass)
        finally:
            eng.pool.shutdown(wait=True)
        if idx_m == 1:
            u_m = {k: (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in u_m.items()}
        u_pre.append(u_m)

    encode_calls = 0
    orig_enc_u = bag_serve.ServeEngine.encode_units

    def _spy_enc_u(self, *args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_enc_u(self, *args, **kwargs)

    monkeypatch.setattr(bag_serve.ServeEngine, "encode_units", _spy_enc_u)
    pre_s1, pre_x = bag_smi_score.score_smiles_candidates_ensemble(
        [m0, m1],
        spectra,
        scans,
        mass,
        smi_batches,
        dev,
        workers=1,
        score_cross=True,
        stage_gpu=False,
        u_precomputed=u_pre,
    )
    assert encode_calls == 0
    for q_i in range(2):
        np.testing.assert_array_equal(pre_s1[q_i], ref_s1[q_i])
        np.testing.assert_array_equal(pre_x[q_i], ref_x[q_i])

    with pytest.raises(ValueError, match="u_precomputed length"):
        bag_smi_score.score_smiles_candidates_ensemble(
            [m0, m1], spectra, scans, mass, smi_batches, dev, workers=1, u_precomputed=[u_pre[0]]
        )


def test_bag_score_queries_ensemble_inverts_cross_staging_across_chunks(tmp_path: Path, monkeypatch) -> None:
    adduct_names = ["[M+H]+", "[M-H]-"]
    smis = [
        "CCCCO",
        "CCC(C)O",
        "CC(C)CO",
        "CC(C)(C)O",
        "CCOCC",
        "CCCOC",
        "CC(C)OC",
        "CCCO",
        "CC(C)O",
        "CCOC",
    ]
    static = tmp_path / "static_bag_chunk_inv"
    store_dir, cat_dir = _build_full_bag_static(static, smis)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    mols = bag_serve.ShardMolecules(cat, store_dir / "db_row.npy", static / "inverse_shards")

    m0, _ = _make_tiny_bag_model(17, adduct_names)
    m1, _ = _make_tiny_bag_model(41, adduct_names)
    m_c4 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    m_c3 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    rows_df = []
    for q_i in range(6):
        bmass = m_c4 if q_i % 2 == 0 else m_c3
        rows_df.append(
            {
                "molecule_id": f"Q{q_i}",
                "precursor_mz": bmass + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 41.04, 57.07, 73.06],
                "ms2_normalized_intensities": [0.3, 0.5, 0.9, 1.0],
                "collision_energy_ev": 20.0,
            }
        )
    df = pl.DataFrame(rows_df)
    spectra, _ = _pack_bag_scans(df, adduct_names, max_peaks=96, above_precursor_da=2.5)
    scans = np.full((6, 7), -1, dtype=np.int32)
    scans[:, 0] = np.arange(6, dtype=np.int32)
    mass = np.array([m_c4 if q_i % 2 == 0 else m_c3 for q_i in range(6)], dtype=np.float64)
    dev = torch.device("cpu")

    eng0 = bag_serve.ServeEngine(m0, mols, spectra, dev)
    eng1 = bag_serve.ServeEngine(m1, mols, spectra, dev)
    try:
        r0, s1_0, x_0, _ = bag_serve.score_queries(eng0, cat, scans, mass, ppm=15.0, topk=32)
        r1, s1_1, x_1, _ = bag_serve.score_queries(eng1, cat, scans, mass, ppm=15.0, topk=32)
    finally:
        eng0.pool.shutdown(wait=True)
        eng1.pool.shutdown(wait=True)

    monkeypatch.setattr(bag_serve, "CROSS_UNITS", 1)
    stage_enters: list[int] = []
    active_models: set[int] = set()
    max_concurrent = 0
    orig_stage = bag_serve._staged_bag_model

    @contextlib.contextmanager
    def _spy_stage(model, d, flag):
        nonlocal max_concurrent
        mid_obj = id(model)
        active_models.add(mid_obj)
        max_concurrent = max(max_concurrent, len(active_models))
        stage_enters.append(mid_obj)
        try:
            with orig_stage(model, d, flag):
                yield
        finally:
            active_models.discard(mid_obj)

    pack_calls = 0
    orig_pack = bag_serve.ServeEngine._pack_cross_items

    def _spy_pack(self, sc, ms, cands):
        nonlocal pack_calls
        pack_calls += 1
        return orig_pack(self, sc, ms, cands)

    monkeypatch.setattr(bag_serve, "_staged_bag_model", _spy_stage)
    monkeypatch.setattr(bag_serve.ServeEngine, "_pack_cross_items", _spy_pack)

    re, s1_e, x_e, _ = bag_serve.score_queries_ensemble(
        [m0, m1], mols, spectra, cat, scans, mass, dev, ppm=15.0, topk=32, stage_gpu=True
    )
    assert max_concurrent == 1
    assert pack_calls == 2
    assert len(stage_enters) == 4
    assert stage_enters == [id(m0), id(m1), id(m0), id(m1)]
    for q_i in range(6):
        map0_s1 = dict(zip(r0[q_i].tolist(), s1_0[q_i].tolist(), strict=True))
        map1_s1 = dict(zip(r1[q_i].tolist(), s1_1[q_i].tolist(), strict=True))
        map0_x = dict(zip(r0[q_i].tolist(), x_0[q_i].tolist(), strict=True))
        map1_x = dict(zip(r1[q_i].tolist(), x_1[q_i].tolist(), strict=True))
        exp_s1 = np.array([0.5 * (map0_s1[r] + map1_s1[r]) for r in re[q_i].tolist()], dtype=np.float64)
        exp_x = np.array([0.5 * (map0_x[r] + map1_x[r]) for r in re[q_i].tolist()], dtype=np.float64)
        np.testing.assert_allclose(s1_e[q_i], exp_s1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(x_e[q_i], exp_x, rtol=1e-5, atol=1e-5)
    mols.close()


@pytest.mark.filterwarnings(r"ignore:index_reduce\(\) is in beta:UserWarning")
def test_isophys_ensemble_packs_once_and_matches_exact_mean(monkeypatch) -> None:
    iso0, _ = _make_tiny_isophys_model(31)
    iso1, _ = _make_tiny_isophys_model(47)
    dev = torch.device("cpu")

    m_c4 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    m_c3 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    raw_bags = [
        [
            {
                "mz": np.array([29.01, 41.04, 57.07, 73.06], dtype=np.float64),
                "intensity": np.array([0.2, 0.5, 0.9, 1.0], dtype=np.float32),
                "precursor_mz": m_c4 + PROTON,
                "adduct": "[M+H]+",
                "ce": [20.0],
            }
        ],
        [
            {
                "mz": np.array([29.01, 31.02, 43.02, 59.05], dtype=np.float64),
                "intensity": np.array([0.3, 0.6, 0.8, 1.0], dtype=np.float32),
                "precursor_mz": m_c3 + PROTON,
                "adduct": "[M+H]+",
                "ce": [20.0],
            }
        ],
    ]
    cand_smis = [["CCCCO", "CCC(C)O", "CC(C)CO"], ["CCCO", "CC(C)O", "CCOC"]]

    r0 = iso_score.score_raw_bags_candidates(iso0, raw_bags, cand_smis, dev, use_cache=False, workers=1, pair_budget=50_000)
    r1 = iso_score.score_raw_bags_candidates(iso1, raw_bags, cand_smis, dev, use_cache=False, workers=1, pair_budget=50_000)

    mol_calls: list[str] = []
    orig_proc = iso_score.process_smiles_3cut_deduped

    def _spy_proc(s: str):
        mol_calls.append(s)
        return orig_proc(s)

    bag_calls = 0
    orig_ext_bag = iso_score.extract_bag_from_raw_scans

    def _spy_ext_bag(*args, **kwargs):
        nonlocal bag_calls
        bag_calls += 1
        return orig_ext_bag(*args, **kwargs)

    pack_calls = 0
    orig_pack = iso_score.pack_records_and_scans

    def _spy_pack(*args, **kwargs):
        nonlocal pack_calls
        pack_calls += 1
        return orig_pack(*args, **kwargs)

    stage_seq: list[int] = []
    active_iso: set[int] = set()
    max_iso_conc = 0
    orig_iso_stage = iso_score._staged_iso_model

    @contextlib.contextmanager
    def _spy_iso_stage(model, d, flag):
        nonlocal max_iso_conc
        active_iso.add(id(model))
        max_iso_conc = max(max_iso_conc, len(active_iso))
        stage_seq.append(id(model))
        try:
            with orig_iso_stage(model, d, flag):
                yield
        finally:
            active_iso.discard(id(model))

    monkeypatch.setattr(iso_score, "process_smiles_3cut_deduped", _spy_proc)
    monkeypatch.setattr(iso_score, "extract_bag_from_raw_scans", _spy_ext_bag)
    monkeypatch.setattr(iso_score, "pack_records_and_scans", _spy_pack)
    monkeypatch.setattr(iso_score, "_staged_iso_model", _spy_iso_stage)

    re = iso_score.score_raw_bags_candidates_ensemble(
        [iso0, iso1],
        raw_bags,
        cand_smis,
        dev,
        use_cache=False,
        workers=1,
        pair_budget=50_000,
        stage_gpu=True,
    )

    uniq_smis = {s for sl in cand_smis for s in sl}
    assert len(mol_calls) == len(uniq_smis)
    assert set(mol_calls) == uniq_smis
    assert bag_calls == len(raw_bags)
    assert pack_calls == 1
    assert max_iso_conc == 1
    assert stage_seq == [id(iso0), id(iso1)]

    for b in range(len(raw_bags)):
        assert bool(re[b]["valid"].all())
        for col in ("score", "ll_gen", "ll_obs", "r_bilat", "r_slate"):
            np.testing.assert_allclose(re[b][col], 0.5 * (r0[b][col] + r1[b][col]), rtol=1e-5, atol=1e-5)


def test_isophys_ensemble_partial_valid_no_bias(monkeypatch) -> None:
    iso0, _ = _make_tiny_isophys_model(37)
    iso1, _ = _make_tiny_isophys_model(41)
    dev = torch.device("cpu")
    m_c4 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    raw_bags = [
        [
            {
                "mz": np.array([29.01, 41.04, 57.07, 73.06], dtype=np.float64),
                "intensity": np.array([0.2, 0.5, 0.9, 1.0], dtype=np.float32),
                "precursor_mz": m_c4 + PROTON,
                "adduct": "[M+H]+",
                "ce": [20.0],
            }
        ]
    ]
    cand_smis = [["CCCCO", "CCC(C)O", "CC(C)CO"]]

    def _fake_score_packed(model, packed_batches, bag_sds_list, cand_records_list, device, **kw):
        res = iso_score._empty_bag_result(3)
        if model is iso0:
            res["score"] = np.array([-5.0, -1.0, 0.0], dtype=np.float32)
            res["ll_gen"] = np.array([-5.0, -1.0, 0.0], dtype=np.float32)
            res["valid"] = np.array([True, True, False], dtype=np.bool_)
        else:
            res["score"] = np.array([0.0, -10.0, 0.0], dtype=np.float32)
            res["ll_gen"] = np.array([0.0, -10.0, 0.0], dtype=np.float32)
            res["valid"] = np.array([False, True, False], dtype=np.bool_)
        return [res]

    monkeypatch.setattr(iso_score, "_score_packed_batches", _fake_score_packed)
    out = iso_score.score_raw_bags_candidates_ensemble(
        [iso0, iso1],
        raw_bags,
        cand_smis,
        dev,
        use_cache=False,
        workers=1,
        pair_budget=50_000,
    )
    assert out[0]["valid"].tolist() == [True, True, False]
    assert float(out[0]["score"][1]) > float(out[0]["score"][0])
    np.testing.assert_allclose(out[0]["score"][0], 0.5 * (-5.0 + -12.0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out[0]["score"][1], 0.5 * (-1.0 + -10.0), rtol=1e-5, atol=1e-5)


def test_c3_writer_quota_in_stratified_topk() -> None:
    prefixes_without = ["pms3:a", "pc1:a", "pc2:a+b", "spec:a"]
    routes_without = [p for p in prefixes_without for _ in range(25)]
    scores_without = np.array([50.0 - 0.1 * i for i in range(len(routes_without))], dtype=np.float64)
    sel_without = c3_site_score.select_stratified_topk(scores_without, routes_without, max_gen=48, min_per_group=12)
    assert len(sel_without) == 48
    assert all(c3_site_score.route_group(routes_without[i]) != "c3_writer" for i in sel_without.tolist())

    routes_with = routes_without + ["c3_writer"] * 25
    scores_with = np.concatenate([scores_without, np.array([-5.0 - 0.1 * i for i in range(25)], dtype=np.float64)])
    sel_with = c3_site_score.select_stratified_topk(scores_with, routes_with, max_gen=48, min_per_group=12)
    assert len(sel_with) == 48
    n_writer = sum(1 for i in sel_with.tolist() if c3_site_score.route_group(routes_with[i]) == "c3_writer")
    assert n_writer >= 6


def test_analog_writer_integration_and_staged_offload(tmp_path: Path, monkeypatch) -> None:
    adduct_names = ["[M+H]+", "[M-H]-"]
    smis_cat = ["CCCO", "CC(C)O", "CCOC"]
    static = tmp_path / "static_writer"
    _build_full_bag_static(static, smis_cat)

    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    but_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    but_key = str(metric_key("CCCCO"))
    pl.DataFrame(
        [
            {
                "inchikey14": but_key,
                "normalized_smiles": "CCCCO",
                "molecular_formula": "C4H10O",
                "precursor_mz": but_mass + PROTON,
                "ionization_mode": "positive",
                "adduct": "[M+H]+",
                "instrument_type": "timsTOF",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [29.01, 31.02, 43.02, 57.07, 59.05],
                "ms2_normalized_intensities": [0.3, 0.7, 0.8, 0.9, 1.0],
            }
        ]
    ).write_parquet(static / "train.parquet")

    bundle = tmp_path / "bundle_writer"
    art = bundle / "artifacts"
    art.mkdir(parents=True)
    _, bag_p0 = _make_tiny_bag_model(71, adduct_names)
    torch.save(bag_p0, art / "bag_model.pt")
    _make_tiny_writer_checkpoint(art / "c3_writer.pt", seed=19, adduct_names=adduct_names, context=2)

    cfg = PipelineConfig(
        stage1_kind="bag",
        use_analog=True,
        c3_mode="online",
        c3_interleave="bayesian",
        c3_writer_ckpt="auto",
        c3_writer_draws=8,
        c3_writer_temp=0.85,
        c3_writer_top_k=16,
        c3_max_iso_cands=8,
        hidden_electron_shift="false",
    )

    seen_temp_scales: list[float] = []
    seen_analog_seeds: list[list] = []
    orig_decode_portfolio = writer_decode.decode_portfolio

    def _spy_decode_portfolio(*args, **kwargs):
        seen_temp_scales.append(float(kwargs.get("temp_scale", 1.0)))
        if kwargs.get("spectral_analogs") is not None:
            seen_analog_seeds.append(list(kwargs["spectral_analogs"]))
        return orig_decode_portfolio(*args, **kwargs)

    monkeypatch.setattr(writer_decode, "decode_portfolio", _spy_decode_portfolio)

    stage_trace: list[tuple[str, str]] = []
    active_c3: set[str] = set()
    orig_c3_staged = c3_online._staged_model

    @contextlib.contextmanager
    def _spy_c3_staged(model, dev, stage_flag):
        tag = None
        if isinstance(model, AnalogWriter):
            tag = "writer"
        elif isinstance(model, BagModel):
            tag = "bag"
        if tag is not None:
            assert not active_c3
            active_c3.add(tag)
            stage_trace.append(("enter", tag))
        try:
            with orig_c3_staged(model, dev, stage_flag) as yielded:
                yield yielded
        finally:
            if tag is not None:
                active_c3.discard(tag)
                stage_trace.append(("exit", tag))

    monkeypatch.setattr(c3_online, "_staged_model", _spy_c3_staged)

    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert assets.c3_writer_model is not None
    assert isinstance(assets.c3_writer_model, AnalogWriter)
    assert assets.c3_online_engine is not None
    assert assets.c3_online_engine.extra_candidates_fn is not None
    assert assets.c3_online_engine.extra_candidates_model is assets.c3_writer_model

    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_W1",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 31.02, 43.02, 59.05],
                "ms2_normalized_intensities": [0.3, 0.7, 0.8, 1.0],
                "collision_energy_ev": 20.0,
            },
            {
                "molecule_id": "Q_W2",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 31.02, 43.02, 59.05],
                "ms2_normalized_intensities": [0.3, 0.6, 0.9, 1.0],
                "collision_energy_ev": 20.0,
            },
        ]
    )

    res = predict_dataframe(q_df, assets, cfg, strict=True)
    assert res.report["has_c3_writer"] is True
    assert res.report["n_bag_models"] == 1
    assert res.report["n_iso_models"] == 0
    assert res.report["ppm"] == cfg.ppm
    assert res.report["ppm_fallback"] == cfg.ppm_fallback
    assert seen_temp_scales and all(ts == pytest.approx(0.85) for ts in seen_temp_scales)
    non_empty_seeds = [
        seed
        for batch_s in seen_analog_seeds
        for seed_l in batch_s
        for seed in seed_l
        if len(seed.mz) > 0 and len(seed.w) > 0 and seed.carrier >= 0
    ]
    assert len(non_empty_seeds) >= 1
    writer_entries = [ev for ev in stage_trace if ev == ("enter", "writer")]
    assert len(writer_entries) == 1
    assert stage_trace[:4] == [("enter", "bag"), ("exit", "bag"), ("enter", "writer"), ("exit", "writer")]
    assert next(assets.c3_writer_model.parameters()).device.type == "cpu"

    empty_df = q_df.head(0)
    empty_res = predict_dataframe(empty_df, assets, cfg, strict=True)
    assert empty_res.report["has_c3_writer"] is True
    assert empty_res.report["n_bag_models"] == 1
    assert empty_res.report["n_iso_models"] == 0
    assert empty_res.report["ppm"] == cfg.ppm
    assert empty_res.report["ppm_fallback"] == cfg.ppm_fallback

    cuda_events: list[str] = []

    class _FakeWriter:
        def to(self, target_dev):
            cuda_events.append(f"writer:{target_dev.type}")
            return self

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cuda_events.append("empty_cache"))
    fw = _FakeWriter()
    with cf_inf._staged_on_device([fw], torch.device("cuda"), True):
        cuda_events.append("generate")
    assert cuda_events == ["writer:cuda", "generate", "writer:cpu", "empty_cache"]


def test_stage_release_multickpt_writer_massbank_and_catalogue(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src/casmi/pipeline/crossfit").mkdir(parents=True)
    (repo / "src/casmi/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pipeline/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pipeline/crossfit/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pipeline/crossfit/serve_unified.py").write_text("x = 1\n", encoding="utf-8")
    mb_dir = repo / "data/external/massbank_2026_11"
    mb_dir.mkdir(parents=True)
    mb_file = mb_dir / "massbank_2026_11_netnew_ms2_hr.parquet"
    mb_file.write_bytes(b"mb26")

    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    adduct_names = ["[M+H]+", "[M-H]-"]
    bag0 = tmp_path / "src_bag0.pt"
    bag1 = tmp_path / "src_bag1.pt"
    iso0 = tmp_path / "src_iso0.pt"
    iso1 = tmp_path / "src_iso1.pt"
    writer_p = tmp_path / "src_writer.pt"
    gate_p = tmp_path / "c1_gate.json"
    _, bp0 = _make_tiny_bag_model(1, adduct_names)
    _, bp1 = _make_tiny_bag_model(2, adduct_names)
    _, ip0 = _make_tiny_isophys_model(3)
    _, ip1 = _make_tiny_isophys_model(4)
    torch.save(bp0, bag0)
    torch.save(bp1, bag1)
    torch.save(ip0, iso0)
    torch.save(ip1, iso1)
    _make_tiny_writer_checkpoint(writer_p, seed=5, adduct_names=adduct_names)
    gate_p.write_text("{}", encoding="utf-8")

    static_v1 = tmp_path / "static_v1"
    _build_full_bag_static(static_v1, ["CCO", "CCCO"], build_name="b1", prior_bias=0.0)
    static_v2 = tmp_path / "static_v2"
    _, cat_v2_dir = _build_full_bag_static(static_v2, ["CCO", "CCCO"], build_name="b1", prior_bias=1.0)

    cfg_in = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_c1_gate=True,
        use_c1_extlib=True,
        use_c1_massbank2026=True,
        c3_mode="online",
        ppm=15.0,
        ppm_fallback=45.0,
    )
    cfg_p = tmp_path / PIPELINE_CONFIG_NAME
    cfg_in.save(cfg_p)

    bundle = tmp_path / "staged_ens"
    manifest = stage_release(
        out_dir=bundle,
        name="unified-ensemble-test",
        artifacts={"c1_gate.json": gate_p},
        pipeline_config=cfg_p,
        bag_ckpts=[bag0, bag1],
        iso_ckpts=[iso0, iso1],
        c3_writer_ckpt=writer_p,
        catalogue_dir=cat_v2_dir,
        allow_missing_c3_vocab=True,
        repo=repo,
        live_tree=True,
    )

    files = manifest["files"]
    for rel in (
        "artifacts/bag_f0.pt",
        "artifacts/bag_f1.pt",
        "artifacts/iso_f0.pt",
        "artifacts/iso_f1.pt",
        "artifacts/c3_writer.pt",
        "artifacts/massbank_2026_11_netnew_ms2_hr.parquet",
        "artifacts/catalogue/prior.npy",
        "artifacts/catalogue/manifest.json",
        f"artifacts/{PIPELINE_CONFIG_NAME}",
    ):
        assert rel in files

    staged_cfg = PipelineConfig.load(bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    assert staged_cfg.bag_ckpts == ("bag_f0.pt", "bag_f1.pt")
    assert staged_cfg.iso_ckpts == ("iso_f0.pt", "iso_f1.pt")
    assert staged_cfg.c3_writer_ckpt == "c3_writer.pt"
    assert staged_cfg.ppm == 15.0
    assert PipelineConfig.load(cfg_p).bag_ckpts == ()

    cfg_load_only = PipelineConfig(
        stage1_kind="bag",
        bag_ckpts=("bag_f0.pt", "bag_f1.pt"),
        use_isophys=True,
        iso_ckpts=("iso_f0.pt", "iso_f1.pt"),
        c3_mode="online",
        c3_writer_ckpt="c3_writer.pt",
        hidden_electron_shift="false",
    )
    loaded = InferenceAssets.load(bundle, static_v1, cfg_load_only, device_name="cpu", strict=True)
    assert len(loaded.effective_bag_models()) == 2
    assert len(loaded.effective_iso_models()) == 2
    assert loaded.c3_writer_model is not None
    assert float(loaded.cat.prior[0, 0]) == pytest.approx(1.0)

    cfg_missing_p = tmp_path / "missing_cfg.json"
    PipelineConfig(stage1_kind="bag", bag_ckpts=("bag_f0.pt", "bag_f1.pt")).save(cfg_missing_p)
    with pytest.raises(ValueError, match="bag_f1.pt"):
        stage_release(
            out_dir=tmp_path / "staged_fail",
            name="missing-bag-ckpt",
            artifacts={"bag_f0.pt": bag0},
            pipeline_config=cfg_missing_p,
            repo=repo,
            live_tree=True,
        )

    cfg_abs_writer_p = tmp_path / "abs_writer_cfg.json"
    PipelineConfig(stage1_kind="bag", c3_mode="online", c3_writer_ckpt=str(writer_p)).save(cfg_abs_writer_p)
    with pytest.raises(ValueError, match="relative artifact path"):
        stage_release(
            out_dir=tmp_path / "staged_abs_writer",
            name="abs-writer",
            artifacts={"bag_model.pt": bag0},
            pipeline_config=cfg_abs_writer_p,
            allow_missing_c3_vocab=True,
            repo=repo,
            live_tree=True,
        )

    cfg_no_iso_p = tmp_path / "no_iso_cfg.json"
    PipelineConfig(stage1_kind="bag", use_isophys=False).save(cfg_no_iso_p)
    with pytest.raises(ValueError, match="use_isophys=False"):
        stage_release(
            out_dir=tmp_path / "staged_unused_iso",
            name="unused-iso",
            artifacts={"bag_model.pt": bag0},
            pipeline_config=cfg_no_iso_p,
            iso_ckpts=[iso0],
            repo=repo,
            live_tree=True,
        )

    cfg_no_c3_p = tmp_path / "no_c3_cfg.json"
    PipelineConfig(stage1_kind="bag", c3_mode="off").save(cfg_no_c3_p)
    with pytest.raises(ValueError, match="c3_mode"):
        stage_release(
            out_dir=tmp_path / "staged_unused_writer",
            name="unused-writer",
            artifacts={"bag_model.pt": bag0},
            pipeline_config=cfg_no_c3_p,
            c3_writer_ckpt=writer_p,
            repo=repo,
            live_tree=True,
        )

    cfg_cf_p = tmp_path / "cf_cfg.json"
    PipelineConfig(stage1_kind="crossfit").save(cfg_cf_p)
    with pytest.raises(ValueError, match="stage1_kind"):
        stage_release(
            out_dir=tmp_path / "staged_unused_bag",
            name="unused-bag",
            artifacts={"scorer.pt": bag0},
            pipeline_config=cfg_cf_p,
            bag_ckpts=[bag0],
            repo=repo,
            live_tree=True,
        )

    cli_out = tmp_path / "cli_staged"
    cli_cfg_p = tmp_path / "cli_pipeline_config.json"
    PipelineConfig(stage1_kind="bag", use_isophys=True, c3_mode="online").save(cli_cfg_p)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/kaggle/stage_release.py"),
            "--out",
            str(cli_out),
            "--name",
            "cli-ensemble",
            "--pipeline-config",
            str(cli_cfg_p),
            "--bag-ckpts",
            str(bag0),
            str(bag1),
            "--iso-ckpts",
            str(iso0),
            str(iso1),
            "--c3-writer-ckpt",
            str(writer_p),
            "--catalogue-dir",
            str(cat_v2_dir),
            "--allow-missing-c3-vocab",
            "--live-tree",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    assert meta["files"] >= 8
    cli_staged_cfg = PipelineConfig.load(cli_out / "artifacts" / PIPELINE_CONFIG_NAME)
    assert cli_staged_cfg.bag_ckpts == ("bag_f0.pt", "bag_f1.pt")
    assert cli_staged_cfg.iso_ckpts == ("iso_f0.pt", "iso_f1.pt")
    assert cli_staged_cfg.c3_writer_ckpt == "c3_writer.pt"


@pytest.mark.filterwarnings(r"ignore:index_reduce\(\) is in beta:UserWarning")
def test_end_to_end_ensemble_predict_and_online_c3(tmp_path: Path) -> None:
    adduct_names = ["[M+H]+", "[M-H]-"]
    smis_cat = ["CCCCO", "CCC(C)O"]
    static = tmp_path / "static_e2e"
    _build_full_bag_static(static, smis_cat)

    bundle = tmp_path / "bundle_e2e"
    art = bundle / "artifacts"
    art.mkdir(parents=True)
    _, bp0 = _make_tiny_bag_model(51, adduct_names)
    _, bp1 = _make_tiny_bag_model(52, adduct_names)
    _, ip0 = _make_tiny_isophys_model(61)
    _, ip1 = _make_tiny_isophys_model(62)
    torch.save(bp0, art / "bag_f0.pt")
    torch.save(bp1, art / "bag_f1.pt")
    torch.save(ip0, art / "iso_f0.pt")
    torch.save(ip1, art / "iso_f1.pt")

    cfg = PipelineConfig(
        stage1_kind="bag",
        bag_ckpts=("bag_f0.pt", "bag_f1.pt"),
        use_isophys=True,
        iso_ckpts=("iso_f0.pt", "iso_f1.pt"),
        w_iso=1.0,
        c3_mode="online",
        c3_interleave="bayesian",
        c3_gate_iso_max=1e9,
        c3_gate_ll_gen_max=1e9,
        c3_max_iso_cands=4,
        hidden_electron_shift="false",
    )
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert len(assets.effective_bag_models()) == 2
    assert len(assets.effective_iso_models()) == 2
    assert assets.c3_online_engine is not None
    assets.c3_online_engine.extra_candidates_fn = lambda bag, seeds: [
        {"smiles": "CC(C)CO", "route": "test_c3", "pms3": 0.5},
        {"smiles": "CCOCC", "route": "test_c3", "pms3": 0.3},
    ]

    but_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_E2E",
                "precursor_mz": but_mass + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 41.04, 57.07, 73.06],
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
                "collision_energy_ev": 20.0,
            }
        ]
    )
    res = predict_dataframe(q_df, assets, cfg, strict=True)
    assert res.report["n_bag_models"] == 2
    assert res.report["n_iso_models"] == 2
    assert res.report["has_c3_writer"] is False
    assert res.report["has_c3"] is True
    assert res.report["c3_online_stats"]["n_gated"] == 1
    assert res.report["c3_online_stats"]["n_scored_total"] >= 2
    assert len(res.ranked_smiles["Q_E2E"]) == 25
