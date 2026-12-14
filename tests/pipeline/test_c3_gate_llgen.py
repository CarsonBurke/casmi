from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import PROTON, formula_vector, metric_key, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.models.writer import decode as writer_decode
from casmi.models.writer.annotate import adduct_carrier_table
from casmi.models.writer.decode import (
    PORTFOLIO_PRESETS,
    WriterCandidateProvider,
    build_evidence_rows,
    decode_portfolio,
    make_analog_seed,
    make_extra_candidates_fn,
    resolve_portfolio_preset,
)
from casmi.models.writer.model import FP_BITS, AnalogWriter, WriterConfig
from casmi.models.writer.vocab import Vocab
from casmi.pipeline.crossfit import c3_gate, c3_online, catalogue, scorer
from casmi.pipeline.crossfit.inference import InferenceAssets, predict_dataframe
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig
from casmi.pipeline.crossfit.serve import _load_smiles_lookup


def _load_script(name: str, rel_path: str):
    if name in sys.modules:
        return sys.modules[name]
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(name, repo / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mk(smi: str) -> str:
    val = metric_key(smi)
    return val.decode("utf-8") if isinstance(val, bytes) else str(val)


def _tiny_writer(
    adduct_names: list[str],
    *,
    fp_cond: bool,
    context: int = 2,
    max_len: int = 28,
    seed: int = 19,
):
    vocab = Vocab.default()
    adduct_vocab = AdductVocab(adduct_names)
    cfg = WriterConfig(
        vocab=len(vocab),
        pad=vocab.pad,
        d=64,
        heads=4,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=2,
        dropout=0.0,
        max_len=max_len,
        spectra=2,
        peaks=16,
        alts=2,
        d_alt=16,
        mass_bands=8,
        sources=2,
        energies=3,
        adducts=len(adduct_vocab),
        context=context,
        context_v2=True,
        annotated=False,
        fp_cond=fp_cond,
        fp_bits=FP_BITS,
        fp_tokens=8,
    )
    torch.manual_seed(seed)
    model = AnalogWriter(cfg, vocab).eval()
    return model, vocab, adduct_vocab


def _write_tiny_env(root: Path, smis: list[str]):
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    store = root / "static/casmi-isomers-index"
    cat_dir = root / "static/crossfit/catalogue"
    store.mkdir(parents=True, exist_ok=True)
    cat_dir.mkdir(parents=True, exist_ok=True)

    by_f: dict[tuple[int, ...], list[int]] = {}
    vecs: list[np.ndarray] = []
    masses: list[float] = []
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        assert m is not None
        fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(m))).astype(np.int16)
        vecs.append(fv)
        masses.append(float(Descriptors.ExactMolWt(m)))
        by_f.setdefault(tuple(fv.tolist()), []).append(i)

    grouped = sorted(by_f.items(), key=lambda kv: (masses[kv[1][0]], kv[0]))
    ord_rows: list[int] = []
    g_forms: list[np.ndarray] = []
    g_masses: list[float] = []
    g_off = [0]
    for _fk, idxs in grouped:
        ord_rows.extend(idxs)
        g_forms.append(vecs[idxs[0]])
        g_masses.append(masses[idxs[0]])
        g_off.append(len(ord_rows))

    smis_o = [smis[i] for i in ord_rows]
    n = len(smis_o)
    fp_arr = np.vstack(
        [np.packbits(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.uint8)).view(np.uint64) for s in smis_o]
    ).astype(np.uint64)
    raw_b = [s.encode("ascii") for s in smis_o]
    np.save(store / "fp.npy", fp_arr)
    np.save(store / "ident.npy", np.arange(n, dtype=np.uint64))
    np.save(store / "group_off.npy", np.asarray(g_off, dtype=np.int64))
    np.save(store / "group_mass.npy", np.asarray(g_masses, dtype=np.float64))
    np.save(store / "group_formula.npy", np.vstack(g_forms).astype(np.int16))
    np.save(store / "smiles_heap.npy", np.frombuffer(b"".join(raw_b), dtype=np.uint8))
    np.save(store / "smiles_off.npy", np.r_[0, np.cumsum([len(x) for x in raw_b])].astype(np.int64))
    (store / "meta.json").write_text(f'{{"build": "tiny", "rows": {n}}}', encoding="utf-8")

    np.save(cat_dir / "prior.npy", np.zeros((n, len(catalogue.PRIOR)), dtype=np.float16))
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
        f'{{"store_build": "tiny", "store_rows": {n}, "extension_rows": 0, "prior": {list(catalogue.PRIOR)!r}}}'.replace(
            "'", '"'
        ),
        encoding="utf-8",
    )

    bundle = root / "bundle"
    art = bundle / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    sc_cfg = scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32, frequencies=8, dropout=0.0)
    sc_model = scorer.Scorer(sc_cfg)
    torch.save(
        {
            "config": sc_model.describe(),
            "model": sc_model.state_dict(),
            "adduct_vocab": {"[M+H]+": 6, "[M-H]-": 19},
            "prior_names": list(catalogue.PRIOR),
            "prior": scorer.Prior(len(catalogue.PRIOR)).state_dict(),
        },
        art / "scorer.pt",
    )
    return bundle, root / "static", store, cat_dir


def test_fp_balanced_preset_and_auto_resolution(monkeypatch) -> None:
    names, temps, kinds, use_fps = PORTFOLIO_PRESETS["fp_balanced"]
    assert names == ("lib_t090", "lib_t105", "blind_t085", "blind_t100")
    assert temps == (0.90, 1.05, 0.85, 1.00)
    assert kinds == ("lib", "lib", "blind", "blind")
    assert use_fps == (True, False, True, False)

    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=True, has_db=False, has_fp=True) == "fp_balanced"
    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=True, has_db=False, has_fp=False) == "lib_only"
    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=False, has_db=False, has_fp=True) == "blind"
    assert resolve_portfolio_preset("auto", context_slots=0, has_lib=True, has_db=False, has_fp=True) == "blind"
    assert (
        resolve_portfolio_preset("auto", context_slots=4, has_lib=True, has_db=True, trained_db=True, has_fp=True)
        == "v2"
    )
    assert resolve_portfolio_preset("lib_only", context_slots=4, has_lib=True, has_db=False, has_fp=True) == "lib_only"
    assert (
        resolve_portfolio_preset("fp_balanced", context_slots=4, has_lib=True, has_db=False, has_fp=False)
        == "fp_balanced"
    )

    adduct_names = ["[M+H]+", "[M-H]-"]
    model_v2, vocab, adduct_vocab = _tiny_writer(adduct_names, fp_cond=True, seed=21)
    model_v1, _, _ = _tiny_writer(adduct_names, fp_cond=False, seed=21)
    ad_carrier = adduct_carrier_table(adduct_vocab.names)
    scans = [
        {"adduct": "[M+H]+", "precursor_mz": 75.044, "ce": [20.0], "mz": [45.033, 57.033], "intensity": [1.0, 0.5]}
    ]
    seed_lib = make_analog_seed("CC(=O)O", np.array([45.033, 61.028]), np.array([1.0, 0.5]), sim=0.72, carrier=0, kind=0.0)
    assert seed_lib is not None
    q_fp = np.full(FP_BITS, 0.25, dtype=np.float32)

    seen_presets: list[str] = []
    orig_resolve = writer_decode.resolve_portfolio_preset

    def _spy_resolve(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        seen_presets.append(res)
        return res

    monkeypatch.setattr(writer_decode, "resolve_portfolio_preset", _spy_resolve)

    seen_temps: list[float] = []
    orig_set_temp = writer_decode.WriterDecodeWorkspace.set_temperature
    orig_ws_init = writer_decode.WriterDecodeWorkspace.__init__

    def _spy_init(self, *args, **kwargs):
        seen_temps.append(float(kwargs.get("temperature", 1.0)))
        return orig_ws_init(self, *args, **kwargs)

    def _spy_set_temp(self, temperature: float):
        seen_temps.append(float(temperature))
        return orig_set_temp(self, temperature)

    monkeypatch.setattr(writer_decode.WriterDecodeWorkspace, "__init__", _spy_init)
    monkeypatch.setattr(writer_decode.WriterDecodeWorkspace, "set_temperature", _spy_set_temp)

    prov_v2 = WriterCandidateProvider(
        model_v2,
        vocab,
        adduct_vocab,
        draws_per_slice=4,
        width=4,
        max_candidates=8,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert prov_v2.preset == "auto"
    prov_v2.generate_for_query(scans, ["C3H6O2"], spectral_analogs=[seed_lib], query_fp_probs=q_fp)
    assert seen_presets[-1] == "fp_balanced"
    assert seen_temps == pytest.approx([0.90, 1.05, 0.85, 1.00])

    seen_temps.clear()
    prov_v2.generate_for_query(scans, ["C3H6O2"], spectral_analogs=[seed_lib], query_fp_probs=None)
    assert seen_presets[-1] == "lib_only"
    assert seen_temps == pytest.approx([0.90, 1.00, 1.10, 1.05])

    seen_temps.clear()
    prov_v2.generate_for_query(scans, ["C3H6O2"], spectral_analogs=[seed_lib], query_fp_probs=q_fp, preset="lib_only")
    assert seen_presets[-1] == "lib_only"
    assert seen_temps == pytest.approx([0.90, 1.00, 1.10, 1.05])
    prov_v2.clear_workspaces()

    prov_v1 = WriterCandidateProvider(
        model_v1,
        vocab,
        adduct_vocab,
        draws_per_slice=4,
        width=4,
        max_candidates=8,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    seen_temps.clear()
    prov_v1.generate_for_query(scans, ["C3H6O2"], spectral_analogs=[seed_lib], query_fp_probs=q_fp)
    assert seen_presets[-1] == "lib_only"
    assert seen_temps == pytest.approx([0.90, 1.00, 1.10, 1.05])
    prov_v1.clear_workspaces()

    extra_fn = make_extra_candidates_fn(prov_v2, max_formulas=1)
    seen_presets.clear()
    extra_fn(
        {"scans": scans, "top_formulas": ["C3H6O2"], "query_fp_probs": q_fp},
        {
            "analog_neighbors": [
                {
                    "ref_key": "QTBSBXVTEAMEQO",
                    "ref_smiles": "CC(=O)O",
                    "ref_mz": np.array([45.033, 61.028], dtype=np.float32),
                    "ref_w": np.array([1.0, 0.5], dtype=np.float32),
                    "sim": 0.7,
                    "adduct": "[M+H]+",
                }
            ]
        },
    )
    assert seen_presets[-1] == "fp_balanced"
    extra_fn.clear_workspaces()

    formulas = np.stack([formula_vector(parse_formula("C3H6O2"))], axis=0)
    ev = build_evidence_rows([scans], formulas, adduct_vocab, model_v2.config)
    seen_presets.clear()
    decode_portfolio(
        model_v2,
        vocab,
        ev,
        formulas,
        ad_carrier,
        spectral_analogs=[[seed_lib]],
        query_fp_probs=q_fp,
        preset="auto",
        draws_per_slice=4,
        width=4,
        max_candidates=8,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert seen_presets[-1] == "fp_balanced"


def test_bayesian_ll_gen_compat_deficit_delta_nan_and_scale_invariance() -> None:
    cat_k = ["C1", "C2", "C3"]
    cat_s = np.array([6.0, 5.2, 4.0], dtype=np.float64)
    cat_i = np.array([0.5, 0.0, -1.0], dtype=np.float64)
    gen_k = ["G1", "G2"]
    gen_s1 = np.array([5.0, 4.0], dtype=np.float64)
    gen_cr = np.array([0.2, 0.1], dtype=np.float64)
    gen_i = np.array([0.6, -0.5], dtype=np.float64)
    gen_an = np.array([0.1, 0.05], dtype=np.float64)

    base = c3_gate.DEFAULT_BAYESIAN_INTERLEAVE
    assert base.w_cat_ll_deficit == 0.0
    assert base.w_delta_ll_gen == 0.0
    assert base.ll_gen_ref == pytest.approx(0.75)

    p_old = c3_gate.interleave_c3_bayesian_probs(
        cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, c1_prob=0.02, params=base
    )
    p_with_ll = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        c1_prob=0.02,
        cat_top1_ll_gen=-3.0,
        gen_ll_gen=np.array([2.5, -1.0]),
        cat_anchor_ll_gen=-2.0,
        params=base,
    )
    assert p_with_ll == p_old

    p_ll = c3_gate.BayesianInterleaveParams(
        bias=-2.5,
        w_cat_ll_deficit=1.5,
        w_delta_ll_gen=1.2,
        ll_gen_ref=0.75,
    )
    p_scaled = c3_gate.scale_bayesian_params(p_ll, w_bag=0.25, w_iso=1.0, w_an=6.0, neural_temp=1.25)
    assert p_scaled.w_cat_ll_deficit == p_ll.w_cat_ll_deficit
    assert p_scaled.w_delta_ll_gen == p_ll.w_delta_ll_gen
    assert p_scaled.ll_gen_ref == p_ll.ll_gen_ref
    assert p_scaled.temp_cat == pytest.approx(1.0 / 1.25)
    assert p_scaled.temp_gen == pytest.approx(0.75)
    assert p_scaled.margin_scale == pytest.approx(4.0)

    p_no_iso_scaled = c3_gate.scale_bayesian_params(p_ll, w_bag=0.5, w_iso=0.0)
    assert p_no_iso_scaled.w_cat_ll_deficit == p_ll.w_cat_ll_deficit
    assert p_no_iso_scaled.w_delta_ll_gen == p_ll.w_delta_ll_gen
    assert p_no_iso_scaled.ll_gen_ref == p_ll.ll_gen_ref

    d_poor = dict(
        c3_gate.interleave_c3_bayesian_probs(
            cat_k,
            cat_s,
            cat_i,
            gen_k,
            gen_s1,
            gen_cr,
            gen_i,
            gen_an,
            cat_top1_ll_gen=-0.75,
            gen_ll_gen=np.array([1.25, -1.0]),
            params=p_ll,
        )
    )
    d_good = dict(
        c3_gate.interleave_c3_bayesian_probs(
            cat_k,
            cat_s,
            cat_i,
            gen_k,
            gen_s1,
            gen_cr,
            gen_i,
            gen_an,
            cat_top1_ll_gen=1.25,
            gen_ll_gen=np.array([1.25, -1.0]),
            params=p_ll,
        )
    )
    assert d_poor["G1"] > d_good["G1"] * 3.0
    assert d_poor["G1"] > d_poor["C1"]
    assert d_good["C1"] > d_good["G1"]

    p_def_only = c3_gate.BayesianInterleaveParams(bias=-2.5, w_cat_ll_deficit=1.5, w_delta_ll_gen=0.0, ll_gen_ref=0.75)
    r_above = c3_gate.interleave_c3_bayesian_probs(
        cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, cat_top1_ll_gen=1.5, params=p_def_only
    )
    r_zero_w = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        cat_top1_ll_gen=1.5,
        params=c3_gate.BayesianInterleaveParams(bias=-2.5, w_cat_ll_deficit=0.0, w_delta_ll_gen=0.0, ll_gen_ref=0.75),
    )
    assert r_above == r_zero_w

    r_cap_lo = c3_gate.interleave_c3_bayesian_probs(
        cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, cat_top1_ll_gen=-5.25, params=p_def_only
    )
    r_cap_extreme = c3_gate.interleave_c3_bayesian_probs(
        cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, cat_top1_ll_gen=-20.0, params=p_def_only
    )
    assert r_cap_lo == r_cap_extreme

    p_c1_hi = dict(
        c3_gate.interleave_c3_bayesian_probs(
            cat_k,
            cat_s,
            cat_i,
            gen_k,
            gen_s1,
            gen_cr,
            gen_i,
            gen_an,
            c1_prob=0.30,
            cat_top1_ll_gen=-0.75,
            gen_ll_gen=np.array([1.25, -1.0]),
            params=p_ll,
        )
    )
    assert p_c1_hi["G1"] < d_poor["G1"]
    r_c1_veto = c3_gate.interleave_c3_bayesian(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        c1_prob=0.50,
        cat_top1_ll_gen=-1.0,
        gen_ll_gen=np.array([2.0, 0.0]),
        params=p_ll,
    )
    assert r_c1_veto == cat_k

    r_anc = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        cat_top1_ll_gen=2.0,
        cat_anchor_ll_gen=-0.75,
        gen_ll_gen=np.array([1.25, -1.0]),
        params=p_ll,
    )
    assert dict(r_anc)["G1"] == pytest.approx(d_poor["G1"], rel=1e-12, abs=1e-12)

    r_anc_nan = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        cat_top1_ll_gen=-0.75,
        cat_anchor_ll_gen=float("nan"),
        gen_ll_gen=np.array([1.25, -1.0]),
        params=p_ll,
    )
    assert dict(r_anc_nan)["G1"] == pytest.approx(d_poor["G1"], rel=1e-12, abs=1e-12)

    r_nan_all = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        cat_top1_ll_gen=float("nan"),
        cat_anchor_ll_gen=float("-inf"),
        gen_ll_gen=np.array([float("nan"), float("inf")]),
        params=p_ll,
    )
    assert all(np.isfinite(p) and p > 0.0 for _, p in r_nan_all)
    assert sum(p for _, p in r_nan_all) == pytest.approx(1.0, abs=1e-9)

    r_gen_nan = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        cat_top1_ll_gen=-0.75,
        gen_ll_gen=np.array([float("nan"), 1.0]),
        params=p_ll,
    )
    r_def_match = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        cat_top1_ll_gen=-0.75,
        params=p_def_only,
    )
    assert r_gen_nan == r_def_match


def test_c3_online_to_inference_ll_gen_threading(tmp_path: Path, monkeypatch) -> None:
    bundle, static, store_dir, cat_dir = _write_tiny_env(tmp_path, ["CCCO", "CC(C)O", "CCOC"])
    (bundle / "artifacts/isophys.pt").write_bytes(b"stub")
    novel_smi = "CCCCO"
    novel_key = _mk(novel_smi)

    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score"])
    monkeypatch.setattr(
        iso_score_mod,
        "load_isophys_checkpoint",
        lambda path, device, use_ema=True: SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
    )

    def _spy_iso_online(model, raw_bags, smis_list, device, **kw):
        out = []
        for bag, smis in zip(raw_bags, smis_list, strict=True):
            is_conf = len(bag) > 0 and float(bag[0]["mz"][0]) > 29.5
            n_s = len(smis)
            if is_conf:
                scores = np.full(n_s, 3.0, dtype=np.float32)
                ll_gen = np.full(n_s, 1.4, dtype=np.float32)
            else:
                scores = np.array([3.05 if s == novel_smi else 3.00 for s in smis], dtype=np.float32)
                ll_gen = np.array([1.80 if s == novel_smi else -1.10 for s in smis], dtype=np.float32)
            out.append({"score": scores, "ll_gen": ll_gen, "valid": np.ones(n_s, dtype=np.bool_)})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso_online)

    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    eng_assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        isophys_model=SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
    )
    engine = c3_online.OnlineC3Engine(
        eng_assets,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=8,
        workers=1,
        extra_candidates_fn=lambda b, s: [{"smiles": novel_smi, "route": "c3_writer", "pms3": 0.0}],
    )
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    cands_out, _ = engine.generate_and_score(
        ["Q1"],
        {"Q1": [{"mz": np.array([28.05]), "intensity": np.array([1.0]), "precursor_mz": prop_mass + PROTON, "adduct": "[M+H]+"}]},
        {"Q1": prop_mass},
        cat_top_smis_by_mid={"Q1": ["CCCO", "CC(C)O"]},
        cat_keys_by_mid={"Q1": {_mk("CCCO"), _mk("CC(C)O")}},
        strict=True,
    )
    by_s = {r["smiles"]: r for r in cands_out["Q1"]}
    assert by_s[novel_smi]["ll_gen"] == pytest.approx(1.80)
    assert by_s[novel_smi]["cat_anchor_ll_gen_joint"] == pytest.approx(-1.10)
    assert by_s[novel_smi]["cat_anchor_iso_joint"] == pytest.approx(3.00)

    def _spy_iso_invalid_anchor(model, raw_bags, smis_list, device, **kw):
        out = []
        for smis in smis_list:
            scores = np.array([3.05 if s == novel_smi else 3.00 for s in smis], dtype=np.float32)
            ll_gen = np.array([1.80 if s == novel_smi else -1.10 for s in smis], dtype=np.float32)
            valid = np.array([s != "CCCO" for s in smis], dtype=np.bool_)
            out.append({"score": scores, "ll_gen": ll_gen, "valid": valid})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso_invalid_anchor)
    cands_inv, _ = engine.generate_and_score(
        ["Q1"],
        {"Q1": [{"mz": np.array([28.05]), "intensity": np.array([1.0]), "precursor_mz": prop_mass + PROTON, "adduct": "[M+H]+"}]},
        {"Q1": prop_mass},
        cat_top_smis_by_mid={"Q1": ["CCCO", "CC(C)O"]},
        cat_keys_by_mid={"Q1": {_mk("CCCO"), _mk("CC(C)O")}},
        strict=True,
    )
    assert all("cat_anchor_ll_gen_joint" not in r for r in cands_inv["Q1"])
    assert {r["smiles"]: r for r in cands_inv["Q1"]}[novel_smi]["ll_gen"] == pytest.approx(1.80)

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso_online)
    gate_cfg = {
        "bias": -3.2,
        "w_delta_iso": 0.2,
        "w_cat_ll_deficit": 2.0,
        "w_delta_ll_gen": 1.5,
        "ll_gen_ref": 0.75,
        "max_pi": 0.90,
        "temp_cat": 1.0,
        "temp_gen": 1.0,
    }
    (bundle / "artifacts/c3_gate.json").write_text(json.dumps(gate_cfg), encoding="utf-8")

    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        w_iso=1.0,
        w_bag=0.25,
        c3_mode="online",
        c3_interleave="bayesian",
        c3_gate_iso_metric="ll_gen",
        c3_gate_ll_gen_max=2.0,
        c3_max_iso_cands=8,
        hidden_electron_shift="false",
    )
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert assets.c3_bayesian_params_custom is True
    assert assets.c3_bayesian_params.w_cat_ll_deficit == pytest.approx(2.0)
    assert assets.c3_bayesian_params.w_delta_ll_gen == pytest.approx(1.5)
    assert assets.c3_online_engine is not None
    assets.c3_online_engine.extra_candidates_fn = lambda b, s: [{"smiles": novel_smi, "route": "c3_writer", "pms3": 0.0}]

    seen_calls: list[dict] = []
    orig_interleave = c3_gate.interleave_c3_bayesian_probs

    def _spy_interleave(*args, **kwargs):
        seen_calls.append(
            {
                "cat_top1_ll_gen": kwargs.get("cat_top1_ll_gen"),
                "cat_anchor_ll_gen": kwargs.get("cat_anchor_ll_gen"),
                "gen_ll_gen": None if kwargs.get("gen_ll_gen") is None else kwargs["gen_ll_gen"].tolist(),
            }
        )
        return orig_interleave(*args, **kwargs)

    monkeypatch.setattr(c3_gate, "interleave_c3_bayesian_probs", _spy_interleave)

    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_POOR_CAT",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [28.05, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q_GOOD_CAT",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [30.05, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
        ]
    )
    res = predict_dataframe(q_df, assets, cfg, strict=True)
    assert len(seen_calls) == 2
    poor_call = next(c for c in seen_calls if c["cat_top1_ll_gen"] == pytest.approx(-1.10))
    good_call = next(c for c in seen_calls if c["cat_top1_ll_gen"] == pytest.approx(1.40))
    assert poor_call["cat_anchor_ll_gen"] == pytest.approx(-1.10)
    assert poor_call["gen_ll_gen"] is not None and any(abs(v - 1.80) < 1e-5 for v in poor_call["gen_ll_gen"])
    assert good_call["cat_anchor_ll_gen"] == pytest.approx(1.40)

    assert res.ranked_keys["Q_POOR_CAT"][0] == novel_key
    assert res.ranked_keys["Q_GOOD_CAT"][0] != novel_key


def test_fit_c3_gate_v2_synthetic_oof_and_bundle_load(tmp_path: Path) -> None:
    fit_mod = _load_script("fit_c3_gate_v2", "scripts/crossfit/fit_c3_gate_v2.py")
    rng = np.random.default_rng(2026)

    rows: list[dict] = []
    idx = 0
    for stratum, n_mols in (("c1", 25), ("c2", 60), ("c3_np", 45), ("c3_ot", 20)):
        for j in range(n_mols):
            idx += 1
            mid = f"M_{stratum}_{j:03d}"
            cluster = f"CLU_{stratum}_{j // 2:03d}"
            cat_keys = [f"CK_{idx}_{k}" for k in range(4)]
            gen_keys = [f"GK_{idx}_{k}" for k in range(3)]
            if stratum == "c1":
                truth_key = cat_keys[0]
                c1_prob = float(rng.uniform(0.20, 0.34))
                cat_scores = [10.0, 7.5, 6.0, 5.0]
                cat_iso = [1.0, 0.2, -0.4, -1.0]
                cat_ll = float(rng.uniform(1.1, 2.0))
                gen_s1 = [8.0, 6.0, 5.0]
                gen_iso = [2.2, 0.5, 0.0]
                gen_ll = [0.2, -0.5, -1.0]
            elif stratum == "c2":
                truth_key = cat_keys[0]
                c1_prob = float(rng.uniform(0.0, 0.05))
                cat_scores = [8.2, 7.8, 6.5, 5.5]
                cat_iso = [0.5, 0.1, -0.5, -1.0]
                cat_ll = float(rng.uniform(1.0, 1.8))
                gen_s1 = [7.5, 6.0, 5.0]
                gen_iso = [2.5, 0.3, -0.2]
                gen_ll = [float(rng.uniform(-0.8, 0.3)), -1.0, -1.5]
            else:
                truth_key = gen_keys[0]
                c1_prob = float(rng.uniform(0.0, 0.03))
                cat_scores = [8.2, 7.8, 6.5, 5.5]
                cat_iso = [0.5, 0.1, -0.5, -1.0]
                cat_ll = float(rng.uniform(-1.4, -0.2))
                gen_s1 = [7.5, 6.0, 5.0]
                gen_iso = [0.7, -0.2, -0.8]
                gen_ll = [float(rng.uniform(1.1, 2.2)), -0.3, -0.8]

            gen_cands = [
                {
                    "key": gen_keys[k],
                    "s1": gen_s1[k],
                    "cross": 0.0,
                    "iso": gen_iso[k],
                    "iso_valid": True,
                    "an": 0.1 if k == 0 else 0.0,
                    "pms3": 0.0,
                    "prior": 0.0,
                    "ll_gen": gen_ll[k],
                    "cat_anchor_iso_joint": cat_iso[0],
                    "cat_anchor_ll_gen_joint": cat_ll,
                }
                for k in range(3)
            ]
            rows.append(
                {
                    "molecule_id": mid,
                    "truth_key": truth_key,
                    "stratum": stratum,
                    "cluster": cluster,
                    "cat_keys": cat_keys,
                    "cat_scores": cat_scores,
                    "cat_iso": cat_iso,
                    "cat_top1_ll_gen": cat_ll,
                    "cat_top1_prior": 0.0,
                    "c1_prob": c1_prob,
                    "gen_cands": json.dumps(gen_cands),
                }
            )

    in_p = tmp_path / "oof_scores.parquet"
    out_gate = tmp_path / "c3_gate.json"
    out_rep = tmp_path / "report.json"
    pl.DataFrame(rows).write_parquet(in_p)

    report = fit_mod.main(
        [
            "--input",
            str(in_p),
            "--out",
            str(out_gate),
            "--report-out",
            str(out_rep),
            "--n-folds",
            "5",
            "--max-c12-tax",
            "0.002",
        ]
    )
    assert out_gate.is_file()
    assert out_rep.is_file()
    assert report["n_folds"] == 5
    assert report["parity_max_diff"] == pytest.approx(0.0, abs=1e-12)
    assert report["oof_cv"]["delta_c12"] >= -0.002 - 1e-12
    assert report["full_fit"]["delta_c12"] >= -0.002 - 1e-12
    assert report["oof_cv"]["lb_prb"] > report["cat_only"]["lb_prb"] + 0.10
    assert report["oof_cv"]["lb_prb"] > report["default_params"]["lb_prb"] + 0.05

    loaded_dict = json.loads(out_gate.read_text(encoding="utf-8"))
    assert set(loaded_dict.keys()) == set(c3_gate.BayesianInterleaveParams.__dataclass_fields__.keys())
    assert loaded_dict["w_cat_ll_deficit"] > 0.0 or loaded_dict["w_delta_ll_gen"] > 0.0

    queries = fit_mod.load_oof_queries([in_p])
    fold_ids = fit_mod.assign_cluster_folds(queries, n_folds=5)
    by_clu: dict[str, set[int]] = {}
    for q, fid in zip(queries, fold_ids.tolist(), strict=True):
        by_clu.setdefault(q.cluster, set()).add(fid)
    assert all(len(fs) == 1 for fs in by_clu.values())

    bundle, static, _, _ = _write_tiny_env(tmp_path / "load_check", ["CCCO", "CC(C)O"])
    (bundle / "artifacts/c3_gate.json").write_text(out_gate.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = PipelineConfig(
        stage1_kind="crossfit",
        c3_mode="online",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert assets.c3_bayesian_params_custom is True
    assert assets.c3_bayesian_params == c3_gate.BayesianInterleaveParams(**loaded_dict)


def test_red_team_fixes_pipeline_cfg_has_iso_and_orig_j_alignment(tmp_path: Path, monkeypatch) -> None:
    cfg_fp = PipelineConfig(c3_writer_preset="fp_balanced")
    assert cfg_fp.c3_writer_preset == "fp_balanced"
    cfg_def = PipelineConfig()
    assert cfg_def.c3_writer_preset == "auto"

    bench_mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")
    assert bench_mod.parse_args(["--tag", "t_def"]).writer_preset == "auto"
    assert bench_mod.parse_args(["--tag", "t_fp", "--writer-preset", "fp_balanced"]).writer_preset == "fp_balanced"

    adduct_names = ["[M+H]+", "[M-H]-"]
    scans = [
        {"adduct": "[M+H]+", "precursor_mz": 75.044, "ce": [20.0], "mz": [45.033, 57.033], "intensity": [1.0, 0.5]}
    ]
    q_fp = np.full(FP_BITS, 0.3, dtype=np.float32)
    seeds_ctx = {
        "analog_neighbors": [
            {
                "ref_key": "QTBSBXVTEAMEQO",
                "ref_smiles": "CC(=O)O",
                "ref_mz": np.array([45.033, 61.028], dtype=np.float32),
                "ref_w": np.array([1.0, 0.5], dtype=np.float32),
                "sim": 0.7,
                "adduct": "[M+H]+",
            }
        ]
    }
    seen_presets: list[str] = []
    orig_resolve = writer_decode.resolve_portfolio_preset

    def _spy_resolve(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        seen_presets.append(res)
        return res

    monkeypatch.setattr(writer_decode, "resolve_portfolio_preset", _spy_resolve)

    for fp_flag, expected_preset in ((False, "lib_only"), (True, "fp_balanced")):
        sub = tmp_path / f"cfg_v_{int(fp_flag)}"
        bundle, static, _, _ = _write_tiny_env(sub, ["CCCO", "CC(C)O"])
        w_model, w_vocab, _ = _tiny_writer(adduct_names, fp_cond=fp_flag, seed=31)
        torch.save(
            {
                "vocab": list(w_vocab.tokens),
                "config": w_model.config.__dict__,
                "model": w_model.state_dict(),
                "adduct_names": adduct_names,
                "recipe": {"use_synth": False},
            },
            bundle / "artifacts/c3_writer.pt",
        )
        cfg = PipelineConfig(
            stage1_kind="crossfit",
            c3_mode="online",
            c3_writer_ckpt="auto",
            c3_writer_draws=8,
            c3_writer_top_k=8,
            hidden_electron_shift="false",
        )
        assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
        assert assets.c3_online_engine is not None
        assert assets.c3_online_engine.extra_candidates_fn is not None
        seen_presets.clear()
        assets.c3_online_engine.extra_candidates_fn(
            {"scans": scans, "top_formulas": ["C3H6O2"], "query_fp_probs": q_fp},
            seeds_ctx,
        )
        assert seen_presets[-1] == expected_preset

    cat_k = ["C1", "C2", "C3"]
    cat_s = np.array([6.0, 5.2, 4.0], dtype=np.float64)
    cat_i = np.array([0.5, 0.0, -1.0], dtype=np.float64)
    gen_k = ["G1", "G2"]
    gen_s1 = np.array([5.0, 4.0], dtype=np.float64)
    gen_cr = np.array([0.2, 0.1], dtype=np.float64)
    gen_i = np.array([0.6, -0.5], dtype=np.float64)
    gen_an = np.array([0.1, 0.05], dtype=np.float64)
    p_ll = c3_gate.BayesianInterleaveParams(bias=-2.5, w_cat_ll_deficit=2.0, w_delta_ll_gen=1.5, ll_gen_ref=0.75)
    p_no_ll = c3_gate.BayesianInterleaveParams(bias=-2.5, w_cat_ll_deficit=0.0, w_delta_ll_gen=0.0, ll_gen_ref=0.75)
    r_no_iso_ll = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        cat_top1_ll_gen=-2.0,
        gen_ll_gen=np.array([2.5, 0.0]),
        has_iso=False,
        params=p_ll,
    )
    r_no_iso_base = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s,
        cat_i,
        gen_k,
        gen_s1,
        gen_cr,
        gen_i,
        gen_an,
        cat_top1_ll_gen=-2.0,
        gen_ll_gen=np.array([2.5, 0.0]),
        has_iso=False,
        params=p_no_ll,
    )
    assert r_no_iso_ll == r_no_iso_base

    fit_mod = _load_script("fit_c3_gate_v2", "scripts/crossfit/fit_c3_gate_v2.py")
    align_p = tmp_path / "align_oof.parquet"
    pl.DataFrame(
        [
            {
                "molecule_id": "M_ALIGN",
                "truth_key": "G_VALID",
                "stratum": "c3_np",
                "cluster": "CLU_A",
                "cat_keys": ["C1", "C2"],
                "cat_scores": [5.0, 4.0],
                "cat_iso": [0.0, -1.0],
                "cat_top1_ll_gen": -1.0,
                "c1_prob": 0.0,
                "gen_cands": json.dumps(
                    [
                        {"key": "", "s1": 9.0, "iso": 3.0, "iso_valid": True},
                        {"key": "G_INV", "s1": 8.0, "iso": 2.0, "iso_valid": False},
                        {"key": "G_VALID", "s1": 7.0, "iso": 1.5, "iso_valid": True},
                    ]
                ),
                "gen_ll_gen": [9.9, 8.8, 1.75],
            },
            {
                "molecule_id": "M_NO_ISO",
                "truth_key": "C1",
                "stratum": "c2",
                "cluster": "CLU_B",
                "cat_keys": ["C1", "C2"],
                "cat_scores": [5.0, 4.0],
                "cat_iso": [0.0, -1.0],
                "cat_top1_ll_gen": -2.0,
                "c1_prob": 0.0,
                "has_iso": False,
                "gen_cands": json.dumps([{"key": "G1", "s1": 7.0, "iso": 1.5, "iso_valid": False}]),
                "gen_ll_gen": [2.5],
            },
        ]
    ).write_parquet(align_p)
    qs = fit_mod.load_oof_queries([align_p])
    q_align = qs[0]
    assert q_align.gen_keys == ["G_INV", "G_VALID"]
    assert q_align.gen_ll_gen is not None
    assert np.isnan(q_align.gen_ll_gen[0])
    assert q_align.gen_ll_gen[1] == pytest.approx(1.75)

    q_no_iso = qs[1]
    assert q_no_iso.has_iso is False
    pq_no_iso = fit_mod.prepare_query(q_no_iso, p_ll, max_inject=12)
    assert pq_no_iso.has_ref_ll is False
    assert pq_no_iso.has_delta_ll is False
    assert pq_no_iso.ll_deficit == 0.0
    assert pq_no_iso.delta_ll_gen == 0.0


def test_zero_comments_and_zero_docstrings_in_leap4_files() -> None:
    repo = Path(__file__).resolve().parents[2]
    targets = [
        repo / "src/casmi/models/writer/decode.py",
        repo / "src/casmi/pipeline/crossfit/c3_gate.py",
        repo / "src/casmi/pipeline/crossfit/c3_online.py",
        repo / "src/casmi/pipeline/crossfit/inference.py",
        repo / "src/casmi/pipeline/crossfit/pipeline_cfg.py",
        repo / "scripts/crossfit/eval_c3_online_bench_f0.py",
        repo / "scripts/crossfit/fit_c3_gate_v2.py",
        repo / "tests/pipeline/test_c3_fix_v2.py",
        repo / "tests/pipeline/test_c3_gate_llgen.py",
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
