from __future__ import annotations

import importlib.util
import sys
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
    WriterDecodeWorkspace,
    build_evidence_rows,
    decode_portfolio,
    make_analog_seed,
    make_extra_candidates_fn,
    resolve_portfolio_preset,
)
from casmi.models.writer.model import AnalogWriter, WriterConfig
from casmi.models.writer.vocab import Vocab
from casmi.pipeline.crossfit import c3_gate, c3_online, c3_site_score, catalogue, scorer
from casmi.pipeline.crossfit import inference as cf_inf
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


def _tiny_writer(adduct_names: list[str], *, context: int = 2, max_len: int = 32, seed: int = 13):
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
    )
    torch.manual_seed(seed)
    model = AnalogWriter(cfg, vocab).eval()
    return model, vocab, adduct_vocab


def _write_tiny_crossfit_env(root: Path, smis: list[str]):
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
    torch.manual_seed(5)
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


def test_ll_gen_gate_passes_high_r_slate_absent_bags(tmp_path: Path, monkeypatch) -> None:
    assert c3_online.should_run_c3(
        0.1, 5.5, cat_top1_ll_gen=0.2, gate_c1_max=0.75, gate_iso_max=2.0, gate_ll_gen_max=0.75, gate_iso_metric="ll_gen"
    ) is True
    assert c3_online.should_run_c3(
        0.1, 5.5, cat_top1_ll_gen=0.2, gate_c1_max=0.75, gate_iso_max=2.0, gate_ll_gen_max=0.75, gate_iso_metric="score"
    ) is False
    assert c3_online.should_run_c3(
        0.1, 5.5, cat_top1_ll_gen=1.2, gate_c1_max=0.75, gate_iso_max=2.0, gate_ll_gen_max=0.75, gate_iso_metric="ll_gen"
    ) is False
    assert c3_online.should_run_c3(
        0.1, 5.5, cat_top1_ll_gen=None, gate_c1_max=0.75, gate_iso_max=2.0, gate_ll_gen_max=0.75, gate_iso_metric="ll_gen"
    ) is False
    assert c3_online.should_run_c3(
        0.85, -1.0, cat_top1_ll_gen=-2.0, gate_c1_max=0.75, gate_iso_max=2.0, gate_ll_gen_max=0.75, gate_iso_metric="ll_gen"
    ) is False

    for bad_kw in (
        {"c3_gate_iso_metric": "invalid"},
        {"c3_gate_ll_gen_max": float("nan")},
        {"c3_writer_preset": "unknown"},
        {"c3_writer_max_formulas": 0},
    ):
        with pytest.raises(ValueError):
            PipelineConfig(**bad_kw)

    default_cfg = PipelineConfig()
    assert default_cfg.c3_gate_iso_metric == "ll_gen"
    assert default_cfg.c3_gate_ll_gen_max == pytest.approx(0.75)
    assert default_cfg.c3_writer_preset == "auto"
    assert default_cfg.c3_writer_max_formulas == 2

    bundle, static, _, _ = _write_tiny_crossfit_env(tmp_path, ["CCCO", "CC(C)O", "CCOC"])
    (bundle / "artifacts/isophys.pt").write_bytes(b"stub")
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score"])
    novel_smi = "c1ccc2ccccc2c1"

    monkeypatch.setattr(
        iso_score_mod,
        "load_isophys_checkpoint",
        lambda path, device, use_ema=True: SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
    )

    def _fake_iso_v42(model, raw_bags, smis_list, device, **kw):
        out = []
        for bag, smis in zip(raw_bags, smis_list, strict=True):
            is_conf = len(bag) > 0 and float(bag[0]["mz"][0]) > 29.5
            n_s = len(smis)
            if is_conf:
                scores = np.full(n_s, 6.2, dtype=np.float32)
                ll_gen = np.full(n_s, 1.4, dtype=np.float32)
            else:
                scores = np.array([7.5 if s == novel_smi else 5.5 for s in smis], dtype=np.float32)
                ll_gen = np.array([2.0 if s == novel_smi else 0.15 for s in smis], dtype=np.float32)
            out.append({"score": scores, "ll_gen": ll_gen, "valid": np.ones(n_s, dtype=np.bool_)})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso_v42)

    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_ABSENT_HIGH_RSLATE",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [28.05, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q_CONF_LLGEN",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [30.05, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
        ]
    )

    cfg_ll = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        w_iso=1.0,
        w_bag=0.25,
        c3_mode="online",
        c3_gate_iso_metric="ll_gen",
        c3_gate_ll_gen_max=0.75,
        c3_gate_iso_max=2.0,
        c3_max_iso_cands=8,
        hidden_electron_shift="false",
    )
    assets_ll = InferenceAssets.load(bundle, static, cfg_ll, device_name="cpu", strict=True)
    assert assets_ll.c3_online_engine is not None
    assets_ll.c3_online_engine.extra_candidates_fn = lambda b, s: [{"smiles": novel_smi, "route": "c3_writer", "pms3": 0.0}]
    res_ll = predict_dataframe(q_df, assets_ll, cfg_ll, strict=True)
    assert res_ll.report["c3_online_stats"]["n_gated"] == 1
    assert res_ll.report["c3_online_stats"]["n_skipped_iso"] == 1

    cfg_sc = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        w_iso=1.0,
        w_bag=0.25,
        c3_mode="online",
        c3_gate_iso_metric="score",
        c3_gate_iso_max=2.0,
        c3_max_iso_cands=8,
        hidden_electron_shift="false",
    )
    assets_sc = InferenceAssets.load(bundle, static, cfg_sc, device_name="cpu", strict=True)
    assert assets_sc.c3_online_engine is not None
    assets_sc.c3_online_engine.extra_candidates_fn = lambda b, s: [{"smiles": novel_smi, "route": "c3_writer", "pms3": 0.0}]
    res_sc = predict_dataframe(q_df, assets_sc, cfg_sc, strict=True)
    assert res_sc.report["c3_online_stats"]["n_gated"] == 0
    assert res_sc.report["c3_online_stats"]["n_skipped_iso"] == 2


def test_writer_lib_only_preset_sync_stride_and_workspace_reuse(tmp_path: Path, monkeypatch) -> None:
    names, temps, kinds = PORTFOLIO_PRESETS["lib_only"]
    assert len(names) == 4
    assert temps == (0.90, 1.00, 1.10, 1.05)
    assert kinds == ("lib", "lib", "lib", "blind")
    assert all(not k.startswith("db") for k in kinds)

    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=True, has_db=True, trained_db=False) == "lib_only"
    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=True, has_db=True, trained_db=True) == "v2"
    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=False, has_db=False, trained_db=False) == "blind"
    assert resolve_portfolio_preset("v2", context_slots=4, has_lib=True, has_db=True, trained_db=False) == "v2"
    assert resolve_portfolio_preset("lib_only", context_slots=4, has_lib=True, has_db=True, trained_db=True) == "lib_only"

    adduct_names = ["[M+H]+", "[M-H]-", "[M+Na]+"]
    model, vocab, adduct_vocab = _tiny_writer(adduct_names, context=2, max_len=28, seed=17)
    ckpt_p = tmp_path / "writer_nosynth.pt"
    torch.save(
        {
            "vocab": list(vocab.tokens),
            "config": model.config.__dict__,
            "model": model.state_dict(),
            "recipe": {"use_synth": False},
        },
        ckpt_p,
    )

    seen_kinds: list[str] = []
    orig_build_ctx = writer_decode.build_context_rows

    def _spy_build_ctx(*args, **kwargs):
        seen_kinds.append(str(kwargs.get("slice_kind", "lib")))
        return orig_build_ctx(*args, **kwargs)

    monkeypatch.setattr(writer_decode, "build_context_rows", _spy_build_ctx)

    provider = WriterCandidateProvider.from_checkpoint(
        ckpt_p,
        adduct_vocab,
        device="cpu",
        preset="auto",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        seed=9,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert provider.trained_db is False

    scans = [
        {"adduct": "[M+H]+", "precursor_mz": 75.044, "ce": [20.0], "mz": [45.033, 57.033], "intensity": [1.0, 0.5]}
    ]
    seed_lib = make_analog_seed("CC(=O)O", np.array([45.033, 61.028]), np.array([1.0, 0.5]), sim=0.72, carrier=0, kind=0.0)
    seed_db = make_analog_seed("COC(=O)C", np.array([45.033, 57.033]), np.array([0.9, 0.4]), sim=0.60, carrier=0, kind=1.0)
    assert seed_lib is not None and seed_db is not None

    ws_inits = 0
    orig_ws_init = WriterDecodeWorkspace.__init__

    def _spy_ws_init(self, *args, **kwargs):
        nonlocal ws_inits
        ws_inits += 1
        return orig_ws_init(self, *args, **kwargs)

    monkeypatch.setattr(WriterDecodeWorkspace, "__init__", _spy_ws_init)

    out_q1 = provider.generate_for_query(scans, ["C3H6O2", "C4H8O2"], spectral_analogs=[seed_lib], db_seeds=[seed_db])
    out_q2 = provider.generate_for_query(scans, ["C3H6O2", "C4H8O2"], spectral_analogs=[seed_lib], db_seeds=[seed_db])
    out_q3 = provider.generate_for_query(scans, ["C3H6O2", "C4H8O2"], spectral_analogs=[seed_lib], db_seeds=[seed_db])

    assert seen_kinds
    assert all(not k.startswith("db") for k in seen_kinds)
    assert set(seen_kinds) == {"lib", "blind"}
    assert ws_inits == 1
    assert len(provider._workspaces) == 1
    assert out_q1 == out_q2 == out_q3

    formulas = np.stack([formula_vector(parse_formula("C3H6O2")), formula_vector(parse_formula("C4H8O2"))], axis=0)
    ev = build_evidence_rows([scans, scans], formulas, adduct_vocab, model.config)
    ad_carrier = adduct_carrier_table(adduct_vocab.names)
    fresh = decode_portfolio(
        model,
        vocab,
        ev,
        formulas,
        ad_carrier,
        spectral_analogs=[[seed_lib], [seed_lib]],
        db_seeds=[[seed_db], [seed_db]],
        preset="lib_only",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        seed=9,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
        workspace_cache=None,
    )
    merged_fresh: dict[str, object] = {}
    for cands in fresh:
        for c in cands:
            prev = merged_fresh.get(c.key)
            if prev is None or (c.count, c.logp) > (prev.count, prev.logp):
                merged_fresh[c.key] = c
    expected_fresh = sorted(merged_fresh.values(), key=lambda c: (-c.count, -c.logp, c.key))[:16]
    assert out_q1 == expected_fresh

    counts_t = torch.as_tensor(formulas[:1])
    mem, msk = model.encode_formula(counts_t)
    ws_1 = WriterDecodeWorkspace(
        model,
        vocab,
        mem,
        msk,
        model.token_atoms,
        width=6,
        length=model.config.max_len,
        fp32=True,
        strict_smiles="constrained",
        use_compile=False,
        use_cuda_graph=False,
    )
    ws_8 = WriterDecodeWorkspace(
        model,
        vocab,
        mem,
        msk,
        model.token_atoms,
        width=6,
        length=model.config.max_len,
        fp32=True,
        strict_smiles="constrained",
        use_compile=False,
        use_cuda_graph=False,
    )
    checks_1 = 0
    checks_8 = 0
    orig_ef_1 = ws_1._enough_finished
    orig_ef_8 = ws_8._enough_finished

    def _cnt_1(frac):
        nonlocal checks_1
        checks_1 += 1
        return orig_ef_1(frac)

    def _cnt_8(frac):
        nonlocal checks_8
        checks_8 += 1
        return orig_ef_8(frac)

    ws_1._enough_finished = _cnt_1
    ws_8._enough_finished = _cnt_8

    ws_1.seed(42)
    ids_1, sc_1, done_1 = ws_1.sample_rounds(
        model.heavy(counts_t), 1, hydrogens=counts_t[:, writer_decode.I_H].to(torch.int32), early_exit_frac=1.0, check_every=1
    )
    ws_8.seed(42)
    ids_8, sc_8, done_8 = ws_8.sample_rounds(
        model.heavy(counts_t), 1, hydrogens=counts_t[:, writer_decode.I_H].to(torch.int32), early_exit_frac=1.0, check_every=8
    )
    assert torch.equal(done_1, done_8)
    assert torch.allclose(sc_1, sc_8, atol=1e-6)
    smis_1 = [vocab.decode(row) for row in ids_1[0].tolist()]
    smis_8 = [vocab.decode(row) for row in ids_8[0].tolist()]
    assert smis_1 == smis_8
    assert checks_8 < checks_1
    assert checks_8 <= max(1, (checks_1 + 7) // 8)
    ws_1.close()
    ws_8.close()
    provider.clear_workspaces()
    assert provider._workspaces == {}

    bench_mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")
    args = bench_mod.parse_args(["--tag", "t_v2"])
    assert args.writer_preset == "auto"
    assert args.writer_max_formulas == 2


def test_bayesian_scale_matching_and_joint_slate_delta_iso(tmp_path: Path, monkeypatch) -> None:
    base_cat = np.array([8.0, 5.5, 4.0, 2.0], dtype=np.float64)
    iso_cat = np.array([-1.0, -2.0, -2.5, -3.5], dtype=np.float64)
    an_cat = np.array([0.25, 0.15, 0.10, 0.05], dtype=np.float64)
    cat_k = ["C1", "C2", "C3", "C4"]
    gen_k = ["G1", "G2", "G3"]
    gen_s1 = np.array([9.0, 7.5, 6.0], dtype=np.float64)
    gen_cr = np.array([1.2, 0.8, 0.3], dtype=np.float64)
    gen_iso = np.array([0.8, -0.5, -1.5], dtype=np.float64)
    gen_an = np.array([0.35, 0.20, 0.10], dtype=np.float64)
    gen_pm = np.array([0.4, 0.1, 0.0], dtype=np.float64)
    gen_pr = np.array([0.5, 0.2, 0.0], dtype=np.float64)

    cat_s_4 = 1.0 * base_cat + 4.0 * iso_cat + 24.0 * an_cat
    cat_s_1 = 0.25 * base_cat + 1.0 * iso_cat + 6.0 * an_cat

    p_def = c3_gate.DEFAULT_BAYESIAN_INTERLEAVE
    assert c3_gate.scale_bayesian_params(p_def, w_bag=1.0, w_iso=4.0, w_an=24.0) == p_def

    p_1 = c3_gate.scale_bayesian_params(p_def, w_bag=0.25, w_iso=1.0, w_an=6.0)
    assert p_1.temp_cat == pytest.approx(0.75)
    assert p_1.temp_gen == pytest.approx(0.75)
    assert p_1.w_iso_rank == pytest.approx(1.0)
    assert p_1.margin_scale == pytest.approx(4.0)

    probs_4 = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s_4,
        iso_cat,
        gen_k,
        gen_s1,
        gen_cr,
        gen_iso,
        gen_an,
        gen_pms3=gen_pm,
        gen_prior=gen_pr,
        c1_prob=0.05,
        cat_top1_prior=0.3,
        params=p_def,
    )
    probs_1 = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s_1,
        iso_cat,
        gen_k,
        gen_s1,
        gen_cr,
        gen_iso,
        gen_an,
        gen_pms3=gen_pm,
        gen_prior=gen_pr,
        c1_prob=0.05,
        cat_top1_prior=0.3,
        params=p_1,
    )
    assert [k for k, _ in probs_1] == [k for k, _ in probs_4]
    np.testing.assert_allclose([p for _, p in probs_1], [p for _, p in probs_4], rtol=1e-12, atol=1e-12)

    nt = 1.25
    p_nt = c3_gate.scale_bayesian_params(p_def, w_bag=0.25, w_iso=1.0, w_an=6.0, neural_temp=nt)
    assert p_nt.temp_cat == pytest.approx(1.0 / nt)
    probs_nt = dict(
        c3_gate.interleave_c3_bayesian_probs(
            cat_k,
            cat_s_1,
            iso_cat,
            gen_k,
            gen_s1,
            gen_cr,
            gen_iso,
            gen_an,
            params=p_nt,
        )
    )
    z_ref = (cat_s_1 - float(cat_s_1.max())) * nt
    q_ref = np.exp(z_ref) / float(np.exp(z_ref).sum())
    assert (probs_nt["C1"] / probs_nt["C2"]) == pytest.approx(float(q_ref[0] / q_ref[1]), rel=1e-10)

    cat_s_uncert = np.array([2.0, 1.9, 1.8, 1.7], dtype=np.float64)
    probs_biased = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s_uncert,
        np.array([4.5, 3.0, 2.0, 1.0]),
        gen_k,
        gen_s1,
        gen_cr,
        np.array([2.5, 0.2, -0.5]),
        gen_an,
        params=p_1,
    )
    probs_joint = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s_uncert,
        np.array([4.5, 3.0, 2.0, 1.0]),
        gen_k,
        gen_s1,
        gen_cr,
        np.array([2.5, 0.2, -0.5]),
        gen_an,
        cat_anchor_iso_joint=0.5,
        params=p_1,
    )
    probs_joint_shifted = c3_gate.interleave_c3_bayesian_probs(
        cat_k,
        cat_s_uncert,
        np.array([4.5, 3.0, 2.0, 1.0]),
        gen_k,
        gen_s1,
        gen_cr,
        np.array([2.5 + 3.0, 0.2 + 3.0, -0.5 + 3.0]),
        gen_an,
        cat_anchor_iso_joint=0.5 + 3.0,
        params=p_1,
    )
    assert probs_biased[0][0] == "C1"
    assert probs_joint[0][0] == "G1"
    assert dict(probs_joint)["G1"] > dict(probs_biased)["G1"] * 5.0
    assert [k for k, _ in probs_joint] == [k for k, _ in probs_joint_shifted]
    np.testing.assert_allclose(
        [p for _, p in probs_joint], [p for _, p in probs_joint_shifted], rtol=1e-12, atol=1e-12
    )

    _, _, store_dir, cat_dir = _write_tiny_crossfit_env(tmp_path / "slate", ["CCCO", "CC(C)O", "CCOC"])
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score"])

    def _spy_iso(model, raw_bags, smis_list, device, **kw):
        out = []
        for smis in smis_list:
            vals = [1.5 if s == "CCCCO" else (0.5 if s == "CCCO" else (3.5 if s == "CC(C)O" else -0.5)) for s in smis]
            out.append({"score": np.asarray(vals, dtype=np.float32), "valid": np.ones(len(vals), dtype=np.bool_)})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso)
    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        isophys_model=SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
    )
    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        max_iso_cands=8,
        workers=1,
        extra_candidates_fn=lambda b, s: [{"smiles": "CCCCO", "route": "c3_writer", "pms3": 0.0}],
    )
    but_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    cands_out, _ = engine.generate_and_score(
        ["Q_J"],
        {"Q_J": [{"mz": np.array([41.04]), "intensity": np.array([1.0]), "precursor_mz": but_mass + PROTON, "adduct": "[M+H]+"}]},
        {"Q_J": but_mass},
        cat_top_smis_by_mid={"Q_J": ["CCCO", "CC(C)O"]},
        cat_keys_by_mid={"Q_J": {_mk("CCCO"), _mk("CC(C)O")}},
        strict=True,
    )
    assert len(cands_out["Q_J"]) >= 1
    by_s = {r["smiles"]: r for r in cands_out["Q_J"]}
    assert "CCCCO" in by_s
    assert all(r["cat_anchor_iso_joint"] == pytest.approx(0.5) for r in cands_out["Q_J"])

    def _spy_iso_invalid_r1(model, raw_bags, smis_list, device, **kw):
        out = []
        for smis in smis_list:
            vals = [1.5 if s == "CCCCO" else (0.5 if s == "CCCO" else 3.5) for s in smis]
            valid = [s != "CCCO" for s in smis]
            out.append({"score": np.asarray(vals, dtype=np.float32), "valid": np.asarray(valid, dtype=np.bool_)})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso_invalid_r1)
    cands_inv, _ = engine.generate_and_score(
        ["Q_J"],
        {"Q_J": [{"mz": np.array([41.04]), "intensity": np.array([1.0]), "precursor_mz": but_mass + PROTON, "adduct": "[M+H]+"}]},
        {"Q_J": but_mass},
        cat_top_smis_by_mid={"Q_J": ["CCCO", "CC(C)O"]},
        cat_keys_by_mid={"Q_J": {_mk("CCCO"), _mk("CC(C)O")}},
        strict=True,
    )
    assert all("cat_anchor_iso_joint" not in r for r in cands_inv["Q_J"])

    bundle_g, static_g, _, _ = _write_tiny_crossfit_env(tmp_path / "custom_gate", ["CCCO", "CC(C)O"])
    custom_gate_p = bundle_g / "artifacts/c3_gate.json"
    custom_gate_p.write_text('{"temp_cat": 2.5, "temp_gen": 2.5}\n', encoding="utf-8")
    cfg_custom = PipelineConfig(
        stage1_kind="crossfit",
        w_bag=0.25,
        w_iso=1.0,
        w_an=6.0,
        c3_mode="online",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )
    assets_custom = InferenceAssets.load(bundle_g, static_g, cfg_custom, device_name="cpu", strict=True)
    assert assets_custom.c3_bayesian_params_custom is True
    assert assets_custom.c3_bayesian_params.temp_cat == pytest.approx(2.5)
    assert assets_custom.c3_bayesian_params.temp_gen == pytest.approx(2.5)
    assert cf_inf._resolve_bayesian_params(assets_custom, PipelineConfig(w_bag=1.0, w_iso=4.0)).temp_cat == pytest.approx(2.5)

    custom_gate_p.unlink()
    assets_auto = InferenceAssets.load(bundle_g, static_g, cfg_custom, device_name="cpu", strict=True)
    assert assets_auto.c3_bayesian_params_custom is False
    assert assets_auto.c3_bayesian_params.temp_cat == pytest.approx(0.75)
    assert assets_auto.c3_bayesian_params.temp_gen == pytest.approx(0.75)
    assert assets_auto.c3_bayesian_params.w_iso_rank == pytest.approx(1.0)
    assert assets_auto.c3_bayesian_params.margin_scale == pytest.approx(4.0)

    cfg_no_iso = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=False,
        w_bag=0.25,
        w_iso=4.0,
        c3_mode="online",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )
    p_no_iso = cf_inf._resolve_bayesian_params(assets_auto, cfg_no_iso)
    assert p_no_iso.temp_cat == pytest.approx(0.75)
    assert p_no_iso.margin_scale == pytest.approx(4.0)

    cfg_a4 = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        w_bag=1.0,
        w_iso=4.0,
        c3_mode="online",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )
    assert cf_inf._resolve_bayesian_params(assets_auto, cfg_a4) == c3_gate.DEFAULT_BAYESIAN_INTERLEAVE

    assets_auto.c1_gate_model = SimpleNamespace(neural_temp=1.25)
    cfg_with_c1 = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        use_c1_gate=True,
        w_bag=0.25,
        w_iso=1.0,
        c3_mode="online",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )
    cfg_without_c1 = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        use_c1_gate=False,
        w_bag=0.25,
        w_iso=1.0,
        c3_mode="online",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )
    assert cf_inf._resolve_bayesian_params(assets_auto, cfg_with_c1).temp_cat == pytest.approx(0.8)
    assert cf_inf._resolve_bayesian_params(assets_auto, cfg_without_c1).temp_cat == pytest.approx(0.75)


def test_dual_polarity_writer_analog_lookup_and_make_extra_fn() -> None:
    adduct_vocab = AdductVocab(["[M+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M+Cl]-"])
    smi_both = "CC(=O)O"
    rk_both = _mk(smi_both)
    smi_pos_only = "CCO"
    rk_pos_only = _mk(smi_pos_only)

    pos_mz = np.linspace(30.0, 120.0, 10, dtype=np.float32)
    pos_in = np.linspace(0.1, 1.0, 10, dtype=np.float32)
    pos_only_mz = np.array([31.02, 45.03], dtype=np.float32)
    pos_only_in = np.array([0.5, 1.0], dtype=np.float32)
    neg_mz = np.array([41.0, 59.01, 71.0, 89.0], dtype=np.float32)
    neg_in = np.array([0.2, 1.0, 0.4, 0.8], dtype=np.float32)

    fake_an = SimpleNamespace(
        ref_smiles={rk_both: smi_both, rk_pos_only: smi_pos_only},
        by_pol={
            1: SimpleNamespace(
                keys=[rk_both, rk_pos_only],
                ik14s=[rk_both, rk_pos_only],
                adducts=["[M+H]+", "[M+H]+"],
                row_ids=np.array([0, 1], dtype=np.int64),
                off=np.array([0, 10, 12], dtype=np.int64),
                mz=np.concatenate([pos_mz, pos_only_mz]),
                inten=np.concatenate([pos_in, pos_only_in]),
            ),
            -1: SimpleNamespace(
                keys=[rk_both],
                ik14s=[rk_both],
                adducts=["[M-H]-"],
                row_ids=np.array([2], dtype=np.int64),
                off=np.array([0, 4], dtype=np.int64),
                mz=neg_mz,
                inten=neg_in,
            ),
        },
    )

    lookup = cf_inf._build_writer_analog_lookup(fake_an, adduct_vocab)
    assert lookup is not None

    got_neg = lookup(rk_both, True)
    assert got_neg is not None
    assert got_neg["adduct"] == "[M-H]-"
    assert got_neg["carrier"] == 3
    assert len(got_neg["mz"]) == 4
    np.testing.assert_allclose(got_neg["mz"], neg_mz)

    got_pos = lookup(rk_both, False)
    assert got_pos is not None
    assert got_pos["adduct"] == "[M+H]+"
    assert got_pos["carrier"] == 0
    assert len(got_pos["mz"]) == 10

    got_fb = lookup(rk_pos_only, True)
    assert got_fb is not None
    assert got_fb["adduct"] == "[M+H]+"
    assert len(got_fb["mz"]) == 2

    got_legacy = lookup(rk_both)
    assert got_legacy is not None
    assert len(got_legacy["mz"]) == 10

    bench_mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")
    bench_lookup = bench_mod.build_analog_lookup(fake_an, adduct_vocab)
    assert bench_lookup is not None
    got_bench_neg = bench_lookup(rk_both, True)
    assert got_bench_neg is not None and got_bench_neg["adduct"] == "[M-H]-" and len(got_bench_neg["mz"]) == 4

    seen_calls: list[dict] = []
    ad_carrier = adduct_carrier_table(adduct_vocab.names)

    class _SpyProvider:
        def __init__(self):
            self.adduct_carrier = ad_carrier
            self.adduct_vocab = adduct_vocab

        def __call__(self, **kwargs):
            seen_calls.append(kwargs)
            return []

    extra_fn = make_extra_candidates_fn(_SpyProvider(), analog_lookup=lookup, max_formulas=2)
    bag_neg = {
        "molecule_id": "Q_NEG",
        "scans": [{"adduct": "[M-H]-", "precursor_mz": 73.029, "mz": [41.0, 59.01], "intensity": [0.5, 1.0]}],
        "top_formulas": ["C3H6O2", "C4H8O2", "C5H10O2"],
    }
    seeds_neg = {
        "analog_neighbors": [{"ref_key": rk_both, "ref_smiles": smi_both, "sim_joint": 0.75}],
        "spec_seeds": [],
        "exclude_keys": set(),
    }
    extra_fn(bag_neg, seeds_neg)
    assert len(seen_calls) == 1
    assert len(seen_calls[0]["target_formulas"]) == 2
    assert len(seen_calls[0]["spectral_analogs"]) == 1
    assert seen_calls[0]["spectral_analogs"][0].carrier == 3
    assert len(seen_calls[0]["spectral_analogs"][0].mz) == 4

    seen_calls.clear()
    extra_legacy = make_extra_candidates_fn(
        _SpyProvider(),
        analog_lookup=lambda k: {"smiles": smi_both, "mz": neg_mz, "w": neg_in, "adduct": "[M-H]-", "carrier": 3}
        if k == rk_both
        else None,
    )
    extra_legacy(bag_neg, seeds_neg)
    assert len(seen_calls) == 1
    assert seen_calls[0]["spectral_analogs"][0].carrier == 3


def test_gmove_route_group_writer_quota_and_cat_key_exclusion(tmp_path: Path) -> None:
    assert c3_site_score.route_group("gmove:CH2") == "iso"
    assert c3_site_score.route_group("gmove:CH2") == c3_site_score.route_group("pcmove:CH2")
    assert c3_site_score.route_group("gmove:CH2") == c3_site_score.route_group("move:CH2")

    quota_dict = dict(c3_site_score._GROUP_QUOTA_ORDER)
    assert quota_dict["c3_writer"] == 24

    prefixes = ["pms3:a", "pc1:a", "c3_writer", "pc2:a+b", "spec:a", "dcouple:a", "pcmove:a", "gmove:CH2"]
    routes = [p for p in prefixes for _ in range(25)]
    scores = np.array([50.0 - 0.1 * i for i in range(len(routes))], dtype=np.float64)
    w_start = 2 * 25
    scores[w_start : w_start + 25] = np.array([-10.0 - 0.1 * i for i in range(25)], dtype=np.float64)
    sel = c3_site_score.select_stratified_topk(scores, routes, max_gen=56, min_per_group=18)
    assert len(sel) == 56
    grps = {c3_site_score.route_group(routes[i]) for i in sel.tolist()}
    assert "gmove" not in grps
    assert "iso" in grps
    n_writer = sum(1 for i in sel.tolist() if c3_site_score.route_group(routes[i]) == "c3_writer")
    assert n_writer >= 6

    _, _, store_dir, cat_dir = _write_tiny_crossfit_env(tmp_path / "cat_excl", ["CCCO", "CC(C)O", "CCOC"])
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
    )
    seen_excls: list[set[str]] = []

    def _spy_extra(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        excl = set(seeds_ctx.get("exclude_keys") or ())
        seen_excls.append(excl)
        pool = ["CCCO", "CC(C)O", "CCCCO"]
        return [{"smiles": s, "route": "c3_writer", "pms3": 0.0} for s in pool if _mk(s) not in excl][:1]

    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        max_iso_cands=8,
        workers=1,
        extra_candidates_fn=_spy_extra,
    )
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    cat_keys = {_mk("CCCO"), _mk("CC(C)O")}

    out_serving, _ = engine.generate_and_score(
        ["Q_SERVE"],
        {"Q_SERVE": []},
        {"Q_SERVE": prop_mass},
        cat_keys_by_mid={"Q_SERVE": cat_keys},
        strict=True,
    )
    assert cat_keys.issubset(seen_excls[-1])
    assert [r["smiles"] for r in out_serving["Q_SERVE"]] == ["CCCCO"]

    out_bench, _ = engine.generate_and_score(
        ["Q_BENCH"],
        {"Q_BENCH": []},
        {"Q_BENCH": prop_mass},
        strict=True,
    )
    assert seen_excls[-1] == set()
    assert [r["smiles"] for r in out_bench["Q_BENCH"]] == ["CCCO"]


def test_stage_gpu_clears_writer_workspaces_before_offload_and_empty_cache(tmp_path: Path, monkeypatch) -> None:
    adduct_names = ["[M+H]+", "[M-H]-", "[M+Na]+"]
    model, vocab, adduct_vocab = _tiny_writer(adduct_names, context=2, max_len=28, seed=29)
    provider = WriterCandidateProvider(
        model,
        vocab,
        adduct_vocab,
        preset="lib_only",
        draws_per_slice=4,
        width=4,
        max_candidates=8,
        seed=5,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    extra_fn = make_extra_candidates_fn(provider, max_formulas=2, max_candidates=8)
    assert callable(getattr(extra_fn, "clear_workspaces", None))

    events: list[str] = []
    orig_clear = provider.clear_workspaces

    def _spy_clear() -> None:
        events.append(f"clear_workspaces:{len(provider._workspaces)}")
        orig_clear()

    provider.clear_workspaces = _spy_clear
    extra_fn.clear_workspaces = _spy_clear

    class _DummyModel:
        def to(self, dev):
            events.append(f"model_to:{dev.type}")
            return self

    monkeypatch.setattr(c3_online, "_clear_cuda_cache", lambda dev: events.append(f"empty_cache:{dev.type}"))

    _, _, store_dir, cat_dir = _write_tiny_crossfit_env(tmp_path / "ws_clear", ["CCCO", "CC(C)O", "CCOC"])
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
    )
    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        max_iso_cands=8,
        workers=1,
        extra_candidates_fn=extra_fn,
        extra_candidates_model=_DummyModel(),
    )
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    scans = [{"adduct": "[M+H]+", "precursor_mz": prop_mass + PROTON, "mz": [43.02, 59.05], "intensity": [0.7, 1.0]}]
    engine.generate_and_score(
        ["Q1"],
        {"Q1": scans},
        {"Q1": prop_mass},
        cat_top_smis_by_mid={"Q1": ["CCCO"]},
        strict=True,
        stage_gpu=True,
    )
    assert provider._workspaces == {}
    assert any(ev.startswith("clear_workspaces:1") for ev in events)
    first_clear = next(idx for idx, ev in enumerate(events) if ev.startswith("clear_workspaces:1"))
    first_empty = next(idx for idx, ev in enumerate(events) if ev.startswith("empty_cache:"))
    assert first_clear < first_empty

    bench_mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")
    policy = bench_mod.SeedMaskPolicy(
        tan_cap=None,
        removed_keys=set(),
        per_mol_removed_keys={},
        truth_fp_skel={},
    )
    bench_events: list[str] = []

    class _FakeStageProvider:
        adduct_carrier = provider.adduct_carrier
        adduct_vocab = provider.adduct_vocab

        def __init__(self):
            self.model = SimpleNamespace(to=lambda dev: bench_events.append(f"bench_to:{dev.type}") or self)

        def clear_workspaces(self) -> None:
            bench_events.append("bench_clear_workspaces")

        def __call__(self, **kwargs):
            bench_events.append("bench_decode")
            return []

    fake_p = _FakeStageProvider()
    masked_extra = bench_mod.make_masked_writer_extra_fn(
        fake_p,
        policy,
        max_formulas=2,
        device=torch.device("cuda"),
        stage_gpu=True,
    )
    assert callable(getattr(masked_extra, "clear_workspaces", None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: bench_events.append("bench_empty_cache"))
    masked_extra(
        {"molecule_id": "Q1", "scans": scans, "top_formulas": ["C3H8O"], "cat_top_smiles": []},
        {"analog_neighbors": [], "spec_seeds": [], "exclude_keys": set()},
    )
    assert bench_events == [
        "bench_to:cuda",
        "bench_decode",
        "bench_clear_workspaces",
        "bench_to:cpu",
        "bench_empty_cache",
    ]


def test_unscored_top1_ll_gen_passes_iso_gate_and_oov_adduct_carrier_fallback(tmp_path: Path, monkeypatch) -> None:
    bundle, static, _, _ = _write_tiny_crossfit_env(tmp_path / "unscored_llgen", ["CCCO", "CC(C)O", "CCOC"])
    (bundle / "artifacts/isophys.pt").write_bytes(b"stub")
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score"])
    novel_smi = "c1ccc2ccccc2c1"

    monkeypatch.setattr(
        iso_score_mod,
        "load_isophys_checkpoint",
        lambda path, device, use_ema=True: SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
    )

    def _fake_crossfit_scores(*args, **kwargs):
        ids = np.array([0, 1, 2], dtype=np.int64)
        is_ext = np.zeros(3, dtype=np.bool_)
        base = np.array([10.0, 2.0, 1.0], dtype=np.float64)
        pr = np.zeros(3, dtype=np.float64)
        return base, pr, is_ext, ids

    monkeypatch.setattr(cf_inf, "_score_crossfit_candidates", _fake_crossfit_scores)

    def _fake_iso_high_llgen(model, raw_bags, smis_list, device, **kw):
        out = []
        for smis in smis_list:
            n_s = len(smis)
            if n_s == 1:
                out.append(
                    {
                        "score": np.array([6.0], dtype=np.float32),
                        "ll_gen": np.array([3.5], dtype=np.float32),
                        "valid": np.array([True], dtype=np.bool_),
                    }
                )
            else:
                out.append(
                    {
                        "score": np.full(n_s, 1.0, dtype=np.float32),
                        "ll_gen": np.full(n_s, 0.2, dtype=np.float32),
                        "valid": np.ones(n_s, dtype=np.bool_),
                    }
                )
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso_high_llgen)

    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        iso_topk=1,
        w_bag=1.0,
        w_iso=1.0,
        c3_mode="online",
        c3_gate_iso_metric="ll_gen",
        c3_gate_ll_gen_max=0.75,
        c3_gate_iso_max=2.0,
        c3_max_iso_cands=8,
        hidden_electron_shift="false",
    )
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert assets.c3_online_engine is not None
    assets.c3_online_engine.extra_candidates_fn = lambda b, s: [{"smiles": novel_smi, "route": "c3_writer", "pms3": 0.0}]

    orig_select = cf_inf._select_iso_topk
    monkeypatch.setattr(cf_inf, "_select_iso_topk", lambda *args, **kwargs: np.array([2], dtype=np.int64))
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_UNSCORED_TOP1",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [28.05, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    )
    res = predict_dataframe(q_df, assets, cfg, strict=True)
    monkeypatch.setattr(cf_inf, "_select_iso_topk", orig_select)
    assert res.report["c3_online_stats"]["n_gated"] == 1
    assert res.report["c3_online_stats"]["n_skipped_iso"] == 0

    bench_mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")
    small_vocab = AdductVocab(["[M+H]+", "[M-H]-"])
    smi = "CC(=O)O"
    rk = _mk(smi)
    fake_oov = SimpleNamespace(
        ref_smiles={rk: smi},
        by_pol={
            -1: SimpleNamespace(
                keys=[rk],
                ik14s=[rk],
                adducts=["[M+FA-H]-"],
                row_ids=np.array([0], dtype=np.int64),
                off=np.array([0, 3], dtype=np.int64),
                mz=np.array([41.0, 59.01, 105.02], dtype=np.float32),
                inten=np.array([0.3, 1.0, 0.5], dtype=np.float32),
            )
        },
    )
    bench_lookup = bench_mod.build_analog_lookup(fake_oov, small_vocab)
    inf_lookup = cf_inf._build_writer_analog_lookup(fake_oov, small_vocab)
    assert bench_lookup is not None and inf_lookup is not None
    got_b = bench_lookup(rk, True)
    got_i = inf_lookup(rk, True)
    assert got_b is not None and got_i is not None
    assert got_b["carrier"] == 3
    assert got_b["carrier"] == got_i["carrier"]


def test_c3_online_batched_writer_decode_and_workspace_retention(tmp_path: Path, monkeypatch) -> None:
    adduct_names = ["[M+H]+", "[M-H]-", "[M+Na]+"]
    model, vocab, adduct_vocab = _tiny_writer(adduct_names, context=2, max_len=28, seed=31)
    provider = WriterCandidateProvider(
        model,
        vocab,
        adduct_vocab,
        preset="lib_only",
        draws_per_slice=4,
        width=4,
        max_candidates=8,
        seed=11,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    raw_extra = make_extra_candidates_fn(provider, max_formulas=2, max_candidates=8)
    wrapped_extra = cf_inf._wrap_writer_cuda_graph_fallback(raw_extra, provider, torch.device("cpu"))

    batch_calls: list[tuple[int, int]] = []
    single_calls = 0
    orig_gen_batch = provider.generate_for_queries
    orig_gen_single = provider.generate_for_query

    def _spy_gen_batch(queries, *, batch_q=16):
        batch_calls.append((len(queries), int(batch_q)))
        return orig_gen_batch(queries, batch_q=batch_q)

    def _spy_gen_single(*args, **kwargs):
        nonlocal single_calls
        single_calls += 1
        return orig_gen_single(*args, **kwargs)

    monkeypatch.setattr(provider, "generate_for_queries", _spy_gen_batch)
    monkeypatch.setattr(provider, "generate_for_query", _spy_gen_single)

    _, _, store_dir, cat_dir = _write_tiny_crossfit_env(tmp_path / "batched_w", ["CCCO", "CC(C)O", "CCOC"])
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
    )
    mids = ["Q1", "Q2", "Q3", "Q4"]
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    scans = [{"adduct": "[M+H]+", "precursor_mz": prop_mass + PROTON, "mz": [43.02, 59.05], "intensity": [0.7, 1.0]}]
    q_scans = {m: scans for m in mids}
    q_mass = {m: prop_mass for m in mids}
    top_smis = {m: ["CCCO"] for m in mids}

    engine_batched = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=8,
        batch_size=16,
        workers=1,
        extra_candidates_fn=wrapped_extra,
        writer_batch_q=16,
    )
    out_batched, _ = engine_batched.generate_and_score(
        mids,
        q_scans,
        q_mass,
        cat_top_smis_by_mid=top_smis,
        strict=True,
        stage_gpu=False,
    )
    assert batch_calls == [(4, 16)]
    assert single_calls == 0
    for m in mids:
        assert len(out_batched.get(m, [])) >= 1
        assert all(r["smiles"] and r["key"] for r in out_batched[m])

    batch_calls.clear()
    engine_batched_q1 = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=8,
        batch_size=16,
        workers=1,
        extra_candidates_fn=wrapped_extra,
        writer_batch_q=1,
    )
    out_batched_q1, _ = engine_batched_q1.generate_and_score(
        mids,
        q_scans,
        q_mass,
        cat_top_smis_by_mid=top_smis,
        strict=True,
        stage_gpu=False,
    )
    assert batch_calls == [(4, 1)]
    assert single_calls == 0

    def _legacy_single_wrapper(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        return raw_extra(bag_ctx, seeds_ctx)

    engine_legacy = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=8,
        batch_size=16,
        workers=1,
        extra_candidates_fn=_legacy_single_wrapper,
    )
    out_legacy, _ = engine_legacy.generate_and_score(
        mids,
        q_scans,
        q_mass,
        cat_top_smis_by_mid=top_smis,
        strict=True,
        stage_gpu=False,
    )
    assert single_calls == 4
    for m in mids:
        assert [r["smiles"] for r in out_batched_q1.get(m, [])] == [r["smiles"] for r in out_legacy.get(m, [])]

    batch_calls.clear()
    engine_prov = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=8,
        batch_size=16,
        workers=1,
        extra_provider=provider,
        writer_batch_q=16,
    )
    engine_prov.generate_and_score(
        mids[:2],
        {m: scans for m in mids[:2]},
        {m: prop_mass for m in mids[:2]},
        cat_top_smis_by_mid={m: ["CCCO"] for m in mids[:2]},
        strict=True,
        stage_gpu=False,
    )
    assert batch_calls == [(2, 16)]

    oom_attempts: list[int] = []
    oom_clears = 0

    class _OomFallbackProvider:
        use_cuda_graph = True

        def clear_workspaces(self) -> None:
            nonlocal oom_clears
            oom_clears += 1

        def generate_for_queries(self, queries, *, batch_q=16):
            oom_attempts.append(int(batch_q))
            if int(batch_q) > 4:
                raise RuntimeError("CUDA out of memory")
            if self.use_cuda_graph:
                raise RuntimeError("CUDA graph capture failed")
            return [[{"smiles": "CCCCO", "route": "c3_writer"}] for _ in queries]

    oom_prov = _OomFallbackProvider()
    oom_res = c3_online._run_provider_generate_for_queries(
        oom_prov,
        [{"scans": scans, "target_formulas": ["C4H10O"]}],
        batch_q=16,
        device=torch.device("cpu"),
        cuda_graph_fallback=True,
    )
    assert oom_attempts == [16, 8, 4, 4]
    assert oom_clears == 3
    assert oom_prov.use_cuda_graph is False
    assert oom_res == [[{"smiles": "CCCCO", "route": "c3_writer"}]]

    ws_events: list[str] = []

    class _DummyCudaModel:
        def to(self, dev):
            ws_events.append(f"to:{dev.type}")
            return self

    class _RetainProvider:
        def clear_workspaces(self) -> None:
            ws_events.append("clear_ws")

        def generate_for_queries(self, queries, *, batch_q=16):
            ws_events.append(f"decode:{len(queries)}:{batch_q}")
            return [[{"smiles": "CCCCO", "route": "c3_writer", "writer_count": 2}] for _ in queries]

    monkeypatch.setattr(c3_online, "_cuda_can_retain_writer_ws", lambda dev: True)
    monkeypatch.setattr(c3_online, "_clear_cuda_cache", lambda dev: ws_events.append(f"empty:{dev.type}"))
    assets_cuda_sim = InferenceAssets(
        device=torch.device("cuda"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
    )
    engine_ret = c3_online.OnlineC3Engine(
        assets_cuda_sim,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=8,
        batch_size=2,
        workers=1,
        extra_provider=_RetainProvider(),
        extra_candidates_model=_DummyCudaModel(),
        writer_batch_q=16,
    )
    engine_ret.generate_and_score(
        mids,
        q_scans,
        q_mass,
        cat_top_smis_by_mid=top_smis,
        strict=True,
        stage_gpu=True,
    )
    decode_idxs = [i for i, e in enumerate(ws_events) if e.startswith("decode:")]
    assert len(decode_idxs) == 2
    between_decodes = ws_events[decode_idxs[0] : decode_idxs[1]]
    assert "clear_ws" not in between_decodes
    assert "to:cpu" not in between_decodes
    after_last_decode = ws_events[decode_idxs[1] :]
    assert "clear_ws" in after_last_decode
    assert "to:cpu" in after_last_decode

    oom_ws_events: list[str] = []
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score"])
    iso_calls = 0

    def _oom_once_iso(model, raw_bags, smis_list, device, **kw):
        nonlocal iso_calls
        iso_calls += 1
        if iso_calls == 1:
            raise RuntimeError("CUDA out of memory")
        return [
            {"score": np.ones(len(smis), dtype=np.float32), "valid": np.ones(len(smis), dtype=np.bool_)}
            for smis in smis_list
        ]

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _oom_once_iso)

    class _DummyCudaModel2:
        def to(self, dev):
            oom_ws_events.append(f"w_to:{dev.type}")
            return self

    class _RetainProvider2:
        def clear_workspaces(self) -> None:
            oom_ws_events.append("w_clear_ws")

        def generate_for_queries(self, queries, *, batch_q=16):
            oom_ws_events.append(f"w_decode:{len(queries)}")
            return [[{"smiles": "CCCCO", "route": "c3_writer", "writer_count": 2}] for _ in queries]

    assets_oom = InferenceAssets(
        device=torch.device("cuda"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        isophys_model=SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96), to=lambda dev: None),
    )
    engine_oom = c3_online.OnlineC3Engine(
        assets_oom,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=8,
        batch_size=2,
        workers=1,
        extra_provider=_RetainProvider2(),
        extra_candidates_model=_DummyCudaModel2(),
    )
    out_oom, _ = engine_oom.generate_and_score(
        mids,
        q_scans,
        q_mass,
        cat_top_smis_by_mid=top_smis,
        strict=True,
        stage_gpu=True,
    )
    assert iso_calls == 3
    assert "w_clear_ws" in oom_ws_events
    assert "w_to:cpu" in oom_ws_events
    assert len(out_oom) == 4


def test_c3_online_parallel_metric_keys_and_prior_batch_and_ens_u_precomputed(monkeypatch) -> None:
    import casmi.core.chem as core_chem
    from casmi.pipeline.crossfit import c3_prior

    def _forbid_disk_mk(*args, **kwargs):
        raise AssertionError("disk MetricKeys must not be instantiated")

    monkeypatch.setattr(core_chem, "MetricKeys", _forbid_disk_mk)
    base_smis = [f"{'C' * (i % 12 + 2)}{'O' if i % 3 == 0 else ''}" + ("C" * (i // 12)) for i in range(280)]
    unique_smis = list(dict.fromkeys(base_smis))
    while len(unique_smis) < 260:
        n = len(unique_smis)
        s = f"CC(C){'C' * (n % 20)}({ 'C' * ((n // 20) + 1) })O"
        if s not in unique_smis:
            unique_smis.append(s)

    local_cache: dict[str, str] = {}
    resolved = c3_online._resolve_canon_metric_keys(unique_smis, workers=2, cache=local_cache)
    assert len(resolved) == len(unique_smis)
    for smi in unique_smis[:10]:
        assert resolved[smi] == _mk(smi)

    bag_serve = __import__("casmi.models.inverse.bag.serve", fromlist=["serve"])
    bag_smi_score = __import__("casmi.models.inverse.bag.smiles_score", fromlist=["smiles_score"])

    prior_batch_calls: list[int] = []
    orig_prior_batch = c3_prior.score_chemical_priors_batch

    def _spy_prior_batch(smis, workers=0, pool=None):
        prior_batch_calls.append(len(smis))
        return orig_prior_batch(smis, workers=workers, pool=pool)

    monkeypatch.setattr(c3_prior, "score_chemical_priors_batch", _spy_prior_batch)

    seen_u_pre: list[object] = []

    def _spy_ens_score(models, spectra, scans, mass, s_lists, dev, *, workers=4, score_cross=True, stage_gpu=False, u_precomputed=None):
        seen_u_pre.append((score_cross, u_precomputed))
        return [np.ones(len(sl), dtype=np.float64) for sl in s_lists], [
            np.zeros(len(sl), dtype=np.float64) for sl in s_lists
        ]

    class _ToyBagM:
        def __init__(self, tag: float):
            self.cfg = SimpleNamespace(formula=False)
            self._tag = tag

    class _FakeSE:
        def __init__(self, model, dummy_mem, spectra, device, **kw):
            self.model = model
            self.pool = SimpleNamespace(shutdown=lambda wait=True: None)

        def encode_units(self, scans_arr, mass_arr):
            n = len(scans_arr)
            return {
                "bits": torch.full((n, 2048), self.model._tag, dtype=torch.float32),
                "bit_query": torch.full((n, 2048), self.model._tag, dtype=torch.float32),
            }

    monkeypatch.setattr(bag_serve, "ServeEngine", _FakeSE)
    monkeypatch.setattr(bag_smi_score, "score_smiles_candidates_ensemble", _spy_ens_score)

    bm0 = _ToyBagM(1.0)
    bm1 = _ToyBagM(2.0)
    assets = SimpleNamespace(
        device=torch.device("cpu"),
        bag_model=bm0,
        effective_bag_models=lambda: [bm0, bm1],
        isophys_model=None,
        effective_iso_models=lambda: [],
        analog_index=None,
        cat=None,
        store_smi=None,
    )
    eng = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=8,
        workers=1,
        extra_candidates_fn=lambda b, s: [
            {"smiles": "CCCCO", "route": "c3_writer", "writer_count": 2},
            {"smiles": "CCC(C)O", "route": "c3_writer", "writer_count": 1},
        ],
    )
    m_but = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    eng.generate_and_score(
        ["Q1", "Q2"],
        {"Q1": [], "Q2": []},
        {"Q1": m_but, "Q2": m_but},
        bag_spectra=SimpleNamespace(),
        bag_scans_by_mid={"Q1": np.array([0, -1], dtype=np.int32), "Q2": np.array([1, -1], dtype=np.int32)},
        strict=True,
        stage_gpu=False,
    )
    assert len(prior_batch_calls) >= 1
    assert prior_batch_calls[0] >= 4
    assert len(seen_u_pre) == 2
    assert seen_u_pre[0][0] is False
    assert seen_u_pre[1][0] is True
    for _sc, u_list in seen_u_pre:
        assert isinstance(u_list, list) and len(u_list) == 2
        assert u_list[0]["bits"].shape == (2, 2048)
        assert float(u_list[0]["bits"][0, 0]) == pytest.approx(1.0)
        assert float(u_list[1]["bits"][0, 0]) == pytest.approx(2.0)
