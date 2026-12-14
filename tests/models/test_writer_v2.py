from __future__ import annotations

import ast
import importlib.util
import math
import tokenize as py_tokenize
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.core.chem import ELEMENT_INDEX, formula_vector, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.core.structure.fingerprint import fingerprint_mol
from casmi.models.inverse.annotate import ion_deltas
from casmi.models.inverse.bag.model import unpack_bits as bag_unpack_bits
from casmi.models.inverse.bag.molecules import WORDS_COUNT, bit_words_count
from casmi.models.writer.annotate import adduct_carrier_table
from casmi.models.writer.data import (
    DATA_ROOT,
    MEASURED_BUCKETS,
    WRITER_CORPUS_FP_SCHEMA,
    WRITER_NP_PRIOR_FP_SCHEMA,
    BatchShape,
    Bucket,
    NpPriorStore,
    WriterBatchDataset,
    _fill_analog_context_row,
    build_eval_batches,
    compute_fold_guard,
    filter_analog_edges,
    load_or_build_smiles_fp16k_cache,
    make_buckets,
    pack_fp16384_smiles,
)
from casmi.models.writer.decode import (
    WriterCandidateProvider,
    build_evidence_rows,
    decode_portfolio,
    load_writer_checkpoint,
    make_analog_seed,
    make_extra_candidates_fn,
)
from casmi.models.writer.model import (
    FP_BITS,
    FP_BYTES,
    AnalogWriter,
    WriterConfig,
    config_of,
    teacher_sums,
)
from casmi.models.writer.train import (
    TrainRecipe,
    _attach_fp_evidence,
    _batch_nll,
    _split_views,
    evaluate_nll,
    sample_noisy_fp_probs,
    unpack_fp_bits,
)
from casmi.models.writer.vocab import Vocab, canonical_smiles, stereo_free
from casmi.nn.training import EMA, lr_at, make_optimizers, set_lr_scale

I_H = ELEMENT_INDEX["H"]

DIVERSE_NP_SMILES: tuple[str, ...] = (
    "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",
    "CC1=CC[C@H](C(=C)C)CC1",
    "O=C(O)c1cc(O)c(O)c(O)c1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=C1O[C@H](c2ccc(O)c(O)c2)[C@@H](O)c2c(O)cc(O)cc21",
    "COc1ccc2c(c1)OC1c3ccc(OC)cc3CC12",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "CC1CCC2(C)CCC3(C)C(C=CC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1",
    "O=C(O)/C=C/c1ccc(O)c(O)c1",
    "COc1cc(C=O)ccc1O",
    "CC(C)=CCC/C(C)=C/CO",
    "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
    "CC(=O)Nc1ccc(O)cc1",
)


def _tiny_v2_config(**overrides) -> WriterConfig:
    base = dict(
        vocab=len(Vocab.default()),
        pad=0,
        adducts=4,
        d=64,
        heads=4,
        enc_layers=2,
        dec_layers=4,
        ffn_mult=2,
        dropout=0.05,
        max_len=48,
        spectra=3,
        peaks=16,
        alts=4,
        d_alt=16,
        mass_bands=8,
        sources=2,
        annotated=True,
        energies=3,
        lossless=True,
        context=4,
        context_layers=2,
        context_v2=True,
        fp_cond=True,
        fp_bits=FP_BITS,
        fp_tokens=8,
    )
    base.update(overrides)
    return WriterConfig(**base)


def _synthetic_v2_batch(
    cfg: WriterConfig,
    vocab: Vocab,
    corpus_smiles: list[str],
    alone_smiles: list[str] = (),
    *,
    with_context: bool = True,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    q = len(corpus_smiles)
    a = len(alone_smiles)
    length = min(cfg.max_len, 40)
    bkt = Bucket(length=length, queries=q, alone=a, synth=0)
    sh = BatchShape(bkt, cfg)
    buf, v = sh.empty(vocab.pad)
    all_smiles = [*corpus_smiles, *alone_smiles]
    for i, smi in enumerate(all_smiles):
        canon = canonical_smiles(smi)
        assert canon is not None
        ids = vocab.encode(canon)
        assert ids is not None and len(ids) <= length
        v["tokens"][i, : len(ids)] = ids.astype(np.uint8)
        mol = Chem.MolFromSmiles(canon)
        assert mol is not None
        fvec = formula_vector(parse_formula(CalcMolFormula(mol)))
        v["formula"][i] = fvec
        if cfg.fp_cond:
            v["fp_bits"][i] = pack_fp16384_smiles(canon)
        if i >= q:
            continue
        v["source"][i] = i % cfg.sources
        for sl in range(min(2, cfg.spectra)):
            v["s_adduct"][i, sl] = sl % cfg.adducts
            v["s_ce"][i, sl, 0] = 20.0 + 20.0 * sl
            v["s_pmz"][i, sl] = 150.0 + 10.0 * i
        n_p = min(6, cfg.peaks)
        for p in range(n_p):
            sl = p % min(2, cfg.spectra)
            v["p_slot"][i, p] = sl
            v["p_mz"][i, p] = 50.0 + 15.0 * p + 0.1 * i
            w = float(0.2 + 0.12 * (n_p - p))
            v["p_w"][i, p] = w
            if cfg.lossless:
                v["p_sw"][i, p, sl] = w
            v["p_n"][i, p] = 1
            v["p_alt"][i, p, 0, 0] = min(int(fvec[0]), 2)
            v["p_alt"][i, p, 0, I_H] = min(int(fvec[I_H]), 3)
            v["p_err"][i, p, 0] = int(rng.integers(-50, 50))
            v["p_kind"][i, p, 0] = 0
        if cfg.context > 0 and with_context:
            la = v["c_tok"].shape[2]
            for r in range(cfg.context):
                alt_smi = canonical_smiles(corpus_smiles[(i + r + 1) % q])
                assert alt_smi is not None
                c_ids = vocab.encode(alt_smi)
                assert c_ids is not None and len(c_ids) <= la
                v["c_tok"][i, r, : len(c_ids)] = c_ids.astype(np.uint8)
                c_mol = Chem.MolFromSmiles(alt_smi)
                v["c_formula"][i, r] = formula_vector(parse_formula(CalcMolFormula(c_mol)))
                v["c_feat"][i, r, 0] = 0.55
                v["c_feat"][i, r, 1] = 0.50
                v["c_feat"][i, r, 2] = 0.35
                v["c_feat"][i, r, 3] = 0.10
                if cfg.context_v2:
                    v["c_feat"][i, r, 4] = 0.25
                    v["c_feat"][i, r, 5] = float(r % 2)
                for p in range(n_p):
                    if p % 2 == 0:
                        v["p_analog"][i, p, r, 0] = 0.4
                        v["p_analog"][i, p, r, 1] = 0.04
    t_views = sh.views(torch.from_numpy(buf))
    tokens, formula, ev = _split_views(t_views, cfg)
    return tokens, formula, ev


def test_fp16384_pack_unpack_bit_exact_with_bagmodel(tmp_path: Path):
    gen_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    smiles = list(DIVERSE_NP_SMILES)
    n = len(smiles)
    morgans = np.zeros((n, 32), dtype=np.uint64)
    idx_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    lens = np.zeros(n, dtype=np.int64)
    writer_packed = np.zeros((n, FP_BYTES), dtype=np.uint8)

    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        morgans[i] = np.packbits(gen_m2.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)
        fi, fv = fingerprint_mol(mol)
        idx_parts.append(fi)
        val_parts.append(fv)
        lens[i] = len(fi)
        writer_packed[i] = pack_fp16384_smiles(smi)
        sf_smi = Chem.MolToSmiles(stereo_free(mol))
        assert np.array_equal(writer_packed[i], pack_fp16384_smiles(sf_smi))

    off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    words = np.zeros((n, WORDS_COUNT), dtype=np.uint64)
    bit_words_count(morgans, off, np.concatenate(idx_parts), np.concatenate(val_parts), words)

    bag_bits = bag_unpack_bits(torch.from_numpy(words.view(np.int64)), dtype=torch.float32)
    writer_bits = unpack_fp_bits(torch.from_numpy(writer_packed))
    assert bag_bits.shape == (n, FP_BITS)
    assert writer_bits.shape == (n, FP_BITS)
    assert torch.equal(bag_bits, writer_bits)
    assert bool((writer_bits.sum(dim=-1) > 10).all())
    assert bool((writer_bits[:, 9216:].sum(dim=-1) > 0).any())

    src_p = tmp_path / "mols.txt"
    src_p.write_text("\n".join(smiles) + "\n", encoding="utf-8")
    cache_dir = tmp_path / "fp_cache"
    cached = load_or_build_smiles_fp16k_cache(
        smiles,
        src_p,
        schema=WRITER_CORPUS_FP_SCHEMA,
        cache_dir=cache_dir,
        workers=1,
    )
    assert cached.shape == (n, FP_BYTES)
    assert cached.dtype == np.uint8
    assert np.array_equal(np.asarray(cached), writer_packed)
    reloaded = load_or_build_smiles_fp16k_cache(
        smiles,
        src_p,
        schema=WRITER_CORPUS_FP_SCHEMA,
        cache_dir=cache_dir,
        workers=1,
    )
    assert np.array_equal(np.asarray(reloaded), writer_packed)


def test_gpu_noisy_fp_generator_empirical_stats():
    base_packed = np.stack([pack_fp16384_smiles(s) for s in DIVERSE_NP_SMILES], axis=0)
    tiled = np.tile(base_packed, (16, 1))
    fp_u8 = torch.from_numpy(tiled)
    y = unpack_fp_bits(fp_u8)

    gen = torch.Generator(device="cpu").manual_seed(2026)
    p_hat, valid = sample_noisy_fp_probs(
        fp_u8,
        queries=len(fp_u8),
        fp_drop_p=0.0,
        alone_fp_drop_p=0.0,
        generator=gen,
    )
    assert p_hat.shape == (len(fp_u8), FP_BITS)
    assert p_hat.dtype == torch.float32
    assert bool(torch.isfinite(p_hat).all())
    assert float(p_hat.min().item()) >= 0.0 and float(p_hat.max().item()) <= 1.0
    assert bool(valid.all())

    cos = (p_hat * y).sum(-1) / (p_hat.norm(dim=-1).clamp(min=1e-6) * y.norm(dim=-1).clamp(min=1e-6))
    pred5 = (p_hat >= 0.5).float()
    tp5 = (pred5 * y).sum(-1)
    f1_5 = 2.0 * tp5 / (pred5.sum(-1) + y.sum(-1)).clamp(min=1e-6)
    pred8 = (p_hat >= 0.8).float()
    tp8 = (pred8 * y).sum(-1)
    prec8 = tp8 / pred8.sum(-1).clamp(min=1.0)

    med_cos = float(cos.median().item())
    med_f1 = float(f1_5.median().item())
    med_prec8 = float(prec8.median().item())
    assert 0.55 <= med_cos <= 0.75, med_cos
    assert 0.48 <= med_f1 <= 0.72, med_f1
    assert 0.76 <= med_prec8 <= 0.92, med_prec8

    zero_test = fp_u8.clone()
    zero_test[0].zero_()
    gen2 = torch.Generator(device="cpu").manual_seed(99)
    _, valid_drop = sample_noisy_fp_probs(
        zero_test,
        queries=128,
        fp_drop_p=0.15,
        alone_fp_drop_p=0.05,
        generator=gen2,
    )
    assert valid_drop.dtype == torch.bool
    assert not bool(valid_drop[0].item())
    corpus_drop_rate = float((~valid_drop[1:128]).float().mean().item())
    alone_drop_rate = float((~valid_drop[128:]).float().mean().item())
    assert 0.05 <= corpus_drop_rate <= 0.30, corpus_drop_rate
    assert 0.0 <= alone_drop_rate <= 0.15, alone_drop_rate


def test_analog_writer_v2_forward_fp_cond_kv_parity_and_v1_compat():
    vocab = Vocab.default()
    cfg = _tiny_v2_config(dropout=0.0)
    torch.manual_seed(17)
    model = AnalogWriter(cfg, vocab).train()
    for blk in model.decoder:
        torch.nn.init.normal_(blk.out.weight, std=0.05)
        torch.nn.init.normal_(blk.cross_out.weight, std=0.05)
        torch.nn.init.normal_(blk.ffn[-1].weight, std=0.05)
    for ca in model.ctx_attn or ():
        torch.nn.init.normal_(ca.out.weight, std=0.05)

    corpus_smis = ["CCO", "c1ccccc1O", "CC(=O)O"]
    alone_smis = ["COc1ccc(C=O)cc1", "CC(=O)Nc1ccc(O)cc1"]
    tokens, formula, ev = _synthetic_v2_batch(cfg, vocab, corpus_smis, alone_smis, with_context=True)
    fp_bits = ev.pop("fp_bits")
    gen = torch.Generator(device="cpu").manual_seed(11)
    fp_probs, _ = sample_noisy_fp_probs(fp_bits, queries=len(corpus_smis), fp_drop_p=0.0, alone_fp_drop_p=0.0, generator=gen)
    fp_valid = torch.tensor([True, False, True, True, False], dtype=torch.bool)
    ev["fp_probs"] = fp_probs
    ev["fp_valid"] = fp_valid

    logits = model(tokens[:, :-1], formula, ev)
    assert logits.shape == (5, tokens.shape[1] - 1, len(vocab))
    assert bool(torch.isfinite(logits).all())
    sums = teacher_sums(logits, tokens[:, 1:].long(), cfg.pad)
    loss = sums[:, 0].sum() / sums[:, 1].sum()
    loss.backward()
    assert model.fp_encoder is not None
    for p in (model.fp_encoder.fc1.weight, model.fp_encoder.fc2.weight, model.fp_encoder.pos, model.fp_encoder.missing):
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().sum().item()) > 0.0

    model.eval()
    ev_mut = dict(ev)
    fp_mut = fp_probs.clone()
    fp_mut[1] = 1.0 - fp_mut[1]
    fp_mut[4] = 0.0
    ev_mut["fp_probs"] = fp_mut
    with torch.no_grad():
        la = model(tokens[:, :-1], formula, ev)
        lb = model(tokens[:, :-1], formula, ev_mut)
        assert float((la - lb).abs().max().item()) == 0.0

        ev_none = dict(ev)
        ev_none["fp_probs"] = None
        ev_none["fp_valid"] = torch.zeros(5, dtype=torch.bool)
        ev_all_false = dict(ev)
        ev_all_false["fp_valid"] = torch.zeros(5, dtype=torch.bool)
        l_none = model(tokens[:, :-1], formula, ev_none)
        l_false = model(tokens[:, :-1], formula, ev_all_false)
        assert float((l_none - l_false).abs().max().item()) == 0.0

        ev_changed = dict(ev)
        ev_changed["fp_probs"] = torch.zeros_like(fp_probs)
        l_zero = model(tokens[:, :-1], formula, ev_changed)
        assert float((la[0] - l_zero[0]).abs().max().item()) > 1e-4
        assert float((la[3] - l_zero[3]).abs().max().item()) > 1e-4

        with torch.autocast("cpu", dtype=torch.bfloat16):
            l_bf16 = model(tokens[:, :-1], formula, ev)
        assert bool(torch.isfinite(l_bf16).all())

    model_fp16 = AnalogWriter(cfg, vocab).eval()
    model_fp16.load_state_dict(model.state_dict())
    model_fp16.half()
    with torch.no_grad():
        l_fp16 = model_fp16(tokens[:, :-1], formula, ev)
    assert bool(torch.isfinite(l_fp16).all())
    assert float((la - l_fp16.float()).abs().max().item()) < 0.25

    t_c, f_c, ev_c = _synthetic_v2_batch(cfg, vocab, corpus_smis, (), with_context=True)
    fp_c_bits = ev_c.pop("fp_bits")
    fp_c = unpack_fp_bits(fp_c_bits)
    fp_c_v = torch.ones(len(corpus_smis), dtype=torch.bool)
    ev_only = {k: ev_c[k] for k in ev_c if k not in ("c_idx", "p_analog", "c_tok", "c_formula", "c_feat")}
    inputs_c = t_c[:, :-1].long()
    with torch.no_grad():
        c_present = (ev_c["c_tok"] != cfg.pad).any(-1)
        mem, msk = model.encode(f_c, **ev_only, p_analog=ev_c["p_analog"], c_present=c_present, fp_probs=fp_c, fp_valid=fp_c_v)
        assert mem.shape[1] == cfg.memory
        peaks_start = 1 + cfg.spectra
        cm, cmk = model.encode_context(
            f_c,
            mem[:, peaks_start : peaks_start + cfg.peaks],
            ev_c["c_tok"],
            ev_c["c_formula"],
            ev_c["c_feat"],
            ev_c["p_analog"],
            p_w=ev_c["p_w"],
        )
        rem_c = model.heavy(f_c)[:, None] - model.token_atoms[inputs_c].cumsum(1)
        full_logits = model.decode(inputs_c, rem_c, mem, msk, cm, cmk)
        cache = model.init_cache(mem, msk, max_len=inputs_c.shape[1], ctx_mem=cm, ctx_mask=cmk)
        step_logits = torch.stack([model.step(inputs_c[:, t], rem_c[:, t], cache) for t in range(inputs_c.shape[1])], dim=1)
        assert float((full_logits - step_logits).abs().max().item()) < 1e-3

    v1_cfg_dict = {
        "vocab": len(vocab),
        "pad": 0,
        "adducts": 4,
        "d": 64,
        "heads": 4,
        "enc_layers": 2,
        "dec_layers": 4,
        "ffn_mult": 2,
        "dropout": 0.0,
        "max_len": 48,
        "spectra": 3,
        "peaks": 16,
        "alts": 4,
        "d_alt": 16,
        "mass_bands": 8,
        "sources": 2,
        "annotated": True,
        "energies": 3,
        "lossless": True,
        "context": 4,
        "context_layers": 2,
        "context_v2": True,
    }
    cfg_v1 = config_of(v1_cfg_dict)
    assert cfg_v1.fp_cond is False
    model_v1 = AnalogWriter(cfg_v1, vocab).eval()
    assert model_v1.fp_encoder is None
    assert not any(k.startswith("fp_encoder.") for k in model_v1.state_dict())

    real_v1_ckpt = DATA_ROOT / "runs/crossfit/c3_writer_f0_s2_v1/best.pt"
    if real_v1_ckpt.is_file():
        m_real, v_real, saved_real = load_writer_checkpoint(real_v1_ckpt, device="cpu")
        assert m_real.config.fp_cond is False
        assert m_real.fp_encoder is None
        assert len(v_real) == m_real.config.vocab
        assert saved_real["schema"] == "c3_writer_s2_v1"
        del m_real, saved_real


def test_decode_portfolio_workspace_and_query_fp_probs_adapter():
    vocab = Vocab.default()
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+"])
    cfg = _tiny_v2_config(adducts=len(adduct_vocab), max_len=36, peaks=24, dropout=0.0)
    torch.manual_seed(41)
    model = AnalogWriter(cfg, vocab).eval()
    for blk in model.decoder:
        torch.nn.init.normal_(blk.out.weight, std=0.05)
        torch.nn.init.normal_(blk.cross_out.weight, std=0.05)
        torch.nn.init.normal_(blk.ffn[-1].weight, std=0.05)

    scans = [
        {"adduct": "[M+H]+", "precursor_mz": 75.044, "ce": [20.0], "mz": [45.033, 57.033], "intensity": [100.0, 40.0]},
    ]
    f_vec = formula_vector(parse_formula("C3H6O2"))
    formulas = np.stack([f_vec, formula_vector(parse_formula("C4H8O2"))], axis=0)
    ev = build_evidence_rows([scans, scans], formulas, adduct_vocab, cfg)
    ad_carrier = adduct_carrier_table(adduct_vocab.names)
    seed_lib = make_analog_seed("CC(=O)O", np.array([45.033, 61.028]), np.array([1.0, 0.5]), sim=0.60, carrier=0, kind=0.0)
    assert seed_lib is not None

    q_fp_1d = unpack_fp_bits(torch.from_numpy(pack_fp16384_smiles("CCC(=O)O"))).numpy()
    q_fp_2d = np.stack([q_fp_1d, unpack_fp_bits(torch.from_numpy(pack_fp16384_smiles("CCCC(=O)O"))).numpy()], axis=0)

    ws_cache: dict = {}
    cands_1d = decode_portfolio(
        model,
        vocab,
        ev,
        formulas,
        ad_carrier,
        spectral_analogs=[[seed_lib], [seed_lib]],
        query_fp_probs=q_fp_1d,
        preset="lib_only",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        seed=3,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
        workspace_cache=ws_cache,
    )
    assert len(cands_1d) == 2
    assert len(ws_cache) == 1
    ws_key = next(iter(ws_cache))
    assert ws_key[3] == cfg.memory

    cands_2d = decode_portfolio(
        model,
        vocab,
        ev,
        formulas,
        ad_carrier,
        spectral_analogs=[[seed_lib], [seed_lib]],
        query_fp_probs=q_fp_2d,
        preset="lib_only",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        seed=3,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
        workspace_cache=ws_cache,
    )
    assert len(cands_2d) == 2
    assert len(ws_cache) == 1

    ev1 = {k: val[:1] for k, val in ev.items()}
    cands_none = decode_portfolio(
        model,
        vocab,
        ev1,
        formulas[:1],
        ad_carrier,
        query_fp_probs=None,
        preset="blind",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        seed=3,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert len(cands_none) == 1
    for ws in ws_cache.values():
        ws.close()
    ws_cache.clear()

    provider = WriterCandidateProvider(
        model,
        vocab,
        adduct_vocab,
        preset="lib_only",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    extra_fn = make_extra_candidates_fn(provider, max_formulas=1)
    bag_ctx = {
        "scans": scans,
        "top_formulas": ["C3H6O2"],
        "top_formula_vecs": [f_vec],
        "query_fp_probs": q_fp_1d,
    }
    seeds_ctx = {
        "analog_neighbors": [
            {
                "ref_key": "QTBSBXVTEAMEQO",
                "ref_smiles": "CC(=O)O",
                "ref_mz": np.array([45.033, 61.028], dtype=np.float32),
                "ref_w": np.array([1.0, 0.5], dtype=np.float32),
                "sim": 0.60,
                "adduct": "[M+H]+",
            }
        ],
    }
    rows = extra_fn(bag_ctx, seeds_ctx)
    assert len(provider._workspaces) == 1
    for r in rows:
        mol = Chem.MolFromSmiles(r["smiles"])
        assert mol is not None
        assert np.array_equal(formula_vector(parse_formula(CalcMolFormula(mol))), f_vec)
    extra_fn.clear_workspaces()
    assert len(provider._workspaces) == 0


def test_hard_analog_curriculum_and_alone_weight_buckets():
    fold_arr = np.array([1, 1, 1, 1, 1], dtype=np.int8)
    buf_arr = np.zeros(5, dtype=np.uint8)
    clu_arr = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    guard = compute_fold_guard(fold_arr, buf_arr, clu_arr, (0,))
    mol_keys = [f"KEY{i:011d}" for i in range(5)]
    mol_all_keys = [frozenset({k}) for k in mol_keys]
    idx_mol = np.arange(5, dtype=np.int64)
    idx_clu = clu_arr.copy()

    cand_nb = np.array([1, 2, 3, 4], dtype=np.int32)
    cand_sim = np.array([0.85, 0.66, 0.64, 0.42], dtype=np.float32)
    _, out_all, sims_all = filter_analog_edges(
        0, mol_all_keys[0], cand_nb, cand_sim, idx_mol, idx_clu, guard, mol_all_keys, 4
    )
    assert out_all == [1, 2, 3, 4]
    assert sims_all[0] > 0.80

    _, out_hard, sims_hard = filter_analog_edges(
        0, mol_all_keys[0], cand_nb, cand_sim, idx_mol, idx_clu, guard, mol_all_keys, 4, max_sim=0.65
    )
    assert out_hard == [3, 4]
    assert all(s < 0.65 for s in sims_hard)

    vocab = Vocab.default()
    smis = ["CCO", "CCCN", "CC(=O)O", "c1ccccc1O", "COc1ccccc1"]
    toks = [vocab.encode(canonical_smiles(s)).astype(np.uint8) for s in smis]
    off = np.r_[0, np.cumsum([len(t) for t in toks])].astype(np.int64)
    tok_flat = np.concatenate(toks)
    forms = np.stack([formula_vector(parse_formula(CalcMolFormula(Chem.MolFromSmiles(s)))) for s in smis], axis=0)
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-"])
    cfg = _tiny_v2_config(adducts=len(adduct_vocab), max_len=32, peaks=8, context=2)

    class _StubAnalog:
        def __init__(self, sims_row: np.ndarray):
            self.mol_id = idx_mol
            self.cluster = idx_clu
            self.mass = np.full(5, 100.0, dtype=np.float64)
            self.adduct_id = np.zeros(5, dtype=np.int16)
            self.pol = np.ones(5, dtype=np.int8)
            self.ref_mz = np.full((5, 2), 50.0, dtype=np.float32)
            self.ref_w = np.full((5, 2), 1.0, dtype=np.float32)
            self.pos_idx = np.tile(cand_nb[None, :], (5, 1))
            self.pos_sim = np.tile(sims_row[None, :], (5, 1))
            self.neg_idx = self.pos_idx
            self.neg_sim = self.pos_sim

    class _StubC:
        def __init__(self, sims_row: np.ndarray):
            self.analog = _StubAnalog(sims_row)
            self.adduct_carrier = adduct_carrier_table(adduct_vocab.names)
            self.mol_all_keys = mol_all_keys
            self.guard = guard
            self.mol_mass = np.full(5, 100.0, dtype=np.float64)
            self.mol_tok = tok_flat
            self.mol_tok_off = off
            self.mol_formula = forms

    stub_mixed = _StubC(np.array([0.85, 0.72, 0.58, 0.41], dtype=np.float32))
    close_toks = {tuple(toks[1].tolist()), tuple(toks[2].tolist())}
    hard_toks = {tuple(toks[3].tolist()), tuple(toks[4].tolist())}
    bkt = Bucket(32, 1, 0, 0)
    sh = BatchShape(bkt, cfg)
    rng = np.random.default_rng(123)
    n_trials = 400
    n_blind = 0
    n_hard_only = 0
    n_has_close = 0
    for _ in range(n_trials):
        _, v = sh.empty(vocab.pad)
        v["s_adduct"][0, 0] = 0
        _fill_analog_context_row(v, 0, 0, stub_mixed, cfg, rng, hard_analog_curriculum=True)
        present_toks: list[tuple[int, ...]] = []
        for slot_r in range(cfg.context):
            row = v["c_tok"][0, slot_r]
            nz = row[row != vocab.pad]
            if len(nz) > 0:
                present_toks.append(tuple(nz.tolist()))
        if not present_toks:
            n_blind += 1
        elif any(t in close_toks for t in present_toks):
            n_has_close += 1
        else:
            assert all(t in hard_toks for t in present_toks)
            n_hard_only += 1

    assert 0.22 <= n_blind / n_trials <= 0.38, n_blind / n_trials
    assert 0.37 <= n_hard_only / n_trials <= 0.53, n_hard_only / n_trials
    assert 0.17 <= n_has_close / n_trials <= 0.33, n_has_close / n_trials

    stub_close_only = _StubC(np.array([0.92, 0.85, 0.78, 0.68], dtype=np.float32))
    n_blind_c = 0
    for _ in range(n_trials):
        _, v = sh.empty(vocab.pad)
        v["s_adduct"][0, 0] = 0
        _fill_analog_context_row(v, 0, 0, stub_close_only, cfg, rng, hard_analog_curriculum=True)
        if not bool((v["c_tok"][0] != vocab.pad).any()):
            n_blind_c += 1
    assert 0.67 <= n_blind_c / n_trials <= 0.83, n_blind_c / n_trials

    b50 = make_buckets(MEASURED_BUCKETS, 0.50)
    assert [(b.length, b.queries, b.alone, b.synth) for b in b50] == [
        (56, 128, 128, 0),
        (88, 80, 80, 0),
        (162, 40, 40, 0),
    ]
    assert make_buckets(MEASURED_BUCKETS, -1.0) == MEASURED_BUCKETS


def test_end_to_end_mini_training_v2_and_cli(tmp_path: Path):
    vocab = Vocab.default()
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-"])
    cfg = _tiny_v2_config(adducts=len(adduct_vocab), max_len=64, spectra=2, peaks=8, context=2, dropout=0.05)

    fit_smiles = ["CCO", "CCCN", "CC(=O)O", "c1ccccc1O"]
    held_smiles = ["COc1ccccc1", "Cc1ccc(O)cc1"]
    all_smiles = fit_smiles + held_smiles
    np_smiles = [
        "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
        "COc1ccc(C=O)cc1",
        "CC(=O)Nc1ccc(O)cc1",
    ]
    db_path = tmp_path / "np_db.parquet"
    pl.DataFrame(
        {
            "ik14": [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in np_smiles],
            "smiles": np_smiles,
            "formula": [CalcMolFormula(Chem.MolFromSmiles(s)) for s in np_smiles],
            "mono": [200.0] * len(np_smiles),
            "in_coconut": [True] * len(np_smiles),
            "in_lotus": [False] * len(np_smiles),
        }
    ).write_parquet(db_path)

    np_store = NpPriorStore(
        blocked_keys=set(),
        blocked_skels=set(),
        blocked_scafs=set(),
        vocab=vocab,
        held=(),
        max_len=64,
        structures_db_path=db_path,
        ext_path=None,
        isomers_dir=None,
        cache_dir=tmp_path / "cache",
        workers=1,
        use_global_metric_keys=False,
        use_fp=True,
    )
    assert np_store.fp is not None
    assert np_store.fp.shape == (len(np_smiles), FP_BYTES)
    assert any(p.name.startswith(WRITER_NP_PRIOR_FP_SCHEMA) for p in (tmp_path / "cache").iterdir())

    toks = [vocab.encode(canonical_smiles(s)).astype(np.uint8) for s in all_smiles]
    off = np.r_[0, np.cumsum([len(t) for t in toks])].astype(np.int64)
    tok_flat = np.concatenate(toks)
    forms = np.stack([formula_vector(parse_formula(CalcMolFormula(Chem.MolFromSmiles(s)))) for s in all_smiles], axis=0)
    mol_fp = np.stack([pack_fp16384_smiles(s) for s in all_smiles], axis=0)
    deltas = np.stack(
        [ion_deltas(int(adduct_vocab.charge[i]), float(adduct_vocab.carrier_mass[i])) for i in range(len(adduct_vocab))],
        axis=0,
    )
    pk = {
        "adduct": np.zeros(len(all_smiles), dtype=np.int16),
        "precursor": np.full(len(all_smiles), 100.0, dtype=np.float32),
        "has_ce": np.ones(len(all_smiles), dtype=bool),
        "ce": np.full((len(all_smiles), cfg.energies), 20.0, dtype=np.float32),
        "count": np.ones(len(all_smiles), dtype=np.int32),
        "mz": np.full((len(all_smiles), 16), 45.033, dtype=np.float32),
        "inten": np.full((len(all_smiles), 16), 1.0, dtype=np.float32),
    }

    class _MiniCorpus:
        def __init__(self):
            self.vocab = vocab
            self.adduct_vocab = adduct_vocab
            self.adduct_carrier = adduct_carrier_table(adduct_vocab.names)
            self.deltas = deltas
            self.fit_mols = np.arange(len(fit_smiles), dtype=np.int64)
            self.fit_scans = [np.array([i], dtype=np.int32) for i in range(len(fit_smiles))]
            self.fit_weights = np.ones(len(fit_smiles), dtype=np.float64)
            self.held_mols = np.arange(len(fit_smiles), len(all_smiles), dtype=np.int64)
            self.held_scans = [np.array([i], dtype=np.int32) for i in range(len(fit_smiles), len(all_smiles))]
            self.mol_smiles = all_smiles
            self.mol_tok = tok_flat
            self.mol_tok_off = off
            self.mol_tok_len = np.diff(off)
            self.mol_formula = forms
            self.mol_fp = mol_fp
            self.pk = pk
            self.analog = None
            self.distill = None
            self.np_prior = np_store

        def release_cache(self) -> None:
            self.np_prior.release_cache()

    corpus = _MiniCorpus()
    buckets = (Bucket(64, 4, 4, 0),)
    ds = WriterBatchDataset(
        corpus,
        cfg,
        buckets=buckets,
        seed=5,
        random_smiles_p=0.0,
        hard_analog_curriculum=True,
    )
    recipe = TrainRecipe(
        steps=4,
        warmup=1,
        decay=1,
        optimizer="normuon",
        lr=1e-3,
        muon_lr=0.01,
        hard_analog_curriculum=True,
        fp_drop_p=0.15,
        alone_fp_drop_p=0.05,
        alone_weight=0.50,
    )
    torch.manual_seed(55)
    model = AnalogWriter(cfg, vocab).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opts = make_optimizers(model, model.hidden_matrices(), recipe)
    ema = EMA(params, 0.9)
    rng = np.random.default_rng(77)
    sh = BatchShape(buckets[0], cfg)
    assert model.fp_encoder is not None
    w0 = model.fp_encoder.fc1.weight.detach().clone()

    for step in range(2):
        _, cpu_buf = ds.build_batch(0, rng)
        v = sh.views(cpu_buf)
        tokens, formula, ev = _split_views(v, cfg)
        assert "fp_bits" in ev and ev["fp_bits"].shape == (8, FP_BYTES)
        assert bool(ev["fp_bits"].any(dim=-1).all())
        _attach_fp_evidence(
            ev,
            cfg,
            use_fp=True,
            fp_drop_p=recipe.fp_drop_p,
            alone_fp_drop_p=recipe.alone_fp_drop_p,
        )
        scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr
        set_lr_scale(opts, scale)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        loss, _ = _batch_nll(model, tokens, formula, ev, cfg.pad)
        assert math.isfinite(float(loss.item()))
        loss.backward()
        for opt in opts:
            opt.step()
        ema.update()

    assert not torch.equal(w0, model.fp_encoder.fc1.weight.detach())

    eval_batches = build_eval_batches(corpus, cfg, max_queries=2, batch_size=2, seed=10, with_analog=False)
    assert len(eval_batches) == 1
    with ema.applied():
        val_blind = evaluate_nll(model, eval_batches, cfg, torch.device("cpu"), None, use_fp=False)
        val_fp_a = evaluate_nll(model, eval_batches, cfg, torch.device("cpu"), None, use_fp=True, fp_seed=999)
        val_fp_b = evaluate_nll(model, eval_batches, cfg, torch.device("cpu"), None, use_fp=True, fp_seed=999)
    assert math.isfinite(val_blind) and math.isfinite(val_fp_a)
    assert abs(val_fp_a - val_fp_b) < 1e-6

    script_p = Path(__file__).resolve().parents[2] / "scripts/crossfit/train_c3_writer.py"
    spec = importlib.util.spec_from_file_location("train_c3_writer_v2_cli", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a_v1 = mod.parse_args(["--out", str(tmp_path)])
    assert a_v1.fp_cond is False and a_v1.hard_analog_curriculum is False and a_v1.dropout is None
    assert a_v1.alone_weight == -1.0
    a_v2 = mod.parse_args(
        [
            "--out",
            str(tmp_path),
            "--fp-cond",
            "--fp-tokens",
            "16",
            "--dropout",
            "0.05",
            "--hard-analog-curriculum",
            "--fp-drop-p",
            "0.15",
            "--alone-weight",
            "0.50",
        ]
    )
    assert a_v2.fp_cond is True
    assert a_v2.fp_tokens == 16
    assert a_v2.dropout == 0.05
    assert a_v2.hard_analog_curriculum is True
    assert a_v2.fp_drop_p == 0.15
    assert a_v2.alone_weight == 0.50
    np_store.release_cache()


def test_zero_comments_and_zero_docstrings_v2():
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / "src/casmi/models/writer/model.py",
        root / "src/casmi/models/writer/data.py",
        root / "src/casmi/models/writer/train.py",
        root / "src/casmi/models/writer/decode.py",
        root / "scripts/crossfit/train_c3_writer.py",
        Path(__file__).resolve(),
    ]
    for path in paths:
        assert path.is_file(), path
        with path.open("rb") as f:
            for tok in py_tokenize.tokenize(f.readline):
                assert tok.type != py_tokenize.COMMENT, f"comment found in {path}:{tok.start[0]}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node, clean=False) is None, f"docstring found in {path}"
