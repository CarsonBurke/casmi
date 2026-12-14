from __future__ import annotations

import ast
import importlib.util
import math
import tokenize as py_tokenize
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

import casmi.models.writer.decode as writer_decode
from casmi.core.chem import ELEMENT_INDEX, formula_vector, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.models.writer.annotate import adduct_carrier_table
from casmi.models.writer.data import (
    BatchShape,
    Bucket,
    pack_fp16384_smiles,
)
from casmi.models.writer.decode import (
    PORTFOLIO_PRESETS,
    WriterCandidateProvider,
    WriterDecodeWorkspace,
    _resolve_graph_chunk,
    build_evidence_rows,
    decode_portfolio,
    deduplicate_valid_smiles,
    load_writer_checkpoint,
    make_analog_seed,
)
from casmi.models.writer.model import (
    FP_BITS,
    AnalogWriter,
    WriterConfig,
    config_of,
    teacher_sums,
)
from casmi.models.writer.train import (
    FP_BANK_SPECS,
    TrainRecipe,
    _attach_fp_evidence,
    _eval_pick_indices,
    _split_views,
    evaluate_nll,
    load_init_checkpoint,
    load_val_real_fp_npz,
    sample_correlated_fp_probs,
    unpack_fp_bits,
)
from casmi.models.writer.vocab import Vocab, canonical_smiles, stereo_free

I_H = ELEMENT_INDEX["H"]

DIVERSE_SMILES: tuple[str, ...] = (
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


def _tiny_cfg(**overrides) -> WriterConfig:
    base = dict(
        vocab=len(Vocab.default()),
        pad=0,
        adducts=4,
        d=64,
        heads=4,
        enc_layers=2,
        dec_layers=4,
        ffn_mult=2,
        dropout=0.0,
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
        fp_bit_dropout=0.0,
        fp_gate_init=0.0,
    )
    base.update(overrides)
    return WriterConfig(**base)


def _make_batch(cfg: WriterConfig, vocab: Vocab, smis: list[str]):
    q = len(smis)
    bkt = Bucket(length=min(cfg.max_len, 40), queries=q, alone=0, synth=0)
    sh = BatchShape(bkt, cfg)
    buf, v = sh.empty(vocab.pad)
    for i, smi in enumerate(smis):
        canon = canonical_smiles(smi)
        assert canon is not None
        ids = vocab.encode(canon)
        assert ids is not None
        v["tokens"][i, : len(ids)] = ids.astype(np.uint8)
        mol = Chem.MolFromSmiles(canon)
        assert mol is not None
        fv = formula_vector(parse_formula(CalcMolFormula(mol)))
        v["formula"][i] = fv
        if cfg.fp_cond:
            v["fp_bits"][i] = pack_fp16384_smiles(canon)
        v["s_adduct"][i, 0] = 0
        v["s_ce"][i, 0, 0] = 20.0
        v["s_pmz"][i, 0] = 120.0 + 10.0 * i
        for p in range(4):
            v["p_slot"][i, p] = 0
            v["p_mz"][i, p] = 45.0 + 12.0 * p
            v["p_w"][i, p] = 0.8 - 0.15 * p
            v["p_sw"][i, p, 0] = 0.8 - 0.15 * p
            v["p_n"][i, p] = 1
            v["p_alt"][i, p, 0, 0] = min(int(fv[0]), 2)
            v["p_alt"][i, p, 0, I_H] = min(int(fv[I_H]), 3)
    tv = sh.views(torch.from_numpy(buf))
    return bkt, torch.from_numpy(buf), _split_views(tv, cfg)


def test_sample_correlated_fp_probs_mix_banks_and_dropout() -> None:
    packed = np.tile(np.stack([pack_fp16384_smiles(s) for s in DIVERSE_SMILES], axis=0), (8, 1))
    fvecs = np.tile(
        np.stack([formula_vector(parse_formula(CalcMolFormula(Chem.MolFromSmiles(s)))) for s in DIVERSE_SMILES], axis=0),
        (8, 1),
    )
    fp_u8 = torch.from_numpy(packed)
    fm = torch.from_numpy(fvecs)
    y = unpack_fp_bits(fp_u8)

    gen = torch.Generator(device="cpu").manual_seed(1234)
    p_hat, valid = sample_correlated_fp_probs(
        fp_u8,
        formula=fm,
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

    pred = (p_hat >= 0.5).float()
    for name, lo, hi, rlo, rhi, _ in FP_BANK_SPECS:
        yb = y[:, lo:hi]
        pb = pred[:, lo:hi]
        rec = float(((pb * yb).sum(-1) / yb.sum(-1).clamp(min=1.0)).mean().item())
        assert rlo - 0.12 <= rec <= rhi + 0.10, (name, rec, rlo, rhi)

    mean_p0 = float(p_hat[y < 0.5].mean().item())
    c2m3_p0 = float(p_hat[:, 9216:13312][y[:, 9216:13312] < 0.5].mean().item())
    assert mean_p0 <= 0.020, mean_p0
    assert c2m3_p0 <= 0.004, c2m3_p0

    fp_count = float(((pred == 1.0) & (y == 0.0)).sum(-1).float().mean().item())
    fn_count = float(((pred == 0.0) & (y == 1.0)).sum(-1).float().mean().item())
    assert fp_count > 10.0, fp_count
    assert fn_count > 30.0, fn_count

    ctx_smi = DIVERSE_SMILES[0]
    base_smi = DIVERSE_SMILES[2]
    fp_single = torch.from_numpy(pack_fp16384_smiles(base_smi)[None, :])
    ctx_single = torch.from_numpy(pack_fp16384_smiles(ctx_smi)[None, None, :])
    y_base = unpack_fp_bits(fp_single)[0]
    y_ctx = unpack_fp_bits(ctx_single[0])[0]
    ctx_only = (y_ctx > 0.5) & (y_base < 0.5)
    neither = (y_ctx < 0.5) & (y_base < 0.5)
    probs_sum = torch.zeros(FP_BITS)
    for sd in range(16):
        g_s = torch.Generator(device="cpu").manual_seed(500 + sd)
        p_s, v_s = sample_correlated_fp_probs(
            fp_single,
            ctx_fp_bits_u8=ctx_single,
            fp_drop_p=0.0,
            alone_fp_drop_p=0.0,
            generator=g_s,
        )
        assert bool(v_s.all())
        probs_sum += p_s[0]
    mean_ctx_only = float((probs_sum[ctx_only] / 16.0).mean().item())
    mean_neither = float((probs_sum[neither] / 16.0).mean().item())
    assert mean_ctx_only > mean_neither + 0.10, (mean_ctx_only, mean_neither)

    zero_fp = fp_u8.clone()
    zero_fp[0].zero_()
    gen_d = torch.Generator(device="cpu").manual_seed(77)
    _, valid_d = sample_correlated_fp_probs(
        zero_fp,
        formula=fm,
        queries=64,
        fp_drop_p=0.50,
        alone_fp_drop_p=0.25,
        generator=gen_d,
    )
    assert not bool(valid_d[0].item())
    q_drop = float((~valid_d[1:64]).float().mean().item())
    a_drop = float((~valid_d[64:]).float().mean().item())
    assert 0.30 <= q_drop <= 0.70, q_drop
    assert 0.10 <= a_drop <= 0.45, a_drop


def test_fp_gate_zero_init_bit_exact_and_v1_warm_start_and_real_val(tmp_path: Path) -> None:
    vocab = Vocab.default()
    cfg_v1 = _tiny_cfg(fp_cond=False, fp_gate_init=None, fp_bit_dropout=0.0)
    torch.manual_seed(7)
    model_v1 = AnalogWriter(cfg_v1, vocab).eval()
    for blk in model_v1.decoder:
        torch.nn.init.normal_(blk.out.weight, std=0.05)
        torch.nn.init.normal_(blk.cross_out.weight, std=0.05)
        torch.nn.init.normal_(blk.ffn[-1].weight, std=0.05)
    v1_path = tmp_path / "v1_best.pt"
    torch.save(
        {
            "schema": "c3_writer_s2_v1",
            "model": model_v1.state_dict(),
            "ema_model": model_v1.state_dict(),
            "config": asdict(cfg_v1),
            "vocab": vocab.tokens,
        },
        v1_path,
    )

    cfg_v3 = _tiny_cfg(fp_cond=True, fp_bit_dropout=0.25, fp_gate_init=0.0, fp_mask_invalid=False)
    model_v3 = AnalogWriter(cfg_v3, vocab)
    info = load_init_checkpoint(model_v3, v1_path, torch.device("cpu"), vocab=vocab)
    assert int(info["loaded_keys"]) == len(model_v1.state_dict())
    assert info["unexpected_keys"] == []
    assert all(k.startswith("fp_encoder.") for k in info["missing_keys"])
    assert "fp_encoder.fp_gate" in info["missing_keys"]
    for k, v in model_v1.state_dict().items():
        assert torch.equal(model_v3.state_dict()[k], v)

    bad_vocab_path = tmp_path / "bad_vocab.pt"
    torch.save({"model": model_v1.state_dict(), "vocab": ("<pad>", "<bos>", "<eos>")}, bad_vocab_path)
    with pytest.raises(ValueError, match="vocab"):
        load_init_checkpoint(model_v3, bad_vocab_path, torch.device("cpu"), vocab=vocab)

    bad_key_path = tmp_path / "bad_key.pt"
    torch.save(
        {"model": {**model_v1.state_dict(), "stray_param": torch.zeros(1)}, "vocab": vocab.tokens},
        bad_key_path,
    )
    with pytest.raises(ValueError, match="unexpected keys"):
        load_init_checkpoint(model_v3, bad_key_path, torch.device("cpu"), vocab=vocab)

    smis = ["CCO", "c1ccccc1O", "CC(=O)O"]
    bkt, buf, (tokens, formula, ev) = _make_batch(cfg_v3, vocab, smis)
    fp_bits = ev.pop("fp_bits")
    fp_probs = unpack_fp_bits(fp_bits)

    model_v3.eval()
    with torch.no_grad():
        ev_on = {**ev, "fp_probs": fp_probs, "fp_valid": torch.ones(len(smis), dtype=torch.bool)}
        ev_off = {**ev, "fp_probs": fp_probs, "fp_valid": torch.zeros(len(smis), dtype=torch.bool)}
        ev_none = {**ev, "fp_probs": None, "fp_valid": torch.zeros(len(smis), dtype=torch.bool)}
        logits_on = model_v3(tokens[:, :-1], formula, ev_on)
        logits_off = model_v3(tokens[:, :-1], formula, ev_off)
        logits_none = model_v3(tokens[:, :-1], formula, ev_none)
        assert float((logits_on - logits_off).abs().max().item()) == 0.0
        assert float((logits_on - logits_none).abs().max().item()) == 0.0

    cfg_v3_masked = _tiny_cfg(fp_cond=True, fp_bit_dropout=0.25, fp_gate_init=0.0, fp_mask_invalid=True)
    model_v3m = AnalogWriter(cfg_v3_masked, vocab)
    load_init_checkpoint(model_v3m, v1_path, torch.device("cpu"), vocab=vocab)
    model_v3m.eval()
    with torch.no_grad():
        logits_v1 = model_v1(tokens[:, :-1], formula, ev)
        logits_v3m_off = model_v3m(tokens[:, :-1], formula, ev_off)
        logits_v3m_none = model_v3m(tokens[:, :-1], formula, ev_none)
        assert float((logits_v3m_off - logits_v1).abs().max().item()) < 1e-6
        assert float((logits_v3m_none - logits_v1).abs().max().item()) < 1e-6

        ev_only = {k: ev[k] for k in ev if k not in ("c_idx", "p_analog", "c_tok", "c_formula", "c_feat")}
        mem_on, msk_on = model_v3m.encode(
            formula[:1],
            **{k: v[:1] for k, v in ev_only.items()},
            fp_probs=fp_probs[:1],
            fp_valid=torch.ones(1, dtype=torch.bool),
        )
        mem_off, msk_off = model_v3m.encode(
            formula[:1],
            **{k: v[:1] for k, v in ev_only.items()},
            fp_probs=None,
            fp_valid=torch.zeros(1, dtype=torch.bool),
        )
        assert bool(msk_on[0, -cfg_v3_masked.fp_tokens :].all().item())
        assert not bool(msk_off[0, -cfg_v3_masked.fp_tokens :].any().item())
        ws = WriterDecodeWorkspace(
            model_v3m,
            vocab,
            mem_on,
            msk_on,
            model_v3m.token_atoms,
            width=2,
            length=16,
            fp32=True,
            strict_smiles="none",
            use_compile=False,
            use_cuda_graph=False,
        )
        try:
            assert bool(ws.cache.mask[0, -cfg_v3_masked.fp_tokens :].all().item())
            ws.update_memory(mem_off, msk_off)
            assert not bool(ws.cache.mask[0, -cfg_v3_masked.fp_tokens :].any().item())
            ws.update_memory(mem_on, msk_on)
            assert bool(ws.cache.mask[0, -cfg_v3_masked.fp_tokens :].all().item())
        finally:
            ws.close()

    model_v3.train()
    ev_tr = {**ev, "fp_probs": fp_probs, "fp_valid": torch.ones(len(smis), dtype=torch.bool)}
    logits_tr = model_v3(tokens[:, :-1], formula, ev_tr)
    sums = teacher_sums(logits_tr, tokens[:, 1:].long(), cfg_v3.pad)
    loss = sums[:, 0].sum() / sums[:, 1].sum()
    loss.backward()
    assert model_v3.fp_encoder is not None
    assert model_v3.fp_encoder.fp_gate is not None
    assert model_v3.fp_encoder.fp_gate.grad is not None
    assert float(model_v3.fp_encoder.fp_gate.grad.abs().sum().item()) > 0.0

    cfg_v2_legacy = config_of({k: v for k, v in asdict(_tiny_cfg(fp_cond=True, fp_gate_init=None)).items() if k not in ("fp_bit_dropout", "fp_gate_init")})
    assert cfg_v2_legacy.fp_bit_dropout == 0.0
    assert cfg_v2_legacy.fp_gate_init is None
    m_v2 = AnalogWriter(cfg_v2_legacy, vocab)
    assert m_v2.fp_encoder is not None and m_v2.fp_encoder.fp_gate is None
    v2_path = tmp_path / "v2.pt"
    torch.save({"model": m_v2.state_dict(), "config": asdict(cfg_v2_legacy), "vocab": vocab.tokens}, v2_path)
    m_v2_reloaded, _, _ = load_writer_checkpoint(v2_path, device="cpu")
    assert m_v2_reloaded.fp_encoder is not None and m_v2_reloaded.fp_encoder.fp_gate is None

    npz_path = tmp_path / "val_real_fp.npz"
    real_probs = np.full((len(smis), FP_BITS), 0.15, dtype=np.float32)
    np.savez(npz_path, mol_id=np.array([10, 20, 30], dtype=np.int64), fp_probs=real_probs)
    stub_corpus = SimpleNamespace(held_mols=np.array([10, 20, 30], dtype=np.int64))
    pick = _eval_pick_indices(3, 3, seed=5)
    real_batches = load_val_real_fp_npz(npz_path, stub_corpus, pick, fp_bits=FP_BITS, batch_size=32)
    assert len(real_batches) == 1
    assert real_batches[0][0].shape == (3, FP_BITS)
    assert bool(real_batches[0][1].all())
    nll_real = evaluate_nll(model_v3, [(bkt, buf)], cfg_v3, torch.device("cpu"), None, use_fp=True, real_fp_batches=real_batches)
    assert math.isfinite(nll_real)

    _, _, (_, _, ev_attach) = _make_batch(cfg_v3, vocab, smis)
    _attach_fp_evidence(
        ev_attach,
        cfg_v3,
        use_fp=True,
        fp_drop_p=0.0,
        alone_fp_drop_p=0.0,
        fp_noise_mode="correlated",
        formula=formula,
        generator=torch.Generator().manual_seed(9),
    )
    assert "fp_probs" in ev_attach and "fp_valid" in ev_attach and "fp_bits" not in ev_attach


def test_fp_balanced_slices_and_deduplicate_valid_smiles_single_metric_key(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = Vocab.default()
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+"])
    cfg = _tiny_cfg(adducts=len(adduct_vocab), max_len=36, peaks=16, fp_gate_init=0.5)
    torch.manual_seed(31)
    model = AnalogWriter(cfg, vocab).eval()
    ad_carrier = adduct_carrier_table(adduct_vocab.names)
    scans = [{"adduct": "[M+H]+", "precursor_mz": 75.044, "ce": [20.0], "mz": [45.033, 57.033], "intensity": [100.0, 40.0]}]
    f_vec = formula_vector(parse_formula("C3H6O2"))
    formulas = f_vec[None, :]
    ev = build_evidence_rows([scans], formulas, adduct_vocab, cfg)
    seed_lib = make_analog_seed("CC(=O)O", np.array([45.033, 61.028]), np.array([1.0, 0.5]), sim=0.70, carrier=0, kind=0.0)
    assert seed_lib is not None
    q_fp = unpack_fp_bits(torch.from_numpy(pack_fp16384_smiles("CCC(=O)O"))).numpy()

    encode_calls: list[tuple[bool, bool]] = []
    orig_encode = model.encode

    def _spy_encode(*args, **kwargs):
        fp_p = kwargs.get("fp_probs")
        fp_v = kwargs.get("fp_valid")
        c_pres = kwargs.get("c_present")
        has_ctx = bool(c_pres is not None and c_pres.any().item())
        has_fp = bool(fp_p is not None and fp_v is not None and fp_v.all().item())
        if not has_fp:
            assert fp_p is None
            assert fp_v is not None and not bool(fp_v.any().item())
        encode_calls.append((has_ctx, has_fp))
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(model, "encode", _spy_encode)
    names, temps, kinds, use_fps = PORTFOLIO_PRESETS["fp_balanced"]
    assert len(names) == 4 and sum(use_fps) == 2 and use_fps == (True, False, True, False)
    decode_portfolio(
        model,
        vocab,
        ev,
        formulas,
        ad_carrier,
        spectral_analogs=[[seed_lib]],
        query_fp_probs=q_fp,
        preset="fp_balanced",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        seed=5,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert encode_calls == [(True, True), (True, False), (False, True), (False, False)]

    cfg_nofp = _tiny_cfg(adducts=len(adduct_vocab), max_len=36, peaks=16, fp_cond=False, fp_gate_init=None)
    model_nofp = AnalogWriter(cfg_nofp, vocab).eval()
    nofp_calls: list[bool] = []
    orig_nofp_encode = model_nofp.encode

    def _spy_nofp_encode(*args, **kwargs):
        c_pres = kwargs.get("c_present")
        nofp_calls.append(bool(c_pres is not None and c_pres.any().item()))
        return orig_nofp_encode(*args, **kwargs)

    monkeypatch.setattr(model_nofp, "encode", _spy_nofp_encode)
    decode_portfolio(
        model_nofp,
        vocab,
        ev,
        formulas,
        ad_carrier,
        spectral_analogs=[[seed_lib]],
        query_fp_probs=q_fp,
        preset="fp_balanced",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        seed=5,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert nofp_calls == [True, False]

    assert writer_decode._FAST_TAUT.GetMaxTautomers() == 64
    assert writer_decode._FAST_TAUT.GetMaxTransforms() == 64
    assert writer_decode._FAST_TAUT.GetReassignStereo() is False

    raw_smis = [
        "CCC(=O)O",
        "O=C(O)CC",
        "CCC(=O)O",
        "COC(C)=O",
        "CC(=O)OC",
        "COC(C)=O",
        "CC(=O)OC",
        "CC(O)C=O",
        "CC(=O)O",
    ]
    logps = np.array([-1.5, -0.8, -2.0, -1.2, -0.4, -1.9, -0.9, -2.5, -0.1], dtype=np.float32)
    done = np.ones(len(raw_smis), dtype=bool)
    max_l = 32
    ids = np.full((len(raw_smis), max_l), vocab.pad, dtype=np.uint8)
    for i, s in enumerate(raw_smis):
        enc = vocab.encode(s)
        assert enc is not None
        ids[i, : len(enc)] = enc

    mk_calls: list[str] = []
    orig_fast_mk = writer_decode._fast_metric_key

    def _counting_mk(smi: str):
        mk_calls.append(smi)
        return orig_fast_mk(smi)

    monkeypatch.setattr(writer_decode, "_fast_metric_key", _counting_mk)
    cands = deduplicate_valid_smiles(ids, logps, done, vocab, f_vec, max_candidates=16)

    expected_canons = []
    for s in raw_smis:
        m = Chem.MolFromSmiles(s)
        assert m is not None
        if np.array_equal(formula_vector(parse_formula(CalcMolFormula(m))), f_vec):
            c_smi = Chem.MolToSmiles(stereo_free(m))
            if c_smi not in expected_canons:
                expected_canons.append(c_smi)
    assert mk_calls == expected_canons
    assert len(mk_calls) == 3

    by_smi = {c.smiles: c for c in cands}
    c_acid = Chem.MolToSmiles(stereo_free(Chem.MolFromSmiles("CCC(=O)O")))
    c_ester = Chem.MolToSmiles(stereo_free(Chem.MolFromSmiles("COC(C)=O")))
    c_ald = Chem.MolToSmiles(stereo_free(Chem.MolFromSmiles("CC(O)C=O")))
    assert by_smi[c_ester].count == 4 and by_smi[c_ester].logp == pytest.approx(-0.4)
    assert by_smi[c_acid].count == 3 and by_smi[c_acid].logp == pytest.approx(-0.8)
    assert by_smi[c_ald].count == 1 and by_smi[c_ald].logp == pytest.approx(-2.5)
    assert [c.smiles for c in cands] == [c_ester, c_acid, c_ald]


def test_train_c3_writer_v3_cli_flags(tmp_path: Path) -> None:
    script_p = Path(__file__).resolve().parents[2] / "scripts/crossfit/train_c3_writer.py"
    spec = importlib.util.spec_from_file_location("train_c3_writer_v3_cli", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args_def = mod.parse_args(["--out", str(tmp_path)])
    assert args_def.fp_drop_p == pytest.approx(0.50)
    assert args_def.alone_fp_drop_p == pytest.approx(0.25)
    assert args_def.fp_noise_mode == "correlated"
    assert args_def.init_ckpt == ""
    assert args_def.val_bag_ckpt == ""
    assert args_def.val_real_fp_npz == ""
    assert TrainRecipe().fp_noise_mode == "correlated"

    args_v3 = mod.parse_args(
        [
            "--out",
            str(tmp_path),
            "--fp-cond",
            "--fp-bit-dropout",
            "0.25",
            "--fp-gate-init",
            "0.0",
            "--fp-noise-mode",
            "correlated",
            "--fp-drop-p",
            "0.50",
            "--alone-fp-drop-p",
            "0.25",
            "--alone-weight",
            "0.20",
            "--init-ckpt",
            "runs/crossfit/c3_writer_f0_s2_v1/best.pt",
            "--val-bag-ckpt",
            "runs/inverse_base/v7_1/best.pt",
        ]
    )
    assert args_v3.fp_bit_dropout == pytest.approx(0.25)
    assert args_v3.fp_gate_init == pytest.approx(0.0)
    assert args_v3.alone_weight == pytest.approx(0.20)
    assert args_v3.init_ckpt == "runs/crossfit/c3_writer_f0_s2_v1/best.pt"
    assert args_v3.val_bag_ckpt == "runs/inverse_base/v7_1/best.pt"


def test_cuda_graph_chunking_bit_exact_and_sync_reduction() -> None:
    assert _resolve_graph_chunk(None, 64, True) == 8
    assert _resolve_graph_chunk(None, 6, True) == 5
    assert _resolve_graph_chunk(None, 64, False) == 1
    assert _resolve_graph_chunk(12, 10, True) == 9
    assert _resolve_graph_chunk(1, 64, True) == 1
    for bad in (0, -2, True):
        with pytest.raises(ValueError):
            _resolve_graph_chunk(bad, 32, True)
    with pytest.raises(ValueError):
        _resolve_graph_chunk(None, 1, True)

    vocab = Vocab.default()
    cfg = _tiny_cfg(max_len=36, peaks=16, context=0, fp_cond=False, fp_gate_init=None)
    torch.manual_seed(17)
    model = AnalogWriter(cfg, vocab).eval()
    f_vec = formula_vector(parse_formula("C4H8O2"))
    counts_t = torch.as_tensor(f_vec[None, :])
    heavy = model.heavy(counts_t)
    hydrogens = counts_t[:, I_H].to(torch.int32)
    with torch.no_grad():
        mem, msk = model.encode_formula(counts_t)

    class _FakeGraph:
        def __init__(self, ws_ref: WriterDecodeWorkspace, steps: int) -> None:
            self._ws = ws_ref
            self._steps = steps
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            for _ in range(self._steps):
                self._ws._body()

    def _run_with_chunk(
        length: int,
        graph_chunk: int | None,
        *,
        mock_graph: bool,
        rounds: int,
        check_every: int,
        max_steps: int | None = None,
        early_exit_frac: float = 0.98,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        ws = WriterDecodeWorkspace(
            model,
            vocab,
            mem,
            msk,
            model.token_atoms,
            width=4,
            length=length,
            graph_chunk=graph_chunk,
            fp32=True,
            strict_smiles="constrained",
            use_compile=False,
            use_cuda_graph=False,
        )
        checks = 0
        orig_ef = ws._enough_finished

        def _spy_ef(frac: float) -> bool:
            nonlocal checks
            checks += 1
            return orig_ef(frac)

        ws._enough_finished = _spy_ef
        replays = 0
        if mock_graph:
            ws.use_cuda_graph = True
            ws.capture = lambda *args, **kwargs: None
            ws.graph = _FakeGraph(ws, ws.graph_chunk)
            rem = (length - 1) % ws.graph_chunk
            ws.remainder_graph = _FakeGraph(ws, rem) if rem else None
        try:
            ws.seed(123)
            ids_o, sc_o, done_o = ws.sample_rounds(
                heavy,
                rounds,
                hydrogens=hydrogens,
                max_steps=max_steps,
                early_exit_frac=early_exit_frac,
                check_every=check_every,
            )
            if mock_graph:
                replays = ws.graph.replays + (ws.remainder_graph.replays if ws.remainder_graph is not None else 0)
            return ids_o, sc_o, done_o, replays, checks
        finally:
            ws.close()

    for length in (24, 30, 33):
        ids_e, sc_e, done_e, _, chk_e = _run_with_chunk(length, 1, mock_graph=False, rounds=2, check_every=16)
        ids_1, sc_1, done_1, rep_1, chk_1 = _run_with_chunk(length, 1, mock_graph=True, rounds=2, check_every=16)
        ids_8, sc_8, done_8, rep_8, chk_8 = _run_with_chunk(length, 8, mock_graph=True, rounds=2, check_every=16)
        assert torch.equal(ids_8, ids_1)
        assert torch.equal(sc_8, sc_1)
        assert torch.equal(done_8, done_1)
        assert torch.equal(ids_8, ids_e)
        assert torch.equal(sc_8, sc_e)
        assert torch.equal(done_8, done_e)
        assert chk_8 == chk_1 == chk_e
        assert rep_8 < rep_1

    ids_ms1, sc_ms1, done_ms1, _, _ = _run_with_chunk(30, 1, mock_graph=True, rounds=1, check_every=16, max_steps=10)
    ids_ms8, sc_ms8, done_ms8, rep_ms8, _ = _run_with_chunk(
        30, 8, mock_graph=True, rounds=1, check_every=16, max_steps=10
    )
    assert torch.equal(ids_ms8, ids_ms1)
    assert torch.equal(sc_ms8, sc_ms1)
    assert torch.equal(done_ms8, done_ms1)
    assert rep_ms8 == 1

    _, _, _, _, chk_every8 = _run_with_chunk(33, 8, mock_graph=True, rounds=1, check_every=8, early_exit_frac=1.0)
    _, _, _, _, chk_every16 = _run_with_chunk(33, 8, mock_graph=True, rounds=1, check_every=16, early_exit_frac=1.0)
    assert chk_every16 <= chk_every8

    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+"])
    provider = WriterCandidateProvider(model, vocab, adduct_vocab, use_compile=False, use_cuda_graph=False)
    assert provider.check_every == 16
    assert provider.graph_chunk is None
    with pytest.raises(ValueError):
        WriterCandidateProvider(model, vocab, adduct_vocab, graph_chunk=0)


def test_deduplicate_valid_smiles_pre_dedup_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = Vocab.default()
    f_vec = formula_vector(parse_formula("C5H12O"))
    isomers = [
        "CCCCCO",
        "CCCC(C)O",
        "CCC(O)CC",
        "CCC(C)CO",
        "CC(C)CCO",
        "CC(C)(C)CO",
        "CC(C)C(C)O",
        "CCC(C)(C)O",
        "CCCCOC",
        "CCC(C)OC",
        "CC(C)COC",
        "CCCOC(C)",
    ]
    canons = [Chem.MolToSmiles(stereo_free(Chem.MolFromSmiles(s))) for s in isomers]
    assert len(set(canons)) == len(isomers)

    raw_rows: list[str] = []
    lp_rows: list[float] = []
    for idx, smi in enumerate(isomers):
        repeats = max(1, len(isomers) - idx)
        for r in range(repeats):
            raw_rows.append(smi)
            lp_rows.append(-0.5 - 0.1 * idx - 0.01 * r)

    max_l = 32
    ids = np.full((len(raw_rows), max_l), vocab.pad, dtype=np.uint8)
    for i, s in enumerate(raw_rows):
        enc = vocab.encode(s)
        assert enc is not None
        ids[i, : len(enc)] = enc
    logps = np.array(lp_rows, dtype=np.float32)
    done = np.ones(len(raw_rows), dtype=bool)

    mk_calls: list[str] = []
    orig_mk = writer_decode._fast_metric_key

    def _spy_mk(smi: str):
        mk_calls.append(smi)
        return orig_mk(smi)

    monkeypatch.setattr(writer_decode, "_fast_metric_key", _spy_mk)

    cands_cap = deduplicate_valid_smiles(ids, logps, done, vocab, f_vec, max_candidates=3)
    assert len(mk_calls) == 6
    assert len(cands_cap) == 3
    assert [c.smiles for c in cands_cap] == canons[:3]
    assert [c.count for c in cands_cap] == [12, 11, 10]

    mk_calls.clear()
    cands_all = deduplicate_valid_smiles(ids, logps, done, vocab, f_vec, max_candidates=None)
    assert len(mk_calls) == len(isomers)
    assert len(cands_all) == len(isomers)
    assert [c.smiles for c in cands_all[:3]] == [c.smiles for c in cands_cap]

    mk_calls.clear()
    assert deduplicate_valid_smiles(ids, logps, done, vocab, f_vec, max_candidates=0) == []
    assert mk_calls == []


def test_generate_for_queries_batched_grouping_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = Vocab.default()
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+"])
    cfg = _tiny_cfg(adducts=len(adduct_vocab), max_len=36, peaks=16, fp_gate_init=0.5)
    torch.manual_seed(29)
    model = AnalogWriter(cfg, vocab).eval()
    scans_a = [{"adduct": "[M+H]+", "precursor_mz": 75.044, "ce": [20.0], "mz": [45.033, 57.033], "intensity": [100.0, 40.0]}]
    scans_b = [{"adduct": "[M+H]+", "precursor_mz": 89.060, "ce": [20.0], "mz": [43.018, 71.049], "intensity": [90.0, 50.0]}]
    seed_lib = make_analog_seed("CC(=O)O", np.array([45.033, 61.028]), np.array([1.0, 0.5]), sim=0.70, carrier=0, kind=0.0)
    assert seed_lib is not None
    fp_a = unpack_fp_bits(torch.from_numpy(pack_fp16384_smiles("CCC(=O)O"))).numpy()
    fp_b = unpack_fp_bits(torch.from_numpy(pack_fp16384_smiles("CCCC(=O)O"))).numpy()

    provider = WriterCandidateProvider(
        model,
        vocab,
        adduct_vocab,
        preset="auto",
        draws_per_slice=4,
        width=4,
        max_candidates=12,
        seed=11,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert provider.generate_for_queries([]) == []
    with pytest.raises(ValueError):
        provider.generate_for_queries([], batch_q=0)
    with pytest.raises(ValueError):
        provider.generate_for_queries([], batch_q=True)

    single_q = {
        "scans": scans_a,
        "target_formulas": ["C3H6O2", "C4H8O2"],
        "spectral_analogs": [seed_lib],
        "query_fp_probs": fp_a,
    }
    single_direct = provider.generate_for_query(
        scans_a,
        ["C3H6O2", "C4H8O2"],
        spectral_analogs=[seed_lib],
        query_fp_probs=fp_a,
    )
    single_via_batch = provider.generate_for_queries([single_q])
    assert len(single_via_batch) == 1
    assert single_via_batch[0] == single_direct

    excl_q0 = {single_direct[0].key} if single_direct else set()
    calls: list[tuple[int, str]] = []
    orig_dp = writer_decode.decode_portfolio

    def _spy_dp(*args, **kwargs):
        formulas_arg = args[3]
        calls.append((len(formulas_arg), str(kwargs.get("preset", ""))))
        return orig_dp(*args, **kwargs)

    monkeypatch.setattr(writer_decode, "decode_portfolio", _spy_dp)

    queries = [
        {
            "scans": scans_a,
            "target_formulas": ["C3H6O2", "C4H8O2"],
            "spectral_analogs": [seed_lib],
            "query_fp_probs": fp_a,
            "exclude_keys": excl_q0,
        },
        {
            "scans": scans_b,
            "target_formulas": ["C3H6O2"],
            "spectral_analogs": None,
            "query_fp_probs": None,
        },
        {
            "scans": scans_b,
            "target_formulas": ["C4H8O2", "C3H6O2"],
            "spectral_analogs": [seed_lib],
            "query_fp_probs": fp_b,
        },
        {
            "scans": scans_a,
            "target_formulas": [],
        },
        {
            "scans": scans_a,
            "target_formulas": ["C3H6O2", "C4H8O2"],
            "spectral_analogs": [seed_lib],
            "query_fp_probs": fp_a,
            "max_candidates": 4,
        },
    ]
    batched = provider.generate_for_queries(queries, batch_q=2)
    assert len(batched) == len(queries)
    assert batched[3] == []
    assert calls == [(4, "fp_balanced"), (2, "fp_balanced"), (1, "blind")]
    assert all(c.key not in excl_q0 for c in batched[0])
    assert len(batched[4]) <= 4
    allowed_f = {
        tuple(formula_vector(parse_formula("C3H6O2")).tolist()),
        tuple(formula_vector(parse_formula("C4H8O2")).tolist()),
    }
    for qi in (0, 2, 4):
        for c in batched[qi]:
            mol = Chem.MolFromSmiles(c.smiles)
            assert mol is not None
            fv = tuple(formula_vector(parse_formula(CalcMolFormula(mol))).tolist())
            assert fv in allowed_f
    f_c3 = tuple(formula_vector(parse_formula("C3H6O2")).tolist())
    for c in batched[1]:
        mol = Chem.MolFromSmiles(c.smiles)
        assert mol is not None
        assert tuple(formula_vector(parse_formula(CalcMolFormula(mol))).tolist()) == f_c3
    provider.clear_workspaces()


def test_zero_comments_and_zero_docstrings_v3() -> None:
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / "src/casmi/models/writer/model.py",
        root / "src/casmi/models/writer/train.py",
        root / "src/casmi/models/writer/decode.py",
        root / "scripts/crossfit/train_c3_writer.py",
        root / "src/casmi/pipeline/crossfit/c3_online.py",
        root / "scripts/crossfit/eval_c3_online_bench_f0.py",
        root / "tests/pipeline/test_crossfit_c3_online.py",
        root / "tests/pipeline/test_eval_c3_online_bench.py",
        root / "tests/pipeline/test_c3_gate_llgen.py",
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
