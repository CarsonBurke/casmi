from __future__ import annotations

import ast
import tokenize as py_tokenize
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.core.chem import ELEMENT_INDEX, ELEMENT_MASSES, formula_vector, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.models.inverse.annotate import ion_deltas
from casmi.models.writer.annotate import (
    ALTS,
    DM_13C,
    DM_37CL,
    adduct_carrier_table,
    annotate_top_iso,
    fill_peak_analog_slot,
)
from casmi.models.writer.data import (
    DATA_ROOT,
    DEFAULT_ANALOG_IDX_F0,
    DEFAULT_ANALOG_NBRS_F0,
    DEFAULT_DISTILL_DIR,
    WRITER_NP_PRIOR_SCHEMA,
    BatchShape,
    Bucket,
    CrossfitAnalogStore,
    DistillSynthStore,
    NpPriorStore,
    WriterBatchDataset,
    assert_no_fold_leakage,
    assert_np_prior_fold_disjoint,
    compute_fold_guard,
    filter_analog_edges,
    filter_np_prior_mask,
    load_or_build_np_prior_cache,
    murcko_scaffold_hash,
)
from casmi.models.writer.decode import (
    WriterCandidateProvider,
    WriterDecodeWorkspace,
    build_context_rows,
    build_evidence_rows,
    decode_portfolio,
    make_analog_seed,
    make_extra_candidates_fn,
)
from casmi.models.writer.grammar import FormulaConstrainedGrammar
from casmi.models.writer.model import (
    N_ELEMENTS,
    AnalogWriter,
    WriterConfig,
    teacher_sums,
)
from casmi.models.writer.train import TrainRecipe
from casmi.models.writer.vocab import (
    Vocab,
    canonical_smiles,
    formula_heavy_and_h,
    heavy_counts,
    random_smiles,
    tokenize,
)
from casmi.nn.training import EMA, lr_at, make_optimizers, set_lr_scale
from casmi.pipeline.crossfit import folds

I_H = ELEMENT_INDEX["H"]


def _tiny_config(**overrides) -> WriterConfig:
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
    )
    base.update(overrides)
    return WriterConfig(**base)


def _synthetic_batch(
    cfg: WriterConfig,
    vocab: Vocab,
    smiles_list: list[str],
    *,
    with_context: bool = True,
    pad_slots: tuple[int, ...] = (),
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    b = len(smiles_list)
    length = min(cfg.max_len, 32)
    bkt = Bucket(length=length, queries=b, alone=0, synth=0)
    sh = BatchShape(bkt, cfg)
    buf, v = sh.empty(vocab.pad)
    for i, smi in enumerate(smiles_list):
        ids = vocab.encode(smi)
        assert ids is not None and len(ids) <= length
        v["tokens"][i, : len(ids)] = ids.astype(np.uint8)
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        fvec = formula_vector(parse_formula(CalcMolFormula(mol)))
        v["formula"][i] = fvec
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
                if r in pad_slots:
                    continue
                alt_smi = smiles_list[(i + r + 1) % b]
                c_ids = vocab.encode(alt_smi)
                assert c_ids is not None and len(c_ids) <= la
                v["c_tok"][i, r, : len(c_ids)] = c_ids.astype(np.uint8)
                c_mol = Chem.MolFromSmiles(alt_smi)
                v["c_formula"][i, r] = formula_vector(parse_formula(CalcMolFormula(c_mol)))
                v["c_feat"][i, r, 0] = 0.65
                v["c_feat"][i, r, 1] = 0.55
                v["c_feat"][i, r, 2] = 0.40
                v["c_feat"][i, r, 3] = 0.15
                if cfg.context_v2:
                    v["c_feat"][i, r, 4] = 0.25
                    v["c_feat"][i, r, 5] = float(r % 2)
                for p in range(n_p):
                    if p % 2 == 0:
                        v["p_analog"][i, p, r, 0] = 0.5
                        v["p_analog"][i, p, r, 1] = 0.05
                    elif p % 3 == 0:
                        v["p_analog"][i, p, r, 2] = 0.3
                        v["p_analog"][i, p, r, 3] = -0.05
    t_views = sh.views(torch.from_numpy(buf))
    ev = {k: val for k, val in t_views.items() if k not in ("tokens", "formula")}
    return t_views["tokens"], t_views["formula"], ev


def test_vocab_roundtrip_and_helpers():
    vocab = Vocab.default()
    assert len(vocab) == 52
    assert vocab.pad == 0
    assert vocab.bos == 1
    assert vocab.eos == 2
    samples = [
        "CCO",
        "c1ccccc1",
        "O=C(O)c1ccccc1O",
        "[O-][N+](=O)c1ccccc1",
        "O=c1cccc[nH]1",
        "CC(=O)Nc1ccc(O)cc1",
        "CCS(=O)(=O)C",
        "OP(=O)(O)O",
        "C1CC2(CC1)CCC2",
        "Clc1ccc(Br)cc1",
        "Fc1ccc(I)cc1",
    ]
    rng = np.random.default_rng(42)
    for smi in samples:
        canon = canonical_smiles(smi)
        assert canon is not None
        ids = vocab.encode(canon)
        assert ids is not None
        assert int(ids[0]) == vocab.bos and int(ids[-1]) == vocab.eos
        assert vocab.decode(ids) == canon
        mol = Chem.MolFromSmiles(canon)
        assert mol is not None
        rs = random_smiles(mol, rng)
        assert canonical_smiles(rs) == canon
        r_ids = vocab.encode(rs)
        assert r_ids is not None
        assert vocab.decode(r_ids) == rs
    hv, h = formula_heavy_and_h("C6H12O6")
    assert h == 12
    assert np.array_equal(hv, heavy_counts("C6H12O6"))
    assert len(tokenize("C%10CCCC%10")) == 7


def _replay_grammar(grammar: FormulaConstrainedGrammar, vocab: Vocab, smiles: list[str], formulas: list[str], *, valid_final: bool = True):
    batch = len(smiles)
    ids = [vocab.encode(s)[1:] for s in smiles]
    atoms = torch.as_tensor(vocab.atoms(), dtype=torch.int32)
    remaining = torch.stack([torch.as_tensor(heavy_counts(f), dtype=torch.int32) for f in formulas])
    charges = torch.tensor([int(Chem.GetFormalCharge(Chem.MolFromSmiles(s))) for s in smiles], dtype=torch.int32)
    grammar.reset(torch.as_tensor([parse_formula(f).get("H", 0) for f in formulas], dtype=torch.int32), charges)
    for pos in range(max(map(len, ids))):
        live = torch.tensor([pos < len(row) for row in ids])
        token = torch.tensor([int(row[pos]) if pos < len(row) else vocab.pad for row in ids])
        allowed = grammar.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, pos + 1)
        actual = allowed[torch.arange(batch), token]
        expected = live if valid_final else live & (token != vocab.eos)
        assert torch.equal(actual & live, expected), (pos, [vocab.tokens[int(i)] for i in token], actual, expected)
        grammar.advance(token, live & actual)
        remaining -= atoms[token] * live[:, None]


def test_grammar_v2_replay_and_blocking():
    vocab = Vocab.default()
    smiles = [
        "O=C(O)C(=O)O",
        "CC[NH2+]C",
        "[O-][N+](=O)c1ccccc1",
        "O=c1cccc[nH]1",
        "c1ccc2ccccc2c1",
        "c1ccsc1",
        "p1ccccc1",
        "[n+]1ccccc1",
        "c1ccccc1c2ccccc2",
        "C1CC2(CC1)CCC2",
        "C%10CCCC%10",
        "CCS(=O)(=O)C",
        "OP(=O)(O)O",
        "C1=CC=CC=C1",
        "c1ccccc-1",
        "C=1CCC=1",
        "C=1C=CC=1",
        "C#1CCCC#1",
        "C=1(C)CCC=1",
    ]
    formulas = [CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
    g = FormulaConstrainedGrammar(vocab, len(smiles), 80, "cpu")
    _replay_grammar(g, vocab, smiles, formulas)
    _replay_grammar(g, vocab, smiles[::-1], formulas[::-1])

    bad_smiles = ["CC", "c1ccccc1", "C1CC1"]
    bad_formulas = ["C2H4", "C6H8", "C3H4"]
    g2 = FormulaConstrainedGrammar(vocab, len(bad_smiles), 24, "cpu")
    ids = [vocab.encode(s)[1:] for s in bad_smiles]
    atoms = torch.as_tensor(vocab.atoms(), dtype=torch.int32)
    remaining = torch.stack([torch.as_tensor(heavy_counts(f), dtype=torch.int32) for f in bad_formulas])
    g2.reset(torch.as_tensor([parse_formula(f).get("H", 0) for f in bad_formulas], dtype=torch.int32))
    ever_blocked = torch.zeros(len(bad_smiles), dtype=torch.bool)
    for pos in range(max(map(len, ids))):
        live = torch.tensor([pos < len(row) for row in ids])
        token = torch.tensor([int(row[pos]) if pos < len(row) else vocab.pad for row in ids])
        allowed = g2.mask((atoms <= remaining[:, None]).all(-1), (remaining == 0).all(-1), remaining, pos + 1)
        actual = allowed[torch.arange(len(bad_smiles)), token]
        ever_blocked |= live & (~actual)
        g2.advance(token, live & actual)
        remaining -= atoms[token] * (live & actual)[:, None]
    assert bool(ever_blocked.all())


def test_grammar_v2_random_draws_exact_formula_and_rdkit_valid():
    vocab = Vocab.default()
    atoms = torch.as_tensor(vocab.atoms(), dtype=torch.int32)
    prior_w = torch.ones(len(vocab), dtype=torch.float32)
    for i, tok in enumerate(vocab.tokens):
        if tok.isdecimal() or tok.startswith("%") or tok.startswith("["):
            prior_w[i] = 0.05
        elif tok in ("c", "n", "o", "s", "p", "(", ")", "=", "#", "-"):
            prior_w[i] = 0.25
    target_formulas = ["C4H10O", "C6H6", "C5H5N", "C4H8O2", "C3H7NO", "C6H12", "C4H4S", "C2H5Cl"]
    draws_per_formula = 128
    max_len = 36
    gen = torch.Generator(device="cpu").manual_seed(12345)
    total_valid = 0

    for f_str in target_formulas:
        hv_np, h_cnt = formula_heavy_and_h(f_str)
        target_vec = formula_vector(parse_formula(f_str))
        g = FormulaConstrainedGrammar(vocab, draws_per_formula, max_len, "cpu")
        remaining = torch.as_tensor(hv_np, dtype=torch.int32)[None].expand(draws_per_formula, -1).clone()
        g.reset(torch.full((draws_per_formula,), h_cnt, dtype=torch.int32))
        done = torch.zeros(draws_per_formula, dtype=torch.bool)
        failed = torch.zeros(draws_per_formula, dtype=torch.bool)
        ids = torch.full((draws_per_formula, max_len), vocab.pad, dtype=torch.long)
        ids[:, 0] = vocab.bos

        for pos in range(1, max_len):
            heavy_allowed = (atoms[None] <= remaining[:, None]).all(-1)
            heavy_complete = (remaining == 0).all(-1)
            allowed = g.mask(heavy_allowed, heavy_complete, remaining, pos)
            inactive = done | failed
            newly_failed = (~allowed.any(-1)) & (~inactive)
            failed |= newly_failed
            inactive = done | failed
            probs = allowed.float() * prior_w[None]
            probs[inactive] = 0.0
            probs[inactive, vocab.eos] = 1.0
            tok = torch.multinomial(probs, 1, generator=gen)[:, 0]
            active = ~inactive
            g.advance(tok, active)
            done |= active & (tok == vocab.eos)
            remaining -= atoms[tok] * active[:, None]
            ids[:, pos] = torch.where(active, tok, vocab.pad)
            if bool((done | failed).all()):
                break

        n_done = int(done.sum().item())
        assert n_done >= 1, f"no completed draw for {f_str}"
        n_rdkit_ok = 0
        for row_i in torch.nonzero(done, as_tuple=False).flatten().tolist():
            smi = vocab.decode(ids[row_i])
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            n_rdkit_ok += 1
            got_vec = formula_vector(parse_formula(CalcMolFormula(mol)))
            assert np.array_equal(got_vec, target_vec), (f_str, smi, CalcMolFormula(mol))
            assert Chem.GetFormalCharge(mol) == 0
        assert n_rdkit_ok >= 1, f"no RDKit-valid draw for {f_str}"
        total_valid += n_rdkit_ok

    assert total_valid >= len(target_formulas) * 4


def test_analog_writer_param_count_and_dtype_parity():
    vocab = Vocab.default()
    full_model = AnalogWriter(WriterConfig(), vocab)
    n_params = sum(p.numel() for p in full_model.parameters())
    assert 58_000_000 <= n_params <= 61_000_000

    cfg = _tiny_config()
    torch.manual_seed(7)
    model = AnalogWriter(cfg, vocab).eval()
    for blk in model.decoder:
        torch.nn.init.normal_(blk.out.weight, std=0.05)
        torch.nn.init.normal_(blk.cross_out.weight, std=0.05)
        torch.nn.init.normal_(blk.ffn[-1].weight, std=0.05)
    for ca in model.ctx_attn or ():
        torch.nn.init.normal_(ca.out.weight, std=0.05)
    torch.nn.init.normal_(model.peak_analog_out.weight, std=0.05)
    tokens, formula, ev = _synthetic_batch(cfg, vocab, ["CCO", "c1ccccc1", "CC(=O)O"])
    with torch.no_grad():
        logits_fp32 = model(tokens[:, :-1], formula, ev)
        mf_fp32 = model.mass(torch.tensor([500.25]))
    assert logits_fp32.shape == (3, tokens.shape[1] - 1, len(vocab))
    assert torch.isfinite(logits_fp32).all()

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits_bf16 = model(tokens[:, :-1], formula, ev)
    assert torch.isfinite(logits_bf16).all()
    assert (logits_fp32 - logits_bf16.float()).abs().max().item() < 0.25

    model_fp16 = AnalogWriter(cfg, vocab).eval()
    model_fp16.load_state_dict(model.state_dict())
    model_fp16.half()
    assert model_fp16.element_mass.dtype == torch.float64
    assert model_fp16.mass.omega.dtype == torch.float64
    assert model_fp16.rot_phase.dtype == torch.float32
    assert model_fp16.rot_cycles.dtype == torch.float32
    with torch.no_grad():
        mf_fp16 = model_fp16.mass(torch.tensor([500.25]))
        logits_fp16 = model_fp16(tokens[:, :-1], formula, ev)
    assert (mf_fp32 - mf_fp16).abs().max().item() < 1e-5
    assert torch.isfinite(logits_fp16).all()
    assert (logits_fp32 - logits_fp16.float()).abs().max().item() < 0.15


def test_analog_writer_context_grad_flow_and_padded_gate_masking():
    vocab = Vocab.default()
    smiles = ["CCO", "c1ccccc1", "CC(=O)O"]

    for ctx_slots in (0, 4):
        cfg = _tiny_config(context=ctx_slots, context_v2=(ctx_slots > 0))
        torch.manual_seed(11 + ctx_slots)
        model = AnalogWriter(cfg, vocab).train()
        tokens, formula, ev = _synthetic_batch(cfg, vocab, smiles, with_context=(ctx_slots > 0))
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for step_i in range(2):
            opt.zero_grad(set_to_none=True)
            logits = model(tokens[:, :-1], formula, ev)
            sums = teacher_sums(logits, tokens[:, 1:].long(), cfg.pad)
            loss = sums[:, 0].sum() / sums[:, 1].sum()
            loss.backward()
            if ctx_slots > 0:
                for ca in model.ctx_attn:
                    assert ca.out.weight.grad is not None and ca.out.weight.grad.abs().sum().item() > 0.0
                if step_i == 1:
                    assert model.peak_analog_out.weight.grad is not None
                    assert model.peak_analog_out.weight.grad.abs().sum().item() > 0.0
                    for name in ("ctx_meta", "ctx_conserved", "ctx_shifted", "ctx_unexplained", "ctx_out"):
                        grad = getattr(model, name).weight.grad
                        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum().item() > 0.0
                    assert model.ctx_gate[0].weight.grad is not None
                    assert model.ctx_gate[0].weight.grad.abs().sum().item() > 0.0
            opt.step()

    cfg = _tiny_config(context=4, context_v2=True)
    torch.manual_seed(19)
    model = AnalogWriter(cfg, vocab).eval()
    tokens, formula, ev_a = _synthetic_batch(cfg, vocab, smiles, with_context=True, pad_slots=(2, 3))
    _, _, ev_b = _synthetic_batch(cfg, vocab, smiles, with_context=True, pad_slots=(2, 3))
    ev_b["c_formula"][:, 2:, :] = 99
    ev_b["c_feat"][:, 2:, :] = 7.5
    ev_b["p_analog"][:, :, 2:, :] = 3.25
    with torch.no_grad():
        la = model(tokens[:, :-1], formula, ev_a)
        lb = model(tokens[:, :-1], formula, ev_b)
    assert torch.isfinite(la).all() and torch.isfinite(lb).all()
    assert (la - lb).abs().max().item() == 0.0

    _, _, ev_all_pad = _synthetic_batch(cfg, vocab, smiles, with_context=False)
    ev_all_pad["c_feat"][:] = 5.0
    ev_all_pad["p_analog"][:] = 2.0
    with torch.no_grad():
        l_pad = model(tokens[:, :-1], formula, ev_all_pad)
    assert torch.isfinite(l_pad).all()


@pytest.mark.parametrize("context_slots", [0, 4])
def test_kv_cache_decode_exact_logit_parity(context_slots: int):
    vocab = Vocab.default()
    cfg = _tiny_config(context=context_slots, context_v2=(context_slots > 0))
    torch.manual_seed(23 + context_slots)
    model = AnalogWriter(cfg, vocab).eval()
    for ca in model.ctx_attn or ():
        torch.nn.init.normal_(ca.out.weight, std=0.05)
    for blk in model.decoder:
        torch.nn.init.normal_(blk.out.weight, std=0.05)
        torch.nn.init.normal_(blk.cross_out.weight, std=0.05)
        torch.nn.init.normal_(blk.ffn[-1].weight, std=0.05)

    smiles = ["CCO", "c1ccccc1", "CC(=O)O"]
    tokens, formula, ev = _synthetic_batch(cfg, vocab, smiles, with_context=(context_slots > 0))
    inputs = tokens[:, :-1].long()
    ev_only = {k: ev[k] for k in ev if k not in ("c_idx", "p_analog", "c_tok", "c_formula", "c_feat")}

    with torch.no_grad():
        if context_slots > 0:
            c_present = (ev["c_tok"] != cfg.pad).any(-1)
            mem, msk = model.encode(formula, **ev_only, p_analog=ev["p_analog"], c_present=c_present)
            cm, cmk = model.encode_context(
                formula, mem[:, 1 + cfg.spectra :], ev["c_tok"], ev["c_formula"], ev["c_feat"], ev["p_analog"], p_w=ev["p_w"]
            )
        else:
            mem, msk = model.encode(formula, **ev_only)
            cm = cmk = None
        remaining = model.heavy(formula)[:, None] - model.token_atoms[inputs].cumsum(1)
        full_logits = model.decode(inputs, remaining, mem, msk, cm, cmk)

        cache = model.init_cache(mem, msk, max_len=inputs.shape[1], ctx_mem=cm, ctx_mask=cmk)
        step_logits = []
        for t in range(inputs.shape[1]):
            step_logits.append(model.step(inputs[:, t], remaining[:, t], cache))
        cached_logits = torch.stack(step_logits, dim=1)

    max_diff = (full_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-3, f"KV-cache parity diff {max_diff} >= 1e-3"

    if context_slots > 0:
        ws = WriterDecodeWorkspace(
            model,
            vocab,
            mem,
            msk,
            model.token_atoms,
            width=2,
            length=inputs.shape[1] + 1,
            fp32=True,
            ctx_mem=cm,
            ctx_mask=cmk,
            compact_cross=True,
            grouped_cross=True,
            strict_smiles="constrained",
            use_compile=False,
            use_cuda_graph=False,
        )
        ws.reset(model.heavy(formula), formula[:, I_H].to(torch.int32))
        with torch.no_grad():
            step0_ws = model.step(ws.token, ws.remaining, ws.cache)
        rep0 = full_logits[:, 0, :][:, None, :].expand(-1, 2, -1).reshape(-1, len(vocab))
        assert (step0_ws - rep0).abs().max().item() < 1e-3
        ws.close()


def test_decode_workspace_portfolio_and_c3_adapter():
    vocab = Vocab.default()
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+"])
    cfg = _tiny_config(adducts=len(adduct_vocab), max_len=36, peaks=32)
    torch.manual_seed(31)
    model = AnalogWriter(cfg, vocab).eval()

    scans = [
        {"adduct": "[M+H]+", "precursor_mz": 75.044, "ce": [20.0, 0.0, -5.0], "mz": [45.033, 57.033], "intensity": [100.0, 40.0]},
        {"adduct": "[M+Na]+", "precursor_mz": float("nan"), "collision_energy_ev": [40.0], "mz": [45.033], "intensity": [80.0]},
    ]
    formulas = np.stack([formula_vector(parse_formula("C3H6O2"))], axis=0)
    ev = build_evidence_rows([scans], formulas, adduct_vocab, cfg)
    assert np.isfinite(ev["s_pmz"]).all()
    assert ev["s_pmz"][0, 1] == 0.0
    assert np.isnan(ev["s_ce"][0, 0, 1]) and np.isnan(ev["s_ce"][0, 0, 2])
    assert ev["s_ce"][0, 1, 0] == 40.0
    ad_carrier = adduct_carrier_table(adduct_vocab.names)

    seed_lib = make_analog_seed("CC(=O)O", np.array([45.033, 61.028]), np.array([1.0, 0.5]), sim=0.72, carrier=0, kind=0.0)
    seed_db = make_analog_seed("COC(=O)C", np.array([45.033, 57.033]), np.array([0.9, 0.4]), sim=0.60, carrier=0, kind=1.0)
    assert seed_lib is not None and seed_db is not None

    ctx_lib = build_context_rows(ev, formulas, cfg, vocab, ad_carrier, spectral_analogs=[[seed_lib]], slice_kind="lib")
    assert ctx_lib["c_feat"][0, 0, 0] > 0.0
    assert abs(float(ctx_lib["c_feat"][0, 0, 0]) - 0.72) > 1e-4
    assert ctx_lib["c_feat"][0, 0, 1] >= ctx_lib["c_feat"][0, 0, 0] - 1e-6

    with pytest.raises(ValueError):
        decode_portfolio(model, vocab, ev, formulas, ad_carrier, preset="blind", draws_per_slice=0, fp32=True, use_compile=False, use_cuda_graph=False)

    cands_list = decode_portfolio(
        model,
        vocab,
        ev,
        formulas,
        ad_carrier,
        spectral_analogs=[[seed_lib]],
        db_seeds=[[seed_db]],
        preset="v2",
        draws_per_slice=8,
        width=8,
        max_candidates=32,
        seed=5,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert len(cands_list) == 1
    target_vec = formulas[0]
    for c in cands_list[0]:
        mol = Chem.MolFromSmiles(c.smiles)
        assert mol is not None
        assert np.array_equal(formula_vector(parse_formula(CalcMolFormula(mol))), target_vec)
        assert c.source == "c3_writer"

    provider = WriterCandidateProvider(
        model,
        vocab,
        adduct_vocab,
        preset="v2",
        draws_per_slice=8,
        width=8,
        max_candidates=16,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    extra_fn = make_extra_candidates_fn(provider)
    excl = {c.key for c in cands_list[0][:1]}
    bag_ctx = {
        "molecule_id": "q0",
        "query_mass": 74.0368,
        "scans": scans,
        "top_formulas": ["C3H6O2"],
        "top_formula_vecs": [target_vec],
        "cat_top_smiles": ["COC(=O)C"],
    }
    seeds_ctx = {
        "spec_seeds": [("QTBSBXVTEAMEQO", "CC(=O)O", 60.0211, 0.72)],
        "analog_neighbors": [
            {
                "ref_key": "QTBSBXVTEAMEQO",
                "ref_smiles": "CC(=O)O",
                "ref_mz": np.array([45.033, 61.028], dtype=np.float32),
                "ref_w": np.array([1.0, 0.5], dtype=np.float32),
                "sim": 0.72,
                "adduct": "[M+H]+",
            }
        ],
        "exclude_keys": excl,
    }
    rows = extra_fn(bag_ctx, seeds_ctx)
    assert all(r["key"] not in excl for r in rows)
    for r in rows:
        assert r["route"] == "c3_writer"
        mol = Chem.MolFromSmiles(r["smiles"])
        assert mol is not None
        assert np.array_equal(formula_vector(parse_formula(CalcMolFormula(mol))), target_vec)

    mem_b, msk_b = model.encode_formula(torch.as_tensor(np.stack([formula_vector(parse_formula("C2H6Si"))])))
    ws_oov = WriterDecodeWorkspace(
        model,
        vocab,
        mem_b,
        msk_b,
        model.token_atoms,
        width=2,
        length=12,
        fp32=True,
        strict_smiles=False,
        use_compile=False,
        use_cuda_graph=False,
    )
    _, sc_oov, done_oov = ws_oov.sample_rounds(
        model.heavy(torch.as_tensor(np.stack([formula_vector(parse_formula("C2H6Si"))]))), 1
    )
    assert not bool(done_oov.any()) and not bool(torch.isfinite(sc_oov).any())
    ws_oov.close()


def test_fold_disjoint_guard_and_leak_assertions():
    fold_arr = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int8)
    buf_arr = np.array([0, 0, 1, 0, 0, 2, 0, 0], dtype=np.uint8)
    clu_arr = np.array([10, 10, 20, 21, 30, 31, 40, 50], dtype=np.int64)
    mol_keys = [f"KEY{i:011d}" for i in range(len(fold_arr))]
    mol_all_keys = [frozenset({k}) for k in mol_keys]
    mol_all_keys[7] = frozenset({mol_keys[7], mol_keys[3]})

    guard = compute_fold_guard(fold_arr, buf_arr, clu_arr, (0,))
    expected_fit = folds.fit_mask(fold_arr, buf_arr, (0,))
    assert np.array_equal(guard.fit_mask, expected_fit)
    assert not guard.fit_mask[0] and not guard.fit_mask[1]
    assert not guard.fit_mask[2]
    assert guard.fit_mask[3] and guard.fit_mask[4] and guard.fit_mask[5] and guard.fit_mask[6] and guard.fit_mask[7]

    idx_mol = np.arange(len(fold_arr), dtype=np.int64)
    idx_clu = clu_arr.copy()
    cand_nb = np.array([3, 0, 1, 2, 7, 4, 5, 6], dtype=np.int32)
    cand_sim = np.array([1.0, 0.99, 0.95, 0.90, 0.88, 0.85, 0.80, 0.75], dtype=np.float32)
    out_idx, out_mol, _ = filter_analog_edges(
        3,
        frozenset({mol_keys[3], mol_keys[5]}),
        cand_nb,
        cand_sim,
        idx_mol,
        idx_clu,
        guard,
        mol_all_keys,
        4,
    )
    assert out_mol == [4, 6]
    assert out_idx == [4, 6]

    assert_no_fold_leakage(np.array([3, 4]), np.array([[4, 6], [6, 7]]), fold_arr, buf_arr, clu_arr, (0,))

    with pytest.raises(AssertionError):
        assert_no_fold_leakage(np.array([0, 3]), np.array([[4, 6], [6, 7]]), fold_arr, buf_arr, clu_arr, (0,))
    with pytest.raises(AssertionError):
        assert_no_fold_leakage(np.array([2, 3]), np.array([[4, 6], [6, 7]]), fold_arr, buf_arr, clu_arr, (0,))
    with pytest.raises(AssertionError):
        assert_no_fold_leakage(np.array([3, 4]), np.array([[0, 6], [6, 7]]), fold_arr, buf_arr, clu_arr, (0,))
    with pytest.raises(AssertionError):
        assert_no_fold_leakage(np.array([3, 4]), np.array([[2, 6], [6, 7]]), fold_arr, buf_arr, clu_arr, (0,))
    with pytest.raises(AssertionError):
        assert_no_fold_leakage(np.array([3, 4]), np.array([[3, 6], [6, 7]]), fold_arr, buf_arr, clu_arr, (0,))


def test_real_crossfit_f0_analog_edges_leak_free():
    folds_p = DATA_ROOT / "data/tmp/crossfit_20261212/folds.parquet"
    if not (folds_p.is_file() and DEFAULT_ANALOG_IDX_F0.is_dir() and DEFAULT_ANALOG_NBRS_F0.is_dir()):
        pytest.skip("F0 analog mmap not present")
    ft = pl.read_parquet(folds_p).sort("mol_id")
    fold_arr = ft["fold"].to_numpy().astype(np.int8)
    buf_arr = ft["buffer"].to_numpy().astype(np.uint8)
    clu_arr = ft["cluster"].to_numpy().astype(np.int64)
    keys = ft["key"].to_list()
    all_keys = [frozenset({k}) for k in keys]
    guard = compute_fold_guard(fold_arr, buf_arr, clu_arr, (0,))
    store = CrossfitAnalogStore(DEFAULT_ANALOG_IDX_F0, DEFAULT_ANALOG_NBRS_F0, guard)
    try:
        fit_mols = np.flatnonzero(guard.fit_mask)
        rng = np.random.default_rng(2026)
        sample_mols = rng.choice(fit_mols, size=min(256, len(fit_mols)), replace=False)
        nb_mat = np.full((len(sample_mols), 4), -1, dtype=np.int64)
        for i, m in enumerate(sample_mols.tolist()):
            _, nms, _ = filter_analog_edges(
                m,
                all_keys[m],
                np.asarray(store.pos_idx[m]),
                np.asarray(store.pos_sim[m], dtype=np.float32),
                store.mol_id,
                store.cluster,
                guard,
                all_keys,
                4,
            )
            for j, nm in enumerate(nms):
                nb_mat[i, j] = nm
        assert_no_fold_leakage(sample_mols, nb_mat, fold_arr, buf_arr, clu_arr, (0,))
        assert int((nb_mat >= 0).sum()) > 0
    finally:
        store.release_cache()


def test_distill_store_fail_closed_for_held_fold(tmp_path: Path):
    vocab = Vocab.default()
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-"])
    if DEFAULT_DISTILL_DIR.is_dir():
        with pytest.raises(ValueError, match="not certified S2"):
            DistillSynthStore(DEFAULT_DISTILL_DIR, set(), vocab, adduct_vocab, held=(0,))
    bad_dir = tmp_path / "unverified_distill"
    bad_dir.mkdir()
    with pytest.raises(ValueError, match="requires an S2"):
        DistillSynthStore(bad_dir, set(), vocab, adduct_vocab, held=(0,))


def test_annotate_top_iso_branch_and_bound_and_same_polarity_analog():
    fvec = formula_vector(parse_formula("C14H18ClNO3")).astype(np.int64)
    deltas = ion_deltas(1, float("nan"))
    frag_a = formula_vector(parse_formula("C7H6ClO")).astype(np.float64)
    m_mono = float(frag_a @ ELEMENT_MASSES) + float(deltas[0])
    m_c13 = m_mono + DM_13C
    m_cl37 = m_mono + DM_37CL
    mz = np.array([m_mono, m_c13, m_cl37, 50.0001], dtype=np.float64)
    alt = np.zeros((len(mz), ALTS, N_ELEMENTS), dtype=np.uint8)
    err = np.zeros((len(mz), ALTS), dtype=np.int16)
    kind = np.zeros((len(mz), ALTS), dtype=np.uint8)
    fit = np.zeros(len(mz), dtype=np.uint8)
    annotate_top_iso(fvec, mz, deltas, alt, err, kind, fit)
    assert int(fit[0]) >= 1 and int(kind[0, 0]) == 0
    assert int(fit[1]) >= 1 and int(kind[1, 0]) in (0, 2)
    assert int(fit[2]) >= 1 and int(kind[2, 0]) in (0, 2, 4)

    ad_carrier = adduct_carrier_table(["[M+H]+", "[M+Na]+", "[M-H]-"])
    p_slot = np.array([[0, 0]], dtype=np.uint8)
    p_mz = np.array([[100.05, 150.08]], dtype=np.float32)
    p_w = np.array([[1.0, 0.5]], dtype=np.float32)
    s_adduct = np.array([[1]], dtype=np.int16)
    out_pa = np.zeros((1, 2, 1, 4), dtype=np.float32)
    cos_d, cos_m, fd, fs, _ = fill_peak_analog_slot(
        0,
        0,
        0,
        2,
        p_slot,
        p_mz,
        p_w,
        s_adduct,
        ad_carrier,
        250.10,
        236.08435,
        0,
        np.array([100.05, 136.06435], dtype=np.float32),
        np.array([1.0, 0.6], dtype=np.float32),
        2,
        out_pa,
    )
    assert cos_d > 0.5 and cos_m > cos_d and fd > 0.5 and fs > 0.2


def test_supervised_normuon_wsd_smoke_step_and_resume(tmp_path: Path):
    vocab = Vocab.default()
    cfg = _tiny_config()
    recipe = TrainRecipe(steps=10, warmup=2, decay=3, schedule="wsd", optimizer="normuon", lr=1e-3, muon_lr=0.01)
    torch.manual_seed(99)
    model = AnalogWriter(cfg, vocab).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opts = make_optimizers(model, model.hidden_matrices(), recipe)
    ema = EMA(params, 0.9)
    tokens, formula, ev = _synthetic_batch(cfg, vocab, ["CCO", "c1ccccc1", "CC(=O)O", "CCN"])

    losses: list[float] = []
    for step in range(4):
        scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr
        set_lr_scale(opts, scale)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        logits = model(tokens[:, :-1], formula, ev)
        sums = teacher_sums(logits, tokens[:, 1:].long(), cfg.pad)
        loss = sums[:, 0].sum() / sums[:, 1].sum()
        loss.backward()
        for opt in opts:
            opt.step()
        ema.update()
        losses.append(float(loss.item()))
    assert all(np.isfinite(x) for x in losses)
    assert losses[-1] < losses[0]

    ckpt_p = tmp_path / "last.pt"
    torch.save(
        {"model": model.state_dict(), "ema": ema.state_dict(), "opts": [o.state_dict() for o in opts], "step": 4},
        ckpt_p,
    )
    dev = torch.device("cpu")
    model2 = AnalogWriter(cfg, vocab).to(dev)
    params2 = [p for p in model2.parameters() if p.requires_grad]
    opts2 = make_optimizers(model2, model2.hidden_matrices(), recipe)
    ema2 = EMA(params2, 0.9)
    saved = torch.load(ckpt_p, map_location=dev, weights_only=False)
    model2.load_state_dict(saved["model"], strict=True)
    ema_st = dict(saved["ema"], avg=[t.to(dev) for t in saved["ema"]["avg"]])
    if isinstance(ema_st.get("n"), torch.Tensor):
        ema_st["n"] = ema_st["n"].to(dev)
    ema2.load_state_dict(ema_st)
    for opt, st in zip(opts2, saved["opts"], strict=True):
        opt.load_state_dict(st)
        for g in opt.param_groups:
            g["lr"] = g["lr"].to(dev) if isinstance(g["lr"], torch.Tensor) else torch.tensor(float(g["lr"]), device=dev)
    for p1, p2 in zip(ema.avg, ema2.avg, strict=True):
        assert torch.allclose(p1, p2)
    set_lr_scale(opts2, 0.5)
    for opt in opts2:
        opt.zero_grad(set_to_none=True)
    logits2 = model2(tokens[:, :-1], formula, ev)
    sums2 = teacher_sums(logits2, tokens[:, 1:].long(), cfg.pad)
    (sums2[:, 0].sum() / sums2[:, 1].sum()).backward()
    for opt in opts2:
        opt.step()
    ema2.update()


def test_np_prior_filter_and_leakage_assertions(tmp_path: Path):
    from casmi.core.chem import metric_key
    from casmi.core.structure.skeleton import skeleton_digest

    ik_arr = np.array(["AAAABBBBCCCCDD", "EEEEFFFFGGGGHH", "IIIIJJJJKKKKLL", "MMMMNNNNOOOOPP", "QQQQRRRRSSSSTT"], dtype="S14")
    mk_arr = np.array(["AAAABBBBCCCCDD", "BLOCKEDMETKEY1", "IIIIJJJJKKKKLL", "MMMMNNNNOOOOPP", "QQQQRRRRSSSSTT"], dtype="S14")
    sk_arr = np.array([101, 202, 303, 0, 0], dtype=np.uint64)
    sc_arr = np.array([0, 0, 0, 0, 999], dtype=np.uint64)

    blocked_keys = {"aaaabbbbccccdd", "BLOCKEDMETKEY1"}
    blocked_skels = {0, 303}
    blocked_scafs = {0, 999}

    clean, stats = filter_np_prior_mask(ik_arr, mk_arr, sk_arr, sc_arr, blocked_keys, blocked_skels, blocked_scafs)
    assert clean.tolist() == [False, False, False, True, False]
    assert stats["kept"] == 1
    assert stats["excl_ik14"] == 1
    assert stats["excl_metric_key"] == 2
    assert stats["excl_skel"] == 1
    assert stats["excl_scaf"] == 1
    assert_np_prior_fold_disjoint(ik_arr, mk_arr, sk_arr, sc_arr, clean, blocked_keys, blocked_skels, blocked_scafs)

    for bad_idx in (0, 1, 2, 4):
        leaked = clean.copy()
        leaked[bad_idx] = True
        with pytest.raises(AssertionError, match="np_prior fold leakage"):
            assert_np_prior_fold_disjoint(ik_arr, mk_arr, sk_arr, sc_arr, leaked, blocked_keys, blocked_skels, blocked_scafs)

    held_smiles = ["c1ccccc1", "c1ccc2ccccc2c1", "O=c1cccc[nH]1", "CC(=O)CC"]
    held_keys: set[str] = set()
    for s in held_smiles:
        m = Chem.MolFromSmiles(s)
        assert m is not None
        held_keys.add(Chem.MolToInchiKey(m)[:14])
        mk = metric_key(s)
        if mk:
            held_keys.add(mk)
    held_skels = {int(skeleton_digest(s)) for s in held_smiles if int(skeleton_digest(s)) != 0}
    held_scafs = {int(murcko_scaffold_hash(s, min_rings=2)) for s in held_smiles if int(murcko_scaffold_hash(s, min_rings=2)) != 0}

    def _ik14(smi: str) -> str:
        return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]

    def _form(smi: str) -> str:
        return CalcMolFormula(Chem.MolFromSmiles(smi))

    db_rows = [
        ("held_exact_acyc", "CC(=O)CC", _ik14("CC(=O)CC"), True, False, 72.0575),
        ("held_tautomer", "Oc1ccccn1", _ik14("Oc1ccccn1"), True, False, 95.0371),
        ("held_skel_match", "C1CCCCC1", _ik14("C1CCCCC1"), True, False, 84.0939),
        ("held_scaf2_match", "Cc1ccc2ccccc2c1", _ik14("Cc1ccc2ccccc2c1"), False, True, 142.0783),
        ("clean_acyclic", "CCCCCO", _ik14("CCCCCO"), True, False, 88.0888),
        ("clean_1ring", "CCc1ccccc1", _ik14("CCc1ccccc1"), False, True, 106.0783),
        ("clean_flavone", "O=c1cc(-c2ccccc2)oc2ccccc12", _ik14("O=c1cc(-c2ccccc2)oc2ccccc12"), True, True, 222.0681),
        ("non_np_excluded", "CCCCN", _ik14("CCCCN"), False, False, 73.0891),
        ("too_heavy", "CCCCCCCCCC", _ik14("CCCCCCCCCC"), True, False, 1600.0),
    ]
    db_path = tmp_path / "structures.parquet"
    pl.DataFrame(
        {
            "ik14": [r[2] for r in db_rows],
            "smiles": [r[1] for r in db_rows],
            "formula": [_form(r[1]) for r in db_rows],
            "mono": [r[5] for r in db_rows],
            "in_coconut": [r[3] for r in db_rows],
            "in_lotus": [r[4] for r in db_rows],
        }
    ).write_parquet(db_path)

    ext_clean_smi = "COc1ccc(C=O)cc1"
    ext_dup_smi = "CCCCCO"
    ext_path = tmp_path / "ext.parquet"
    pl.DataFrame(
        {
            "metric_key": [metric_key(ext_clean_smi), metric_key(ext_dup_smi)],
            "ik14": [_ik14(ext_clean_smi), _ik14(ext_dup_smi)],
            "smiles": [ext_clean_smi, ext_dup_smi],
            "formula": [_form(ext_clean_smi), _form(ext_dup_smi)],
            "mono": [136.0524, 88.0888],
        }
    ).write_parquet(ext_path)

    vocab = Vocab.default()
    cache_dir = tmp_path / "cache"
    built = load_or_build_np_prior_cache(
        structures_db_path=db_path,
        ext_path=ext_path,
        isomers_dir=None,
        vocab=vocab,
        max_len=80,
        cache_dir=cache_dir,
        workers=1,
        use_global_metric_keys=False,
    )
    assert built["meta"]["schema"] == WRITER_NP_PRIOR_SCHEMA
    assert built["meta"]["count"] == 8

    store_f0 = NpPriorStore(
        blocked_keys=held_keys,
        blocked_skels=held_skels,
        blocked_scafs=held_scafs,
        vocab=vocab,
        held=(0,),
        max_len=80,
        structures_db_path=db_path,
        ext_path=ext_path,
        isomers_dir=None,
        cache_dir=cache_dir,
        workers=1,
        use_global_metric_keys=False,
    )
    kept_iks = {bytes(x).decode() for x in store_f0.ik14[store_f0.clean_mask].tolist()}
    expected_kept = {
        _ik14("CCCCCO"),
        _ik14("CCc1ccccc1"),
        _ik14("O=c1cc(-c2ccccc2)oc2ccccc12"),
        _ik14(ext_clean_smi),
    }
    assert kept_iks == expected_kept
    assert _ik14("CC(=O)CC") not in kept_iks
    assert _ik14("Oc1ccccn1") not in kept_iks
    assert _ik14("C1CCCCC1") not in kept_iks
    assert _ik14("Cc1ccc2ccccc2c1") not in kept_iks
    store_f0.release_cache()

    for full_held in ((), (-1,)):
        store_full = NpPriorStore(
            blocked_keys=held_keys,
            blocked_skels=held_skels,
            blocked_scafs=held_scafs,
            vocab=vocab,
            held=full_held,
            max_len=80,
            structures_db_path=db_path,
            ext_path=ext_path,
            isomers_dir=None,
            cache_dir=cache_dir,
            workers=1,
            use_global_metric_keys=False,
        )
        assert int(store_full.clean_mask.sum()) == 8
        assert store_full.stats["excl_total"] == 0
        store_full.release_cache()

    guard_neg = compute_fold_guard(
        np.array([0, 1, 2], dtype=np.int8),
        np.array([0, 1, 0], dtype=np.uint8),
        np.array([10, 20, 30], dtype=np.int64),
        (-1,),
    )
    assert bool(guard_neg.fit_mask.all()) and not bool(guard_neg.held_mask.any())


def test_np_prior_alone_bucket_sampling_and_backward_compat(tmp_path: Path):
    import importlib.util

    vocab = Vocab.default()
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-"])
    cfg = _tiny_config(adducts=len(adduct_vocab), max_len=64, spectra=2, peaks=8, context=0, context_v2=False)

    fit_smiles = ["CCO", "CCCN", "CC(=O)O"]
    np_short_smiles = ["c1ccccc1O", "COc1ccccc1", "Cc1ccc(O)cc1"]
    np_long_smiles = [
        "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
        "CC1CCC2(C)CCC3(C)C(C=CC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1",
    ]
    np_all = np_short_smiles + np_long_smiles
    db_path = tmp_path / "np_db.parquet"
    pl.DataFrame(
        {
            "ik14": [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in np_all],
            "smiles": np_all,
            "formula": [CalcMolFormula(Chem.MolFromSmiles(s)) for s in np_all],
            "mono": [200.0] * len(np_all),
            "in_coconut": [True] * len(np_all),
            "in_lotus": [False] * len(np_all),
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
    )

    fit_toks = [vocab.encode(canonical_smiles(s)).astype(np.uint8) for s in fit_smiles]
    fit_off = np.zeros(len(fit_toks) + 1, dtype=np.int64)
    np.cumsum([len(t) for t in fit_toks], out=fit_off[1:])
    fit_tok_flat = np.concatenate(fit_toks)
    fit_forms = np.stack([formula_vector(parse_formula(CalcMolFormula(Chem.MolFromSmiles(s)))) for s in fit_smiles], axis=0)
    deltas = np.stack(
        [ion_deltas(int(adduct_vocab.charge[i]), float(adduct_vocab.carrier_mass[i])) for i in range(len(adduct_vocab))],
        axis=0,
    )
    pk = {
        "adduct": np.zeros(len(fit_smiles), dtype=np.int16),
        "precursor": np.full(len(fit_smiles), 100.0, dtype=np.float32),
        "has_ce": np.ones(len(fit_smiles), dtype=bool),
        "ce": np.full((len(fit_smiles), cfg.energies), 20.0, dtype=np.float32),
        "count": np.ones(len(fit_smiles), dtype=np.int32),
        "mz": np.full((len(fit_smiles), 16), 45.033, dtype=np.float32),
        "inten": np.full((len(fit_smiles), 16), 1.0, dtype=np.float32),
    }

    class _StubCorpus:
        def __init__(self, prior: NpPriorStore | None):
            self.vocab = vocab
            self.adduct_vocab = adduct_vocab
            self.adduct_carrier = adduct_carrier_table(adduct_vocab.names)
            self.deltas = deltas
            self.fit_mols = np.arange(len(fit_smiles), dtype=np.int64)
            self.fit_scans = [np.array([i], dtype=np.int32) for i in range(len(fit_smiles))]
            self.fit_weights = np.ones(len(fit_smiles), dtype=np.float64)
            self.mol_smiles = fit_smiles
            self.mol_tok = fit_tok_flat
            self.mol_tok_off = fit_off
            self.mol_tok_len = np.diff(fit_off)
            self.mol_formula = fit_forms
            self.pk = pk
            self.analog = None
            self.distill = None
            self.np_prior = prior

        def release_cache(self) -> None:
            if self.np_prior is not None:
                self.np_prior.release_cache()

    buckets = (Bucket(24, 4, 20, 0), Bucket(64, 4, 20, 0))
    ds_np = WriterBatchDataset(_StubCorpus(np_store), cfg, buckets=buckets, seed=7, random_smiles_p=0.0)
    assert len(ds_np.np_prior_by_bucket[0]) == len(np_short_smiles)
    assert len(ds_np.np_prior_by_bucket[1]) == len(np_long_smiles)

    np_short_canon = {canonical_smiles(s) for s in np_short_smiles}
    fit_canon = {canonical_smiles(s) for s in fit_smiles}
    rng = np.random.default_rng(1234)
    n_from_np = 0
    n_from_fit = 0
    for _ in range(15):
        b_id, buf = ds_np.build_batch(0, rng)
        assert b_id == 0
        sh = BatchShape(buckets[0], cfg)
        v = sh.views(buf.numpy())
        for row_i in range(buckets[0].evidence, buckets[0].rows):
            tok_row = v["tokens"][row_i]
            smi = vocab.decode(tok_row)
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            got_f = formula_vector(parse_formula(CalcMolFormula(mol)))
            assert np.array_equal(got_f, v["formula"][row_i])
            if smi in np_short_canon:
                n_from_np += 1
            elif smi in fit_canon:
                n_from_fit += 1
            else:
                raise AssertionError(f"unexpected alone SMILES {smi!r}")
    assert n_from_np + n_from_fit == 300
    assert 0.70 <= n_from_np / 300.0 <= 0.90

    ds_no_np = WriterBatchDataset(_StubCorpus(None), cfg, buckets=buckets, seed=7, random_smiles_p=0.0)
    rng2 = np.random.default_rng(5678)
    _, buf2 = ds_no_np.build_batch(0, rng2)
    v2 = BatchShape(buckets[0], cfg).views(buf2.numpy())
    for row_i in range(buckets[0].evidence, buckets[0].rows):
        smi = vocab.decode(v2["tokens"][row_i])
        assert smi in fit_canon

    assert TrainRecipe().use_np_prior is False
    script_p = Path(__file__).resolve().parents[2] / "scripts/crossfit/train_c3_writer.py"
    spec = importlib.util.spec_from_file_location("train_c3_writer_cli", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_args(["--out", str(tmp_path)]).use_np_prior is False
    assert mod.parse_args(["--out", str(tmp_path), "--use-np-prior"]).use_np_prior is True
    np_store.release_cache()


def test_zero_comments_and_zero_docstrings_in_writer_files():
    root = Path(__file__).resolve().parents[2]
    paths = [
        *sorted((root / "src/casmi/models/writer").glob("*.py")),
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
