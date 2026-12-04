"""Unit tests for Track H: Stage 1 Flipped-Distillation Store + `IsoRefine v1` (`AtomErrorAdapter`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem

from casmi.aligned.writer import ABSENT, WriterConfig, c_feat_dim, context_len
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.tokens import Vocab, stereo_free, token_element, tokenize
from casmi.distill.store import _spectrum_stats
from casmi.writer.isorefine import (
    IsoRefineWriter,
    apply_isorefine_perturbations,
    fill_isorefine_context_chunk,
    map_atom_errors_to_tokens,
)
from casmi.writer.specgen_v4 import SpecGenWriterV4


def _tiny_vocab() -> Vocab:
    return Vocab.build({"C", "O", "N", "c", "o", "n", "Cl", "Br", "(", ")", "=", "#", "1", "2", "[nH]", "[O-]"})


def _tiny_config(vocab: Vocab) -> WriterConfig:
    return WriterConfig(
        vocab=len(vocab.tokens),
        pad=vocab.pad,
        adducts=22,
        d=64,
        heads=4,
        enc_layers=2,
        dec_layers=2,
        ffn_mult=2,
        max_len=162,
        spectra=4,
        peaks=16,
        alts=4,
        d_alt=16,
        mass_bands=8,
        sources=2,
        annotated=True,
        energies=6,
        lossless=True,
        context=2,
        context_layers=1,
        context_v2=True,
        formula_head=False,
    )


def _dummy_evidence(cfg: WriterConfig, vocab: Vocab, B: int = 2) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    la = context_len(cfg.max_len)
    tok = torch.full((B, 14), cfg.pad, dtype=torch.long)
    s0 = vocab.encode("CCO")
    s1 = vocab.encode("c1ccccc1O")
    assert s0 is not None and s1 is not None
    tok[0, : len(s0)] = torch.as_tensor(s0)
    tok[1, : len(s1)] = torch.as_tensor(s1)

    formula = torch.zeros((B, 16), dtype=torch.int16)
    formula[0, 0] = 2
    formula[0, 1] = 6
    formula[0, 3] = 1
    formula[1, 0] = 6
    formula[1, 1] = 6
    formula[1, 3] = 1

    c_tok = torch.full((B, cfg.context, la), cfg.pad, dtype=torch.long)
    c_tok[0, 0, : len(s0)] = torch.as_tensor(s0)
    c_tok[1, 0, : len(s1)] = torch.as_tensor(s1)

    p_slot = torch.full((B, cfg.peaks), ABSENT, dtype=torch.uint8)
    p_slot[:, :4] = 0
    s_adduct = torch.full((B, cfg.spectra), -1, dtype=torch.int16)
    s_adduct[:, 0] = 6
    s_ce = torch.full((B, cfg.spectra, cfg.energies), float("nan"), dtype=torch.float32)
    s_ce[:, 0, 0] = 20.0
    s_pmz = torch.zeros((B, cfg.spectra), dtype=torch.float32)
    s_pmz[:, 0] = 100.0
    p_mz = torch.zeros((B, cfg.peaks), dtype=torch.float32)
    p_mz[:, :4] = torch.tensor([45.0, 60.0, 75.0, 90.0])
    p_w = torch.zeros((B, cfg.peaks), dtype=torch.float32)
    p_w[:, :4] = torch.tensor([1.0, 0.7, 0.4, 0.2])
    p_sw = torch.zeros((B, cfg.peaks, cfg.spectra), dtype=torch.float32)
    p_sw[:, :4, 0] = p_w[:, :4]

    ev = {
        "source": torch.zeros((B,), dtype=torch.uint8),
        "s_adduct": s_adduct,
        "s_ce": s_ce,
        "s_pmz": s_pmz,
        "p_slot": p_slot,
        "p_mz": p_mz,
        "p_w": p_w,
        "p_n": torch.zeros((B, cfg.peaks), dtype=torch.uint8),
        "p_alt": torch.zeros((B, cfg.peaks, cfg.alts, 16), dtype=torch.uint8),
        "p_err": torch.zeros((B, cfg.peaks, cfg.alts), dtype=torch.int16),
        "p_kind": torch.zeros((B, cfg.peaks, cfg.alts), dtype=torch.uint8),
        "p_sw": p_sw,
        "c_idx": torch.arange(B, dtype=torch.long),
        "p_analog": torch.zeros((B, cfg.peaks, cfg.context, 4), dtype=torch.float32),
        "c_tok": c_tok,
        "c_formula": formula[:, None, :].expand(B, cfg.context, 16).clone(),
        "c_feat": torch.zeros((B, cfg.context, c_feat_dim(cfg)), dtype=torch.float32),
        "c_tok_err": torch.full((B, cfg.context, la), 0.75, dtype=torch.float32),
        "c_err_valid": torch.ones((B, cfg.context), dtype=torch.uint8),
    }
    return tok, formula, ev


def test_map_atom_errors_exact_1to1_alignment() -> None:
    vocab = _tiny_vocab()
    is_atom = (vocab.atoms().sum(axis=-1) > 0).astype(np.bool_)
    test_smiles = [
        "CCO",
        "c1ccc(O)cc1",
        "CC(=O)Nc1ccc(Cl)cc1",
        "c1cc2[nH]ccc2cc1O",
        "CC(C)CC(=O)O",
    ]
    for smi in test_smiles:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        csmi = Chem.MolToSmiles(stereo_free(mol), canonical=True, isomericSmiles=False)
        mol_c = Chem.MolFromSmiles(csmi)
        assert mol_c is not None
        toks = tokenize(csmi)
        atom_syms = [token_element(t) for t in toks if (e := token_element(t)) is not None and e != "H"]
        rd_syms = [a.GetSymbol() for a in mol_c.GetAtoms()]
        assert atom_syms == rd_syms

        ids = vocab.encode(csmi)
        assert ids is not None
        pw = np.linspace(0.1, 0.9, mol_c.GetNumAtoms(), dtype=np.float32)
        tok_err, ok = map_atom_errors_to_tokens(ids, is_atom, pw, out_len=64)
        assert ok
        atom_pos = np.flatnonzero(is_atom[ids])
        assert np.allclose(tok_err[atom_pos], pw, atol=1e-6)
        non_atom_mask = np.ones(64, dtype=np.bool_)
        non_atom_mask[atom_pos] = False
        assert float(tok_err[non_atom_mask].sum()) == 0.0


def test_isorefine_zero_init_exact_parity_with_specgen_v4() -> None:
    torch.manual_seed(42)
    vocab = _tiny_vocab()
    cfg = _tiny_config(vocab)
    v4 = SpecGenWriterV4(cfg, vocab, d_specuni=32, d_se=16).eval()
    iso = IsoRefineWriter(cfg, vocab, d_specuni=32, d_se=16).eval()
    missing, unexpected = iso.load_state_dict(v4.state_dict(), strict=False)
    assert all(k.startswith("err_adapter.") for k in missing)
    assert unexpected == []

    tok, formula, ev = _dummy_evidence(cfg, vocab)
    ev_v4 = {k: v for k, v in ev.items() if k not in ("c_tok_err", "c_err_valid")}

    with torch.no_grad():
        lg_v4 = v4.forward_v4(tok[:, :-1], formula, ev_v4)
        lg_iso = iso.forward_v4(tok[:, :-1], formula, ev)
    assert torch.allclose(lg_v4, lg_iso, atol=1e-6)


def test_atom_error_adapter_nonzero_gradients_and_masking() -> None:
    torch.manual_seed(7)
    vocab = _tiny_vocab()
    cfg = _tiny_config(vocab)
    iso = IsoRefineWriter(cfg, vocab, d_specuni=32, d_se=16).train()
    # Simulate warm-started SpecGen v4 where ContextAttention.out is already trained (non-zero)
    for ca in iso.ctx_attn:
        torch.nn.init.normal_(ca.out.weight, std=0.05)
    tok, formula, ev = _dummy_evidence(cfg, vocab)

    # First-step gradient must flow cleanly into zero-init gate_tok and gate_hdr!
    lg = iso.forward_v4(tok[:, :-1], formula, ev)
    loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tok[:, 1:].reshape(-1), ignore_index=cfg.pad)
    loss.backward()
    assert iso.err_adapter.gate_tok.grad is not None
    assert iso.err_adapter.gate_hdr.grad is not None
    assert float(iso.err_adapter.gate_tok.grad.abs().sum().item()) > 0.0
    assert float(iso.err_adapter.gate_hdr.grad.abs().sum().item()) > 0.0

    # When c_err_valid == 0, AtomErrorAdapter must output exact zeros even with nonzero gates
    with torch.no_grad():
        iso.err_adapter.gate_tok.fill_(1.0)
        iso.err_adapter.gate_hdr.fill_(1.0)
        td, hd = iso.err_adapter(ev["c_tok"], ev["c_tok_err"], torch.zeros_like(ev["c_err_valid"]))
        assert float(td.abs().max().item()) == 0.0
        assert float(hd.abs().max().item()) == 0.0


def test_isorefine_perturbations_and_fill_context_chunk() -> None:
    vocab = _tiny_vocab()
    cfg = _tiny_config(vocab)
    _, formula, ev = _dummy_evidence(cfg, vocab, B=4)
    ev["c_err_valid"] = torch.ones((4, cfg.context), dtype=torch.uint8)
    ev["c_tok_err"] = torch.ones_like(ev["c_tok_err"])

    gen = torch.Generator().manual_seed(123)
    pert = apply_isorefine_perturbations(
        ev,
        cfg.pad,
        err_drop_prob=0.5,
        seed_drop_prob=0.5,
        ce_drop_prob=0.5,
        calibrate_mcs_noise=True,
        generator=gen,
    )
    assert torch.isfinite(pert["c_tok_err"]).all()
    assert (pert["c_tok_err"] >= 0.0).all() and (pert["c_tok_err"] <= 1.0).all()

    ctx = fill_isorefine_context_chunk(
        cfg,
        vocab,
        formula[:2].numpy(),
        [["CCO"], ["c1ccccc1O"]],
        [[np.array([0.1, 0.2, 0.9], dtype=np.float32)], [np.linspace(0.0, 1.0, 7, dtype=np.float32)]],
        use_error_maps=True,
    )
    assert ctx["c_err_valid"][0, 0] == 1
    assert ctx["c_err_valid"][1, 0] == 1
    assert float(ctx["c_feat"][0, 0, 5]) == pytest.approx(1.0)


def test_spectrum_stats_monotonic_physics() -> None:
    mz_20 = np.array([120.0, 250.0, 301.107], dtype=np.float32)
    pr_20 = np.array([0.1, 0.2, 0.7], dtype=np.float32)
    mz_60 = np.array([85.0, 120.0, 301.107], dtype=np.float32)
    pr_60 = np.array([0.6, 0.35, 0.05], dtype=np.float32)
    _, _, surv20, bp20 = _spectrum_stats(mz_20, pr_20, 301.107)
    _, _, surv60, bp60 = _spectrum_stats(mz_60, pr_60, 301.107)
    assert surv20 > surv60
    assert bp20 > bp60


def test_isorefine_encode_v4_compatible_with_step_decoding() -> None:
    vocab = _tiny_vocab()
    cfg = _tiny_config(vocab)
    iso = IsoRefineWriter(cfg, vocab, d_specuni=32, d_se=16).eval()
    _, formula, ev = _dummy_evidence(cfg, vocab, B=2)
    ev_only = {k: ev[k] for k in ev if not k.startswith("c_") and k != "p_analog"}
    ctx_only = {k: ev[k] for k in ev if k.startswith("c_") or k == "p_analog"}
    with torch.no_grad():
        mc, mkc, cm, cmk = iso.encode_v4(formula, ev_only, ctx_only, None, None)
    assert mc.shape[:2] == (2, cfg.memory)
    assert cm is not None and cmk is not None
    assert torch.isfinite(mc).all() and torch.isfinite(cm).all()
    assert GuidedDecodeWorkspace is not None


def test_isorefine_v2_calibrated_noise_heavy_atom_cfeat_and_query_drop() -> None:
    vocab = _tiny_vocab()
    cfg = _tiny_config(vocab)
    iso = IsoRefineWriter(cfg, vocab, d_specuni=32, d_se=16).eval()
    token_is_atom = iso.err_adapter.token_is_atom

    # Encode a SMILES with many syntax tokens: "c1ccc(O)cc1" (7 heavy atoms + 5 syntax tokens)
    smi = "c1ccc(O)cc1"
    ids = vocab.encode(smi)
    assert ids is not None
    la = context_len(cfg.max_len)
    B = 64
    c_tok = torch.full((B, cfg.context, la), cfg.pad, dtype=torch.long)
    c_tok[:, :, : len(ids)] = torch.as_tensor(ids, dtype=torch.long)
    is_atom = token_is_atom[c_tok]

    # Set crisp MCS error mask: 2 wrong atoms, 5 right atoms
    c_tok_err = torch.zeros((B, cfg.context, la), dtype=torch.float32)
    atom_pos = torch.nonzero(is_atom[0, 0], as_tuple=False).squeeze(-1)
    assert len(atom_pos) == 7
    c_tok_err[:, :, atom_pos[:2]] = 1.0
    ev = {
        "c_tok": c_tok,
        "c_tok_err": c_tok_err,
        "c_err_valid": torch.ones((B, cfg.context), dtype=torch.uint8),
        "c_feat": torch.zeros((B, cfg.context, c_feat_dim(cfg)), dtype=torch.float32),
    }

    # 1. With token_is_atom: non-atom syntax tokens MUST stay exact 0.0 and c_feat MUST equal 1 - mean(heavy-atom pw)
    gen = torch.Generator().manual_seed(2026)
    pert = apply_isorefine_perturbations(
        ev,
        cfg.pad,
        err_drop_prob=0.0,
        query_err_drop_prob=0.0,
        seed_drop_prob=0.0,
        ce_drop_prob=0.0,
        calibrate_mcs_noise=True,
        mu_range=(0.25, 0.90),
        bias_jitter=0.35,
        token_is_atom=token_is_atom,
        generator=gen,
    )
    non_atom = ~is_atom
    assert float(pert["c_tok_err"][non_atom].abs().max().item()) == 0.0
    # Verify heavy-atom-only c_feat exact match!
    atom_pw_mean = (pert["c_tok_err"] * is_atom.float()).sum(dim=-1) / is_atom.float().sum(dim=-1)
    expected_compat = (1.0 - atom_pw_mean).clamp(0.05, 0.99)
    assert torch.allclose(pert["c_feat"][..., 0], expected_compat, atol=1e-5)

    # Verify empirical AUROC lies in realistic Atom-pLDDT range [0.65, 0.90] (not Track H's 0.99!)
    pos_vals = pert["c_tok_err"][:, :, atom_pos[:2]].reshape(-1)
    neg_vals = pert["c_tok_err"][:, :, atom_pos[2:]].reshape(-1)
    emp_auc = float((pos_vals[:, None] > neg_vals[None, :]).float().mean().item())
    assert 0.65 <= emp_auc <= 0.88, f"Expected realistic Atom-pLDDT AUROC in [0.65, 0.88], got {emp_auc:.4f}"

    # 2. Query-level error-map dropout: query_err_drop_prob=1.0 must drop ALL K slots to zero
    pert_drop = apply_isorefine_perturbations(
        ev,
        cfg.pad,
        err_drop_prob=0.0,
        query_err_drop_prob=1.0,
        seed_drop_prob=0.0,
        ce_drop_prob=0.0,
        token_is_atom=token_is_atom,
        generator=gen,
    )
    assert int(pert_drop["c_err_valid"].sum().item()) == 0
    assert float(pert_drop["c_tok_err"].abs().max().item()) == 0.0
    assert torch.allclose(pert_drop["c_feat"][..., 0], torch.full((B, cfg.context), 0.5))
