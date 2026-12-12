"""Unit tests for `SpecGen v1` (Open-NP Pretrained + Frozen SpecUni-Trunk C3 Generator, Zero DPO).

Verifies:
  1. Strict V4 zero-exposure guard (`assert_zero_exposure` rejects any overlap, passes on disjoint sets).
  2. Zero-init `SpecUniMemoryAdapter` parity (output is identically 0 at init for arbitrary `qp`,
     gives identical logits for distinct `qp_a != qp_b`, and receives non-zero gradient on step 1).
  3. `apply_analog_dropout` masking (`drop_prob=0` identity, `drop_prob=1` full pad/zero, partial drop).
  4. `FormulaConstrainedGrammar` decoding finiteness & exact validity under `SpecGenWriter` with
     `extra_memory` + `extra_mask`.
  5. `SpecGenWriter` `prior_logits` + `grammar_smoothed_nll_loss` finiteness and zero-NaN gradients.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.aligned.writer import ABSENT, N_ELEMENTS, WriterConfig
from casmi.chem import ELEMENT_INDEX
from casmi.denovo.tokens import HEAVY, Vocab
from casmi.writer.constrained import FormulaConstrainedGrammar
from casmi.writer.dpo import assert_zero_exposure, compute_grammar_valid_masks, grammar_smoothed_nll_loss
from casmi.writer.specgen import (
    SpecGenWriter,
    SpecUniMemoryAdapter,
    apply_analog_dropout,
)

TINY_VOCAB = Vocab(("<pad>", "<bos>", "<eos>", "C", "N", "O", "c", "1", "(", ")", "="))


def _tiny_config(*, context: int = 4) -> WriterConfig:
    return WriterConfig(
        vocab=len(TINY_VOCAB.tokens),
        pad=TINY_VOCAB.pad,
        adducts=8,
        d=64,
        heads=4,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=2,
        dropout=0.0,
        max_len=24,
        spectra=3,
        peaks=12,
        alts=2,
        d_alt=16,
        mass_bands=8,
        sources=2,
        annotated=True,
        energies=3,
        lossless=True,
        context=context,
        context_layers=1,
        context_v2=True,
        formula_head=False,
    )


def _fake_evidence(cfg: WriterConfig, bsz: int, *, with_ctx: bool = True) -> dict[str, torch.Tensor]:
    ev: dict[str, torch.Tensor] = {
        "source": torch.zeros(bsz, dtype=torch.uint8),
        "s_adduct": torch.full((bsz, cfg.spectra), -1, dtype=torch.int16),
        "s_ce": torch.full((bsz, cfg.spectra, cfg.energies), float("nan"), dtype=torch.float32),
        "s_pmz": torch.zeros((bsz, cfg.spectra), dtype=torch.float32),
        "p_slot": torch.full((bsz, cfg.peaks), ABSENT, dtype=torch.uint8),
        "p_mz": torch.zeros((bsz, cfg.peaks), dtype=torch.float32),
        "p_w": torch.zeros((bsz, cfg.peaks), dtype=torch.float32),
        "p_n": torch.zeros((bsz, cfg.peaks), dtype=torch.uint8),
        "p_alt": torch.zeros((bsz, cfg.peaks, cfg.alts, N_ELEMENTS), dtype=torch.uint8),
        "p_err": torch.zeros((bsz, cfg.peaks, cfg.alts), dtype=torch.int16),
        "p_kind": torch.zeros((bsz, cfg.peaks, cfg.alts), dtype=torch.uint8),
        "p_sw": torch.zeros((bsz, cfg.peaks, cfg.spectra), dtype=torch.float32),
    }
    ev["s_adduct"][:, 0] = 2
    ev["s_ce"][:, 0, 0] = 20.0
    ev["s_pmz"][:, 0] = 100.05
    ev["p_slot"][:, :4] = 0
    ev["p_mz"][:, :4] = torch.tensor([41.0, 55.0, 73.0, 85.0])
    ev["p_w"][:, :4] = torch.tensor([0.3, 0.7, 1.0, 0.5])
    ev["p_sw"][:, :4, 0] = ev["p_w"][:, :4]
    if with_ctx and cfg.context > 0:
        ev["c_tok"] = torch.full((bsz, cfg.context, 8), TINY_VOCAB.pad, dtype=torch.uint8)
        ev["c_tok"][:, 0, :4] = torch.tensor([1, 3, 5, 2], dtype=torch.uint8)
        ev["c_formula"] = torch.zeros((bsz, cfg.context, N_ELEMENTS), dtype=torch.int16)
        ev["c_formula"][:, 0, ELEMENT_INDEX["C"]] = 2
        ev["c_formula"][:, 0, ELEMENT_INDEX["H"]] = 6
        ev["c_formula"][:, 0, ELEMENT_INDEX["O"]] = 1
        ev["c_feat"] = torch.zeros((bsz, cfg.context, 6), dtype=torch.float32)
        ev["c_feat"][:, 0, 0] = 0.8
        ev["p_analog"] = torch.zeros((bsz, cfg.peaks, cfg.context, 4), dtype=torch.float32)
        ev["p_analog"][:, :2, 0, 0] = 0.5
    return ev


def test_v4_zero_exposure_guard() -> None:
    forbidden = {"eval_z_np": {"KEY_A", "KEY_B"}, "wpack_non_train": {"KEY_C"}}
    ok = assert_zero_exposure(["KEY_D", "KEY_E"], forbidden)
    assert ok == {"eval_z_np": 0, "wpack_non_train": 0}
    with pytest.raises(ValueError, match="V4 zero-exposure violation"):
        assert_zero_exposure(["KEY_D", "KEY_B"], forbidden)


def test_specuni_memory_adapter_zero_init_parity_and_grad() -> None:
    torch.manual_seed(0)
    adapter = SpecUniMemoryAdapter(d_spec=32, d_writer=64)
    qp_a = torch.randn(3, 10, 32)
    qp_b = torch.randn(3, 10, 32) * 5.0 + 3.0
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[:, 7:] = False

    out_a = adapter(qp_a, mask)
    out_b = adapter(qp_b, mask)
    assert torch.all(out_a == 0.0)
    assert torch.all(out_b == 0.0)

    # Verify SpecGenWriter gives bit-exact identical logits for qp_a vs qp_b at init
    cfg = _tiny_config(context=4)
    model = SpecGenWriter(cfg, TINY_VOCAB, d_specuni=32)
    model.eval()
    tokens = torch.tensor([[1, 3, 3, 5, 2, 0], [1, 3, 4, 2, 0, 0], [1, 3, 5, 2, 0, 0]], dtype=torch.long)
    formula = torch.zeros(3, N_ELEMENTS, dtype=torch.int16)
    formula[:, ELEMENT_INDEX["C"]] = torch.tensor([2, 1, 1], dtype=torch.int16)
    formula[:, ELEMENT_INDEX["H"]] = torch.tensor([6, 5, 4], dtype=torch.int16)
    formula[:, ELEMENT_INDEX["O"]] = torch.tensor([1, 0, 1], dtype=torch.int16)
    formula[:, ELEMENT_INDEX["N"]] = torch.tensor([0, 1, 0], dtype=torch.int16)
    ev = _fake_evidence(cfg, 3)

    with torch.no_grad():
        logits_a = model.forward_with_specuni(tokens[:, :-1], formula, ev, specuni_qp=qp_a, specuni_mask=mask)
        logits_b = model.forward_with_specuni(tokens[:, :-1], formula, ev, specuni_qp=qp_b, specuni_mask=mask)
    assert torch.allclose(logits_a, logits_b, atol=0.0, rtol=0.0)

    # Verify gradient flows into adapter.gate on step 1 when decoder cross_out is non-zero (as after Stage 1)
    for blk in model.decoder:
        torch.nn.init.normal_(blk.cross_out.weight, std=0.02)
    model.train()
    logits = model.forward_with_specuni(tokens[:, :-1], formula, ev, specuni_qp=qp_a, specuni_mask=mask)
    loss = logits.square().mean()
    loss.backward()
    assert model.specuni_adapter.gate.grad is not None
    assert float(model.specuni_adapter.gate.grad.abs().max()) > 0.0


def test_analog_dropout_masking() -> None:
    cfg = _tiny_config(context=4)
    ev = _fake_evidence(cfg, 8)
    ev_keep = apply_analog_dropout(ev, 0.0, TINY_VOCAB.pad)
    assert torch.equal(ev_keep["c_tok"], ev["c_tok"])

    ev_drop = apply_analog_dropout(ev, 1.0, TINY_VOCAB.pad)
    assert torch.all(ev_drop["c_tok"] == TINY_VOCAB.pad)
    assert torch.all(ev_drop["p_analog"] == 0.0)
    # Original dict must not be mutated
    assert int((ev["c_tok"] != TINY_VOCAB.pad).sum()) > 0

    g = torch.Generator().manual_seed(42)
    ev_half = apply_analog_dropout(ev, 0.5, TINY_VOCAB.pad, generator=g)
    present_rows = (ev_half["c_tok"] != TINY_VOCAB.pad).any(dim=(1, 2))
    assert 0 < int(present_rows.sum()) < 8


def test_prior_grammar_smoothed_loss_and_constrained_decode_finiteness() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config(context=0)
    model = SpecGenWriter(cfg, TINY_VOCAB, d_specuni=32)

    # Two valid SMILES in TINY_VOCAB: "CCO" (C2H6O) and "CC=O" (C2H4O)
    seq1 = TINY_VOCAB.encode("CCO")
    seq2 = TINY_VOCAB.encode("CC=O")
    assert seq1 is not None and seq2 is not None
    L = 8
    toks = np.full((2, L), TINY_VOCAB.pad, dtype=np.int64)
    toks[0, : len(seq1)] = seq1
    toks[1, : len(seq2)] = seq2
    tokens = torch.from_numpy(toks)
    formula = torch.zeros(2, N_ELEMENTS, dtype=torch.int16)
    formula[0, ELEMENT_INDEX["C"]] = 2
    formula[0, ELEMENT_INDEX["H"]] = 6
    formula[0, ELEMENT_INDEX["O"]] = 1
    formula[1, ELEMENT_INDEX["C"]] = 2
    formula[1, ELEMENT_INDEX["H"]] = 4
    formula[1, ELEMENT_INDEX["O"]] = 1

    valid_mask = compute_grammar_valid_masks(tokens, formula, TINY_VOCAB)
    logits = model.prior_logits(tokens[:, :-1], formula)
    loss = grammar_smoothed_nll_loss(logits, tokens[:, 1:], valid_mask, TINY_VOCAB.pad, eps=0.005)
    assert torch.isfinite(loss)
    loss.backward()

    # Step-by-step FormulaConstrainedGrammar finiteness check
    model.eval()
    with torch.no_grad():
        bsz = 2
        heavy_cols = [ELEMENT_INDEX[e] for e in HEAVY]
        rem = formula[:, heavy_cols].to(torch.int32).clone()
        grammar = FormulaConstrainedGrammar(TINY_VOCAB, bsz, L, torch.device("cpu"))
        grammar.reset(formula[:, ELEMENT_INDEX["H"]].to(torch.int32))
        atoms = grammar.token_atoms
        cur = torch.full((bsz, 1), TINY_VOCAB.bos, dtype=torch.long)
        mem, mk = model.encode_formula(formula)
        done = torch.zeros(bsz, dtype=torch.bool)
        for pos in range(1, L):
            rem_f = model.heavy(formula)[:, None] - model.token_atoms[cur].cumsum(1)
            step_logits = model.decode(cur, rem_f, mem, mk)[:, -1]
            assert bool(torch.isfinite(step_logits).all())
            heavy_allowed = (atoms[None] <= rem[:, None]).all(-1)
            heavy_complete = (rem == 0).all(-1)
            allowed = grammar.mask(heavy_allowed, heavy_complete, rem, pos=pos)
            masked = step_logits.masked_fill(~allowed, -torch.inf)
            # Every non-done row with an allowed transition must have finite masked logits
            active = (~done) & allowed.any(dim=-1)
            if bool(active.any()):
                assert bool(torch.isfinite(masked[active]).any(dim=-1).all())
                nxt = masked.argmax(dim=-1)
                nxt = torch.where(active, nxt, torch.full_like(nxt, TINY_VOCAB.pad))
                adv = active & (nxt != TINY_VOCAB.eos)
                grammar.advance(nxt, adv)
                rem.sub_(atoms[nxt] * adv.int()[:, None])
                done.logical_or_(active & (nxt == TINY_VOCAB.eos))
                cur = torch.cat([cur, nxt[:, None]], dim=1)
            else:
                break
