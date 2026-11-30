"""Unit tests for `C3-Writer-DPO v2` grammar-valid-only label smoothing (`casmi.writer.dpo`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.aligned import writer
from casmi.chem import ELEMENTS, parse_formula
from casmi.writer.dpo import (
    compute_grammar_valid_masks,
    grammar_smoothed_nll_loss,
    grammar_smoothed_target_probs,
    pad_canonical_sequences,
)

VOCAB_TOKENS = (
    "<pad>",
    "<bos>",
    "<eos>",
    "C",
    "N",
    "O",
    "c",
    "n",
    "o",
    "=",
    "#",
    "(",
    ")",
    "1",
    "2",
    "[N+]",
    "[O-]",
)


def _encode_mols(smiles_list: list[str], vocab: writer.Vocab, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    seqs = []
    formulas = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        enc = vocab.encode(can)
        assert enc is not None
        seqs.append(np.asarray(enc, dtype=np.int64))
        f_dict = parse_formula(CalcMolFormula(mol))
        formulas.append([f_dict.get(e, 0) for e in ELEMENTS])
    tok_np = pad_canonical_sequences(seqs, vocab, max_len=max_len)
    return torch.from_numpy(tok_np), torch.tensor(formulas, dtype=torch.int64)


def test_grammar_valid_masks_and_target_probs_zero_on_invalid() -> None:
    vocab = writer.Vocab(VOCAB_TOKENS)
    # Include acyclic, branched, aromatic ring, and zwitterion (net charge 0)
    smiles_list = ["CCO", "CC(=O)O", "c1ccccc1", "C[N+](=O)[O-]"]
    tokens, formula = _encode_mols(smiles_list, vocab, max_len=24)

    valid_mask = compute_grammar_valid_masks(tokens, formula, vocab)
    assert valid_mask.shape == (len(smiles_list), 23, len(VOCAB_TOKENS))

    targets = tokens[:, 1:]
    eps = 0.03
    probs = grammar_smoothed_target_probs(targets, valid_mask, pad_id=vocab.pad, eps=eps)
    assert probs.shape == valid_mask.shape

    non_pad = targets != vocab.pad
    # 1. Every invalid token MUST receive strictly 0.0 target probability.
    invalid = ~valid_mask
    assert torch.all(probs[invalid] == 0.0)

    # 2. Every non-pad position sums to 1.0; every pad position sums to 0.0.
    sums = probs.sum(dim=-1)
    assert torch.allclose(sums[non_pad], torch.ones_like(sums[non_pad]), atol=1e-6)
    assert torch.all(sums[~non_pad] == 0.0)

    # 3. Special tokens (<pad>, <bos>) and absent elements (e.g. 'N' in CCO) must never get smoothing mass.
    assert torch.all(probs[:, :, vocab.pad] == 0.0)
    assert torch.all(probs[:, :, vocab.bos] == 0.0)
    n_id = vocab.index["N"]
    assert torch.all(probs[0, :, n_id] == 0.0)  # CCO has 0 N
    # At step 0 (after BOS), closing branch ')' and ring digits '1'/'2' and EOS are strictly invalid.
    assert torch.all(probs[:, 0, vocab.index[")"]] == 0.0)
    assert torch.all(probs[:, 0, vocab.index["1"]] == 0.0)
    assert torch.all(probs[:, 0, vocab.eos] == 0.0)

    # 4. At the EOS step (when all heavy atoms are placed and formula is complete), ONLY EOS is valid -> prob == 1.0.
    eos_pos = (targets == vocab.eos).nonzero(as_tuple=False)
    for b_i, t_i in eos_pos.tolist():
        assert float(probs[b_i, t_i, vocab.eos].item()) == pytest.approx(1.0, abs=1e-6)


def test_grammar_smoothed_nll_loss_matches_hard_nll_at_eps_zero_and_pushes_invalid_down() -> None:
    vocab = writer.Vocab(VOCAB_TOKENS)
    tokens, formula = _encode_mols(["CCO", "c1ccccc1"], vocab, max_len=16)
    valid_mask = compute_grammar_valid_masks(tokens, formula, vocab)
    targets = tokens[:, 1:]

    torch.manual_seed(0)
    logits = torch.randn((2, 15, len(VOCAB_TOKENS)), requires_grad=True)

    # At eps=0, grammar_smoothed_nll_loss must match standard cross_entropy exactly.
    loss_eps0 = grammar_smoothed_nll_loss(logits, targets, valid_mask, pad_id=vocab.pad, eps=0.0)
    ce_ref = torch.nn.functional.cross_entropy(
        logits.reshape(-1, len(VOCAB_TOKENS)), targets.long().reshape(-1), ignore_index=vocab.pad
    )
    assert torch.allclose(loss_eps0, ce_ref, atol=1e-6)

    # At eps=0.02, gradients on invalid tokens at non-pad positions must be strictly > 0 (pushing invalid logits down).
    loss_sm = grammar_smoothed_nll_loss(logits, targets, valid_mask, pad_id=vocab.pad, eps=0.02)
    loss_sm.backward()
    assert logits.grad is not None
    non_pad = targets != vocab.pad
    inv_active = non_pad.unsqueeze(-1) & (~valid_mask)
    assert torch.all(logits.grad[inv_active] > 0.0)
    # Pad positions must have strictly zero gradient.
    assert torch.all(logits.grad[~non_pad] == 0.0)


def test_grammar_smoothed_target_probs_with_ref_logits_prior() -> None:
    vocab = writer.Vocab(VOCAB_TOKENS)
    tokens, formula = _encode_mols(["CCO", "CC(=O)O", "c1ccccc1"], vocab, max_len=20)
    valid_mask = compute_grammar_valid_masks(tokens, formula, vocab)
    targets = tokens[:, 1:]
    non_pad = targets != vocab.pad

    torch.manual_seed(7)
    ref_logits = torch.randn((3, 19, len(VOCAB_TOKENS))) * 3.0
    probs = grammar_smoothed_target_probs(
        targets, valid_mask, pad_id=vocab.pad, eps=0.25, ref_logits=ref_logits, ref_temp=1.5
    )

    # Invalid tokens MUST still receive strictly 0.0 probability even with huge ref_logits.
    assert torch.all(probs[~valid_mask] == 0.0)
    sums = probs.sum(dim=-1)
    assert torch.allclose(sums[non_pad], torch.ones_like(sums[non_pad]), atol=1e-6)
    assert torch.all(sums[~non_pad] == 0.0)
    assert torch.isfinite(probs).all()
