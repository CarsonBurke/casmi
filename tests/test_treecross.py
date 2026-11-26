"""Unit tests for TreeCrossFormer: architecture invariants, zero-leak glob/PoE isolation, equivariance, and losses."""

from __future__ import annotations

import numpy as np
import torch

from casmi.inverse.annotate import A_MATCHED, N_ANN, N_ELEMENTS
from casmi.inverse.fingerprint import FP_DIM
from casmi.inverse.fragments import N_FRAGMENT_CODES, N_FRAGMENT_STATS
from casmi.molgraph import BONDS_PER_TOKEN
from casmi.molstore import N_ATOM_FEAT
from casmi.spectra import MAX_CE_VALUES
from casmi.treecross.losses import compute_treecross_loss
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer


def _synthetic_batch(u_groups: int = 2, k_mem: int = 2, cands: int = 4, p_max: int = 12, s_max: int = 2, a_max: int = 10, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    B_q = u_groups * k_mem
    N_mol = u_groups * cands
    row_len = 16
    n_rows = N_mol
    B_cap = BONDS_PER_TOKEN * row_len

    # Build simple 4..8 atom chains for each molecule
    g_feat = torch.zeros((n_rows * row_len, N_ATOM_FEAT), dtype=torch.uint8)
    g_kind = torch.zeros((n_rows * row_len,), dtype=torch.uint8)
    g_mol = torch.zeros((n_rows * row_len,), dtype=torch.int16)
    g_bond_pos = torch.zeros((n_rows, B_cap, 2), dtype=torch.uint8)
    g_bond = torch.zeros((n_rows, B_cap), dtype=torch.uint8)
    g_mol_tok = torch.zeros((N_mol,), dtype=torch.int32)
    g_tok = torch.zeros((N_mol, a_max + 1), dtype=torch.int32)
    g_len = torch.zeros((N_mol,), dtype=torch.int16)
    bond_adj = torch.zeros((N_mol, a_max, a_max), dtype=torch.uint8)

    for i in range(N_mol):
        n = 4 + (i % 5)
        base = i * row_len
        g_kind[base] = 1
        g_mol[base] = i
        g_mol_tok[i] = base
        g_len[i] = 1 + n
        g_tok[i, :] = base
        g_tok[i, 1 : 1 + n] = base + 1 + torch.arange(n, dtype=torch.int32)
        g_kind[base + 1 : base + 1 + n] = 2
        g_mol[base + 1 : base + 1 + n] = i
        g_feat[base + 1 : base + 1 + n, 0] = (i % 4)
        for a in range(n):
            bond_adj[i, a, a] = 5
        for b in range(n - 1):
            g_bond_pos[i, b, 0] = 1 + b
            g_bond_pos[i, b, 1] = 2 + b
            g_bond[i, b] = 1 + (b % 3)
            bond_adj[i, b, b + 1] = 1 + (b % 3)
            bond_adj[i, b + 1, b] = 1 + (b % 3)

    # Sparse fingerprints
    fp_idx = torch.randint(0, FP_DIM, (N_mol * 12,), generator=g, dtype=torch.int16)
    fp_val = torch.randint(1, 5, (N_mol * 12,), generator=g, dtype=torch.uint8)
    fp_row = torch.arange(N_mol, dtype=torch.int32).repeat_interleave(12)

    # Shared candidates per group
    cand_mol = torch.zeros((B_q, cands), dtype=torch.int64)
    cand_hash = torch.zeros((B_q, cands), dtype=torch.int64)
    truth_slot = torch.zeros((B_q,), dtype=torch.int64)
    truth_hash = torch.zeros((B_q,), dtype=torch.int64)
    mol_hash = torch.arange(1000, 1000 + N_mol, dtype=torch.int64)
    for u in range(u_groups):
        mids = torch.arange(u * cands, (u + 1) * cands, dtype=torch.int64)
        for k in range(k_mem):
            bq = u * k_mem + k
            cand_mol[bq] = mids
            cand_hash[bq] = mol_hash[mids]
            truth_slot[bq] = k
            truth_hash[bq] = mol_hash[mids[k]]

    mz = torch.rand((B_q, p_max), generator=g, dtype=torch.float64) * 300.0 + 50.0
    pmz = torch.full((B_q, p_max), 360.2, dtype=torch.float32)
    w = torch.rand((B_q, p_max), generator=g, dtype=torch.float32)
    w = w / w.sum(dim=-1, keepdim=True)
    peak_valid = torch.ones((B_q, p_max), dtype=torch.bool)
    peak_valid[:, -2:] = False
    scan_idx = torch.zeros((B_q, p_max), dtype=torch.int64)
    scan_idx[:, p_max // 2 :] = 1
    adduct = torch.full((B_q, p_max), 6, dtype=torch.int64)
    polarity = torch.ones((B_q, p_max), dtype=torch.int64)
    ce = torch.full((B_q, p_max, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    ce[:, : p_max // 2, 0] = 10.0
    ce[:, p_max // 2 :, 0] = 40.0
    s_valid = torch.ones((B_q, s_max), dtype=torch.bool)
    s_add = torch.full((B_q, s_max), 6, dtype=torch.int64)
    s_pol = torch.ones((B_q, s_max), dtype=torch.int64)
    s_ce = torch.full((B_q, s_max, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    s_ce[:, 0, 0] = 10.0
    s_ce[:, 1, 0] = 40.0
    s_energy = torch.rand((B_q, s_max, 4), generator=g, dtype=torch.float32)

    ann = torch.zeros((B_q, p_max, N_ANN), dtype=torch.int16)
    ann[:, : p_max - 2, 0] = torch.randint(1, 10, (B_q, p_max - 2), generator=g, dtype=torch.int16)
    ann[:, : p_max - 2, 1] = torch.randint(2, 16, (B_q, p_max - 2), generator=g, dtype=torch.int16)
    ann[:, : p_max - 2, A_MATCHED] = 1

    frag_code = torch.randint(0, N_FRAGMENT_CODES, (B_q, cands, p_max), generator=g, dtype=torch.uint8)
    frag_stat = torch.rand((B_q, cands, p_max, N_FRAGMENT_STATS), generator=g, dtype=torch.float32)
    frag_atoms = torch.rand((B_q, cands, p_max, a_max), generator=g) > 0.5

    return {
        "n_mols": N_mol,
        "mol_hash": mol_hash,
        "cand_mol": cand_mol,
        "cand_valid": torch.ones((B_q, cands), dtype=torch.bool),
        "cand_hash": cand_hash,
        "truth_slot": truth_slot,
        "truth_hash": truth_hash,
        "mz": mz,
        "pmz": pmz,
        "w": w,
        "peak_valid": peak_valid,
        "scan_idx": scan_idx,
        "adduct": adduct,
        "polarity": polarity,
        "ce": ce,
        "ann": ann,
        "s_valid": s_valid,
        "s_add": s_add,
        "s_pol": s_pol,
        "s_ce": s_ce,
        "s_energy": s_energy,
        "fp_idx": fp_idx,
        "fp_val": fp_val,
        "fp_row": fp_row,
        "g_feat": g_feat,
        "g_kind": g_kind,
        "g_mol": g_mol,
        "g_bond_pos": g_bond_pos,
        "g_bond": g_bond,
        "g_mol_tok": g_mol_tok,
        "g_tok": g_tok,
        "g_len": g_len,
        "mol_bond_adj": bond_adj,
        "frag_code": frag_code,
        "frag_stat": frag_stat,
        "frag_atoms": frag_atoms,
    }


def _tiny_cfg() -> TreeCrossConfig:
    return TreeCrossConfig(
        d_spec=32, spec_layers=2, spec_heads=4, spec_ffn_mult=2, n_fourier=8, p_max=12, s_max=2,
        d_mol=32, mol_layers=2, mol_heads=4, mol_ffn_mult=2, mol_hidden=64, d_embed=32, a_max=10,
        d_cross=32, cross_layers=2, cross_heads=4, cross_ffn_mult=2, dropout=0.0,
    )


def test_treecross_forward_backward_and_poe_isolation():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = TreeCrossFormer(cfg)
    batch = _synthetic_batch()
    out = model(batch, compute_aux=True)
    assert out.score.shape == (4, 4)
    assert out.poe_bias.shape == (4, 4)
    assert out.z_spec.shape == (4, 32)
    assert out.z_mol.shape == (8, 32)
    assert out.aux_peak_pred is not None and out.aux_peak_pred.shape == (4, 12, 2)
    assert torch.isfinite(out.score).all()

    loss_out = compute_treecross_loss(out, batch, u_groups=2, k_mem=2)
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()

    # Check non-zero gradients flow on step 0 to key physical modules
    assert model.mist_bias.mlp[-1].weight.grad is not None and model.mist_bias.mlp[-1].weight.grad.abs().sum() > 0
    assert model.tree_bias.mlp[-1].weight.grad is not None and model.tree_bias.mlp[-1].weight.grad.abs().sum() > 0
    assert model.layers[0].a2p.q.weight.grad is not None and model.layers[0].a2p.q.weight.grad.abs().sum() > 0
    assert model.layers[0].bond_prop.bond_bias.weight.grad is not None and model.layers[0].bond_prop.bond_bias.weight.grad.abs().sum() > 0
    assert model.mol.fp.fp_weight.grad is not None and model.mol.fp.fp_weight.grad.abs().sum() > 0

    # Verify poe_bias NEVER backpropagates into mol encoder (stop_grad isolation!)
    model.zero_grad(set_to_none=True)
    out2 = model(batch)
    out2.poe_bias.sum().backward()
    assert model.mol.embed_out.weight.grad is None
    assert model.mol.fp.fp_weight.grad is None
    assert model.poe_head[0].weight.grad is not None


def test_treecross_candidate_permutation_equivariance():
    torch.manual_seed(1)
    model = TreeCrossFormer(_tiny_cfg()).eval()
    batch = _synthetic_batch()
    with torch.no_grad():
        s0 = model(batch).score
        perm = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
        b2 = dict(batch)
        b2["cand_mol"] = batch["cand_mol"][:, perm]
        b2["cand_valid"] = batch["cand_valid"][:, perm]
        b2["frag_code"] = batch["frag_code"][:, perm]
        b2["frag_stat"] = batch["frag_stat"][:, perm]
        b2["frag_atoms"] = batch["frag_atoms"][:, perm]
        s1 = model(b2).score
    assert torch.allclose(s1, s0[:, perm], atol=1e-5, rtol=1e-5)


def test_treecross_tree_and_mist_ablation_and_empty_graph_safety():
    torch.manual_seed(2)
    model = TreeCrossFormer(_tiny_cfg()).eval()
    # Non-zero init of bias output heads to verify ablation toggles work cleanly
    with torch.no_grad():
        model.tree_bias.mlp[-1].weight.fill_(0.25)
        model.mist_bias.mlp[-1].weight.fill_(0.25)
    batch = _synthetic_batch()
    # Make molecule 0 an empty graph (g_len=1, zero heavy atoms) -> must stay 100% finite!
    batch["g_len"][0] = 1
    with torch.no_grad():
        s_full = model(batch).score
        s_notree = model(batch, disable_tree_bias=True).score
        s_nomist = model(batch, disable_mist_bias=True).score
    assert torch.isfinite(s_full).all()
    assert torch.isfinite(s_notree).all()
    assert not torch.allclose(s_full, s_notree, atol=1e-4)
    assert not torch.allclose(s_full, s_nomist, atol=1e-4)


def test_donor_centered_gauge_penalizes_query_independent_prior():
    batch = _synthetic_batch(u_groups=2, k_mem=2, cands=4)
    B_q, C = 4, 4
    base_score = torch.zeros((B_q, C), dtype=torch.float32)
    # Query-independent constant bias b(c) across all queries in each formula group
    bias = torch.tensor([[2.0, -1.0, 0.5, -1.5]], dtype=torch.float32).expand(B_q, C)
    dummy = dict(
        poe_bias=torch.zeros((B_q, C)),
        z_spec=torch.eye(B_q, 8),
        z_mol=torch.eye(8),
        log_tau_bi=torch.tensor(2.0),
        aux_peak_pred=None,
    )
    from casmi.treecross.model import TreeCrossOut

    l0 = compute_treecross_loss(TreeCrossOut(score=base_score, **dummy), batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0)
    l1 = compute_treecross_loss(TreeCrossOut(score=base_score + bias, **dummy), batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0)
    assert l0.gauge.item() < 1e-6
    assert l1.gauge.item() > 0.15


import pytest


@pytest.mark.slow(reason="Muon inductor compile on CPU")
def test_treecross_optimizer_and_ema_step():
    from casmi.training import EMA
    from casmi.treecross.train import TreeCrossTrainConfig, _build_optimizers, _set_lr_scale

    torch.manual_seed(3)
    model = TreeCrossFormer(_tiny_cfg())
    cfg = TreeCrossTrainConfig()
    opts = _build_optimizers(model, cfg)
    ema = EMA(list(model.parameters()), decay=0.99)
    batch = _synthetic_batch()
    for step in range(2):
        _set_lr_scale(opts, 0.5 * (step + 1))
        for o in opts:
            o.zero_grad(set_to_none=True)
        out = model(batch, compute_aux=True)
        lo = compute_treecross_loss(out, batch, u_groups=2, k_mem=2)
        lo.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        ema.update()
    with ema.applied():
        s = model(batch).score
    assert torch.isfinite(s).all()
