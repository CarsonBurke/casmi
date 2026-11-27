"""Unit tests for TreeCrossFormer v3: CleavedBond, IntensityBudget, Swapped-Perm, SymmetricBiQueue, and isolation."""

from __future__ import annotations

import pytest
import torch

from casmi.inverse.annotate import A_MATCHED, N_ANN
from casmi.inverse.fingerprint import FP_DIM
from casmi.inverse.fragments import N_FRAGMENT_CODES, N_FRAGMENT_STATS
from casmi.molgraph import BONDS_PER_TOKEN
from casmi.molstore import N_ATOM_FEAT
from casmi.spectra import MAX_CE_VALUES
from casmi.treecross.losses import SymmetricBiQueue, compute_treecross_loss
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer, TreeCrossOut


def _synthetic_batch(
    u_groups: int = 2,
    k_mem: int = 2,
    cands: int = 4,
    p_max: int = 12,
    s_max: int = 2,
    a_max: int = 10,
    perm_queries: int = 2,
    seed: int = 0,
) -> dict:
    g = torch.Generator().manual_seed(seed)
    B_q = u_groups * k_mem
    N_mol = u_groups * cands
    row_len = 16
    n_rows = N_mol
    B_cap = BONDS_PER_TOKEN * row_len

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
        # Mix C (0) and heteroatoms (2=N, 3=O)
        g_feat[base + 1 : base + 1 + n, 0] = torch.tensor([(a + i) % 4 for a in range(n)], dtype=torch.uint8)
        for a in range(n):
            bond_adj[i, a, a] = 5
        for b in range(n - 1):
            g_bond_pos[i, b, 0] = 1 + b
            g_bond_pos[i, b, 1] = 2 + b
            bt = 1 + (b % 4)
            g_bond[i, b] = bt
            bond_adj[i, b, b + 1] = bt
            bond_adj[i, b + 1, b] = bt

    fp_idx = torch.randint(0, FP_DIM, (N_mol * 12,), generator=g, dtype=torch.int16)
    fp_val = torch.randint(1, 5, (N_mol * 12,), generator=g, dtype=torch.uint8)
    fp_row = torch.arange(N_mol, dtype=torch.int32).repeat_interleave(12)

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
    scan_idx = torch.arange(p_max, dtype=torch.int64)[None, :].expand(B_q, p_max) % s_max
    adduct = torch.full((B_q, p_max), 6, dtype=torch.int64)
    polarity = torch.ones((B_q, p_max), dtype=torch.int64)
    ce = torch.full((B_q, p_max, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    ce[:, :, 0] = 10.0 + 15.0 * scan_idx.float()
    s_valid = torch.ones((B_q, s_max), dtype=torch.bool)
    s_add = torch.full((B_q, s_max), 6, dtype=torch.int64)
    s_pol = torch.ones((B_q, s_max), dtype=torch.int64)
    s_ce = torch.full((B_q, s_max, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    for si in range(s_max):
        s_ce[:, si, 0] = 10.0 + 15.0 * si
    s_energy = torch.rand((B_q, s_max, 4), generator=g, dtype=torch.float32)

    ann = torch.zeros((B_q, p_max, N_ANN), dtype=torch.int16)
    ann[:, : p_max - 2, 0] = torch.randint(1, 10, (B_q, p_max - 2), generator=g, dtype=torch.int16)
    ann[:, : p_max - 2, 1] = torch.randint(2, 16, (B_q, p_max - 2), generator=g, dtype=torch.int16)
    ann[:, : p_max - 2, A_MATCHED] = 1

    frag_code = torch.randint(0, N_FRAGMENT_CODES, (B_q, cands, p_max), generator=g, dtype=torch.uint8)
    frag_stat = torch.rand((B_q, cands, p_max, N_FRAGMENT_STATS), generator=g, dtype=torch.float32)
    frag_atoms = torch.rand((B_q, cands, p_max, a_max), generator=g) > 0.5
    mol_n_frags = torch.randint(20, 500, (N_mol,), generator=g, dtype=torch.int64).float()

    batch = {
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
        "mol_n_frags": mol_n_frags,
        "frag_code": frag_code,
        "frag_stat": frag_stat,
        "frag_atoms": frag_atoms,
    }
    if perm_queries > 0 and B_q > k_mem:
        B_p = min(perm_queries, B_q)
        batch["perm_q_idx"] = (torch.arange(B_p, dtype=torch.int64) + k_mem) % B_q
        batch["perm_ann"] = torch.zeros((B_p, p_max, N_ANN), dtype=torch.int16)
        batch["perm_ann"][:, :2, A_MATCHED] = 1
        batch["perm_frag_code"] = torch.zeros((B_p, cands, p_max), dtype=torch.uint8)
        batch["perm_frag_stat"] = torch.zeros((B_p, cands, p_max, N_FRAGMENT_STATS), dtype=torch.float32)
        batch["perm_frag_atoms"] = torch.zeros((B_p, cands, p_max, a_max), dtype=torch.bool)
    return batch


def _tiny_cfg() -> TreeCrossConfig:
    return TreeCrossConfig(
        d_spec=32, spec_layers=2, spec_heads=4, spec_ffn_mult=2, n_fourier=8, p_max=12, s_max=2,
        d_mol=32, mol_layers=2, mol_heads=4, mol_ffn_mult=2, mol_hidden=64, d_embed=32, a_max=10,
        d_cross=32, cross_layers=2, cross_heads=4, cross_ffn_mult=2,
        use_comparative=False, use_cleaved_bond=True, use_intensity_budget=True, dropout=0.0,
    )


def test_treecross_v3_forward_backward_perm_and_poe_isolation():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = TreeCrossFormer(cfg)
    batch = _synthetic_batch()
    out = model(batch, compute_aux=True, compute_perm=True)
    assert out.score.shape == (4, 4)
    assert out.poe_bias.shape == (4, 4)
    assert out.score_perm is not None and out.score_perm.shape == (2, 4)
    assert out.z_spec.shape == (4, 32)
    assert out.z_mol.shape == (8, 32)
    assert out.aux_peak_pred is not None and out.aux_peak_pred.shape == (4, 12, 2)
    assert torch.isfinite(out.score).all() and torch.isfinite(out.score_perm).all()

    loss_out = compute_treecross_loss(out, batch, u_groups=2, k_mem=2)
    assert torch.isfinite(loss_out.total)
    assert loss_out.perm_var.item() >= 0.0
    loss_out.total.backward()

    # Check non-zero gradients flow on step 0 to ALL physical modules (incl. CleavedBond & IntensityBudget!)
    assert model.mist_bias.mlp[-1].weight.grad is not None and model.mist_bias.mlp[-1].weight.grad.abs().sum() > 0
    assert model.tree_bias.mlp[-1].weight.grad is not None and model.tree_bias.mlp[-1].weight.grad.abs().sum() > 0
    assert model.cleaved_in[-1].weight.grad is not None and model.cleaved_in[-1].weight.grad.abs().sum() > 0
    assert model.budget_proj[-1].weight.grad is not None and model.budget_proj[-1].weight.grad.abs().sum() > 0
    assert model.layers[0].a2p.q.weight.grad is not None and model.layers[0].a2p.q.weight.grad.abs().sum() > 0
    assert model.layers[0].bond_prop.bond_bias.weight.grad is not None and model.layers[0].bond_prop.bond_bias.weight.grad.abs().sum() > 0
    assert model.mol.fp.fp_weight.grad is not None and model.mol.fp.fp_weight.grad.abs().sum() > 0

    # Verify upgraded poe_bias NEVER backpropagates into mol encoder or atom states (strict stop_grad isolation!)
    model.zero_grad(set_to_none=True)
    out2 = model(batch)
    out2.poe_bias.sum().backward()
    assert model.mol.embed_out.weight.grad is None
    assert model.mol.fp.fp_weight.grad is None
    assert model.mol.atom_ln.weight.grad is None
    assert model.poe_head[0].weight.grad is not None


def test_cleaved_bond_exact_cut_counts_and_full_union_gating():
    """Verify diagonal code 5 is excluded, single/arom/hetero cuts are exact, and full-molecule union is gated to 0."""
    model = TreeCrossFormer(_tiny_cfg()).eval()
    # 1 molecule, 4 atoms: 0(C)-1(O)=2(C)~3(N) -> bond (0,1)=1 (single+het), (1,2)=2 (double+het), (2,3)=4 (arom+het)
    A = 6
    a_raw = torch.randn(1, A, 32)
    a_valid = torch.tensor([[True, True, True, True, False, False]])
    b_adj = torch.zeros((1, A, A), dtype=torch.long)
    for i in range(4):
        b_adj[0, i, i] = 5
    b_adj[0, 0, 1] = b_adj[0, 1, 0] = 1
    b_adj[0, 1, 2] = b_adj[0, 2, 1] = 2
    b_adj[0, 2, 3] = b_adj[0, 3, 2] = 4
    is_het = torch.tensor([[False, True, False, True, False, False]])
    n_atoms = torch.tensor([4.0])
    # Peak 0: fragment {0, 1} -> cleaves bond (1, 2) [double + het]!
    # Peak 1: full molecule union {0, 1, 2, 3} -> gated to 0!
    frag_mask = torch.zeros((1, 2, A))
    frag_mask[0, 0, :2] = 1.0
    frag_mask[0, 1, :4] = 1.0
    frag_code = torch.tensor([[11, 21]], dtype=torch.long)  # peak 0: 1-cut, peak 1: 2-cut
    frag_stat = torch.zeros((1, 2, 3))
    in_b, out_b, c_feat = model._cleaved_bond_features(
        frag_mask, a_raw, a_valid, b_adj, is_het, n_atoms, frag_code, frag_stat
    )
    # Peak 0: c_s=0, c_m=1 (log1p(1)=0.693), c_ar=0, c_het=1 (0.693), not_full_union=1
    assert abs(c_feat[0, 0, 0].item()) < 1e-5
    assert abs(c_feat[0, 0, 1].item() - torch.log1p(torch.tensor(1.0)).item()) < 1e-5
    assert abs(c_feat[0, 0, 2].item()) < 1e-5
    assert abs(c_feat[0, 0, 3].item() - torch.log1p(torch.tensor(1.0)).item()) < 1e-5
    assert abs(c_feat[0, 0, 6].item() - 1.0) < 1e-5
    # in_border of {0,1} is atom 1 ONLY; out_border is atom 2 ONLY!
    assert torch.allclose(in_b[0, 0], a_raw[0, 1], atol=1e-5)
    assert torch.allclose(out_b[0, 0], a_raw[0, 2], atol=1e-5)
    # Peak 1 (full union): cleaved counts & border pools must all be strictly 0!
    assert abs(c_feat[0, 1, 6].item()) < 1e-6
    assert c_feat[0, 1, :4].abs().max().item() < 1e-6
    assert in_b[0, 1].abs().max().item() < 1e-6 and out_b[0, 1].abs().max().item() < 1e-6


def test_symmetric_bi_queue_hash_masking_and_wraparound():
    dev = torch.device("cpu")
    q = SymmetricBiQueue(capacity=6, d_embed=8, device=dev)
    assert q.view() is None
    zs1 = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    zm1 = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    h1 = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
    q.enqueue(zs1, zm1, h1)
    assert q.filled == 4 and q.ptr == 4
    # Wrap around past capacity=6
    zs2 = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    zm2 = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    h2 = torch.tensor([50, 60, 70, 80], dtype=torch.int64)
    q.enqueue(zs2, zm2, h2)
    assert q.filled == 6 and q.ptr == 2
    assert q.hashes.tolist() == [70, 80, 30, 40, 50, 60]

    # Check state_dict round-trip
    q2 = SymmetricBiQueue(capacity=6, d_embed=8, device=dev)
    q2.load_state_dict(q.state_dict())
    assert q2.filled == 6 and q2.ptr == 2 and torch.equal(q2.hashes, q.hashes)

    # Verify loss stays finite with duplicate hashes present in queue
    batch = _synthetic_batch(u_groups=2, k_mem=2, cands=4)
    q_dup = SymmetricBiQueue(capacity=8, d_embed=32, device=dev)
    q_dup.enqueue(
        torch.nn.functional.normalize(torch.randn(4, 32), dim=-1),
        torch.nn.functional.normalize(torch.randn(4, 32), dim=-1),
        batch["truth_hash"].clone(),  # 100% duplicate hashes -> must all be masked cleanly!
    )
    model = TreeCrossFormer(_tiny_cfg())
    out = model(batch, compute_perm=True)
    lo = compute_treecross_loss(out, batch, u_groups=2, k_mem=2, bi_queue=q_dup)
    assert torch.isfinite(lo.bi) and torch.isfinite(lo.total)


def test_treecross_candidate_permutation_and_zeroshot_eval_shapes():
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

    # Zero-shot eval with LARGER S=6, P=20, A=14 than trained (S=2, P=12, A=10)!
    b_wide = _synthetic_batch(p_max=20, s_max=6, a_max=14, perm_queries=0, seed=7)
    with torch.no_grad():
        s_wide = model(b_wide).score
    assert s_wide.shape == (4, 4) and torch.isfinite(s_wide).all()


def test_treecross_tree_and_mist_ablation_and_empty_graph_safety():
    torch.manual_seed(2)
    model = TreeCrossFormer(_tiny_cfg()).eval()
    with torch.no_grad():
        model.tree_bias.mlp[-1].weight.fill_(0.25)
        model.mist_bias.mlp[-1].weight.fill_(0.25)
    batch = _synthetic_batch()
    batch["g_len"][0] = 1
    with torch.no_grad():
        s_full = model(batch).score
        s_notree = model(batch, disable_tree_bias=True).score
        s_nomist = model(batch, disable_mist_bias=True).score
    assert torch.isfinite(s_full).all()
    assert torch.isfinite(s_notree).all()
    assert not torch.allclose(s_full, s_notree, atol=1e-4)
    assert not torch.allclose(s_full, s_nomist, atol=1e-4)


def test_donor_centered_gauge_and_perm_var_penalize_query_independent_prior():
    batch = _synthetic_batch(u_groups=2, k_mem=2, cands=4)
    B_q, C = 4, 4
    base_score = torch.zeros((B_q, C), dtype=torch.float32)
    bias = torch.tensor([[2.0, -1.0, 0.5, -1.5]], dtype=torch.float32).expand(B_q, C)
    dummy = dict(
        poe_bias=torch.zeros((B_q, C)),
        z_spec=torch.eye(B_q, 8),
        z_mol=torch.eye(8),
        log_tau_bi=torch.tensor(2.0),
        aux_peak_pred=None,
    )
    l0 = compute_treecross_loss(
        TreeCrossOut(score=base_score, score_perm=base_score[:2], **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    l1 = compute_treecross_loss(
        TreeCrossOut(score=base_score + bias, score_perm=base_score[:2] + bias[:2], **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    assert l0.gauge.item() < 1e-6 and l0.perm_var.item() < 1e-6
    assert l1.gauge.item() > 0.15 and l1.perm_var.item() > 0.50

    # Verify scale invariance: scaling both score and score_perm by 3x leaves gauge & perm_var invariant!
    l2 = compute_treecross_loss(
        TreeCrossOut(score=3.0 * (base_score + bias), score_perm=3.0 * (base_score[:2] + bias[:2]), **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    assert abs(l1.gauge.item() - l2.gauge.item()) < 1e-4
    assert abs(l1.perm_var.item() - l2.perm_var.item()) < 1e-4


def test_treecross_v5_yield_head_intensity_invariance_detach_and_quartet():
    """Verify YieldHead is 100% intensity-free, detached from score, and trains cleanly with KL + quartet."""
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    cfg.use_yield_head = True
    cfg.use_tree_bias = False
    model = TreeCrossFormer(cfg)
    batch = _synthetic_batch(u_groups=3, k_mem=2, cands=4, perm_queries=4)

    # 1. Strict intensity invariance of yield_logits (0.000000 diff when w & s_energy are scrambled!)
    model.eval()
    with torch.no_grad():
        out_a = model(batch)
        b_scr = dict(batch)
        b_scr["w"] = torch.rand_like(batch["w"])
        b_scr["s_energy"] = torch.rand_like(batch["s_energy"])
        out_b = model(b_scr)
    assert out_a.yield_logits is not None and out_b.yield_logits is not None
    assert out_a.yield_logits.shape == (6, 4, 12)
    assert torch.allclose(out_a.yield_logits, out_b.yield_logits, atol=1e-6)

    # 2. Strict detachment isolation: out.score NEVER backpropagates into yield_head or peak_coord_mlp!
    model.train()
    model.zero_grad(set_to_none=True)
    out_sc = model(batch, compute_perm=True)
    out_sc.score.sum().backward()
    assert model.yield_head[-1].weight.grad is None
    assert model.peak_coord_mlp[-1].weight.grad is None

    # 3. Full v5 forward + loss + backward (finite, non-zero grads to yield_head, yield_res_in, budget_proj!)
    model.zero_grad(set_to_none=True)
    out_full = model(batch, compute_aux=True, compute_perm=True, k_mem=2)
    lo = compute_treecross_loss(out_full, batch, u_groups=3, k_mem=2)
    assert torch.isfinite(lo.total)
    assert lo.yield_kl.item() > 0.0
    assert lo.yield_quartet.item() >= 0.0
    assert lo.perm_pair.item() >= 0.0 and lo.perm_cov.item() >= 0.0
    assert lo.bi_perm.item() >= 0.0 and lo.xform.item() >= 0.0
    lo.total.backward()
    assert model.yield_head[-1].weight.grad is not None and model.yield_head[-1].weight.grad.abs().sum() > 0
    assert model.peak_coord_mlp[-1].weight.grad is not None and model.peak_coord_mlp[-1].weight.grad.abs().sum() > 0
    assert model.yield_res_in[-1].weight.grad is not None and model.yield_res_in[-1].weight.grad.abs().sum() > 0
    assert model.budget_proj[-1].weight.grad is not None and model.budget_proj[-1].weight.grad.abs().sum() > 0


def test_treecross_v5_group_frag_dropout_and_zero_nfrags_leak():
    """Verify group-level frag_dropout masks YieldHead cleanly and w_2c_excess never leaks -n_frags(c)."""
    torch.manual_seed(17)
    cfg = _tiny_cfg()
    cfg.use_yield_head = True
    cfg.use_tree_bias = False
    cfg.frag_dropout = 1.0  # force 100% drop
    model = TreeCrossFormer(cfg).train()
    batch = _synthetic_batch(u_groups=2, k_mem=2, cands=4, perm_queries=2)
    out = model(batch, compute_perm=True, k_mem=2)
    assert out.frag_dropped is not None and out.frag_dropped.all()
    lo = compute_treecross_loss(out, batch, u_groups=2, k_mem=2)
    assert torch.isfinite(lo.total)
    assert lo.yield_kl.item() == 0.0 and lo.yield_quartet.item() == 0.0

    # Verify _intensity_budget_features w_2c_excess == 0 regardless of mol_n_frags when frag_code == 0!
    B_q, C, P = 4, 4, 12
    fc_zero = torch.zeros((B_q * C, P), dtype=torch.long)
    fs_zero = torch.zeros((B_q * C, P, N_FRAGMENT_STATS))
    w_p = batch["w"][:, None, :].expand(B_q, C, P).reshape(B_q * C, P)
    pmz_p = batch["pmz"][:, None, :].expand(B_q, C, P).reshape(B_q * C, P)
    pv_p = batch["peak_valid"][:, None, :].expand(B_q, C, P).reshape(B_q * C, P)
    si_p = batch["scan_idx"][:, None, :].expand(B_q, C, P).reshape(B_q * C, P)
    am_p = (batch["ann"][..., A_MATCHED] > 0)[:, None, :].expand(B_q, C, P).reshape(B_q * C, P)
    b_lo = model._intensity_budget_features(w_p, pmz_p, pv_p, si_p, 2, am_p, fc_zero, fs_zero, torch.full((B_q * C,), 10.0))
    b_hi = model._intensity_budget_features(w_p, pmz_p, pv_p, si_p, 2, am_p, fc_zero, fs_zero, torch.full((B_q * C,), 5000.0))
    assert torch.allclose(b_lo, b_hi, atol=1e-6)


def test_treecross_v5_unbiased_antiprior_and_xform_margin():
    """Verify perm_pair is bounded >= 0 on anti-correlated p1=-p2, fires on f(c), and xform lifts truth above sp_mean."""
    batch = _synthetic_batch(u_groups=2, k_mem=2, cands=4, perm_queries=4)
    B_q, C = 4, 4
    base = torch.tensor(
        [[2.0, -1.0, -0.5, -0.5], [-1.0, 2.0, -0.5, -0.5], [2.0, -1.0, -0.5, -0.5], [-1.0, 2.0, -0.5, -0.5]],
        dtype=torch.float32,
    )
    bias = torch.tensor([[1.5, -1.0, 0.5, -1.0]], dtype=torch.float32).expand(B_q, C)
    # Anti-correlated p1 = -p2 (pure noise, zero f(c)): perm_pair MUST be strictly 0.0!
    p_anti = torch.stack([bias[0], -bias[0], bias[0], -bias[0]], dim=0)
    dummy = dict(
        poe_bias=torch.zeros((B_q, C)),
        z_spec=torch.nn.functional.normalize(torch.randn(B_q, 8), dim=-1),
        z_mol=torch.nn.functional.normalize(torch.randn(8, 8), dim=-1),
        log_tau_bi=torch.tensor(2.0),
        aux_peak_pred=None,
    )
    l_anti = compute_treecross_loss(
        TreeCrossOut(score=base, score_perm=p_anti, **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    l_bias = compute_treecross_loss(
        TreeCrossOut(score=base + bias, score_perm=bias, **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    assert l_anti.perm_pair.item() == 0.0
    assert l_bias.perm_pair.item() > 0.30 and l_bias.perm_cov.item() > 0.05

    # Cross-formula margin: truth=-3.0 below sp_mean=0.0 -> xform > 0; truth=+5.0 well above sp_mean=-2.0 -> xform == 0!
    l_xf_bad = compute_treecross_loss(
        TreeCrossOut(score=base - 5.0, score_perm=torch.zeros((4, C)), **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    l_xf_ok = compute_treecross_loss(
        TreeCrossOut(score=base + 5.0, score_perm=torch.full((4, C), -2.0), **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    assert l_xf_bad.xform.item() > 5.0 and l_xf_ok.xform.item() == 0.0


def test_treecross_v6_single_owner_clean_antiprior_mass_weights_and_unmuted_scale():
    """Verify v6.1 SO groups send ZERO CE grad into score_perm, ZERO bi_iso grad into SO decoys, and keep sd>=0.20 scale-invariant."""
    import numpy as np

    from casmi.treecross.data import _mass_balanced_weights

    # 1. Mass-balanced weights match requested bin totals exactly
    masses = np.array([250.0, 350.0, 450.0, 500.0, 600.0, 700.0, 800.0])
    raw_w = np.array([1.0, 3.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    probs = (0.62, 0.23, 0.06, 0.09)
    bw = _mass_balanced_weights(raw_w, masses, probs)
    assert abs(bw.sum() - 1.0) < 1e-9
    assert abs(bw[masses < 400].sum() - 0.62) < 1e-9
    assert abs(bw[(masses >= 400) & (masses < 550)].sum() - 0.23) < 1e-9
    assert abs(bw[(masses >= 550) & (masses < 650)].sum() - 0.06) < 1e-9
    assert abs(bw[masses >= 650].sum() - 0.09) < 1e-9
    assert abs(bw[1] / bw[0] - 3.0) < 1e-9

    # 2. Mixed batch: group 0 = SO (same truth slot for k=0,1), groups 1..2 = MO (distinct truths)
    torch.manual_seed(23)
    batch = _synthetic_batch(u_groups=3, k_mem=2, cands=4, perm_queries=4)
    batch["group_is_mo"] = torch.tensor([False, True, True], dtype=torch.bool)
    batch["truth_slot"][0] = 0
    batch["truth_slot"][1] = 0
    batch["truth_hash"][1] = batch["truth_hash"][0]
    batch["pmz"][0:2] = 650.0
    batch["pmz"][2:4] = 640.0
    batch["pmz"][4:6] = 280.0

    # Verify v6.1 clean SO handling: SO uses `ce_adj` (ZERO CE grad into `score_perm`), while MO uses donor-centered CE!
    B_q, C = 6, 4
    base = torch.randn((B_q, C), dtype=torch.float32, requires_grad=True)
    p_base = (torch.randn((4, C), dtype=torch.float32) * 0.2).detach().requires_grad_(True)
    bias = torch.tensor([[2.0, -1.0, 0.5, -1.5]], dtype=torch.float32)
    zm = torch.nn.functional.normalize(torch.randn(12, 8), dim=-1).detach().requires_grad_(True)
    zs = torch.nn.functional.normalize(torch.randn(B_q, 8), dim=-1).detach().requires_grad_(True)
    dummy = dict(
        poe_bias=torch.zeros((B_q, C)),
        z_spec=zs,
        z_mol=zm,
        log_tau_bi=torch.tensor(2.0),
        aux_peak_pred=None,
    )
    l_ce = compute_treecross_loss(
        TreeCrossOut(score=base, score_perm=p_base, **dummy),
        batch, u_groups=3, k_mem=2,
        qce_weight=0.0, offdiag_gauge_weight=0.0, truth_gauge_weight=0.0, poe_weight=0.0,
        perm_var_weight=0.0, perm_pair_weight=0.0, perm_cov_weight=0.0, xform_weight=0.0,
        bi_weight=0.0, bi_perm_weight=0.0, aux_peak_weight=0.0,
    )
    l_ce.total.backward()
    assert p_base.grad is None or p_base.grad.abs().max().item() == 0.0

    # On purely MO groups, ce_cent_frac=1.0 is 100% donor-centered -> exact f(c) invariance!
    b_mo = dict(batch)
    b_mo["group_is_mo"] = torch.tensor([True, True, True], dtype=torch.bool)
    l0 = compute_treecross_loss(
        TreeCrossOut(score=base.detach(), score_perm=p_base.detach(), **dummy),
        b_mo, u_groups=3, k_mem=2, ce_cent_frac=1.0, bi_weight=0.0, aux_peak_weight=0.0,
    )
    l1 = compute_treecross_loss(
        TreeCrossOut(score=base.detach() + bias, score_perm=p_base.detach() + bias, **dummy),
        b_mo, u_groups=3, k_mem=2, ce_cent_frac=1.0, bi_weight=0.0, aux_peak_weight=0.0,
    )
    assert abs(l0.ce_match.item() - l1.ce_match.item()) < 1e-5
    assert l1.perm_pair.item() > l0.perm_pair.item() + 0.2

    # Regression guard for v6 S1 `perm_bi=0.1395` bug: `bi` (with bi_perm=0) MUST send ZERO grad into SO decoy mols (1,2,3)!
    zm2 = torch.nn.functional.normalize(torch.randn(12, 8), dim=-1).detach().requires_grad_(True)
    zs2 = torch.nn.functional.normalize(torch.randn(B_q, 8), dim=-1).detach().requires_grad_(True)
    l_bi = compute_treecross_loss(
        TreeCrossOut(
            score=base.detach(), score_perm=p_base.detach(),
            poe_bias=torch.zeros((B_q, C)), z_spec=zs2, z_mol=zm2, log_tau_bi=torch.tensor(2.0), aux_peak_pred=None,
        ),
        batch, u_groups=3, k_mem=2, bi_weight=1.0, bi_iso_frac=0.60, bi_perm_weight=0.0,
        perm_var_weight=0.0, perm_pair_weight=0.0, perm_cov_weight=0.0, xform_weight=0.0, aux_peak_weight=0.0,
    )
    l_bi.total.backward()
    # Group 0 (SO) candidate mols are [0, 1, 2, 3], where 0 is truth (gets bi_cross grad) and 1,2,3 are SO decoys (MUST be 0!)
    assert zm2.grad is not None
    assert zm2.grad[0].abs().sum().item() > 0.0
    assert zm2.grad[1:4].abs().max().item() == 0.0

    # 3. Un-muted heavy scale invariance down to sd=0.25 (previously broken by clamp(min=0.5)!)
    small_base = 0.25 * torch.tensor([[1.0, -1.0, 1.0, -1.0]], dtype=torch.float32).expand(B_q, C)
    small_p = 0.10 * torch.tensor([[1.0, -1.0, 1.0, -1.0]], dtype=torch.float32).expand(4, C)
    ls1 = compute_treecross_loss(
        TreeCrossOut(score=small_base, score_perm=small_p, **dummy),
        batch, u_groups=3, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    ls2 = compute_treecross_loss(
        TreeCrossOut(score=2.0 * small_base, score_perm=2.0 * small_p, **dummy),
        batch, u_groups=3, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
    )
    assert abs(ls1.perm_var.item() - ls2.perm_var.item()) < 1e-4

    # 4. End-to-end forward + loss + backward with mixed MO/SO batch and YieldHead!
    cfg = _tiny_cfg()
    cfg.use_yield_head = True
    cfg.use_tree_bias = False
    cfg.frag_dropout = 0.08
    model = TreeCrossFormer(cfg).train()
    out = model(batch, compute_aux=True, compute_perm=True, k_mem=2)
    lo = compute_treecross_loss(out, batch, u_groups=3, k_mem=2)
    assert torch.isfinite(lo.total) and torch.isfinite(lo.bi_perm) and torch.isfinite(lo.yield_kl)
    lo.total.backward()
    assert model.score_head.weight.grad is not None and torch.isfinite(model.score_head.weight.grad).all()
    assert model.yield_head[-1].weight.grad is not None and torch.isfinite(model.yield_head[-1].weight.grad).all()


def test_treecross_v6b_library_rag_adapter_zero_init_and_aux_loss():
    """Verify v6b LibraryDonorReadout adapter: step-0 exact zero-init equivalence, sidecar assembly, and aux CE grads."""
    import numpy as np

    from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES
    from casmi.isoformer.library_data import LibrarySidecar
    from casmi.treecross.rag import assemble_sidecar_for_treecross, compute_rag_aux_loss

    torch.manual_seed(29)
    cfg = _tiny_cfg()
    cfg.use_yield_head = True
    cfg.use_tree_bias = False
    cfg.use_library_rag = True
    cfg.rag_dropout = 0.0
    model = TreeCrossFormer(cfg).eval()
    batch = _synthetic_batch(u_groups=2, k_mem=2, cands=4, p_max=12, perm_queries=2)
    B_q, C, P = 4, 4, 12

    # Build a certified synthetic v3 LibrarySidecar (R=6 donors, R_peak=2 peak-aligned donors)
    R, R_peak = 6, 2
    bag_ids = np.array([10, 20, 30, 40], dtype=np.int64)
    cand_rows = np.arange(B_q * C, dtype=np.int64).reshape(B_q, C)
    cand_keys = np.array([(int(bag_ids[b]), int(cand_rows[b, c])) for b in range(B_q) for c in range(C)], dtype=np.int64)
    scan_keys = np.array([(int(bag_ids[b]), int(b * 10 + s)) for b in range(B_q) for s in range(2)], dtype=np.int64)
    peak_keys = np.array(
        [(int(bag_ids[b]), int(b * 10 + (p % 2)), int(p // 2)) for b in range(B_q) for p in range(P - 2)],
        dtype=np.int64,
    )
    peak_keys = peak_keys[np.lexsort((peak_keys[:, 2], peak_keys[:, 1], peak_keys[:, 0]))]
    rng = np.random.default_rng(7)
    same_key = np.zeros((len(cand_keys), R), dtype=bool)
    same_key[0, 0] = True  # exact donor on bag 0 cand 0
    same_mk = same_key.copy()
    sidecar = LibrarySidecar(
        bag_ids=bag_ids,
        donor=rng.uniform(0.1, 0.8, size=(B_q, R, DONOR_FEATURES)).astype(np.float32),
        candidate_keys=cand_keys,
        pair=rng.uniform(0.0, 0.9, size=(len(cand_keys), R, PAIR_FEATURES)).astype(np.float32),
        same_key=same_key,
        scan_keys=scan_keys,
        scan_sizes=np.full(len(scan_keys), P, dtype=np.int32),
        peak_keys=peak_keys,
        peak=rng.uniform(0.1, 0.9, size=(len(peak_keys), R_peak, PEAK_FEATURES)).astype(np.float32),
        peak_valid=np.ones((len(peak_keys), R_peak), dtype=bool),
        direct=np.ones((len(peak_keys), R_peak), dtype=bool),
        donor_present=np.ones((B_q, R), dtype=bool),
        flash_entropy=rng.uniform(0.1, 0.9, size=(B_q, R)).astype(np.float32),
        same_metric_key=same_mk,
    )
    peak_sid = np.array([[b * 10 + (p % 2) for p in range(P)] for b in range(B_q)], dtype=np.int64)
    peak_lpos = np.array([[p // 2 for p in range(P)] for b in range(B_q)], dtype=np.int64)
    ev = assemble_sidecar_for_treecross(sidecar, bag_ids, cand_rows, peak_sid, peak_lpos, batch["peak_valid"].numpy())
    assert ev.donor.shape == (B_q, R, DONOR_FEATURES)
    assert ev.pair.shape == (B_q, C, R, PAIR_FEATURES)
    assert ev.peak.shape == (B_q, P, R_peak, PEAK_FEATURES)

    # 1. Step-0 exact zero-init equivalence: score(library=ev) == score(library=None) to 1e-6!
    with torch.no_grad():
        out_norag = model(batch, library=None)
        out_rag = model(batch, library=ev)
    assert out_norag.lib_out is None and out_rag.lib_out is not None
    assert torch.allclose(out_norag.score, out_rag.score, atol=1e-6)

    # 2. Exact equivalence between `model(batch, library=ev)` and frozen-backbone `return_h=True` + `apply_rag_head(...)`!
    from casmi.treecross.rag import apply_rag_head, multi_truth_list_ce

    with torch.no_grad():
        for p in model.lib_readout.parameters():
            p.add_(0.05)
        out_full = model(batch, library=ev)
        out_h = model(batch, library=None, return_h=True)
        assert out_h.h_base is not None
        sc_cached, lib_cached = apply_rag_head(
            model, out_h.h_base, ev, batch["peak_valid"], batch["cand_valid"], batch["w"]
        )
        assert torch.allclose(out_full.score, sc_cached, atol=1e-5)
        assert torch.allclose(out_full.lib_out.pooled, lib_cached.pooled, atol=1e-5)
        if out_full.lib_out.r_lib is not None:
            assert torch.allclose(out_full.lib_out.r_lib, lib_cached.r_lib, atol=1e-5)

    # 3. `multi_truth_list_ce` matches single-positive F.cross_entropy and handles multi-positive bags cleanly
    logits_mt = torch.tensor([[2.0, 1.0, -1.0, 0.0], [0.5, 1.5, 2.5, -2.0]])
    cv_mt = torch.tensor([[True, True, True, False], [True, True, True, True]])
    it_single = torch.tensor([[True, False, False, False], [False, True, False, False]])
    ce_ref = torch.nn.functional.cross_entropy(logits_mt.masked_fill(~cv_mt, -1e9), torch.tensor([0, 1]))
    assert torch.allclose(multi_truth_list_ce(logits_mt, it_single, cv_mt), ce_ref, atol=1e-6)
    it_multi = torch.tensor([[True, False, False, False], [False, True, True, False]])
    ce_multi = multi_truth_list_ce(logits_mt, it_multi, cv_mt)
    assert torch.isfinite(ce_multi) and ce_multi.item() < ce_ref.item()

    # 4. Training forward + main CE + compute_rag_aux_loss sends finite non-zero grads to lib_readout!
    model.train()
    model.zero_grad(set_to_none=True)
    out_tr = model(batch, library=ev, compute_perm=True)
    lo = compute_treecross_loss(out_tr, batch, u_groups=2, k_mem=2)
    elig = batch["cand_valid"].bool()
    valid_q = torch.ones((B_q,), dtype=torch.bool)
    aux_rag = compute_rag_aux_loss(out_tr.lib_out, model.lib_readout, elig, batch["truth_slot"], valid_q)
    assert torch.isfinite(aux_rag) and aux_rag.item() > 0.0
    (lo.total + 0.5 * aux_rag).backward()
    assert model.lib_readout.direct_gate[-1].weight.grad is not None
    assert model.lib_readout.direct_analog_head[0].weight.grad.abs().sum().item() > 0.0
    assert model.lib_readout.analog_out.weight.grad.abs().sum().item() > 0.0


def test_treecross_v7_ssmax_p2a_hit_bias_perm_scale_norm_and_ce_nan():
    """Verify v7 SSMax small-N positivity, L1/L2 p2a_hit_bias grad flow, scale-normalized perm_pair, and ce=NaN parity."""
    from casmi.treecross.model import _qk_ssmax_scale

    # 1. Small-N SSMax positivity: strictly >= 0.25 even for N=1,2 and extreme alpha!
    log_s = torch.zeros(4)
    alpha_extreme = torch.full((4,), 10.0)
    kv_small = torch.tensor([[True, False, False, False], [True, True, False, False], [True, True, True, True]])
    sc_small = _qk_ssmax_scale(log_s, alpha_extreme, kv_small, torch.float32)
    assert torch.isfinite(sc_small).all() and (sc_small >= 0.25).all()
    kv_large = torch.ones((1, 64), dtype=torch.bool)
    sc_large = _qk_ssmax_scale(log_s, torch.zeros(4), kv_large, torch.float32)
    sc_tiny = _qk_ssmax_scale(log_s, torch.zeros(4), torch.tensor([[True, True] + [False] * 62]), torch.float32)
    assert (sc_large > sc_tiny).all()

    # 2. L0/L1/L2 p2a_hit_bias + SSMax forward/backward & finite grads + ce=NaN parity!
    torch.manual_seed(31)
    cfg = _tiny_cfg()
    cfg.cross_layers = 3
    cfg.use_yield_head = True
    cfg.use_tree_bias = False
    cfg.use_ssmax = True
    cfg.use_p2a_hit_bias = True
    model = TreeCrossFormer(cfg).train()
    batch = _synthetic_batch(u_groups=2, k_mem=2, cands=4, p_max=12, perm_queries=4)
    batch["frag_atoms"][:, :, :6, :4] = True
    out = model(batch, compute_aux=True, compute_perm=True, k_mem=2)
    lo = compute_treecross_loss(out, batch, u_groups=2, k_mem=2, perm_scale_norm=True)
    assert torch.isfinite(lo.total)
    lo.total.backward()
    for li, layer in enumerate(model.layers):
        assert layer.p2a_hit_bias is not None and layer.p2a_hit_bias.grad is not None
        assert layer.p2a_hit_bias.grad.abs().sum().item() > 0.0, f"L{li}.p2a_hit_bias got zero grad"
        assert layer.p2a.log_scale is not None and layer.p2a.log_scale.grad is not None
        assert layer.p2a.log_scale.grad.abs().sum().item() > 0.0, f"L{li}.p2a.log_scale got zero grad"

    # ce=NaN parity: masking all CE to NaN produces strictly finite scores (no NaN leak!)
    model.eval()
    batch_noce = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    batch_noce["ce"].fill_(float("nan"))
    batch_noce["s_ce"].fill_(float("nan"))
    with torch.no_grad():
        out_noce = model(batch_noce)
    assert torch.isfinite(out_noce.score).all()

    # 3. Scale-normalized `perm_scale_norm=True` catches tiny 0.01-scale prior inside flat sd_p=0.011!
    B_q, C = 4, 4
    base = torch.randn((B_q, C), dtype=torch.float32) * 1.0
    tiny_prior = torch.tensor([[0.015, -0.010, 0.005, -0.010]], dtype=torch.float32).expand(4, C)
    dummy = dict(
        poe_bias=torch.zeros((B_q, C)),
        z_spec=torch.nn.functional.normalize(torch.randn(B_q, 8), dim=-1),
        z_mol=torch.nn.functional.normalize(torch.randn(8, 8), dim=-1),
        log_tau_bi=torch.tensor(2.0),
        aux_peak_pred=None,
    )
    l_old = compute_treecross_loss(
        TreeCrossOut(score=base, score_perm=tiny_prior, **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0, perm_scale_norm=False,
    )
    l_new = compute_treecross_loss(
        TreeCrossOut(score=base, score_perm=tiny_prior, **dummy),
        batch, u_groups=2, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0, perm_scale_norm=True,
    )
    assert l_new.perm_pair.item() > 20.0 * l_old.perm_pair.item() and l_new.perm_pair.item() > 0.25


@pytest.mark.slow(reason="Muon inductor compile on CPU")
def test_treecross_optimizer_and_ema_step():
    from casmi.training import EMA, set_lr_scale
    from casmi.treecross.train import TreeCrossTrainConfig, _build_optimizers

    torch.manual_seed(3)
    model = TreeCrossFormer(_tiny_cfg())
    cfg = TreeCrossTrainConfig()
    opts = _build_optimizers(model, cfg)
    ema = EMA(list(model.parameters()), decay=0.99)
    batch = _synthetic_batch()
    for step in range(2):
        set_lr_scale(opts, 0.5 * (step + 1))
        for o in opts:
            o.zero_grad(set_to_none=True)
        out = model(batch, compute_aux=True, compute_perm=True)
        lo = compute_treecross_loss(out, batch, u_groups=2, k_mem=2)
        lo.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        ema.update()
    with ema.applied():
        s = model(batch).score
    assert torch.isfinite(s).all()


def test_dualpol_bridge_view_split_f_invariance_and_grad_flow():
    """Verify _split_disjoint_views, DualPol-Bridge forward/backward, and exact f(c) invariance of cv_ce & cv_kl."""
    import numpy as np

    from casmi.treecross.data import _split_disjoint_views

    rng = np.random.default_rng(42)
    sp_dom = np.array([0, 0, 1, 1, 2, 2], dtype=np.int16)
    sp_pol = np.array([1, 0, 1, 0, 1, 1], dtype=np.int8)

    # 1. Cross-domain split takes priority in mode="auto" and mode="dom"
    pa, pb, disj, kind = _split_disjoint_views(np.array([0, 1, 2, 3]), sp_dom, sp_pol, rng, mode="auto")
    assert disj and kind == 1
    assert set(sp_dom[pa]).isdisjoint(set(sp_dom[pb]))
    assert set(pa).isdisjoint(set(pb))

    # 2. Cross-polarity split when single domain has both pos & neg
    pa2, pb2, disj2, kind2 = _split_disjoint_views(np.array([0, 1]), sp_dom, sp_pol, rng, mode="auto")
    assert disj2 and kind2 == 2
    assert set(sp_pol[pa2]) != set(sp_pol[pb2])
    assert set(pa2).isdisjoint(set(pb2))

    # 3. Random disjoint split when single domain & single polarity with >=2 scans
    pa3, pb3, disj3, kind3 = _split_disjoint_views(np.array([4, 5]), sp_dom, sp_pol, rng, mode="auto")
    assert disj3 and kind3 == 3
    assert set(pa3).isdisjoint(set(pb3))

    # 4. Single scan -> not disjoint
    pa4, pb4, disj4, kind4 = _split_disjoint_views(np.array([4]), sp_dom, sp_pol, rng, mode="auto")
    assert (not disj4) and kind4 == 0

    # 5. Exact algebraic f(c) prior invariance of `cv_ce` and `cv_kl` (both MO donor-centered & SO perm-centered!)
    torch.manual_seed(11)
    batch = _synthetic_batch(u_groups=3, k_mem=2, cands=4, perm_queries=4, seed=11)
    batch["group_is_mo"] = torch.tensor([False, True, True], dtype=torch.bool)
    batch["so_view_disjoint"] = torch.tensor([True], dtype=torch.bool)
    batch["truth_slot"][1] = 0
    batch["truth_hash"][1] = batch["truth_hash"][0]
    batch["cv_q_idx"] = torch.tensor([2, 3], dtype=torch.int64)
    batch["cv_valid"] = torch.tensor([True, True], dtype=torch.bool)
    batch["br_hash"] = torch.tensor([9001, 9002, 9003, 9004], dtype=torch.int64)
    batch["br_is_dom"] = torch.tensor([True, True, False, False], dtype=torch.bool)

    B_q, C = 6, 4
    base = torch.randn((B_q, C), dtype=torch.float32)
    p_base = torch.randn((4, C), dtype=torch.float32) * 0.2
    cv_base = torch.randn((2, C), dtype=torch.float32)
    bias = torch.tensor([[3.5, -2.0, 1.0, -2.5]], dtype=torch.float32)
    za = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1)
    zb = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1)
    zcv = torch.nn.functional.normalize(torch.randn(2, 32), dim=-1)
    dummy = dict(
        poe_bias=torch.zeros((B_q, C)),
        z_spec=torch.nn.functional.normalize(torch.randn(B_q, 32), dim=-1),
        z_mol=torch.nn.functional.normalize(torch.randn(12, 32), dim=-1),
        log_tau_bi=torch.tensor(2.0),
        z_bridge_a=za,
        z_bridge_b=zb,
        z_spec_cv=zcv,
        log_tau_view=torch.tensor(2.2),
    )
    l0 = compute_treecross_loss(
        TreeCrossOut(score=base, score_perm=p_base, score_cv=cv_base, **dummy),
        batch, u_groups=3, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
        view_bridge_weight=0.40, cv_ce_weight=0.25, cv_kl_weight=0.25,
    )
    l1 = compute_treecross_loss(
        TreeCrossOut(score=base + bias, score_perm=p_base + bias, score_cv=cv_base + bias, **dummy),
        batch, u_groups=3, k_mem=2, bi_weight=0.0, aux_peak_weight=0.0,
        view_bridge_weight=0.40, cv_ce_weight=0.25, cv_kl_weight=0.25,
    )
    assert abs(l0.cv_ce.item() - l1.cv_ce.item()) < 1e-5
    assert abs(l0.cv_kl.item() - l1.cv_kl.item()) < 1e-5
    assert l0.view_bridge.item() > 0.0 and l0.cv_kl.item() >= 0.0

    # Verify SO centering detaches `score_perm` so CE/KL NEVER push `score_perm(truth)` negative!
    p_req = p_base.clone().requires_grad_(True)
    l_det = compute_treecross_loss(
        TreeCrossOut(score=base, score_perm=p_req, score_cv=cv_base, **dummy),
        batch, u_groups=3, k_mem=2, ce_cent_frac=1.0,
        perm_var_weight=0.0, perm_pair_weight=0.0, perm_cov_weight=0.0,
        xform_weight=0.0, bi_weight=0.0, aux_peak_weight=0.0,
        view_bridge_weight=0.0, cv_ce_weight=0.0, cv_kl_weight=0.25,
    )
    l_det.total.backward()
    assert p_req.grad is None or p_req.grad.abs().max().item() < 1e-7

    # 6. End-to-end DualPol-Bridge forward + backward (gradients reach spec encoder, log_tau_view, CrossHead!)
    cfg = _tiny_cfg()
    cfg.use_yield_head = True
    cfg.use_view_bridge = True
    cfg.use_tree_bias = False
    cfg.frag_dropout = 0.08
    model = TreeCrossFormer(cfg).train()

    # Attach synthetic br_* (4 pairs = 8 bags, S_br=2) and cv_* (2 bags, S=2) tensors
    batch["br_mz"] = batch["mz"][:4].repeat(2, 1)
    batch["br_pmz"] = batch["pmz"][:4].repeat(2, 1)
    batch["br_w"] = batch["w"][:4].repeat(2, 1)
    batch["br_peak_valid"] = batch["peak_valid"][:4].repeat(2, 1)
    batch["br_scan_idx"] = batch["scan_idx"][:4].repeat(2, 1)
    batch["br_adduct"] = batch["adduct"][:4].repeat(2, 1)
    batch["br_polarity"] = torch.cat([torch.ones_like(batch["polarity"][:4]), torch.zeros_like(batch["polarity"][:4])], dim=0)
    batch["br_ce"] = batch["ce"][:4].repeat(2, 1, 1)
    batch["br_s_valid"] = batch["s_valid"][:4].repeat(2, 1)
    batch["br_s_add"] = batch["s_add"][:4].repeat(2, 1)
    batch["br_s_pol"] = torch.cat([torch.ones_like(batch["s_pol"][:4]), torch.zeros_like(batch["s_pol"][:4])], dim=0)
    batch["br_s_ce"] = batch["s_ce"][:4].repeat(2, 1, 1)
    batch["br_s_energy"] = batch["s_energy"][:4].repeat(2, 1, 1)

    for k in ("mz", "pmz", "w", "peak_valid", "scan_idx", "adduct", "polarity", "ce",
              "s_valid", "s_add", "s_pol", "s_ce", "s_energy", "ann",
              "frag_code", "frag_stat", "frag_atoms"):
        batch[f"cv_{k}"] = batch[k][2:4].clone()

    out = model(batch, compute_aux=True, compute_perm=True, k_mem=2)
    assert out.z_bridge_a is not None and out.z_bridge_a.shape == (4, 32)
    assert out.z_bridge_b is not None and out.z_bridge_b.shape == (4, 32)
    assert out.z_spec_cv is not None and out.z_spec_cv.shape == (2, 32)
    assert out.score_cv is not None and out.score_cv.shape == (2, 4)

    lo = compute_treecross_loss(
        out, batch, u_groups=3, k_mem=2,
        view_bridge_weight=0.40, cv_ce_weight=0.25, cv_kl_weight=0.25,
    )
    assert torch.isfinite(lo.total) and torch.isfinite(lo.view_bridge) and torch.isfinite(lo.cv_ce) and torch.isfinite(lo.cv_kl)
    lo.total.backward()
    assert model.log_tau_view is not None and model.log_tau_view.grad is not None and torch.isfinite(model.log_tau_view.grad)
    assert model.spec.embed_out.weight.grad is not None and model.spec.embed_out.weight.grad.abs().sum() > 0
    assert model.score_head.weight.grad is not None and torch.isfinite(model.score_head.weight.grad).all()
