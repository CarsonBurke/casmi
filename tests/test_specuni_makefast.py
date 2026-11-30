"""Strict numerical parity tests for SpecUni make-fast optimizations (forward + backward)."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from casmi.specduel.model import CandidateAxisBlock, _masked_mean_k
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import build_gpu_mol_graph_aux
from casmi.specuni.ionize_head import IonizeSubHead
from casmi.specuni.losses import (
    absent_bce_loss,
    build_l2sp_anchors,
    compute_l2sp,
    r_cross_swapguard_loss,
)
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _ema_update
from casmi.treecross.model import CrossAttn, _neg_mask


def test_ionize_forward_dense_parity_and_empty_mol() -> None:
    torch.manual_seed(0)
    head = IonizeSubHead(d_mol=32, n_physchem=54, d_phys=32, d_trunk=32, n_attn_heads=4, dropout=0.0)
    head.eval()
    N, A, d = 5, 12, 32
    atom_states = torch.randn(N, A, d)
    atom_valid = torch.zeros(N, A, dtype=torch.bool)
    atom_valid[0, :7] = True
    atom_valid[1, :3] = True
    atom_valid[2, :] = True
    # Mol 3 intentionally has 0 valid atoms to test empty-molecule parity
    atom_valid[4, :1] = True
    physchem = torch.randn(N, 54)

    # Reference ragged path
    a_ref = atom_states.clone().requires_grad_(True)
    flat_a = a_ref[atom_valid]
    flat_m = torch.arange(N)[:, None].expand(N, A)[atom_valid]
    head_ref = copy.deepcopy(head)
    th_ref = head_ref(flat_a, flat_m, physchem)
    th_ref.sum().backward()

    # Fast dense path
    a_fast = atom_states.clone().requires_grad_(True)
    th_fast = head.forward_dense(a_fast, atom_valid, physchem)
    th_fast.sum().backward()

    assert torch.allclose(th_fast, th_ref, atol=1e-5, rtol=1e-5), (th_fast - th_ref).abs().max()
    assert torch.allclose(a_fast.grad, a_ref.grad, atol=1e-5, rtol=1e-5), (a_fast.grad - a_ref.grad).abs().max()
    for (n1, p1), (_, p2) in zip(head.named_parameters(), head_ref.named_parameters(), strict=True):
        if p2.grad is not None:
            assert p1.grad is not None, f"missing grad for {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"grad mismatch on {n1}"


def test_l2sp_fast_parity_and_zero_grad_at_init() -> None:
    torch.manual_seed(1)
    cfg = SpecUniConfig(
        d_mol=32, mol_layers=2, mol_heads=4, mol_ffn_mult=2, d_pair=32, frag_layers=1, frag_heads=4,
        n_adducts=8, noise_dim=32, noise_layers=1, noise_ffn=2, d_ion_phys=32, d_ion_trunk=32,
        ion_attn_heads=2, d_spec=32, spec_layers=1, spec_heads=4, spec_ffn_mult=2, n_fourier=8,
        s_max=2, p_max=8, a_max=8, d_cross=32, cross_layers=1, cross_heads=4, cross_ffn_mult=2,
        d_duel=16, d_frag_emb=8, d_h_proj=8, duel_axial_layers=1, duel_heads=2, top_ions=4,
        max_absent_channels=4, grad_checkpoint_layers=False,
    )
    model = SpecUni(cfg)
    anchors = build_l2sp_anchors(model)

    # At exact init (p == ref): loss == 0 and all grads == 0 (no NaN!)
    loss0 = compute_l2sp(anchors)
    assert float(loss0.item()) == 0.0
    loss0.backward()
    for p, _ in anchors:
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) == 0.0

    # After perturbation: exact parity with scalar loop
    with torch.no_grad():
        for p, _ in anchors:
            p.grad = None
            p.add_(torch.randn_like(p) * 0.05)

    loss_fast = compute_l2sp(anchors)
    loss_fast.backward()
    grads_fast = [p.grad.clone() for p, _ in anchors]

    for p, _ in anchors:
        p.grad = None
    acc = anchors[0][0].new_zeros((), dtype=torch.float32)
    n_el = 0
    for p, ref in anchors:
        diff = p.float() - ref.float()
        acc = acc + diff.square().sum()
        n_el += diff.numel()
    loss_ref = acc / max(1, n_el)
    loss_ref.backward()

    assert torch.allclose(loss_fast, loss_ref, atol=1e-6, rtol=1e-5)
    for gf, (p, _) in zip(grads_fast, anchors, strict=True):
        assert torch.allclose(gf, p.grad, atol=1e-6, rtol=1e-5)


def test_sync_free_losses_all_inactive_no_nan() -> None:
    B, C = 3, 5
    score = torch.randn(B, C, requires_grad=True)
    z_absent = torch.randn(B, requires_grad=True)
    cand_valid = torch.zeros(B, C, dtype=torch.bool)
    bag_has_truth = torch.zeros(B, dtype=torch.bool)
    active = torch.zeros(B, dtype=torch.bool)
    truth_idx = torch.full((B,), -1, dtype=torch.long)

    l_abs = absent_bce_loss(score, z_absent, cand_valid, bag_has_truth, active)
    assert float(l_abs.item()) == 0.0
    l_abs.backward()
    assert torch.isfinite(z_absent.grad).all() and float(z_absent.grad.abs().max().item()) == 0.0

    r_right = torch.randn(B, C)
    r_perm = torch.randn(B, C, requires_grad=True)
    l_perm = r_cross_swapguard_loss(r_right, r_perm, cand_valid, truth_idx, bag_has_truth, active)
    assert float(l_perm.item()) == 0.0
    l_perm.backward()
    assert torch.isfinite(r_perm.grad).all() and float(r_perm.grad.abs().max().item()) == 0.0


def test_candidate_axis_block_sdpa_parity_and_fp16_safe() -> None:
    torch.manual_seed(2)
    N, K, d, H = 8, 12, 32, 4
    blk = CandidateAxisBlock(d, H)
    # Non-zero init on output projections so we test full attention path
    with torch.no_grad():
        blk.out.weight.normal_(std=0.05)
        blk.ffn[-1].weight.normal_(std=0.05)

    x = torch.randn(N, K, d)
    valid = torch.ones(N, K, dtype=torch.bool)
    valid[0, 5:] = False
    valid[1, :] = False  # all-invalid row edge case!

    # Reference manual matmul attention
    def _ref_forward(mod: CandidateAxisBlock, x2: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        h = mod.norm1(x2)
        q, k, v = mod.qkv(h).chunk(3, dim=-1)
        q = q.view(N, K, H, mod.hd).transpose(1, 2)
        k = k.view(N, K, H, mod.hd).transpose(1, 2)
        v = v.view(N, K, H, mod.hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(mod.hd)
        any_v = v2.any(dim=-1, keepdim=True)
        key_ok = v2[:, None, None, :] | ~any_v[:, None, None, :]
        att = att.masked_fill(~key_ok, -1e9)
        w = torch.softmax(att.float(), dim=-1).to(v.dtype)
        y = torch.matmul(w, v).transpose(1, 2).reshape(N, K, d)
        x2 = x2 + mod.out(y)
        x2 = (x2 - _masked_mean_k(x2, v2, dim=1)) * v2[:, :, None].to(x2.dtype)
        x2 = x2 + mod.ffn(mod.norm2(x2))
        x2 = (x2 - _masked_mean_k(x2, v2, dim=1)) * v2[:, :, None].to(x2.dtype)
        return x2

    x_ref = x.clone().requires_grad_(True)
    y_ref = _ref_forward(blk, x_ref, valid)
    y_ref.sum().backward()

    x_sdpa = x.clone().requires_grad_(True)
    y_sdpa = blk(x_sdpa, valid)
    y_sdpa.sum().backward()

    assert torch.allclose(y_sdpa, y_ref, atol=1e-5, rtol=1e-5), (y_sdpa - y_ref).abs().max()
    assert torch.allclose(x_sdpa.grad, x_ref.grad, atol=1e-5, rtol=1e-5), (x_sdpa.grad - x_ref.grad).abs().max()

    # FP16 safety check (no overflow!)
    blk_fp16 = copy.deepcopy(blk).half()
    y_fp16 = blk_fp16(x.half(), valid)
    assert torch.isfinite(y_fp16).all()


def test_cross_attn_bias_sdpa_parity() -> None:
    torch.manual_seed(3)
    N, Lq, Lkv, d, H = 4, 16, 10, 32, 4
    mod = CrossAttn(d, H, dropout=0.0, use_ssmax=True)
    x = torch.randn(N, Lq, d)
    kv = torch.randn(N, Lkv, d)
    kv_valid = torch.ones(N, Lkv, dtype=torch.bool)
    kv_valid[0, 6:] = False
    kv_valid[1, :] = False  # all-invalid kv edge case!
    attn_bias = torch.randn(N, H, Lq, Lkv)

    # Reference manual matmul
    x_ref = x.clone().requires_grad_(True)
    kv_ref = kv.clone().requires_grad_(True)
    q = mod.q(mod.ln_q(x_ref)).view(N, Lq, H, mod.hd).transpose(1, 2)
    k, v = mod.kv(mod.ln_kv(kv_ref)).view(N, -1, 2, H, mod.hd).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = F.rms_norm(q, (mod.hd,)).to(v.dtype), F.rms_norm(k, (mod.hd,)).to(v.dtype)
    from casmi.treecross.model import _qk_ssmax_scale

    q = q * _qk_ssmax_scale(mod.log_scale, mod.ssmax_alpha, kv_valid, q.dtype)
    any_kv = kv_valid.any(dim=-1, keepdim=True)
    safe_kv = kv_valid | (~any_kv & (torch.arange(Lkv)[None, :] == 0))
    neg = _neg_mask(q.dtype)
    bias = torch.where(safe_kv[:, None, None, :], attn_bias.to(q.dtype).clamp(min=neg), neg)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (mod.hd**-0.5) + bias
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
    a = torch.matmul(probs, v)
    y_ref = mod.out(a.transpose(1, 2).reshape(N, Lq, d)) * any_kv[:, None, :].to(q.dtype)
    y_ref.sum().backward()

    # SDPA path
    x_fast = x.clone().requires_grad_(True)
    kv_fast = kv.clone().requires_grad_(True)
    y_fast = mod(x_fast, kv_fast, kv_valid, attn_bias=attn_bias)
    y_fast.sum().backward()

    assert torch.allclose(y_fast, y_ref, atol=1e-5, rtol=1e-5), (y_fast - y_ref).abs().max()
    assert torch.allclose(x_fast.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kv_fast.grad, kv_ref.grad, atol=1e-5, rtol=1e-5)


def test_foreach_ema_parity() -> None:
    torch.manual_seed(4)
    cfg = SpecUniConfig(
        d_mol=16, mol_layers=1, mol_heads=2, mol_ffn_mult=2, d_pair=16, frag_layers=1, frag_heads=2,
        n_adducts=4, noise_dim=16, noise_layers=1, noise_ffn=2, d_ion_phys=16, d_ion_trunk=16,
        ion_attn_heads=2, d_spec=16, spec_layers=1, spec_heads=2, spec_ffn_mult=2, n_fourier=4,
        s_max=2, p_max=8, a_max=8, d_cross=16, cross_layers=1, cross_heads=2, cross_ffn_mult=2,
        d_duel=16, d_frag_emb=8, d_h_proj=8, duel_axial_layers=1, duel_heads=2, top_ions=4,
        max_absent_channels=4, grad_checkpoint_layers=False,
    )
    m = SpecUni(cfg)
    ema_fast = copy.deepcopy(m)
    ema_ref = copy.deepcopy(m)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.1)

    decay = 0.997
    _ema_update(ema_fast, m, decay=decay)
    with torch.no_grad():
        for pe, pm in zip(ema_ref.parameters(), m.parameters(), strict=True):
            pe.data.mul_(decay).add_(pm.data, alpha=1.0 - decay)

    for (n, p1), (_, p2) in zip(ema_fast.named_parameters(), ema_ref.named_parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6), f"EMA mismatch on {n}"


def test_build_gpu_mol_graph_aux_zero_sync_parity() -> None:
    shape = SimpleNamespace(mols=3, atoms=10, bonds=6)
    raw = {
        "n": torch.tensor([3]),
        "m_atoms": torch.tensor([3, 2, 0], dtype=torch.int32),
        "m_bonds": torch.tensor([2, 1, 0], dtype=torch.int32),
        "m_frags": torch.tensor([5, 3, 0], dtype=torch.int32),
        "atom_feat": torch.tensor([[0], [1], [2], [0], [3], [0], [0], [0], [0], [0]], dtype=torch.int32),
        "bonds": torch.tensor([[0, 1], [1, 2], [0, 1], [0, 0], [0, 0], [0, 0]], dtype=torch.int32),
        "bond_feat": torch.tensor([[1], [4], [2], [0], [0], [0]], dtype=torch.int32),
    }
    adj, het, nf = build_gpu_mol_graph_aux(raw, shape, a_max=6)
    assert adj.shape == (3, 6, 6)
    assert het.shape == (3, 6)
    assert adj[0, 0, 1] == 1 and adj[0, 1, 0] == 1
    assert adj[0, 1, 2] == 4 and adj[0, 2, 1] == 4
    assert adj[0, 0, 0] == 5 and adj[0, 3, 3] == 0
    assert adj[1, 0, 1] == 2 and adj[1, 1, 0] == 2
    assert adj[2].sum() == 0
    assert het[0].tolist() == [False, True, True, False, False, False]
    assert het[1].tolist() == [False, True, False, False, False, False]
    assert het[2].sum() == 0
    assert nf.tolist() == [5.0, 3.0, 0.0]
