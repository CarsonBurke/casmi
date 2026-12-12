"""Unit tests for SpecUni v27 Stage-2b centering, leak-free cross-bag SwapGuard, and v27 config transfer."""

from __future__ import annotations

import torch

from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES, LibraryEvidence
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.losses import r_cross_swapguard_loss
from casmi.specuni.model import SpecUni


def _tiny_v27_cfg() -> SpecUniConfig:
    return SpecUniConfig(
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=16,
        frag_layers=1,
        frag_heads=2,
        n_adducts=4,
        n_energies=3,
        noise_dim=16,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=16,
        d_ion_trunk=32,
        ion_attn_heads=2,
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=4,
        s_max=2,
        p_max=8,
        a_max=8,
        d_cross=32,
        cross_layers=1,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=16,
        d_frag_emb=8,
        d_h_proj=16,
        duel_axial_layers=1,
        duel_heads=2,
        dropout=0.0,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_attn_pooling=True,
        layerscale_init=0.28,
        use_atom_peak=True,
        atom_peak_gate_init=0.05,
        use_latent_ce=True,
        ce_drop_prob=0.45,
        ce_aux_weight=0.10,
        use_mass_self_cal=True,
        use_bilat_unmatched=True,
        use_zeroce_multice_head1=False,
        use_frag_tree_pair_bias=True,
        use_peak_residual_duel=True,
        denoise_mode="ABC",
        rag_dropout=0.0,
        use_exact_flash_feat=True,
        use_c1_readout=True,
        c1_dropout=0.0,
        c1_gate_scale=8.0,
    )


def test_analog_mean_penalty_and_leakfree_sg_perm_grads() -> None:
    torch.manual_seed(0)
    cfg = _tiny_v27_cfg()
    model = SpecUni(cfg)
    model.enable_library_rag()
    assert model.lib_readout is not None
    # Open direct_gate slightly so r_lib_analog is non-zero at step 0
    with torch.no_grad():
        for p in model.lib_readout.direct_gate.parameters():
            p.fill_(0.25)

    B, K, P, R_p, R_d = 4, 6, 8, 2, 4
    h_base = torch.randn(B, K, cfg.d_cross)
    qp = torch.randn(B, P, cfg.d_spec)
    w = torch.rand(B, P)
    pv = torch.ones(B, P, dtype=torch.bool)
    cv = torch.tensor(
        [
            [True, True, True, True, True, True],
            [True, True, True, False, False, False],
            [True, True, True, True, False, False],
            [True, True, True, True, True, False],
        ]
    )
    cfid = torch.zeros(B, K, dtype=torch.long)
    ll_fwd = torch.randn(B, K)
    ll_ion = torch.randn(B, K)
    s_duel = torch.randn(B, K)
    s_bilat = torch.randn(B, K)
    expl = torch.rand(B, K)
    unm = torch.rand(B, K)
    gate = torch.rand(B)
    truth = torch.tensor([0, 1, 2, 0])
    has_t = torch.ones(B, dtype=torch.bool)

    lib_ev = LibraryEvidence(
        peak=torch.rand(B, P, R_p, PEAK_FEATURES),
        peak_valid=torch.ones(B, P, R_p, dtype=torch.bool),
        direct=torch.ones(B, P, R_p, dtype=torch.bool),
        donor=torch.rand(B, R_d, DONOR_FEATURES),
        pair=torch.rand(B, K, R_d, PAIR_FEATURES),
        same_key=torch.zeros(B, K, R_d, dtype=torch.bool),
        donor_valid=torch.ones(B, R_d, dtype=torch.bool),
        flash_entropy=torch.rand(B, R_d).clamp(min=0.1),
        same_metric_key=torch.zeros(B, K, R_d, dtype=torch.bool),
        c1_feat=torch.zeros(B, K, 5),
    )

    out = model.forward_rag_from_base(
        h_base=h_base,
        qp=qp,
        w=w,
        peak_valid=pv,
        cand_valid=cv,
        cand_formula_id=cfid,
        ll_fwd=ll_fwd,
        ll_ion=ll_ion,
        s_duel=s_duel,
        explained_bag=expl,
        unmatched_bag=unm,
        bag_spec_gate=gate,
        library=lib_ev,
        s_bilat=s_bilat,
    )
    assert out.lib_out is not None and out.lib_out.r_lib_analog is not None

    # 1. Zero-mean L2 penalty on r_lib_analog
    a_mask = cv & out.lib_out.has_analog[:, None]
    cnt_a = a_mask.float().sum(dim=-1)
    r_la = out.lib_out.r_lib_analog.float()
    mean_a = torch.where(a_mask, r_la, torch.zeros_like(r_la)).sum(dim=-1) / cnt_a.clamp(min=1.0)
    l_analog_mean = (mean_a.square() * (cnt_a > 0.5).float()).sum() / (cnt_a > 0.5).float().sum().clamp(min=1.0)
    assert torch.isfinite(l_analog_mean) and l_analog_mean.item() > 0.0

    # 2. Leak-free cross-bag pair construction (handles heterogeneous valid counts cleanly!)
    pb = 3
    sh = (torch.arange(pb) + 1) % B
    pair_sh = lib_ev.pair[sh]
    cv_sh = cv[sh]
    rand_key = torch.rand((pb, K)) + (~cv_sh).float() * 2.0
    valid_order = rand_key.argsort(dim=-1)
    m_sh = cv_sh.sum(dim=-1, keepdim=True).clamp(min=1)
    slot_idx = torch.arange(K)[None, :] % m_sh
    k_src = valid_order.gather(1, slot_idx)
    pair_perm = pair_sh.gather(1, k_src[:, :, None, None].expand(-1, -1, R_d, PAIR_FEATURES)).masked_fill(
        ~cv[:pb, :, None, None], 0.0
    )
    # Invalid slots in bag i must be zeroed; valid slots must come strictly from valid slots of sh
    assert (pair_perm[~cv[:pb]] == 0.0).all()
    for i in range(pb):
        valid_src = cv_sh[i, k_src[i, cv[i]]]
        assert bool(valid_src.all())

    lib_perm = LibraryEvidence(
        peak=lib_ev.peak[sh],
        peak_valid=lib_ev.peak_valid[sh],
        direct=lib_ev.direct[sh],
        donor=lib_ev.donor[sh],
        pair=pair_perm,
        same_key=torch.zeros_like(lib_ev.same_key[:pb]),
        donor_valid=lib_ev.donor_valid[sh],
        flash_entropy=lib_ev.flash_entropy[sh],
        same_metric_key=torch.zeros_like(lib_ev.same_metric_key[:pb]),
        c1_feat=torch.zeros_like(lib_ev.c1_feat[:pb]),
    )
    out_perm = model.forward_rag_from_base(
        h_base=h_base[:pb],
        qp=qp[sh],
        w=w[sh],
        peak_valid=pv[sh],
        cand_valid=cv[:pb],
        cand_formula_id=cfid[:pb],
        ll_fwd=ll_fwd[:pb],
        ll_ion=ll_ion[:pb],
        s_duel=s_duel[:pb],
        explained_bag=expl[:pb],
        unmatched_bag=unm[:pb],
        bag_spec_gate=gate[sh],
        library=lib_perm,
        s_bilat=s_bilat[:pb],
    )
    rc0 = torch.zeros(B, K)
    l_sg = r_cross_swapguard_loss(
        out.r_cross[:pb] - rc0[:pb],
        out_perm.r_cross - rc0[:pb],
        cv[:pb],
        truth[:pb],
        has_t[:pb],
        torch.ones(pb, dtype=torch.bool),
        var_weight=0.0,
    )
    assert torch.isfinite(l_sg)
    loss = 0.02 * l_analog_mean + 0.10 * l_sg
    loss.backward()
    has_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.lib_readout.parameters()
    )
    assert has_grad


def test_v27_config_disables_multice_head1() -> None:
    cfg = _tiny_v27_cfg()
    assert cfg.use_bilat_unmatched is True
    assert cfg.use_frag_tree_pair_bias is True
    assert cfg.use_peak_residual_duel is True
    assert cfg.use_zeroce_multice_head1 is False
