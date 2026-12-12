"""Unit tests for SpecUni v8-recycle (1-Step Analysis-by-Synthesis Recycling stacked on v7-arch)."""

from __future__ import annotations

import torch

from casmi.forward.data import N_PEAK_FEATURES
from casmi.inverse.annotate import A_MATCHED, N_ANN
from casmi.specduel.wl import N_WL_FEATURES
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni import SpecUni, SpecUniConfig
from casmi.specuni.losses import compute_specuni_loss
from casmi.specuni.model import MolTrunkOut


def _tiny_cfg(**overrides) -> SpecUniConfig:
    kw = dict(
        d_mol=32,
        mol_layers=2,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=32,
        frag_layers=1,
        frag_heads=4,
        n_adducts=8,
        n_energies=3,
        noise_dim=32,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=32,
        d_ion_trunk=32,
        ion_attn_heads=2,
        d_spec=32,
        spec_layers=2,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        s_max=4,
        p_max=16,
        a_max=12,
        d_cross=32,
        cross_layers=2,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=32,
        d_frag_emb=16,
        d_h_proj=16,
        duel_axial_layers=1,
        duel_heads=4,
        top_ions=6,
        absent_per_cand=2,
        max_absent_channels=8,
        grad_checkpoint_layers=False,
        dropout=0.0,
        ion_dropout=0.0,
        layerscale_init=0.28,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
    )
    kw.update(overrides)
    return SpecUniConfig(**kw)


def _make_synthetic_batch(
    cfg: SpecUniConfig,
    B_q: int = 2,
    C: int = 6,
    P: int = 12,
    S_scans: int = 3,
    seed: int = 17,
):
    g = torch.Generator().manual_seed(seed)
    N_mol = B_q * C
    A = cfg.a_max

    atom_states = torch.randn((N_mol, A, cfg.d_mol), generator=g)
    atom_valid = torch.zeros((N_mol, A), dtype=torch.bool)
    atom_valid[:, :8] = True
    glob = torch.randn((N_mol, cfg.d_mol), generator=g)
    projected = torch.randn((N_mol * 4, cfg.d_pair), generator=g)
    theta_ion = torch.randn((N_mol, 33), generator=g) * 0.2
    mol_out = MolTrunkOut(
        atom_states=atom_states,
        atom_valid=atom_valid,
        glob=glob,
        projected=projected,
        theta_ion=theta_ion,
    )

    base_mz = torch.tensor(
        [
            100.0500, 118.0606, 145.0290, 163.0396, 180.0650, 210.0800,
            262.1028, 280.1134, 300.1200, 318.1306, 332.1400, 350.1506,
        ],
        dtype=torch.float64,
    )[:P]
    mz = base_mz[None, :].expand(B_q, P).clone()
    pmz = torch.full((B_q, P), 350.1506, dtype=torch.float32)
    w = torch.rand((B_q, P), generator=g) + 0.05
    w = w / w.sum(dim=-1, keepdim=True)
    peak_valid = torch.ones((B_q, P), dtype=torch.bool)
    scan_idx = (torch.arange(P) * S_scans // P)[None, :].expand(B_q, P).long().clone()
    adduct = torch.ones((B_q, P), dtype=torch.long)
    polarity = torch.ones((B_q, P), dtype=torch.long)
    ce = torch.full((B_q, P, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    ce[:, :, 0] = 10.0 + 15.0 * scan_idx.float()
    s_valid = torch.zeros((B_q, cfg.s_max), dtype=torch.bool)
    s_valid[:, :S_scans] = True
    s_add = torch.ones((B_q, cfg.s_max), dtype=torch.long)
    s_pol = torch.ones((B_q, cfg.s_max), dtype=torch.long)
    s_ce = torch.full((B_q, cfg.s_max, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    for s in range(S_scans):
        s_ce[:, s, 0] = 10.0 + 15.0 * s
    s_energy = torch.rand((B_q, cfg.s_max, 4), generator=g)
    ann = torch.zeros((B_q, P, N_ANN), dtype=torch.int16)
    ann[:, :, A_MATCHED] = 1

    spec_batch = {
        "mz": mz,
        "pmz": pmz,
        "w": w,
        "peak_valid": peak_valid,
        "scan_idx": scan_idx,
        "adduct": adduct,
        "polarity": polarity,
        "ce": ce,
        "s_valid": s_valid,
        "s_add": s_add,
        "s_pol": s_pol,
        "s_ce": s_ce,
        "s_energy": s_energy,
        "ann": ann,
    }

    cand_mol = torch.arange(N_mol, dtype=torch.long).view(B_q, C)
    cand_valid = torch.ones((B_q, C), dtype=torch.bool)
    cand_formula_id = torch.zeros((B_q, C), dtype=torch.long)
    mol_bond_adj = torch.zeros((N_mol, A, A), dtype=torch.long)
    for i in range(7):
        mol_bond_adj[:, i, i + 1] = 1
        mol_bond_adj[:, i + 1, i] = 1
    for i in range(8):
        mol_bond_adj[:, i, i] = 5
    mol_is_hetero = torch.zeros((N_mol, A), dtype=torch.bool)
    mol_is_hetero[:, 2] = True
    mol_is_hetero[:, 6] = True
    mol_n_frags = torch.full((N_mol,), 12.0)

    frag_code = torch.ones((B_q, C, P), dtype=torch.long)
    frag_stat = torch.rand((B_q, C, P, 3), generator=g)
    frag_atoms = torch.zeros((B_q, C, P, A), dtype=torch.bool)
    frag_atoms[:, :, :6, :4] = True
    frag_atoms[:, :, 6:10, 4:8] = True
    frag_atoms[:, :, 10:, :8] = True
    u_atom_cand = torch.rand((B_q, C, A, 4), generator=g)

    G = B_q * S_scans
    S = G * C + 1
    pk_per_s = P // S_scans
    Q = G * C * pk_per_s + 1

    group_bag = torch.arange(B_q).repeat_interleave(S_scans)
    group_real = torch.ones(G, dtype=torch.bool)
    group_inst = torch.arange(G * C).view(G, C)
    group_valid = torch.ones((G, C), dtype=torch.bool)

    inst_to_bag = torch.cat([group_bag[:, None].expand(G, C).reshape(-1), torch.zeros(1, dtype=torch.long)])
    inst_to_cand = torch.cat([torch.arange(C)[None, :].expand(G, C).reshape(-1), torch.zeros(1, dtype=torch.long)])
    inst_valid = torch.cat([torch.ones(G * C, dtype=torch.bool), torch.zeros(1, dtype=torch.bool)])

    P_grp = G * pk_per_s
    gpeak_group = torch.arange(G).repeat_interleave(pk_per_s)
    gpeak_valid = torch.ones(P_grp, dtype=torch.bool)
    gp_idx = torch.arange(P_grp * C).view(P_grp, C)
    rep_inst = group_inst[:, 0]
    rep_gp = gp_idx[:, 0]

    grid_peak_idx = torch.full((B_q, C, P), -1, dtype=torch.long)
    for b in range(B_q):
        for s in range(S_scans):
            grp = b * S_scans + s
            for lp in range(pk_per_s):
                p_glob = s * pk_per_s + lp
                gp_row = grp * pk_per_s + lp
                if p_glob < P:
                    grid_peak_idx[b, :, p_glob] = gp_idx[gp_row]

    # Give candidates distinct bilateral_ll so Pass-0 posterior p_0 is sharp & non-trivial
    b_ll = torch.randn(S, generator=g) * 1.5
    fwd_ev = {
        "bilateral_ll": b_ll,
        "spec_ll": b_ll * 0.8,
        "explained": torch.rand(S, generator=g),
        "unmatched_mass": torch.rand(S, generator=g) * 0.3,
        "scan_feat": torch.randn((S, 20), generator=g),
        "ce_vals": torch.full((S, MAX_CE_VALUES), 20.0),
        "ce_known": torch.ones((S, MAX_CE_VALUES), dtype=torch.bool),
        "scan_min_w": torch.full((S,), 0.01),
        "precursor_mz": torch.full((S,), 350.15),
        "adduct_id": torch.ones(S, dtype=torch.long),
        "gain": torch.randn(Q, generator=g),
        "resp": torch.rand(Q, generator=g),
        "log_p_det_peak": -torch.rand(Q, generator=g) * 5.0,
        "supported": (torch.rand(Q, generator=g) > 0.2).float(),
        "dmz_ppm": torch.randn(Q, generator=g) * 0.3,
        "u_obs": torch.rand((Q, N_WL_FEATURES), generator=g),
        "e_obs": torch.randn((Q, cfg.d_frag_emb), generator=g) * 0.1,
        "peak_w": torch.rand(Q, generator=g) + 0.01,
        "peak_mz": torch.rand(Q, generator=g) * 300.0 + 50.0,
        "noise": torch.rand(Q, generator=g) * 0.05,
        "peak_feat": torch.randn((Q, N_PEAK_FEATURES), generator=g),
        "top_mz": torch.rand((S, cfg.top_ions), generator=g) * 300.0 + 50.0,
        "top_p": torch.rand((S, cfg.top_ions), generator=g) * 0.3,
        "top_valid": torch.ones((S, cfg.top_ions), dtype=torch.bool),
        "top_u": torch.rand((S, cfg.top_ions, N_WL_FEATURES), generator=g),
        "top_e": torch.randn((S, cfg.top_ions, cfg.d_frag_emb), generator=g) * 0.1,
    }

    return dict(
        mol_out=mol_out,
        spec_batch=spec_batch,
        fwd_ev=fwd_ev,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
        cand_formula_id=cand_formula_id,
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
        mol_n_frags=mol_n_frags,
        frag_code=frag_code,
        frag_stat=frag_stat,
        frag_atoms=frag_atoms,
        u_atom_cand=u_atom_cand,
        inst_to_bag=inst_to_bag,
        inst_to_cand=inst_to_cand,
        inst_valid=inst_valid,
        grid_peak_idx=grid_peak_idx,
        group_bag=group_bag,
        group_inst=group_inst,
        group_valid=group_valid,
        group_real=group_real,
        gpeak_group=gpeak_group,
        gpeak_valid=gpeak_valid,
        gp_idx=gp_idx,
        rep_inst=rep_inst,
        rep_gp=rep_gp,
    )


def _permute_batch_cands(inp: dict, perm: torch.Tensor) -> dict:
    """Permute candidates in-place (on a shallow copy) by `perm: (C,)` for every bag."""
    B_q, C = inp["cand_mol"].shape
    out = dict(inp)
    out["cand_mol"] = inp["cand_mol"][:, perm]
    out["cand_valid"] = inp["cand_valid"][:, perm]
    out["cand_formula_id"] = inp["cand_formula_id"][:, perm]
    out["frag_code"] = inp["frag_code"][:, perm]
    out["frag_stat"] = inp["frag_stat"][:, perm]
    out["frag_atoms"] = inp["frag_atoms"][:, perm]
    out["u_atom_cand"] = inp["u_atom_cand"][:, perm]
    out["grid_peak_idx"] = inp["grid_peak_idx"][:, perm]
    out["group_inst"] = inp["group_inst"][:, perm]
    out["group_valid"] = inp["group_valid"][:, perm]
    out["gp_idx"] = inp["gp_idx"][:, perm]
    # Remap inst_to_cand via inverse permutation (valid instances only)
    inv_perm = torch.argsort(perm)
    itc = inp["inst_to_cand"].clone()
    iv = inp["inst_valid"]
    itc[iv] = inv_perm[itc[iv]]
    out["inst_to_cand"] = itc
    return out


def test_backward_compatibility_when_recycle_false():
    """use_recycle=False instantiates zero recycle modules and produces bit-identical v7 outputs."""
    cfg_default = _tiny_cfg()
    assert cfg_default.use_recycle is False
    cfg_explicit = _tiny_cfg(use_recycle=False)

    torch.manual_seed(123)
    m1 = SpecUni(cfg_default).eval()
    m2 = SpecUni(cfg_explicit).eval()
    m2.load_state_dict(m1.state_dict(), strict=True)

    assert m1.recycle_in is None
    assert m1.recycle_layer is None
    assert m1.recycle_ln is None
    assert m1.recycle_head is None

    inp = _make_synthetic_batch(cfg_default, B_q=2, C=6)
    with torch.no_grad():
        o1 = m1.forward_unified(**inp)
        o2 = m2.forward_unified(**inp)

    assert o1.r_cross_0 is None
    assert o1.r_rec is None
    assert torch.equal(o1.score, o2.score)
    assert torch.equal(o1.r_cross, o2.r_cross)
    assert torch.equal(o1.s_duel, o2.s_duel)
    assert torch.equal(o1.h_cand, o2.h_cand)


def test_step0_parity_gradient_flow_and_strict_stopgrad():
    """Step-0 parity (r_cross_1 == r_cross_0, score == ll_fwd), gradient flow into recycle modules, and strict stop-grad."""
    cfg = _tiny_cfg(use_recycle=True, recycle_eval_k=4, recycle_temp=1.0, recycle_aux_w=0.25)
    torch.manual_seed(42)
    model = SpecUni(cfg).train()
    inp = _make_synthetic_batch(cfg, B_q=2, C=6)

    # 1. Exact step-0 parity
    out0 = model.forward_unified(**inp)
    assert out0.r_cross_0 is not None
    assert out0.r_rec is not None
    assert out0.r_cross_0.abs().max().item() == 0.0
    assert out0.r_rec.abs().max().item() == 0.0
    assert torch.equal(out0.r_cross, out0.r_cross_0)
    assert out0.s_duel.abs().max().item() == 0.0
    assert torch.allclose(out0.score, out0.ll_fwd, atol=1e-5)

    # 2. Perturb zero-init gates and verify strict stop-grad on r_rec alone
    with torch.no_grad():
        model.cross_score_head.weight.normal_(std=0.05)
        model.recycle_in[-1].weight.normal_(std=0.05)
        model.recycle_head.weight.normal_(std=0.05)
        model.recycle_layer.cand.out.weight.normal_(std=0.05)
        model.recycle_layer.cand.ffn[-1].weight.normal_(std=0.05)
        model.duel_head.duel_mlp[-1].weight.normal_(std=0.05)

    model.zero_grad(set_to_none=True)
    out_sg = model.forward_unified(**inp)
    assert out_sg.r_rec is not None
    assert out_sg.r_rec.abs().max().item() > 1e-4
    out_sg.r_rec.square().sum().backward()

    # ALL recycle modules (recycle_in, recycle_layer, recycle_ln, recycle_head) MUST receive non-zero gradients
    checked = 0
    for name, p in model.named_parameters():
        if name.startswith(("recycle_in.", "recycle_layer.", "recycle_ln.", "recycle_head.")):
            checked += 1
            assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"missing/zero grad on {name}"
    assert checked >= 20

    # Pass-0 trunk (cross_layers, post_cand, cross_score_head, mist_bias, cross_nl_bias) MUST have ZERO grad from r_rec!
    for name, p in model.named_parameters():
        if name.startswith(("cross_layers.", "post_cand.", "cross_score_head.", "mist_bias.", "cross_nl_bias.")):
            assert p.grad is None or p.grad.abs().sum().item() == 0.0, f"stop-grad leaked into {name}!"

    # 3. Full unified loss with aux_rcross0_weight=0.25 flows into BOTH Pass-0 and Recycle
    model.zero_grad(set_to_none=True)
    out_full = model.forward_unified(**inp)
    B_q = inp["cand_mol"].shape[0]
    loss_out = compute_specuni_loss(
        out_full,
        truth_idx=torch.zeros(B_q, dtype=torch.long),
        cand_valid=inp["cand_valid"],
        bag_has_truth=torch.ones(B_q, dtype=torch.bool),
        active=torch.ones(B_q, dtype=torch.bool),
        aux_rcross0_weight=cfg.recycle_aux_w,
    )
    loss_out.total.backward()
    for prefix in ("cross_layers.0.", "cross_score_head.", "recycle_in.", "recycle_layer.", "recycle_head."):
        g_norm = sum(
            p.grad.abs().sum().item()
            for n, p in model.named_parameters()
            if n.startswith(prefix) and p.grad is not None
        )
        assert g_norm > 0.0, f"zero total grad for prefix {prefix}"


def test_candidate_permutation_equivariance_and_fp16_finiteness():
    """Exact candidate permutation equivariance (SwapGuard safety) and FP16 finiteness."""
    cfg = _tiny_cfg(use_recycle=True, recycle_eval_k=4)
    torch.manual_seed(77)
    model = SpecUni(cfg).eval()
    with torch.no_grad():
        model.cross_score_head.weight.normal_(std=0.05)
        model.recycle_in[-1].weight.normal_(std=0.05)
        model.recycle_head.weight.normal_(std=0.05)
        model.recycle_layer.cand.out.weight.normal_(std=0.05)
        model.recycle_layer.cand.ffn[-1].weight.normal_(std=0.05)
        model.duel_head.duel_mlp[-1].weight.normal_(std=0.05)

    # Test both C <= K_rec (full) and C > K_rec (sliced top-K_rec)
    for C in (4, 8):
        inp = _make_synthetic_batch(cfg, B_q=2, C=C, seed=20 + C)
        perm = torch.randperm(C, generator=torch.Generator().manual_seed(99 + C))
        inp_p = _permute_batch_cands(inp, perm)

        with torch.no_grad():
            o1 = model.forward_unified(**inp)
            o2 = model.forward_unified(**inp_p)

        assert torch.allclose(o1.r_cross_0[:, perm], o2.r_cross_0, atol=1e-4)
        assert torch.allclose(o1.r_rec[:, perm], o2.r_rec, atol=1e-4)
        assert torch.allclose(o1.r_cross[:, perm], o2.r_cross, atol=1e-4)
        assert torch.allclose(o1.score[:, perm], o2.score, atol=1e-4)
        # Antisymmetry of A_neural preserved
        assert torch.allclose(o1.A_neural, -o1.A_neural.transpose(1, 2), atol=1e-5)

    # FP16 / BF16 finiteness including invalid candidates & unmatched peaks
    inp_edge = _make_synthetic_batch(cfg, B_q=2, C=8, seed=55)
    inp_edge["cand_valid"][:, -2:] = False
    inp_edge["grid_peak_idx"][:, :, -2:] = -1
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        o_bf = model.forward_unified(**inp_edge)
    for t in (o_bf.score, o_bf.r_cross, o_bf.r_cross_0, o_bf.r_rec, o_bf.s_duel, o_bf.h_cand):
        assert torch.isfinite(t).all()
    assert o_bf.r_rec[:, -2:].abs().max().item() == 0.0


def test_top_k_eval_slicing_and_stage2b_rag_parity():
    """Top-K_rec eval slicing matches full-K when K_rec >= C, leaves non-finalists untouched when C > K_rec, and matches Stage-2b RAG."""
    torch.manual_seed(314)
    cfg_full = _tiny_cfg(use_recycle=True, recycle_eval_k=16)
    m_full = SpecUni(cfg_full).eval()
    with torch.no_grad():
        m_full.cross_score_head.weight.normal_(std=0.05)
        m_full.recycle_in[-1].weight.normal_(std=0.05)
        m_full.recycle_head.weight.normal_(std=0.05)

    cfg_slice = _tiny_cfg(use_recycle=True, recycle_eval_k=4)
    m_slice = SpecUni(cfg_slice).eval()
    m_slice.load_state_dict(m_full.state_dict(), strict=True)

    # 1. When C <= K_rec (C=4, K_rec=4 vs K_rec=16): exact match!
    inp_small = _make_synthetic_batch(cfg_full, B_q=2, C=4, seed=41)
    with torch.no_grad():
        of_s = m_full.forward_unified(**inp_small)
        os_s = m_slice.forward_unified(**inp_small)
    assert torch.allclose(of_s.r_rec, os_s.r_rec, atol=1e-5)
    assert torch.allclose(of_s.score, os_s.score, atol=1e-5)

    # 2. When C > K_rec (C=10, K_rec=4): exactly 4 finalists have non-zero r_rec, 6 non-finalists have exact 0.0!
    inp_big = _make_synthetic_batch(cfg_slice, B_q=2, C=10, seed=42)
    with torch.no_grad():
        os_b = m_slice.forward_unified(**inp_big)
    assert torch.isfinite(os_b.score).all()
    assert torch.isfinite(os_b.r_rec).all()
    score_0 = m_slice.beta_fwd * os_b.ll_fwd + m_slice.beta_ion * os_b.ll_ion + os_b.r_cross_0
    top4 = torch.topk(score_0, k=4, dim=1).indices
    for b in range(2):
        finalist_set = set(top4[b].tolist())
        for c in range(10):
            if c not in finalist_set:
                assert os_b.r_rec[b, c].item() == 0.0
                assert os_b.r_cross[b, c].item() == os_b.r_cross_0[b, c].item()
            else:
                assert abs(os_b.r_rec[b, c].item()) > 1e-6

    # 3. Stage-2b frozen-trunk RAG readout (`forward_rag_from_base(..., r_rec=...)`) matches `forward_unified` when library=None!
    with torch.no_grad():
        o_rag0 = m_slice.forward_rag_from_base(
            h_base=os_b.h_base,
            qp=os_b.qp,
            w=inp_big["spec_batch"]["w"],
            peak_valid=inp_big["spec_batch"]["peak_valid"],
            cand_valid=inp_big["cand_valid"],
            cand_formula_id=inp_big["cand_formula_id"],
            ll_fwd=os_b.ll_fwd,
            ll_ion=os_b.ll_ion,
            s_duel=os_b.s_duel,
            explained_bag=os_b.explained_bag,
            unmatched_bag=os_b.unmatched_bag,
            bag_spec_gate=os_b.bag_spec_gate,
            library=None,
            r_rec=os_b.r_rec,
        )
    assert torch.allclose(o_rag0.r_cross, os_b.r_cross, atol=1e-5)
    assert torch.allclose(o_rag0.score, os_b.score, atol=1e-5)
