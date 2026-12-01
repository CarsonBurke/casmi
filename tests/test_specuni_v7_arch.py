"""Unit tests for SpecUni v7-arch (Upgrades 0, 1, 2): backward parity, real frag_atoms, NL bias + triangle, attn pooling, equivariance, FP16."""

from __future__ import annotations

import torch

from casmi.forward.data import N_PEAK_FEATURES
from casmi.inverse.annotate import A_MATCHED, N_ANN
from casmi.specduel.wl import N_WL_FEATURES
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni import SpecUni, SpecUniConfig
from casmi.specuni.data import build_head2_frags_from_head1
from casmi.specuni.model import MolTrunkOut
from casmi.treecross.model import NeutralLossPairBias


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
    )
    kw.update(overrides)
    return SpecUniConfig(**kw)


def _make_synthetic_batch(cfg: SpecUniConfig, B_q: int = 2, C: int = 4, P: int = 12, S_scans: int = 3, seed: int = 11):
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

    # Spectrum with realistic neutral-loss pairs (including H2O = 18.0106, hexose = 162.0528)
    base_mz = torch.tensor(
        [100.0500, 118.0606, 145.0290, 163.0396, 180.0650, 210.0800, 262.1028, 280.1134, 300.1200, 318.1306, 332.1400, 350.1506],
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

    # Proper subset fragment masks on sub-molecular peaks
    frag_code = torch.ones((B_q, C, P), dtype=torch.long)
    frag_stat = torch.rand((B_q, C, P, 3), generator=g)
    frag_atoms = torch.zeros((B_q, C, P, A), dtype=torch.bool)
    frag_atoms[:, :, :6, :4] = True
    frag_atoms[:, :, 6:10, 4:8] = True
    frag_atoms[:, :, 10:, :8] = True
    u_atom_cand = torch.rand((B_q, C, A, 4), generator=g)

    # Build consistent Head-1 / Head-3 group tensors
    G = B_q * S_scans
    S = G * C + 1
    Q = G * C * (P // S_scans) + 1
    pk_per_s = P // S_scans

    group_bag = torch.arange(B_q).repeat_interleave(S_scans)
    group_real = torch.ones(G, dtype=torch.bool)
    group_inst = torch.arange(G * C).view(G, C)
    group_valid = torch.ones((G, C), dtype=torch.bool)

    inst_to_bag = group_bag[:, None].expand(G, C).reshape(-1)
    inst_to_bag = torch.cat([inst_to_bag, torch.zeros(1, dtype=torch.long)])
    inst_to_cand = torch.arange(C)[None, :].expand(G, C).reshape(-1)
    inst_to_cand = torch.cat([inst_to_cand, torch.zeros(1, dtype=torch.long)])
    inst_valid = torch.ones(S, dtype=torch.bool)
    inst_valid[-1] = False

    P_grp = G * pk_per_s
    gpeak_group = torch.arange(G).repeat_interleave(pk_per_s)
    gpeak_valid = torch.ones(P_grp, dtype=torch.bool)
    gp_idx = torch.zeros((P_grp, C), dtype=torch.long)
    grid_peak_idx = torch.full((B_q, C, P), -1, dtype=torch.long)
    cur_q = 0
    for g_id in range(G):
        b = g_id // S_scans
        s_pos = g_id % S_scans
        for c in range(C):
            for loc in range(pk_per_s):
                gp_idx[g_id * pk_per_s + loc, c] = cur_q
                grid_peak_idx[b, c, s_pos * pk_per_s + loc] = cur_q
                cur_q += 1

    rep_inst = group_inst[:, 0]
    rep_gp = gp_idx[:, 0]

    fwd_ev = {
        "spec_ll": torch.randn(S, generator=g),
        "bilateral_ll": torch.randn(S, generator=g),
        "explained": torch.rand(S, generator=g),
        "unmatched_mass": torch.rand(S, generator=g) * 0.3,
        "gain": torch.rand(Q, generator=g) * 3.0,
        "resp": torch.rand(Q, generator=g),
        "supported": torch.ones(Q),
        "dmz_ppm": torch.randn(Q, generator=g) * 0.2,
        "log_p_det_peak": -torch.rand(Q, generator=g) * 5.0,
        "noise": torch.randn(Q, generator=g) - 4.0,
        "u_obs": torch.rand((Q, N_WL_FEATURES), generator=g),
        "e_obs": torch.randn((Q, cfg.d_frag_emb), generator=g),
        "top_mz": torch.rand((S, cfg.top_ions), generator=g, dtype=torch.float64) * 200.0 + 60.0,
        "top_p": torch.rand((S, cfg.top_ions), generator=g) * 0.2,
        "top_valid": torch.ones((S, cfg.top_ions), dtype=torch.bool),
        "top_u": torch.rand((S, cfg.top_ions, N_WL_FEATURES), generator=g),
        "top_e": torch.randn((S, cfg.top_ions, cfg.d_frag_emb), generator=g),
        "scan_feat": torch.randn((S, 2 * MAX_CE_VALUES + 8), generator=g) * 0.2,
        "ce_vals": torch.full((S, MAX_CE_VALUES), 20.0),
        "ce_known": torch.zeros((S, MAX_CE_VALUES), dtype=torch.bool),
        "scan_min_w": torch.full((S,), 0.01),
        "precursor_mz": torch.full((S,), 350.15),
        "peak_w": torch.rand(Q, generator=g) + 0.05,
        "peak_mz": torch.rand(Q, generator=g) * 250.0 + 80.0,
        "peak_feat": torch.randn((Q, N_PEAK_FEATURES), generator=g) * 0.2,
        "adduct_id": torch.ones(S, dtype=torch.long),
    }
    fwd_ev["ce_known"][:, 0] = True
    for g_id in range(G):
        s_pos = g_id % S_scans
        fwd_ev["ce_vals"][group_inst[g_id], 0] = 10.0 + 15.0 * s_pos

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


def test_v6_backward_compatibility_bit_identical():
    """All v7 flags default False -> identical state_dict keys and bit-identical outputs."""
    cfg_default = _tiny_cfg()
    assert cfg_default.use_real_frag_atoms is False
    assert cfg_default.use_nl_pair_bias is False
    assert cfg_default.use_nl_triangle is False
    assert cfg_default.use_attn_pooling is False

    torch.manual_seed(123)
    m1 = SpecUni(cfg_default).eval()
    m2 = SpecUni(_tiny_cfg()).eval()
    m2.load_state_dict(m1.state_dict(), strict=True)

    # Confirm no v7 modules are instantiated
    assert m1.spec.nl_bias is None
    assert m1.cross_nl_bias is None
    assert m1.peak_pma_q is None
    assert m1.duel_head.xscan_qkv is None

    inp = _make_synthetic_batch(cfg_default)
    with torch.no_grad():
        o1 = m1.forward_unified(**inp)
        o2 = m2.forward_unified(**inp)
    assert torch.equal(o1.score, o2.score)
    assert torch.equal(o1.r_cross, o2.r_cross)
    assert torch.equal(o1.s_duel, o2.s_duel)


def test_upgrade0_real_frag_atoms_unlocks_out_mean_and_cleaved_bonds():
    """Upgrade 0: real frag_atoms is a proper subset of mol_a_ok and produces non-zero out_mean & _cleaved_bond_features."""
    A = 12
    # 1 molecule with 8 heavy atoms (chain 0-1-2-3-4-5-6-7) and 3 fragments:
    # frag 0 (formula 0): atoms {0,1,2} -> bitmask 0b00000111 = 7
    # frag 1 (formula 1): atoms {4,5,6,7} -> bitmask 0b11110000 = 240
    # frag 2 (formula 2): intact precursor {0..7} -> bitmask 0b11111111 = 255
    raw = {
        "m_atoms": torch.tensor([8], dtype=torch.int64),
        "m_frags": torch.tensor([3], dtype=torch.int64),
        "m_formulas": torch.tensor([3], dtype=torch.int64),
        "frag_lo": torch.tensor([0b00000111, 0b11110000, 0b11111111], dtype=torch.int64),
        "frag_hi": torch.zeros(3, dtype=torch.int64),
        "frag_formula": torch.tensor([0, 1, 2], dtype=torch.int64),
    }
    physical = {
        "formula_mol": torch.tensor([0, 0, 0], dtype=torch.int64),
        "row_formula": torch.tensor([0, 1, 2], dtype=torch.int64),
    }
    # 3 peaks (Q=3): peak 0 -> row 0 (atoms 0..2), peak 1 -> row 1 (atoms 4..7), peak 2 -> row 2 (intact 0..7)
    fwd_ev = {
        "supported": torch.tensor([1.0, 1.0, 1.0]),
        "dmz_ppm": torch.tensor([0.1, -0.2, 0.05]),
        "log_p_det_peak": torch.tensor([-1.5, -2.0, -0.5]),
        "gain": torch.tensor([2.0, 1.5, 3.0]),
        "e_peak": torch.tensor([0, 1, 2], dtype=torch.int64),
        "e_row": torch.tensor([0, 1, 2], dtype=torch.int64),
        "ew": torch.tensor([1.0, 1.0, 1.0]),
        "real_e": torch.tensor([True, True, True]),
    }
    grid_peak_idx = torch.tensor([[[0, 1, 2]]], dtype=torch.int64)
    cand_mol = torch.tensor([[0]], dtype=torch.int64)
    cand_valid = torch.tensor([[True]])

    fc_old, fs_old, fa_old = build_head2_frags_from_head1(
        fwd_ev, raw, physical, grid_peak_idx, cand_mol, cand_valid, a_max=A, use_real_frag_atoms=False
    )
    fc_new, fs_new, fa_new = build_head2_frags_from_head1(
        fwd_ev, raw, physical, grid_peak_idx, cand_mol, cand_valid, a_max=A, use_real_frag_atoms=True
    )

    # Check exact bitmasks for sub-molecular peaks 0 & 1 and intact peak 2
    assert fa_new[0, 0, 0, :8].tolist() == [True, True, True, False, False, False, False, False]
    assert fa_new[0, 0, 1, :8].tolist() == [False, False, False, False, True, True, True, True]
    assert fa_new[0, 0, 2, :8].tolist() == [True] * 8
    # Strict proper subset on sub-molecular peaks
    assert fa_new[0, 0, 0].sum().item() == 3 < 8
    assert fa_new[0, 0, 1].sum().item() == 4 < 8

    # Verify out_mean and _cleaved_bond_features are ZERO under old behavior and NON-ZERO under Upgrade 0
    cfg = _tiny_cfg(use_real_frag_atoms=True)
    model = SpecUni(cfg).eval()
    a_raw = torch.randn((1, A, cfg.d_mol))
    a_valid = torch.zeros((1, A), dtype=torch.bool)
    a_valid[0, :8] = True
    b_adj = torch.zeros((1, A, A), dtype=torch.long)
    for i in range(7):
        b_adj[0, i, i + 1] = 1
        b_adj[0, i + 1, i] = 1
    for i in range(8):
        b_adj[0, i, i] = 5
    is_het = torch.zeros((1, A), dtype=torch.bool)
    is_het[0, 3] = True  # cleaved bond 2-3 is heteroatom-adjacent!
    n_atoms = torch.tensor([8.0])

    # Old: all atoms marked -> rest_mask == 0 and cleaved_bond_features == 0
    fm_old = fa_old.reshape(1, 3, A).float()
    rest_old = (a_valid[:, None, :] & ~(fm_old > 0.5)).float()
    out_mean_old = torch.bmm(rest_old, a_raw) / rest_old.sum(-1, keepdim=True).clamp(min=1.0)
    in_b_old, out_b_old, c_feat_old = model._cleaved_bond_features(
        fm_old, a_raw, a_valid, b_adj, is_het, n_atoms, fc_old.reshape(1, 3), fs_old.reshape(1, 3, 3)
    )
    assert out_mean_old.abs().max().item() == 0.0
    assert in_b_old.abs().max().item() == 0.0
    assert out_b_old.abs().max().item() == 0.0
    assert c_feat_old[:, :, 0:4].abs().max().item() == 0.0

    # New: non-zero out_mean and non-zero _cleaved_bond_features on sub-molecular peaks 0 & 1!
    fm_new = fa_new.reshape(1, 3, A).float()
    rest_new = (a_valid[:, None, :] & ~(fm_new > 0.5)).float()
    out_mean_new = torch.bmm(rest_new, a_raw) / rest_new.sum(-1, keepdim=True).clamp(min=1.0)
    in_b_new, out_b_new, c_feat_new = model._cleaved_bond_features(
        fm_new, a_raw, a_valid, b_adj, is_het, n_atoms, fc_new.reshape(1, 3), fs_new.reshape(1, 3, 3)
    )
    assert out_mean_new[0, 0].abs().max().item() > 0.05
    assert out_mean_new[0, 1].abs().max().item() > 0.05
    assert in_b_new[0, 0].abs().max().item() > 0.05
    assert out_b_new[0, 0].abs().max().item() > 0.05
    assert c_feat_new[0, 0, 0].item() > 0.0  # single bond cleaved (2-3)
    assert c_feat_new[0, 0, 3].item() > 0.0  # heteroatom bond cleaved (atom 3 is hetero)
    assert c_feat_new[0, 0, 6].item() == 1.0  # not_full_union == 1
    assert c_feat_new[0, 2, 6].item() == 0.0  # intact precursor -> not_full_union == 0


def test_upgrade1_nl_pair_bias_zero_init_and_triangle_grad():
    """Upgrade 1: NeutralLossPairBias is exact zero at init, resolves chemical losses, and flows gradients through triangle update."""
    nl = NeutralLossPairBias(n_heads=4, use_triangle=True)
    # Peaks with exact H2O (18.010565), hexose (162.052823), and caffeoyl (162.031694) neutral losses
    mz = torch.tensor([[100.0, 118.010565, 262.052823, 262.031694]], dtype=torch.float64)
    pmz = torch.full((1, 4), 280.063388, dtype=torch.float32)
    w = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32)
    valid = torch.ones((1, 4), dtype=torch.bool)

    out0 = nl(mz, pmz, w, valid)
    assert out0.shape == (1, 4, 4, 4)
    assert out0.abs().max().item() == 0.0  # exact step-0 zero init!

    # Perturb zero-init output layers so gradients flow through triangle update
    with torch.no_grad():
        nl.out_proj.weight.normal_(std=0.1)
        nl.tri_out.weight.normal_(std=0.1)
    out1 = nl(mz, pmz, w, valid)
    assert out1.abs().max().item() > 1e-4
    # Hexose (idx 2) vs Caffeoyl (idx 3) differ by 0.0211 Da and must get distinct biases
    assert (out1[0, :, 0, 2] - out1[0, :, 0, 3]).abs().max().item() > 1e-4

    loss = out1.square().sum()
    loss.backward()
    for name, p in nl.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"zero grad on {name}"


def test_v7_arch_step0_parity_and_full_gradient_flow():
    """All 3 upgrades active: exact step-0 parity (r_cross=0, s_duel=0, score=ll_fwd) + full grad flow."""
    cfg = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
    )
    torch.manual_seed(42)
    model = SpecUni(cfg).train()
    inp = _make_synthetic_batch(cfg)

    # 1. Exact step-0 parity
    out0 = model.forward_unified(**inp)
    assert out0.r_cross.abs().max().item() == 0.0
    assert out0.s_duel.abs().max().item() == 0.0
    assert torch.allclose(out0.score, out0.ll_fwd, atol=1e-5)

    # 2. Perturb zero-init residual gates slightly to verify non-zero gradient flow through EVERY new module
    with torch.no_grad():
        model.cross_score_head.weight.normal_(std=0.05)
        model.duel_head.duel_mlp[-1].weight.normal_(std=0.05)
        model.spec.nl_bias.out_proj.weight.normal_(std=0.05)
        model.spec.nl_bias.tri_out.weight.normal_(std=0.05)
        model.cross_nl_bias.out_proj.weight.normal_(std=0.05)
        model.cross_nl_bias.tri_out.weight.normal_(std=0.05)
        model.duel_head.xscan_out.weight.normal_(std=0.05)
        model.duel_head.xscan_pair_mlp[-1].weight.normal_(std=0.05)
        model.peak_pma_sa_out.weight.normal_(std=0.05)

    out = model.forward_unified(**inp)
    loss = out.score.square().sum() + out.r_cross.square().sum() + out.s_duel.square().sum()
    loss.backward()

    checked_modules = [
        "spec.nl_bias.in_proj.weight",
        "spec.nl_bias.tri_l.weight",
        "spec.nl_bias.tri_r.weight",
        "spec.nl_bias.tri_out.weight",
        "cross_nl_bias.in_proj.weight",
        "cross_nl_bias.tri_l.weight",
        "cross_nl_bias.tri_out.weight",
        "peak_pma_q",
        "peak_pma_cross.q.weight",
        "peak_pma_sa_qkv.weight",
        "atom_delta_pool.weight",
        "atom_delta_proj.1.weight",
        "duel_head.obs_pool_alpha",
        "duel_head.abs_pool_alpha",
        "duel_head.xscan_pair_mlp.0.weight",
        "duel_head.xscan_qkv.weight",
        "duel_head.pma_q_scan",
        "duel_head.pma_out.weight",
    ]
    params = dict(model.named_parameters())
    for name in checked_modules:
        assert name in params, f"missing param {name}"
        g = params[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0, f"bad grad on {name}"


def test_v7_arch_candidate_permutation_equivariance_and_antisymmetry():
    """SwapGuard safety: permuting candidates permutes score, r_cross, s_duel identically; A_neural is exact antisymmetric."""
    cfg = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
    )
    torch.manual_seed(99)
    model = SpecUni(cfg).eval()
    with torch.no_grad():
        model.cross_score_head.weight.normal_(std=0.1)
        model.duel_head.duel_mlp[-1].weight.normal_(std=0.1)
        model.spec.nl_bias.out_proj.weight.normal_(std=0.1)
        model.cross_nl_bias.out_proj.weight.normal_(std=0.1)
        model.duel_head.xscan_out.weight.normal_(std=0.1)

    B_q, C = 2, 4
    inp = _make_synthetic_batch(cfg, B_q=B_q, C=C)
    with torch.no_grad():
        out1 = model.forward_unified(**inp)

    # Exact antisymmetry of A_neural
    assert torch.allclose(out1.A_neural, -out1.A_neural.transpose(1, 2), atol=1e-5)

    # Permute candidates by [2, 0, 3, 1]
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    inv_perm = torch.argsort(perm)
    inp_p = dict(inp)
    inp_p["cand_mol"] = inp["cand_mol"][:, perm]
    inp_p["cand_valid"] = inp["cand_valid"][:, perm]
    inp_p["cand_formula_id"] = inp["cand_formula_id"][:, perm]
    inp_p["frag_code"] = inp["frag_code"][:, perm]
    inp_p["frag_stat"] = inp["frag_stat"][:, perm]
    inp_p["frag_atoms"] = inp["frag_atoms"][:, perm]
    inp_p["u_atom_cand"] = inp["u_atom_cand"][:, perm]
    inp_p["grid_peak_idx"] = inp["grid_peak_idx"][:, perm]
    inp_p["group_inst"] = inp["group_inst"][:, perm]
    inp_p["group_valid"] = inp["group_valid"][:, perm]
    inp_p["gp_idx"] = inp["gp_idx"][:, perm]
    inp_p["inst_to_cand"] = torch.where(inp["inst_valid"], inv_perm[inp["inst_to_cand"]], inp["inst_to_cand"])

    with torch.no_grad():
        out2 = model.forward_unified(**inp_p)

    assert torch.allclose(out2.score, out1.score[:, perm], atol=1e-4)
    assert torch.allclose(out2.r_cross, out1.r_cross[:, perm], atol=1e-4)
    assert torch.allclose(out2.s_duel, out1.s_duel[:, perm], atol=1e-4)


def test_v7_arch_fp16_finiteness():
    """Verify FP16 autocast finiteness (Kaggle 2xT4 serving safety) for all 3 upgrades."""
    cfg = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    model = SpecUni(cfg).to(dev).eval()
    with torch.no_grad():
        model.cross_score_head.weight.normal_(std=0.1)
        model.duel_head.duel_mlp[-1].weight.normal_(std=0.1)
        model.spec.nl_bias.out_proj.weight.normal_(std=0.1)
        model.spec.nl_bias.tri_out.weight.normal_(std=0.1)
        model.cross_nl_bias.out_proj.weight.normal_(std=0.1)
        model.duel_head.xscan_out.weight.normal_(std=0.1)

    inp = _make_synthetic_batch(cfg)
    inp_dev = {}
    for k, v in inp.items():
        if isinstance(v, torch.Tensor):
            inp_dev[k] = v.to(dev)
        elif isinstance(v, dict):
            inp_dev[k] = {kk: vv.to(dev) if isinstance(vv, torch.Tensor) else vv for kk, vv in v.items()}
        elif isinstance(v, MolTrunkOut):
            inp_dev[k] = MolTrunkOut(*(t.to(dev) for t in v))
        else:
            inp_dev[k] = v

    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16):
        out = model.forward_unified(**inp_dev)

    assert torch.isfinite(out.score).all()
    assert torch.isfinite(out.r_cross).all()
    assert torch.isfinite(out.s_duel).all()
    assert torch.isfinite(out.A_neural).all()
    if out.p_absent is not None:
        assert torch.isfinite(out.p_absent).all()
