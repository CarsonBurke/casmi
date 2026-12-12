"""Unit tests for SpecUni v11-grammarfree (`GrammarFreeNLChannel`: unmasked peak-to-atom & neutral-loss channel)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.specuni import SpecUni, SpecUniConfig
from casmi.specuni.losses import build_specuni_param_groups

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_specuni_v7_arch import _make_synthetic_batch, _tiny_cfg  # noqa: E402


def test_backward_compat_flag_off() -> None:
    cfg_def = SpecUniConfig()
    assert cfg_def.use_grammar_free_nl is False
    assert cfg_def.grammar_free_dim == 128
    assert cfg_def.grammar_free_heads == 4

    cfg = _tiny_cfg(use_real_frag_atoms=True, use_nl_pair_bias=True, use_nl_triangle=True, use_attn_pooling=True)
    m = SpecUni(cfg).eval()
    assert m.grammar_free_nl is None
    assert not any(k.startswith("grammar_free_nl.") for k in m.state_dict())


def test_step0_exact_parity_warm_start() -> None:
    """Warm-starting a v7-arch model with `use_grammar_free_nl=True` must be bit-exact (max_abs_diff == 0.0) at step 0."""
    torch.manual_seed(42)
    cfg_base = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_grammar_free_nl=False,
    )
    cfg_gf = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_grammar_free_nl=True,
        grammar_free_dim=32,
        grammar_free_heads=4,
    )
    m_base = SpecUni(cfg_base).eval()
    m_gf = SpecUni(cfg_gf).eval()
    missing, unexpected = m_gf.load_state_dict(m_base.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) > 0 and all(k.startswith("grammar_free_nl.") for k in missing)

    batch = _make_synthetic_batch(cfg_base, B_q=2, C=4, P=12, S_scans=3, seed=17)
    with torch.no_grad():
        out_base = m_base.forward_unified(**batch)
        out_gf = m_gf.forward_unified(**batch)

    assert float((out_gf.h_cand - out_base.h_cand).abs().max()) == 0.0
    assert float((out_gf.r_cross - out_base.r_cross).abs().max()) == 0.0
    assert float((out_gf.score - out_base.score).abs().max()) == 0.0


def test_gradient_flow_on_unexplained_2cut_peaks() -> None:
    """Verify non-zero finite gradients into GrammarFreeNLChannel even when ALL peaks have frag_atoms == False."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_grammar_free_nl=True,
        grammar_free_dim=32,
        grammar_free_heads=4,
    )
    m = SpecUni(cfg).train()
    assert m.grammar_free_nl is not None

    batch = _make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=23)
    # Simulate 100% 2-cut enumerator blindness: EVERY peak has frag_atoms == False and flat phys_res!
    batch["frag_atoms"] = torch.zeros_like(batch["frag_atoms"])
    batch["frag_code"] = torch.zeros_like(batch["frag_code"])
    batch["frag_stat"] = torch.zeros_like(batch["frag_stat"])
    # Make cross_score_head non-zero so gradients reach x cleanly on step 0 as well
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)

    # Step 0: both zero-init injection gates (gf_to_x.weight, alpha_gf) must receive non-zero gradients
    out0 = m.forward_unified(**batch)
    loss0 = (out0.r_cross * torch.tensor([[1.0, -0.5, 0.25, -0.75], [-0.4, 0.8, -0.2, -0.2]])).sum()
    loss0.backward()
    assert m.grammar_free_nl.gf_to_x.weight.grad is not None
    assert float(m.grammar_free_nl.gf_to_x.weight.grad.abs().sum()) > 0.0
    assert m.grammar_free_nl.alpha_gf.grad is not None
    assert float(m.grammar_free_nl.alpha_gf.grad.abs().sum()) > 0.0

    # Simulate 1 optimizer step -> EVERY parameter in GrammarFreeNLChannel must get finite non-zero grad!
    with torch.no_grad():
        for p in m.grammar_free_nl.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.1)
    m.zero_grad()

    out1 = m.forward_unified(**batch)
    loss1 = (out1.r_cross * torch.tensor([[1.0, -0.5, 0.25, -0.75], [-0.4, 0.8, -0.2, -0.2]])).sum() + 0.01 * out1.h_cand.pow(2).mean()
    loss1.backward()

    for name, p in m.grammar_free_nl.named_parameters():
        assert p.grad is not None, f"missing grad on grammar_free_nl.{name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on grammar_free_nl.{name}"
        # pol_emb/adduct_emb only receive grads on indices present in the batch, which is still > 0 overall
        assert float(p.grad.abs().sum()) > 0.0, f"zero grad on grammar_free_nl.{name}"


def test_candidate_permutation_equivariance() -> None:
    """Permuting candidates must permute r_cross and h_cand identically when GrammarFreeNLChannel is active."""
    torch.manual_seed(99)
    cfg = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_grammar_free_nl=True,
        grammar_free_dim=32,
        grammar_free_heads=4,
    )
    m = SpecUni(cfg).eval()
    assert m.grammar_free_nl is not None
    # Activate both injection paths with non-zero weights
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)
        m.grammar_free_nl.gf_to_x.weight.normal_(std=0.05)
        m.grammar_free_nl.alpha_gf.fill_(0.75)

    batch = _make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=31)
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    # Test run_head2_cross directly for clean candidate permutation equivariance
    with torch.no_grad():
        qp, _, w_in, pv_in, sv_in, _ = m.encode_spectrum_once(batch["spec_batch"])
        n_scans_cap = int(sv_in.shape[1])
        B_q, C = batch["cand_mol"].shape
        P = batch["spec_batch"]["mz"].shape[1]
        phys_res_peak = torch.randn((B_q, C, P, 5))
        phys_bag_summary = torch.randn((B_q, C, 3))

        h1, r1, _, _ = m.run_head2_cross(
            qp, batch["spec_batch"]["mz"], batch["spec_batch"]["pmz"], w_in, pv_in,
            batch["spec_batch"]["scan_idx"], batch["spec_batch"]["ce"], batch["spec_batch"]["ann"], n_scans_cap,
            batch["mol_out"].atom_states, batch["mol_out"].atom_valid,
            batch["mol_bond_adj"], batch["mol_is_hetero"], batch["mol_n_frags"],
            batch["cand_mol"], batch["cand_valid"], batch["frag_code"], batch["frag_stat"], batch["frag_atoms"],
            phys_res_peak, phys_bag_summary,
            u_atom_cand=batch["u_atom_cand"], cand_formula_id=batch["cand_formula_id"],
            adduct=batch["spec_batch"]["adduct"], polarity=batch["spec_batch"]["polarity"],
        )
        h2, r2, _, _ = m.run_head2_cross(
            qp, batch["spec_batch"]["mz"], batch["spec_batch"]["pmz"], w_in, pv_in,
            batch["spec_batch"]["scan_idx"], batch["spec_batch"]["ce"], batch["spec_batch"]["ann"], n_scans_cap,
            batch["mol_out"].atom_states, batch["mol_out"].atom_valid,
            batch["mol_bond_adj"], batch["mol_is_hetero"], batch["mol_n_frags"],
            batch["cand_mol"][:, perm], batch["cand_valid"][:, perm],
            batch["frag_code"][:, perm], batch["frag_stat"][:, perm], batch["frag_atoms"][:, perm],
            phys_res_peak[:, perm], phys_bag_summary[:, perm],
            u_atom_cand=batch["u_atom_cand"][:, perm], cand_formula_id=batch["cand_formula_id"][:, perm],
            adduct=batch["spec_batch"]["adduct"], polarity=batch["spec_batch"]["polarity"],
        )

    assert torch.allclose(r2, r1[:, perm], atol=1e-5, rtol=1e-5)
    assert torch.allclose(h2, h1[:, perm], atol=1e-5, rtol=1e-5)


def test_fp16_and_padded_atom_finiteness() -> None:
    """Verify FP16/BF16 finiteness including all-NaN CE and a padded candidate with 0 valid atoms."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_grammar_free_nl=True,
        grammar_free_dim=32,
        grammar_free_heads=4,
    )
    m = SpecUni(cfg).eval()
    assert m.grammar_free_nl is not None
    with torch.no_grad():
        m.grammar_free_nl.gf_to_x.weight.normal_(std=0.05)
        m.grammar_free_nl.alpha_gf.fill_(0.5)

    batch = _make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=41)
    # All-NaN CE on bag 1 + 0 valid atoms on molecule 0 + invalid candidate slot 3
    batch["spec_batch"]["ce"][1] = float("nan")
    batch["mol_out"].atom_valid[0] = False
    batch["cand_valid"][:, 3] = False

    with torch.no_grad():
        qp, _, w_in, pv_in, _, _ = m.encode_spectrum_once(batch["spec_batch"])
        for dt in (torch.float16, torch.bfloat16):
            gf_dt = m.grammar_free_nl.to(dt)
            dx_gf, gf_ll = gf_dt(
                qp=qp.to(dt),
                mz=batch["spec_batch"]["mz"],
                pmz=batch["spec_batch"]["pmz"],
                w=w_in,
                peak_valid=pv_in,
                adduct=batch["spec_batch"]["adduct"],
                polarity=batch["spec_batch"]["polarity"],
                ce=batch["spec_batch"]["ce"],
                mol_atoms=batch["mol_out"].atom_states.to(dt),
                mol_atom_valid=batch["mol_out"].atom_valid,
                cand_mol=batch["cand_mol"],
                cand_valid=batch["cand_valid"],
                out_dtype=dt,
            )
            assert torch.isfinite(dx_gf).all(), f"non-finite dx_gf in {dt}"
            assert torch.isfinite(gf_ll).all(), f"non-finite gf_ll in {dt}"
            # Invalid candidate slot must have exact 0.0 gf_ll
            assert float(gf_ll[:, 3].abs().max()) == 0.0
        m.grammar_free_nl.to(torch.float32)


def test_warm_start_param_groups_lr_split() -> None:
    """Verify head_lr_scale=0.25 with new_module_prefixes=('grammar_free_nl.',) assigns 3e-4 to GF and 7.5e-5 to Head 2/3."""
    cfg = _tiny_cfg(use_grammar_free_nl=True, grammar_free_dim=32, grammar_free_heads=4)
    m = SpecUni(cfg)
    groups = build_specuni_param_groups(
        m,
        base_lr=3e-4,
        head_lr_scale=0.25,
        new_module_prefixes=("grammar_free_nl.",),
        backbone_lr_scale=0.05,
        bottom_gnn_lr_scale=0.025,
        cascade_lr_scale=0.05,
    )
    param_to_lr = {}
    for g in groups:
        for p in g["params"]:
            param_to_lr[id(p)] = g["lr"]

    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        lr = param_to_lr[id(p)]
        if name.startswith("grammar_free_nl."):
            assert abs(lr - 3e-4) < 1e-12, f"{name} got lr={lr}"
        elif not name.startswith("forward_v5."):
            assert abs(lr - 7.5e-5) < 1e-12, f"{name} got lr={lr}"
