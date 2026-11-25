"""Unit tests for IsoFormer-E2E: Fragment-Membership-Masked `(Peak, Atom)` attention, generative bilateral MS2
peak-intensity anchor `L_gen`, and wrapper-free end-to-end trunk configuration."""

from __future__ import annotations

import torch

from casmi.isoformer.frag_mask import compute_peak_atom_membership, compute_row_atom_membership
from casmi.isoformer.intensity import compute_inst_peak_arrays, generative_bilateral_loss, truth_instance_mask
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.omni.readout import responsibilities
from tests.test_isoformer import _randomize_zero_inits, _tiny_cfg, _toy_inputs


def test_fragment_atom_membership_exact_geometry():
    """Verify `compute_row_atom_membership` & `compute_peak_atom_membership` match bitmask geometry exactly."""
    bb, bag = _toy_inputs(B_q=2, K=4, P=6, seed=23)
    # Build deterministic known bitmasks on the toy fixture:
    # row 0 has 2 slots: slot 0 = atoms {0, 1} (bits 0b0011 = 3), slot 1 = atoms {0, 2} (bits 0b0101 = 5)
    # -> M_row[0, 0(glob)]=0, M_row[0, 1(a0)]=1.0, M_row[0, 2(a1)]=0.5, M_row[0, 3(a2)]=0.5, others=0
    F_rows = bb.row_state.shape[0]
    lo = torch.zeros(4, dtype=torch.int64)
    hi = torch.zeros(4, dtype=torch.int64)
    sf = torch.tensor([0, 0, 1, -1], dtype=torch.int64)
    lo[0] = 0b0011
    lo[1] = 0b0101
    lo[2] = 0b1000  # atom 3 only on row 1
    bb2 = bb._replace(frag_lo=lo, frag_hi=hi, slot_formula=sf)

    m_row = compute_row_atom_membership(bb2, a_batch=8)
    assert m_row.shape == (F_rows, 8)
    assert (m_row[:, 0] == 0.0).all(), "glob token must always have 0 fragment membership"
    assert torch.allclose(m_row[0, 1:5], torch.tensor([1.0, 0.5, 0.5, 0.0]))
    assert torch.allclose(m_row[1, 1:5], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    assert (m_row[2:] == 0.0).all()

    rp = responsibilities(bb2.table, bb2.peak_w.shape[0], F_rows)
    ip = bag.inst_peak
    ok = (ip >= 0) & (ip < bb2.peak_w.shape[0]) & bag.cand_valid[:, :, None] & bag.valid[:, None, :]
    ip_safe = torch.where(ok, ip, 0)
    has_grid = (rp.n_edges[ip_safe] > 0) & ok
    frag_prob = compute_peak_atom_membership(bb2, bb2.table, rp, ip, has_grid, ok, a_batch=8)
    assert frag_prob.shape == (2, 4, 6, 8)
    assert (frag_prob[..., 0] == 0.0).all()
    assert (frag_prob[~has_grid] == 0.0).all()
    assert (frag_prob >= 0.0).all() and (frag_prob <= 1.0).all()


def test_frag_atom_mask_step0_parity_and_gradients():
    """Fragment-Membership-Masked Peak->Atom attention preserves step-0 parity and trains `frag_in/loss_bias`."""
    bb, bag = _toy_inputs(B_q=2, K=5, P=8, seed=41)
    F_rows = bb.row_state.shape[0]
    lo = torch.randint(1, 31, (F_rows,), dtype=torch.int64)
    hi = torch.zeros(F_rows, dtype=torch.int64)
    sf = torch.arange(F_rows, dtype=torch.int64)
    bb = bb._replace(frag_lo=lo, frag_hi=hi, slot_formula=sf, peak_evidence_offset=torch.full((bb.gate.shape[0],), 8.0))

    base_cfg = IsoFormerConfig(
        **{
            **_tiny_cfg(comparative=True).__dict__,
            "graph_adapter_layers": 0,
            "frag_atom_bind": False,
            "use_absent_head": True,
            "use_fit_summary": True,
            "intensity_physics": True,
        }
    )
    e2e_cfg = IsoFormerConfig(**{**base_cfg.__dict__, "frag_atom_mask": True})

    torch.manual_seed(0)
    m_base = IsoFormer(base_cfg).eval()
    _randomize_zero_inits(m_base)
    m_e2e = IsoFormer(e2e_cfg).eval()
    missing, unexpected = m_e2e.load_state_dict(m_base.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) == {"peak_atom.frag_in_bias", "peak_atom.frag_loss_bias"}
    # Verify physics head bank init: strict fragment-ion (+3/-3) and neutral-loss (-2/+3) heads active from step 1
    assert m_e2e.peak_atom.frag_in_bias[0].item() == 3.0 and m_e2e.peak_atom.frag_loss_bias[0].item() == -3.0
    assert (m_e2e.peak_atom.frag_loss_bias > 2.0).any()

    # Zeroing biases restores exact parity with unmasked base
    with torch.no_grad():
        m_e2e.peak_atom.frag_in_bias.zero_()
        m_e2e.peak_atom.frag_loss_bias.zero_()
    out_base = m_base(bb, bag)
    out_e2e = m_e2e(bb, bag)
    assert torch.allclose(out_e2e.score, out_base.score, atol=1e-5)

    m_e2e.train()
    m_e2e.peak_atom.frag_in_bias.data.fill_(1.0)
    m_e2e.peak_atom.frag_loss_bias.data.fill_(-1.0)
    out_tr = m_e2e(bb, bag)
    out_tr.score.square().mean().backward()
    assert m_e2e.peak_atom.frag_in_bias.grad is not None and m_e2e.peak_atom.frag_in_bias.grad.abs().sum() > 0
    assert m_e2e.peak_atom.frag_loss_bias.grad is not None and m_e2e.peak_atom.frag_loss_bias.grad.abs().sum() > 0


def test_mol_contrastive_zero_init_parity_and_gradients():
    """MolContrastiveHead gives exact step-0 parity, active-row scatter parity, and clean gradients."""
    from casmi.isoformer.loss import intensity_aux_loss

    bb, bag = _toy_inputs(B_q=2, K=5, P=8, seed=67)
    bag = bag._replace(cand_formula_id=torch.tensor([[0, 0, 1, 1, 1], [0, 0, 0, 1, 1]]))
    base_cfg = IsoFormerConfig(
        **{
            **_tiny_cfg(comparative=True).__dict__,
            "graph_adapter_layers": 0,
            "frag_atom_bind": False,
            "use_absent_head": True,
            "use_fit_summary": True,
        }
    )
    con_cfg = IsoFormerConfig(**{**base_cfg.__dict__, "mol_contrastive": True})
    torch.manual_seed(0)
    m_base = IsoFormer(base_cfg).eval()
    _randomize_zero_inits(m_base)
    m_con = IsoFormer(con_cfg).eval()
    missing, unexpected = m_con.load_state_dict(m_base.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith("mol_contrastive.") for k in missing)

    out_base = m_base(bb, bag)
    out_con = m_con(bb, bag)
    assert torch.allclose(out_con.score, out_base.score, atol=1e-5)
    assert torch.allclose(out_con.z_absent, out_base.z_absent, atol=1e-5)
    assert out_con.s_con is not None and (out_con.s_con.abs() <= 1.0 + 1e-5).all()

    # Active-row compaction parity
    out_comp = m_con(bb, bag, active_rows=torch.tensor([0]))
    assert torch.allclose(out_comp.s_con[0], out_con.s_con[0], atol=1e-5)
    assert (out_comp.s_con[1] == 0.0).all()

    m_con.train()
    _randomize_zero_inits(m_con)
    m_con.mol_contrastive.direct_con_scale.data.fill_(0.1)
    out_tr = m_con(bb, bag)
    tau_c = torch.exp(m_con.mol_contrastive.log_tau_con.clamp(0.0, 3.5))
    l_con = intensity_aux_loss(
        out_tr.s_con, bag.cand_valid, torch.tensor([1, 0]), torch.tensor([True, True]), torch.tensor([True, True]),
        tau_int=tau_c,
    )
    (out_tr.score.square().mean() + out_tr.z_absent.square().mean() + 0.25 * l_con).backward()
    assert m_con.mol_contrastive.spec_proj[1].weight.grad.abs().sum() > 0
    assert m_con.mol_contrastive.mol_proj[1].weight.grad.abs().sum() > 0
    assert m_con.mol_contrastive.direct_con_scale.grad is not None
    assert m_con.mol_contrastive.log_tau_con.grad is not None


def test_generative_bilateral_loss_pushes_up_explained_peaks_and_trains_backbone():
    """Verify `L_gen` carries finite gradients into both `bb.spec_ll` and `bb.table.log_share`."""
    bb, bag = _toy_inputs(B_q=2, K=5, P=8, seed=53)
    spec_ll = bb.spec_ll.clone().detach().requires_grad_(True)
    log_share = bb.table.log_share.clone().detach().requires_grad_(True)
    bb_live = bb._replace(
        spec_ll=spec_ll,
        table=bb.table._replace(log_share=log_share),
        peak_evidence_offset=torch.full((bb.gate.shape[0],), 10.0),
    )
    S_all = bag.all_scan_valid.shape[1]
    inst_for_all = torch.zeros((2, 5, S_all), dtype=torch.int64)
    inst_for_all[0, 1, 0] = 0
    inst_for_all[1, 2, 0] = 1
    t_mask = truth_instance_mask(
        inst_for_all, bag.all_scan_valid, torch.tensor([1, 2]), torch.tensor([True, True]), bb.spec_ll.shape[0]
    )
    assert t_mask[0].item() and t_mask[1].item()

    rp = responsibilities(bb_live.table, bb_live.peak_w.shape[0], bb_live.row_state.shape[0])
    lph, phr, _do, pe = compute_inst_peak_arrays(bb_live, bb_live.table, rp)
    loss = generative_bilateral_loss(bb_live, lph, phr, pe, t_mask, lin_int_weight=0.5, missing_mass_weight=0.5)
    assert torch.isfinite(loss) and loss.item() != 0.0
    loss.backward()
    assert spec_ll.grad is not None and torch.isfinite(spec_ll.grad).all() and spec_ll.grad[t_mask].abs().sum() > 0
    assert (spec_ll.grad[~t_mask] == 0.0).all(), "L_gen must only supervise truth instances!"
    assert log_share.grad is not None and torch.isfinite(log_share.grad).all() and log_share.grad.abs().sum() > 0


def test_e2e_legacy_receipt_omits_default_flags():
    """New E2E defaults must not alter legacy signed optimizer receipts."""
    from casmi.isoformer import train_s3

    c0 = train_s3.Stage3TrainConfig()
    opt0 = train_s3._stage3_optimizer_config(c0)
    for key in (
        "frag_atom_bind", "frag_atom_mask", "mol_contrastive", "con_aux_weight",
        "gen_loss_weight", "gen_lin_weight", "gen_miss_weight",
    ):
        assert key not in opt0

    ce = train_s3.Stage3TrainConfig(
        unfreeze_backbone_mode="full", graph_adapter_layers=0, frag_atom_bind=False,
        frag_atom_mask=True, mol_contrastive=True, con_aux_weight=0.25, gen_loss_weight=0.04,
    )
    opte = train_s3._stage3_optimizer_config(ce)
    assert opte["frag_atom_bind"] is False
    assert opte["frag_atom_mask"] is True
    assert opte["mol_contrastive"] is True
    assert opte["con_aux_weight"] == 0.25
    assert opte["gen_loss_weight"] == 0.04
