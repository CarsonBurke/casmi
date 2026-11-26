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
        "frag_atom_bind", "frag_atom_mask", "mol_contrastive", "mol_contrastive_fp", "fp_sidecar",
        "con_aux_weight", "gen_loss_weight", "gen_lin_weight", "gen_miss_weight",
        "library_direct_gate_scale", "conserved_peak_mass",
    ):
        assert key not in opt0

    ce = train_s3.Stage3TrainConfig(
        unfreeze_backbone_mode="full", graph_adapter_layers=0, frag_atom_bind=False,
        frag_atom_mask=True, mol_contrastive=True, mol_contrastive_fp=True, fp_sidecar="/tmp/fp",
        con_aux_weight=0.25, gen_loss_weight=0.04, library_direct_gate_scale=5.0, conserved_peak_mass=True,
    )
    opte = train_s3._stage3_optimizer_config(ce)
    assert opte["frag_atom_bind"] is False
    assert opte["frag_atom_mask"] is True
    assert opte["mol_contrastive"] is True
    assert opte["mol_contrastive_fp"] is True
    assert opte["fp_sidecar"] == "/tmp/fp"
    assert opte["con_aux_weight"] == 0.25
    assert opte["gen_loss_weight"] == 0.04
    assert opte["library_direct_gate_scale"] == 5.0
    assert opte["conserved_peak_mass"] is True


def test_count_fp_sidecar_and_contrastive_fp_gradients_and_adamw(tmp_path):
    """Verify FpSidecar @njit gather, MolContrastiveHead(use_count_fp=True) zero-init parity, active_rows pass-through,
    live gradients into fp_emb, and AdamW (non-NorMuon) routing for fp_emb.weight."""
    import json

    import numpy as np

    from casmi.isoformer.fp_sidecar import FORMAT, FpSidecar
    from casmi.isoformer.loss import intensity_aux_loss
    from casmi.isoformer.train import hidden_matrices

    # Build a synthetic FpSidecar on disk (3 of 5 packed molecules populated, 2 missing)
    sc_dir = tmp_path / "fp"
    sc_dir.mkdir()
    np.save(sc_dir / "row_to_local.npy", np.array([0, -1, 1, 2, -1], dtype=np.int32))
    np.save(sc_dir / "fp_off.npy", np.array([0, 3, 5, 8], dtype=np.int64))
    np.save(sc_dir / "fp_idx.npy", np.array([10, 500, 7167, 42, 999, 7, 128, 4096], dtype=np.uint16))
    np.save(sc_dir / "fp_val.npy", np.array([1, 4, 2, 10, 1, 3, 2, 5], dtype=np.uint8))
    (sc_dir / "manifest.json").write_text(json.dumps({"format": FORMAT, "fp_dim": 7168}))

    sc = FpSidecar(sc_dir)
    # Verify pickle round-trip reopens read-only mmaps without copying arrays
    import pickle

    sc_rt = pickle.loads(pickle.dumps(sc))
    assert sc_rt.root == sc.root
    f_idx, f_val, f_off = sc_rt.gather(np.array([0, 1, 3, -1, 99], dtype=np.int64))
    assert f_off.tolist() == [0, 3, 3, 6, 6, 6]
    assert f_idx.tolist() == [10, 500, 7167, 7, 128, 4096]
    assert f_val.tolist() == [1, 4, 2, 3, 2, 5]

    bb, bag = _toy_inputs(B_q=2, K=4, P=8, seed=71)
    M = bb.glob.shape[0]
    mol_rows = np.array([0, 2, 3] * ((M + 2) // 3), dtype=np.int64)[:M]
    g_idx, g_val, g_off = sc.gather(mol_rows)
    bag_fp = bag._replace(
        fp_idx=torch.from_numpy(g_idx.astype(np.int32)),
        fp_val=torch.from_numpy(g_val),
        fp_off=torch.from_numpy(g_off),
    )

    from dataclasses import replace

    base_cfg = replace(_tiny_cfg(True), graph_adapter_layers=0, frag_atom_bind=False, use_absent_head=True)
    fp_cfg = replace(base_cfg, mol_contrastive=True, mol_contrastive_fp=True)
    torch.manual_seed(0)
    m_base = IsoFormer(base_cfg)
    torch.manual_seed(0)
    m_fp = IsoFormer(fp_cfg)
    m_base.eval()
    m_fp.eval()

    with torch.no_grad():
        o0 = m_base(bb, bag_fp)
        o1 = m_fp(bb, bag_fp)
        assert torch.allclose(o0.score, o1.score, atol=1e-5)
        assert torch.allclose(o0.z_absent, o1.z_absent, atol=1e-5)
        # Active-row compaction must NOT slice molecule-indexed fp_idx/fp_val/fp_off!
        o_comp = m_fp(bb, bag_fp, active_rows=torch.tensor([0], dtype=torch.long))
        assert torch.allclose(o_comp.s_con[0], o1.s_con[0], atol=1e-5)

    # Confirm fp_emb.weight is excluded from NorMuon hidden matrices AND gets explicit AdamW weight_decay >= 0.05
    from casmi.isoformer.train import TrainConfig, _optimizer_parts

    hid_ids = {id(p) for p in hidden_matrices(m_fp)}
    assert id(m_fp.mol_contrastive.fp_emb.weight) not in hid_ids
    _params, opts = _optimizer_parts(m_fp, None, {}, TrainConfig())
    fp_wd = [
        grp["weight_decay"]
        for opt in opts
        if isinstance(opt, torch.optim.AdamW)
        for grp in opt.param_groups
        if any(p is m_fp.mol_contrastive.fp_emb.weight for p in grp["params"])
    ]
    assert fp_wd == [0.05], f"Expected fp_emb.weight in AdamW with weight_decay=0.05, got {fp_wd}"

    # Confirm live finite gradients flow into fp_emb.weight AND fp_proj
    m_fp.train()
    _randomize_zero_inits(m_fp)
    m_fp.mol_contrastive.direct_con_scale.data.fill_(0.1)
    out_tr = m_fp(bb, bag_fp)
    tau_c = torch.exp(m_fp.mol_contrastive.log_tau_con.clamp(0.0, 3.5))
    l_con = intensity_aux_loss(
        out_tr.s_con, bag_fp.cand_valid, torch.tensor([1, 0]), torch.tensor([True, True]), torch.tensor([True, True]),
        tau_int=tau_c,
    )
    (out_tr.score.square().mean() + 0.25 * l_con).backward()
    assert m_fp.mol_contrastive.fp_emb.weight.grad is not None
    assert torch.isfinite(m_fp.mol_contrastive.fp_emb.weight.grad).all()
    assert m_fp.mol_contrastive.fp_emb.weight.grad.abs().sum() > 0


def test_conserved_peak_mass_and_library_gate_scale():
    """Verify conserved `retained_peak_mass` in L_gen & IntensityPhysics plus 5x `library_direct_gate_scale`."""
    from casmi.isoformer.intensity import compute_conserved_peak_mass
    from casmi.isoformer.library import LibraryDonorReadout

    bb, bag = _toy_inputs(B_q=2, K=4, P=8, seed=79)
    # Use a valid sub-probability log_share simplex (sum exp(log_share) <= 1.0 as Omni emits)
    log_share = (bb.table.log_share.clone().detach() - 3.5).requires_grad_(True)
    spec_ll = bb.spec_ll.clone().detach().requires_grad_(True)
    peak_mz = torch.linspace(100.0, 400.0, bb.peak_w.shape[0], dtype=torch.float64)
    bb_c = bb._replace(
        spec_ll=spec_ll,
        table=bb.table._replace(log_share=log_share),
        peak_mz=peak_mz,
        peak_evidence_offset=torch.full((bb.gate.shape[0],), 10.0),
    )
    pm = compute_conserved_peak_mass(bb_c, bb_c.table)
    assert pm is not None
    assert torch.isfinite(pm.divergence).all() and torch.isfinite(pm.missing).all()
    assert (pm.missing >= 0.0).all() and (pm.missing <= 1.0).all()

    t_mask = torch.ones(bb_c.spec_ll.shape[0], dtype=torch.bool)
    rp = responsibilities(bb_c.table, bb_c.peak_w.shape[0], bb_c.row_state.shape[0])
    lph, phr, _do, pe = compute_inst_peak_arrays(bb_c, bb_c.table, rp)
    loss = generative_bilateral_loss(bb_c, lph, phr, pe, t_mask, lin_int_weight=0.5, missing_mass_weight=0.5, conserved_pm=pm)
    assert torch.isfinite(loss)
    loss.backward()
    assert log_share.grad is not None and torch.isfinite(log_share.grad).all() and log_share.grad.abs().sum() > 0

    # Verify library_direct_gate_scale=5.0 leaves direct_fl_agg non-zero (Kaiming) while keeping step-0 gate exact 0.0
    lib5 = LibraryDonorReadout(64, flash_analog=True, direct_logit=True, direct_gate_scale=5.0)
    assert lib5.direct_fl_agg.weight.abs().sum() > 0
    assert (lib5.direct_gate[-1].weight == 0.0).all() and (lib5.direct_gate[-1].bias == 0.0).all()

    # Verify truth_instance_mask NEVER lets trailing False padding overwrite live truth instance 0!
    inst_for_all = torch.tensor([[[0, -1], [1, 2]], [[-1, -1], [3, -1]]], dtype=torch.long)
    all_scan_valid = torch.tensor([[True, False], [False, False]])
    m0 = truth_instance_mask(inst_for_all, all_scan_valid, torch.tensor([0, 1]), torch.tensor([True, False]), n_inst=5)
    assert m0.tolist() == [True, False, False, False, False], f"Instance 0 overwritten by padding: {m0.tolist()}"


def test_detach_ll_in_ce_and_differential_backbone_lr():
    """Verify detach_ll_in_ce blocks CE grads to all_scan_ll while keeping forward bit-exact & w_ll/rho_head live,
    and verify differential backbone_emission_lr_scale splits structure.encoder.mol vs emission/kinetic LRs."""
    from dataclasses import replace

    from casmi.isoformer.train import _optimizer_parts
    from casmi.isoformer.train_s3 import Stage3TrainConfig, _stage3_optimizer_config

    bb, bag = _toy_inputs(B_q=2, K=4, P=8, seed=83)
    base_cfg = replace(_tiny_cfg(True), graph_adapter_layers=0, frag_atom_bind=False)
    det_cfg = replace(base_cfg, detach_ll_in_ce=True)

    torch.manual_seed(0)
    m0 = IsoFormer(base_cfg)
    torch.manual_seed(0)
    m1 = IsoFormer(det_cfg)
    _randomize_zero_inits(m0)
    m1.load_state_dict(m0.state_dict())

    ll0 = bag.all_scan_ll.clone().detach().requires_grad_(True)
    ll1 = bag.all_scan_ll.clone().detach().requires_grad_(True)
    m0.train()
    m1.train()
    o0 = m0(bb, bag._replace(all_scan_ll=ll0))
    o1 = m1(bb, bag._replace(all_scan_ll=ll1))
    # Bit-exact forward parity
    assert torch.equal(o0.score.detach(), o1.score.detach())
    assert torch.equal(o0.ll_weighted.detach(), o1.ll_weighted.detach())

    o0.score.square().mean().backward()
    o1.score.square().mean().backward()
    assert ll0.grad is not None and ll0.grad.abs().sum() > 0
    assert ll1.grad is None, "detach_ll_in_ce=True must block discriminative gradients into bag.all_scan_ll"
    # w_ll_head and rho_head must STILL receive live gradients
    assert m1.w_ll_head[-1].weight.grad is not None and m1.w_ll_head[-1].weight.grad.abs().sum() > 0
    assert m1.rho_head.weight.grad is not None and m1.rho_head.weight.grad.abs().sum() > 0

    # Verify differential backbone_emission_lr_scale in _optimizer_parts
    class _StubBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mol_w = torch.nn.Parameter(torch.randn(8, 8))
            self.em_w = torch.nn.Parameter(torch.randn(8, 8))

        def param_sets(self):
            return {}

    stub = _StubBackbone()
    selected = {"structure.encoder.mol.layers.0.w": stub.mol_w, "emission.head.w": stub.em_w}
    cfg = Stage3TrainConfig(
        lr=1e-3,
        backbone_lr_scale=0.20,
        backbone_emission_lr_scale=0.03,
        detach_ll_in_ce=True,
    )
    _params, opts = _optimizer_parts(m1, stub, selected, cfg, scales={})
    lrs = {}
    for opt in opts:
        for grp in opt.param_groups:
            for p in grp["params"]:
                if p is stub.mol_w:
                    lrs["mol"] = grp["lr"]
                elif p is stub.em_w:
                    lrs["em"] = grp["lr"]
    assert abs(lrs["mol"] - 2e-4) < 1e-9, f"Expected mol LR 2e-4, got {lrs}"
    assert abs(lrs["em"] - 3e-5) < 1e-9, f"Expected emission LR 3e-5, got {lrs}"

    opt_cfg = _stage3_optimizer_config(cfg)
    assert opt_cfg["detach_ll_in_ce"] is True
    assert opt_cfg["backbone_emission_lr_scale"] == 0.03
    opt_def = _stage3_optimizer_config(Stage3TrainConfig())
    assert "detach_ll_in_ce" not in opt_def and "backbone_emission_lr_scale" not in opt_def


def test_spec_energy_physics_ce_dropout_and_soft_frag_mask():
    """Verify SpecEnergyPhysics step-0 parity, live gradients under all-NaN CE (H1 regime), ce_dropout=1.0
    exact parity with all-NaN CE, and frag_atom_mask_soft half-free-head initialization."""
    from dataclasses import replace

    from casmi.isoformer.train_s3 import Stage3TrainConfig, _stage3_optimizer_config

    bb, bag = _toy_inputs(B_q=2, K=4, P=8, seed=91)
    B_q, S_bag = bag.scan_valid.shape
    S_all = bag.all_scan_valid.shape[1]
    # Synthetic physical scan energies: scan 0 = low CE (high f_prec=0.8, high mean_rel_mz=0.95),
    # scan 1 = high CE (low f_prec=0.05, low mean_rel_mz=0.35, higher entropy).
    se = torch.zeros((B_q, S_bag, 4), dtype=torch.float32)
    se[:, 0] = torch.tensor([0.80, 0.95, 0.10, 0.30])
    if S_bag > 1:
        se[:, 1] = torch.tensor([0.05, 0.35, 0.25, 0.85])
    ase = torch.zeros((B_q, S_all, 4), dtype=torch.float32)
    ase[:, : min(S_all, S_bag)] = se[:, : min(S_all, S_bag)]
    bag_e = bag._replace(scan_energy=se, all_scan_energy=ase)

    base_cfg = replace(_tiny_cfg(True), graph_adapter_layers=0, frag_atom_bind=False)
    e_cfg = replace(base_cfg, spec_energy_physics=True, ce_dropout=1.0, frag_atom_mask=True, frag_atom_mask_soft=True)

    torch.manual_seed(0)
    m_base = IsoFormer(base_cfg)
    torch.manual_seed(0)
    m_e = IsoFormer(e_cfg)
    # Verify half of PeakAtomCross heads are free global (0/0) under frag_atom_mask_soft=True
    H = m_e.peak_atom.heads
    assert (m_e.peak_atom.frag_in_bias[H // 2 :] == 0.0).all()
    assert (m_e.peak_atom.frag_loss_bias[H // 2 :] == 0.0).all()
    assert m_e.peak_atom.frag_in_bias[0].item() == 1.5

    # Verify step-0 zero-init parity in eval mode (no ce_dropout, zero-init energy projections)
    m_base.eval()
    m_e.eval()
    # Align shared weights (peak_atom frag_in/loss_bias only fires when frag_prob is passed; here frag_prob=None)
    with torch.no_grad():
        for k, v in m_base.state_dict().items():
            if k in m_e.state_dict():
                m_e.state_dict()[k].copy_(v)
        o_base = m_base(bb, bag_e)
        o_e = m_e(bb, bag_e)
        assert torch.allclose(o_base.score, o_e.score, atol=1e-5)

    # Verify ce_dropout=1.0 in train mode matches explicit all-NaN CE bit-identically (with dropout=0)
    m_nodrop = IsoFormer(replace(e_cfg, dropout=0.0, ce_dropout=1.0))
    _randomize_zero_inits(m_nodrop)
    m_nodrop.train()
    nan_bag = bag_e._replace(
        ce=torch.full_like(bag_e.ce, float("nan")),
        scan_ce=torch.full_like(bag_e.scan_ce, float("nan")),
        all_scan_ce=torch.full_like(bag_e.all_scan_ce, float("nan")),
    )
    with torch.no_grad():
        o_drop = m_nodrop(bb, bag_e)
        o_nan = m_nodrop(bb, nan_bag)
        assert torch.allclose(o_drop.score, o_nan.score, atol=1e-5)

    # Verify live finite gradients flow into all 3 SpecEnergyPhysics projections under all-NaN CE (H1 regime!)
    out_nan = m_nodrop(bb, nan_bag)
    out_nan.score.square().mean().backward()
    for mod_name in ("peak_energy_proj", "scan_pair_energy_mlp", "scan_tok_energy_proj"):
        mod = getattr(m_nodrop, mod_name)
        g = mod[-1].weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, f"Dead grad in {mod_name}"

    opt = _stage3_optimizer_config(Stage3TrainConfig(spec_energy_physics=True, ce_dropout=0.5, frag_atom_mask_soft=True))
    assert opt["spec_energy_physics"] is True and opt["ce_dropout"] == 0.5 and opt["frag_atom_mask_soft"] is True
    opt0 = _stage3_optimizer_config(Stage3TrainConfig())
    assert "spec_energy_physics" not in opt0 and "ce_dropout" not in opt0 and "frag_atom_mask_soft" not in opt0


def test_contrastive_s2_loss_detached_tau_gauge():
    """Verify exact trainer S2 contrastive_s2_loss path (offdiag + truth_gauge with detached tau_c)."""
    from casmi.isoformer.loss import contrastive_s2_loss
    from casmi.omni.contracts import Units

    u = Units(
        k=torch.tensor([2, 2]),
        n=torch.tensor([4, 4]),
        truth=torch.tensor([[0, 1], [2, 3]]),
        mol=torch.arange(8).view(2, 4),
        member=torch.tensor([[True, True], [True, True]]),
        live=torch.ones((2, 2, 4), dtype=torch.bool),
        prior_den=torch.ones((2, 2, 4), dtype=torch.bool),
        logw=torch.zeros((2, 4)),
        query=torch.tensor([[0, 1], [2, 3]]),
    )
    torch.manual_seed(7)
    s_base = torch.randn(2, 2, 4)
    s0 = s_base.clone().requires_grad_(True)
    log_tau0 = torch.tensor(2.0, requires_grad=True)
    l0 = contrastive_s2_loss(s0, torch.exp(log_tau0), u, qce_weight=1.0, gauge_weight=0.0, truth_gauge_weight=0.0)
    l0.backward()

    s1 = s_base.clone().requires_grad_(True)
    log_tau1 = torch.tensor(2.0, requires_grad=True)
    l1 = contrastive_s2_loss(s1, torch.exp(log_tau1), u, qce_weight=1.0, gauge_weight=0.20, truth_gauge_weight=0.25)
    l1.backward()
    assert torch.isfinite(l1) and l1.item() > l0.item()
    # tau_c gradient must be IDENTICAL (gauge never crushes log_tau_con!) while s_con grad changes!
    assert torch.allclose(log_tau0.grad, log_tau1.grad, atol=1e-6)
    assert not torch.allclose(s0.grad, s1.grad)


def test_isoformer_loss_exposes_truth_gauge_and_matches_offdiag_gauge():
    from casmi.isoformer.loss import isoformer_loss, offdiag_gauge
    from casmi.omni.contracts import Units

    torch.manual_seed(0)
    U, K, C = 2, 2, 5
    s_con = torch.randn(U, K, C, requires_grad=True)
    log_tau = torch.tensor(1.2, requires_grad=True)
    tau = torch.exp(log_tau)
    live = torch.ones(U, K, C, dtype=torch.bool)
    member = torch.ones(U, K, dtype=torch.bool)
    truth = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    u = Units(
        k=torch.tensor([2, 2]),
        n=torch.tensor([C, C]),
        truth=truth,
        mol=torch.arange(U * C).view(U, C),
        member=member,
        live=live,
        prior_den=torch.ones(U, K, C, dtype=torch.bool),
        logw=torch.zeros(U, C),
        query=None,
    )

    lo_ce = isoformer_loss(
        torch.zeros_like(s_con), torch.ones_like(s_con), s_con * tau, u,
        qce_weight=0.5, gauge_weight=0.0, truth_gauge_weight=0.0,
    )
    s_g = s_con * tau.detach()
    og = offdiag_gauge(s_g.float(), u)
    denom = lo_ce.units.clamp(min=1).float()
    lo_g = isoformer_loss(
        torch.zeros_like(s_g), torch.ones_like(s_g), s_g, u,
        qce_weight=0.0, gauge_weight=0.2, truth_gauge_weight=0.25,
    )
    assert lo_g.truth_gauge is not None
    assert torch.allclose(lo_g.gauge, og["gauge"] / denom)
    assert torch.allclose(lo_g.truth_gauge, og["truth_gauge"] / denom)
    loss = lo_ce.total + 0.2 * (og["gauge"] / denom) + 0.25 * (og["truth_gauge"] / denom)
    loss.backward()
    assert s_con.grad is not None and torch.isfinite(s_con.grad).all()
    assert log_tau.grad is not None and torch.isfinite(log_tau.grad)


def test_wide_qbag_density_strip_dense_fp_omni_readout_and_scalar_lr():
    """Verify E2E v6 upgrades:
    1. Wide Q_bag (d_q > d_model, n_fourier=32, q_peak_mlp=True, q_strip_density=True) + dense-GEMM fp_hidden MLP.
    2. q_strip_density=True gives EXACT 0.0 sensitivity to raw_peaks, rank_frac, and log_rank.
    3. load_pretrained_qbag preserves bit-exact step-0 cosine (mol_proj[-1]==0) + qbag_l2_sp_loss + qbag_lr_scale.
    4. use_omni_readout=True preserves step-0 parity, active-row compaction exactness, and live grads.
    5. scalar_lr_mult=10.0 gives 10x AdamW LR to ALL tagged fusion scalars while keeping legacy optimizer config clean.
    """
    from dataclasses import replace

    from casmi.isoformer.train import _optimizer_parts
    from casmi.isoformer.train_s3 import Stage3TrainConfig, _joint_fit_parts, _stage3_optimizer_config

    bb, bag = _toy_inputs(B_q=2, K=4, P=8, seed=97)
    M = int(bb.n_mols.item())
    rng = torch.Generator().manual_seed(97)
    idx_list, val_list, off_list = [], [], [0]
    for _ in range(M):
        n = int(torch.randint(4, 12, (1,), generator=rng).item())
        idx_list.append(torch.randint(0, 7168, (n,), generator=rng, dtype=torch.int64))
        val_list.append(torch.randint(1, 5, (n,), generator=rng, dtype=torch.uint8))
        off_list.append(off_list[-1] + n)
    bag_fp = bag._replace(
        fp_idx=torch.cat(idx_list),
        fp_val=torch.cat(val_list),
        fp_off=torch.tensor(off_list, dtype=torch.int64),
    )
    bb_ro = bb._replace(omni_r_cell=torch.randn(2 * 4, generator=rng))

    v6_cfg = replace(
        _tiny_cfg(True),
        graph_adapter_layers=0,
        frag_atom_bind=False,
        use_absent_head=True,
        d_q=96,
        q_heads=4,
        q_ffn_mult=4,
        n_fourier=32,
        q_peak_mlp=True,
        q_strip_density=True,
        mol_contrastive=True,
        mol_contrastive_fp=True,
        d_con=64,
        fp_hidden=128,
        con_zero_init_mol=True,
        use_omni_readout=True,
        intensity_physics=True,
        library_analog=True,
        library_donor_readout=True,
        library_flash_analog=True,
        library_direct_logit=True,
        library_topology=True,
    )
    torch.manual_seed(0)
    m = IsoFormer(v6_cfg)
    m.eval()

    # 1. Density-strip exact invariance: wildly perturb raw_peaks, rank_frac, log_rank -> IDENTICAL Q_bag & s_con!
    bag_pert = bag_fp._replace(
        raw_peaks=bag_fp.raw_peaks * 50.0 + 100.0,
        rank_frac=torch.ones_like(bag_fp.rank_frac) * 0.99,
        log_rank=torch.ones_like(bag_fp.log_rank) * 4.5,
    )
    with torch.no_grad():
        o0 = m(bb_ro, bag_fp)
        o_p = m(bb_ro, bag_pert)
        assert torch.equal(o0.s_con, o_p.s_con), "q_strip_density=True leaked raw_peaks/rank_frac/log_rank into s_con!"
        # Also verify standalone encode_qbag_peaks + encode_spec + encode_fp matches IsoFormer s_con bit-exact!
        qp, qs, _, _, _ = m.encode_qbag_peaks(
            bag_fp.mz, bag_fp.pmz, bag_fp.w, bag_fp.valid, bag_fp.scan_idx,
            bag_fp.adduct, bag_fp.polarity, bag_fp.ce,
            bag_fp.scan_valid, bag_fp.scan_adduct, bag_fp.scan_polarity, bag_fp.scan_ce,
            scan_energy=bag_fp.scan_energy,
        )
        z_s, _ = m.mol_contrastive.encode_spec(qp, qs, bag_fp.valid)
        fp_d, _ = m.mol_contrastive.encode_fp(bag_fp.fp_idx, bag_fp.fp_val, bag_fp.fp_off, M)
        z_m = torch.nn.functional.normalize(fp_d, dim=-1, eps=1e-6)
        s_standalone = (z_s[:, None, :] * z_m[bag_fp.cand_mol]).sum(-1) * bag_fp.cand_valid.float()
        assert torch.allclose(s_standalone, o0.s_con, atol=1e-5), "mol_proj[-1]=0 must preserve exact FP contrastive cosine!"
        # Active-row compaction must preserve omni_r_cell & s_con exactly!
        m.omni_r_scale.data.fill_(0.7)
        o_full = m(bb_ro, bag_fp)
        o_comp = m(bb_ro, bag_fp, active_rows=torch.tensor([1], dtype=torch.long))
        assert torch.allclose(o_comp.score[1], o_full.score[1], atol=1e-5)
        assert torch.allclose(o_comp.s_con[1], o_full.s_con[1], atol=1e-5)

    # 2. load_pretrained_qbag + qbag_l2_sp_loss + scalar_lr_mult=10.0 + qbag_lr_scale=0.20
    m2 = IsoFormer(v6_cfg)
    loaded, missing = m2.load_pretrained_qbag(m.state_dict(), anchor=True, zero_init_mol=True)
    assert len(loaded) > 10 and not missing, f"Pretrained Q_bag load mismatch: loaded={len(loaded)}, missing={missing}"
    assert float(m2.qbag_l2_sp_loss().item()) == 0.0
    cfg_s3 = Stage3TrainConfig(
        lr=1e-3,
        init_qbag="dummy.pt",
        qbag_lr_scale=0.20,
        qbag_l2_sp_weight=1e-2,
        scalar_lr_mult=10.0,
        d_q=96,
        q_heads=4,
        q_ffn_mult=4,
        n_fourier=32,
        q_peak_mlp=True,
        q_strip_density=True,
        d_con=64,
        fp_hidden=128,
        use_omni_readout=True,
    )
    parts = _joint_fit_parts(cfg_s3, m2, None, None)
    param_lr = {id(p): grp["lr"] for opt in parts.opts for grp in opt.param_groups for p in grp["params"]}
    for p in (
        m2.mol_contrastive.direct_con_scale,
        m2.mol_contrastive.log_tau_con,
        m2.intensity_physics.direct_int_scale,
        m2.omni_r_scale,
        m2.library_topology.sites.weight,
        m2.library_donor.direct_gate[-1].bias,
    ):
        assert abs(param_lr[id(p)] - 1e-2) < 1e-9, f"Expected 10x scalar LR 1e-2, got {param_lr[id(p)]}"
    assert abs(param_lr[id(m2.q_ln.weight)] - 2e-4) < 1e-9, f"Expected 0.20x Q_bag LR 2e-4, got {param_lr[id(m2.q_ln.weight)]}"

    # 3. Live finite gradients through dense fp_mlp, omni_r_scale, omni_r_proj (after step-0 readout_head opens)
    m2.train()
    _randomize_zero_inits(m2)
    o_tr = m2(bb_ro, bag_fp)
    (o_tr.score.square().mean() + 0.1 * o_tr.s_con.square().mean()).backward()
    for name, p in [
        ("fp_mlp.0.weight", m2.mol_contrastive.fp_mlp[0].weight),
        ("omni_r_scale", m2.omni_r_scale),
        ("omni_r_proj[-1].weight", m2.omni_r_proj[-1].weight),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"Dead grad on {name}"

    # 4. Legacy optimizer config hygiene (default Stage3TrainConfig omits all new keys)
    opt_def = _stage3_optimizer_config(Stage3TrainConfig())
    for k in (
        "d_q", "n_fourier", "q_strip_density", "fp_hidden",
        "use_omni_readout", "omni_r_dropout", "init_qbag", "scalar_lr_mult",
    ):
        assert k not in opt_def, f"Legacy optimizer_config leaked default key {k}"
    opt_drop = _stage3_optimizer_config(Stage3TrainConfig(use_omni_readout=True, omni_r_dropout=0.5))
    assert opt_drop["omni_r_dropout"] == 0.5

    # 5. omni_r_dropout=1.0 zeroes BOTH omni_r_proj (including bias) and r_omni in train(), while eval() stays live
    drop_cfg = replace(v6_cfg, dropout=0.0, omni_r_dropout=1.0)
    torch.manual_seed(0)
    m_drop = IsoFormer(drop_cfg)
    _randomize_zero_inits(m_drop)
    m_drop.omni_r_scale.data.fill_(0.25)
    m_drop.train()
    with torch.no_grad():
        torch.manual_seed(123)
        o_dropped = m_drop(bb_ro, bag_fp)
        torch.manual_seed(123)
        o_none = m_drop(bb, bag_fp)
        assert torch.allclose(o_dropped.score, o_none.score, atol=1e-5), "omni_r_dropout=1.0 leaked omni_r in train()"
        assert torch.allclose(o_dropped.r_iso, o_none.r_iso, atol=1e-5)
    m_drop.eval()
    with torch.no_grad():
        o_eval_ro = m_drop(bb_ro, bag_fp)
        o_eval_none = m_drop(bb, bag_fp)
        assert (o_eval_ro.score - o_eval_none.score).abs().max() > 1e-3, "omni_r_dropout must NOT fire in eval()"


def test_decoupled_backbone_grad_clip_and_s2_accum_hygiene():
    """Verify backbone_max_grad_norm clips backbone independently so huge backbone spikes never starve IsoFormer."""
    from casmi.isoformer.train import EMA, _FitParts, _update
    from casmi.isoformer.train_s3 import Stage3TrainConfig, _stage3_optimizer_config

    # Legacy receipt hygiene
    opt0 = _stage3_optimizer_config(Stage3TrainConfig())
    for k in ("backbone_max_grad_norm", "s2_accum", "shuffle_s2"):
        assert k not in opt0
    opt1 = _stage3_optimizer_config(Stage3TrainConfig(backbone_max_grad_norm=0.5, s2_accum=2, shuffle_s2=True))
    assert opt1["backbone_max_grad_norm"] == 0.5 and opt1["s2_accum"] == 2 and opt1["shuffle_s2"] is True

    # Decoupled vs joint clipping: bb grad=100.0, iso grad=0.5
    def _run_step(bb_clip: float) -> tuple[float, float]:
        iso_p = torch.nn.Parameter(torch.zeros(4))
        bb_p = torch.nn.Parameter(torch.zeros(4))
        iso_p.grad = torch.full((4,), 0.25)  # norm = 0.5
        bb_p.grad = torch.full((4,), 50.0)   # norm = 100.0
        opt = torch.optim.SGD([iso_p, bb_p], lr=1.0)
        from casmi.training import device_lrs
        device_lrs([opt])
        parts = _FitParts(
            model=torch.nn.Linear(1, 1),
            backbone=None,
            params=[iso_p, bb_p],
            opts=[opt],
            selected={"structure.encoder.mol.w": bb_p},
            anchors=(),
            sha256=None,
        )
        ema = EMA(parts.params, decay=0.9)
        cfg = Stage3TrainConfig(lr=1.0, max_grad_norm=1.0, backbone_max_grad_norm=bb_clip)
        _update(parts, ema, cfg, 1.0, diagnostics=True)
        return float(iso_p.detach().norm()), float(bb_p.detach().norm())

    iso_joint, bb_joint = _run_step(0.0)
    iso_dec, bb_dec = _run_step(0.5)
    # Under joint clip: iso_p step was crushed ~100x to 0.005!
    assert iso_joint < 0.01
    # Under decoupled clip: iso_p takes its FULL uncrushed 0.5 step while bb_p is cleanly capped at 0.5!
    assert abs(iso_dec - 0.5) < 1e-5, f"Decoupled clip starved IsoFormer: {iso_dec}"
    assert abs(bb_dec - 0.5) < 1e-5, f"Decoupled clip failed to cap backbone at 0.5: {bb_dec}"


def test_pretrain_qbag_v2_dropout_sigreg_max_tau_and_csr_gather():
    """Verify fp_mlp_dropout, SIGReg isotropy loss, max_log_tau cap, and Numba decoy CSR gather."""
    import numpy as np

    from casmi.inverse.objectives import SIGReg
    from casmi.isoformer.contrastive import MolContrastiveHead
    from casmi.isoformer.pretrain_qbag import _gather_csr_numba, compute_pretrain_loss

    # 1. fp_mlp_dropout=0 keeps exact 7-layer legacy Sequential; >0 inserts 2 Dropout layers cleanly
    h0 = MolContrastiveHead(64, 64, d_con=32, use_count_fp=True, fp_hidden=64, fp_mlp_dropout=0.0)
    h1 = MolContrastiveHead(64, 64, d_con=32, use_count_fp=True, fp_hidden=64, fp_mlp_dropout=0.15)
    assert len(h0.fp_mlp) == 7 and len(h1.fp_mlp) == 9

    # 2. _gather_csr_numba exactness
    off = np.array([0, 2, 2, 5], dtype=np.int64)
    idx = np.array([3, 9, 1, 4, 7], dtype=np.uint16)
    val = np.array([2, 1, 5, 3, 2], dtype=np.uint8)
    g_idx, g_val, g_off = _gather_csr_numba(np.array([2, 1, 0], dtype=np.int64), off, idx, val)
    assert g_off.tolist() == [0, 3, 3, 5]
    assert g_idx.tolist() == [1, 4, 7, 3, 9]
    assert g_val.tolist() == [5, 3, 2, 2, 1]

    # 3. compute_pretrain_loss with csls_alpha=0.0, SIGReg, and max_log_tau=3.2
    torch.manual_seed(0)
    raw_s = torch.randn(8, 32, requires_grad=True)
    raw_m = torch.randn(16, 32, requires_grad=True)
    z_s = torch.nn.functional.normalize(raw_s, dim=-1)
    z_m = torch.nn.functional.normalize(raw_m, dim=-1)
    log_tau = torch.tensor(5.0, requires_grad=True)  # above max_log_tau=3.2
    pg = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    ph = torch.arange(8)
    mg = torch.cat([pg, pg])
    mh = torch.arange(16)
    loss, stats = compute_pretrain_loss(
        z_s, raw_s, z_m, log_tau, pg, ph, mg, mh,
        csls_alpha=0.0, iso_weight=0.5, gauge_weight=0.25,
        max_log_tau=3.2, raw_mol=raw_m, sigreg=SIGReg(slices=16), sigreg_weight=0.05,
        bit_head=None, bit_weight=0.0,
    )
    assert torch.isfinite(loss)
    assert abs(float(stats["tau"].item()) - float(torch.exp(torch.tensor(3.2)).item())) < 1e-3
    assert float(stats["sig"].item()) > 0.0
    loss.backward()
    assert raw_s.grad is not None and raw_m.grad is not None and torch.isfinite(raw_s.grad).all()
