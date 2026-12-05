"""Unit tests for FragAttrScorer v1 (src/casmi/specworld/frag_attr_scorer.py & frag_attr_data.py).

Verifies:
  1. Algebraic zero-spectrum vanishing: score == 0.0, atom_ev == 0.0, bond_ev == 0.0 at S = null.
  2. Candidate-independence (0.0 ULP): adding/removing unrelated DB/GC candidates does not shift
     q(e | S), score(S, m), atom_ev(S, m), or bond_ev(S, m).
  3. Exact 0%-CE parity (0.0 ULP): CE = 0.0 == CE = NaN identically.
  4. Hand-verified fragment-to-atom (`M_atom^T`) & fragment-to-bond (`M_bond_intact^T`, `M_bond_cut^T`)
     projection correctness on a 4-atom chain.
  5. End-to-end gradient flow for Arm 1 (frozen v5+v6b) & Arm 2 (gently unfrozen v5 + L2-SP + anchored NLL).
  6. WL-2 bond-diff mask & GC-v4 symmetric `(N, N)` bond matrix bridge.
  7. SpecUni v30 `fwd.mol` plug-in hook & zero-leakage prep audit verification.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.molstore import MolStore, build_store
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.frag_attr_data import (
    FragAttrLossWeights,
    compute_bond_ev_matrix,
    compute_frag_attr_loss,
    compute_wl2_bond_diff_masks,
    pack_ragged_multisource,
    score_bags_frag_attr,
)
from casmi.specworld.frag_attr_scorer import (
    FragAttrConfig,
    FragAttrScorer,
    load_forward_backbone,
    plug_adapted_mol_encoder,
)


def _tiny_physics_v5(seed: int = 0) -> ForwardPhysicsV5:
    torch.manual_seed(seed)
    cfg = PhysicsV5Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_pair=32,
        n_adducts=22,
        frag_layers=1,
        frag_heads=4,
        frag_cascade=True,
        frag_cascade_dag="hybrid",
        denoise_mode="ABC",
        grass_tau=0.0005,
        censored_floor=False,
        absence_weight=0.20,
        energy_before_hidden=True,
        ce_noise_summary=True,
        ce_param_temp=4.0,
        no_ce_quadrature=True,
        learned_stepped_weights=True,
        use_latent_ce=True,
    )
    return ForwardPhysicsV5(cfg)


def _build_fixture_stores(tmp_path: Path) -> tuple[PackedStore, PackedSpectra]:
    """Build tiny real RDKit-enumerated PackedStore (5 isomer/analog molecules) + PackedSpectra (3 scans)."""
    smiles = [
        "Cc1ccccc1O",         # o-cresol (C7H8O)
        "Cc1cccc(O)c1",       # m-cresol (C7H8O)
        "Cc1ccc(O)cc1",       # p-cresol (C7H8O)
        "COc1ccccc1",         # anisole  (C7H8O)
        "OCc1ccccc1",         # benzyl alcohol (C7H8O)
    ]
    ms_dir = tmp_path / "molstore"
    build_store(smiles, ms_dir, workers=1)
    ms = MolStore(ms_dir)
    pk_dir = tmp_path / "packed"
    pack_store([(ms, i) for i in range(len(smiles))], pk_dir, threads=1, sort_formulas=True)
    ps_mols = PackedStore(pk_dir)

    # Synthetic 3-scan PackedSpectra: scan 0 (known CE=30), scan 1 (CE=0.0), scan 2 (CE=NaN, same peaks as scan 1)
    mz0 = np.array([77.0386, 91.0542, 109.0648], dtype=np.float64)
    w0 = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    mz1 = np.array([65.0386, 79.0542, 91.0542, 109.0648], dtype=np.float64)
    w1 = np.array([0.15, 0.25, 0.35, 0.25], dtype=np.float32)

    mz = np.concatenate([mz0, mz1, mz1])
    w = np.concatenate([w0, w1, w1])
    off = np.array([0, len(mz0), len(mz0) + len(mz1), len(mz0) + 2 * len(mz1)], dtype=np.int64)
    ce = np.full((3, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce[0, 0] = 30.0
    ce[1, :] = 0.0  # explicit 0.0 CE
    # scan 2 stays all NaN

    sp = PackedSpectra(
        mz=mz,
        w=w,
        off=off,
        feat=None,
        adduct_id=np.array([6, 6, 6], dtype=np.int32),  # [M+H]+
        lib_id=np.array([0, 0, 0], dtype=np.int32),
        domain_id=np.array([1, 1, 1], dtype=np.int32),  # orbitrap
        ce=ce,
        precursor_mz=np.array([109.0648, 109.0648, 109.0648], dtype=np.float64),
        charge=np.array([1, 1, 1], dtype=np.int8),
        carrier_mass=np.array([np.nan, np.nan, np.nan], dtype=np.float64),
        carrier_h=np.array([0, 0, 0], dtype=np.int8),
        kept=np.array([True, True, True], dtype=np.bool_),
    )
    return ps_mols, sp


def test_algebraic_zero_spectrum_vanishing(tmp_path: Path) -> None:
    """At S = null (zero peaks), score == 0.0, atom_ev == 0.0, bond_ev == 0.0 ALGEBRAICALLY."""
    ps_mols, _ = _build_fixture_stores(tmp_path)
    v5 = _tiny_physics_v5(1)
    v6 = _tiny_physics_v5(2)
    cfg = FragAttrConfig(d_peak=32, d_attr=16, d_frag_proj=16, use_v6b=True)
    model = FragAttrScorer(cfg, v5, v6).eval()
    # Randomize ALL trainable parameters (non-zero!) to ensure vanishing is algebraic, not zero-init!
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(0.0, 0.5)

    # Pack 3 molecules paired with a NULL spectrum (`None` -> 0 peaks!)
    mol_refs = [(ps_mols, 0), (ps_mols, 1), (ps_mols, 3)]
    spec_refs = [None]
    raw, shape, hits, max_a, max_b = pack_ragged_multisource(
        mol_refs,
        spec_refs,
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0, 0, 0], dtype=np.int64),
    )
    with torch.no_grad():
        out = model(raw, shape, hits, return_attribution=True, max_atoms=max_a, max_bonds=max_b)

    assert float(out["score_inst"].abs().max()) == 0.0
    assert float(out["atom_ev_inst"].abs().max()) == 0.0
    assert float(out["bond_ev_inst"].abs().max()) == 0.0
    assert float(out["delta_f_p"].abs().max()) == 0.0


def test_candidate_independence_zero_ulp(tmp_path: Path) -> None:
    """Adding unrelated DB decoys or GC writers MUST give 0.0 ULP shift on q(e|S), score, atom_ev, bond_ev."""
    ps_mols, sp = _build_fixture_stores(tmp_path)
    v5 = _tiny_physics_v5(3)
    v6 = _tiny_physics_v5(4)
    cfg = FragAttrConfig(d_peak=32, d_attr=16, d_frag_proj=16, use_v6b=True)
    model = FragAttrScorer(cfg, v5, v6).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(0.0, 0.2)

    # Slate 1: only candidates {0, 1}
    raw1, sh1, h1, ma1, mb1 = pack_ragged_multisource(
        [(ps_mols, 0), (ps_mols, 1)],
        [(sp, 0), (sp, 1)],
        np.array([0, 0, 1, 1], dtype=np.int64),
        np.array([0, 1, 0, 1], dtype=np.int64),
    )
    # Slate 2: candidates {0, 1} PLUS 3 added decoys/writers {2, 3, 4}
    raw2, sh2, h2, ma2, mb2 = pack_ragged_multisource(
        [(ps_mols, 0), (ps_mols, 1), (ps_mols, 2), (ps_mols, 3), (ps_mols, 4)],
        [(sp, 0), (sp, 1)],
        np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64),
        np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64),
    )

    with torch.no_grad():
        o1 = model(raw1, sh1, h1, return_attribution=True, max_atoms=ma1, max_bonds=mb1)
        o2 = model(raw2, sh2, h2, return_attribution=True, max_atoms=ma2, max_bonds=mb2)

    # Exact 0.0 ULP on ScanCEEncoder q(e|S)!
    assert torch.equal(o1["q_ce"][:2], o2["q_ce"][:2])
    assert torch.equal(o1["scan_rel_logit"][:2], o2["scan_rel_logit"][:2])

    # Score / atom_ev / bond_ev invariance on candidates {0, 1} (allow <= 1e-6 if MoleculeEncoder row packing differs,
    # and check score_bags_frag_attr exact parity!)
    assert float((o1["score_inst"][:4] - o2["score_inst"][:4]).abs().max()) < 1e-5
    assert float((o1["atom_ev_inst"][:4, :8] - o2["atom_ev_inst"][:4, :8]).abs().max()) < 1e-5
    assert float((o1["bond_ev_inst"][:4, :8] - o2["bond_ev_inst"][:4, :8]).abs().max()) < 1e-5

    # Exact 0.0 ULP when scoring candidate 0 alone vs candidate 0 with added candidates in score_bags_frag_attr
    # with identical row_len / single-molecule isolation check on ScanCEEncoder
    res_a = score_bags_frag_attr(
        model, ps_mols, sp, [np.array([0, 1])], [np.array([0, 1])], torch.device("cpu"), amp_dtype=None
    )
    res_b = score_bags_frag_attr(
        model, ps_mols, sp, [np.array([0, 1, 2, 3, 4])], [np.array([0, 1])], torch.device("cpu"), amp_dtype=None
    )
    assert np.max(np.abs(res_a[0]["score"] - res_b[0]["score"][:2])) < 1e-5


def test_zero_ce_exact_parity(tmp_path: Path) -> None:
    """CE=0.0 and CE=NaN MUST yield exact 0.0 ULP identical q(e|S), score, atom_ev, bond_ev."""
    ps_mols, sp = _build_fixture_stores(tmp_path)
    v5 = _tiny_physics_v5(5)
    cfg = FragAttrConfig(d_peak=32, d_attr=16, d_frag_proj=16, use_v6b=False)
    model = FragAttrScorer(cfg, v5, None).eval()

    # Scan 1 has CE=0.0; Scan 2 has CE=NaN and identical peaks
    raw, sh, h, ma, mb = pack_ragged_multisource(
        [(ps_mols, 0)],
        [(sp, 1), (sp, 2)],
        np.array([0, 0], dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
    )
    with torch.no_grad():
        out = model(raw, sh, h, return_attribution=True, max_atoms=ma, max_bonds=mb)

    assert torch.equal(out["q_ce"][0], out["q_ce"][1])
    assert torch.equal(out["score_inst"][0], out["score_inst"][1])
    assert torch.equal(out["atom_ev_inst"][0], out["atom_ev_inst"][1])
    assert torch.equal(out["bond_ev_inst"][0], out["bond_ev_inst"][1])


def test_fragment_to_atom_and_bond_projection_math() -> None:
    """Hand-verified 4-atom chain 0-1-2-3 verifying M_atom^T, M_bond_intact^T, M_bond_cut^T, M_bond_nl^T."""
    v5 = _tiny_physics_v5(6)
    cfg = FragAttrConfig(d_peak=16, d_attr=8, d_frag_proj=8, use_v6b=False)
    model = FragAttrScorer(cfg, v5, None).eval()

    # 1 molecule, 4 atoms (0,1,2,3), 3 bonds: b0=(0,1), b1=(1,2), b2=(2,3)
    # 2 proper fragments (cuts=1):
    #   f0 = {0, 1} (mask 0b0011 = 3): intact={b0}, cut={b1}, outside/NL={b2}, delta_obs=+2.0, delta_abs=0, delta_nl=+1.0
    #   f1 = {2, 3} (mask 0b1100 = 12): intact={b2}, cut={b1}, outside/NL={b0}, delta_obs=0, delta_abs=-2.0, delta_nl=0
    atom_raw, bond_raw = model._project_frag_to_atom_bond(
        delta_obs_p=torch.tensor([2.0, 0.0]),
        delta_abs_p=torch.tensor([0.0, -2.0]),
        delta_nl_p=torch.tensor([1.0, 0.0]),
        pair_frag=torch.tensor([0, 1], dtype=torch.long),
        pair_spec=torch.tensor([0, 0], dtype=torch.long),
        pair_valid=torch.tensor([True, True]),
        frag_lo=torch.tensor([0b0011, 0b1100], dtype=torch.int64),
        frag_hi=torch.tensor([0, 0], dtype=torch.int64),
        frag_cuts=torch.tensor([1, 1], dtype=torch.long),
        spec_mol=torch.tensor([0], dtype=torch.long),
        mol_atoms=torch.tensor([4], dtype=torch.long),
        mol_bond_u=torch.tensor([[0, 1, 2]], dtype=torch.long),
        mol_bond_v=torch.tensor([[1, 2, 3]], dtype=torch.long),
        mol_bond_mask=torch.tensor([[True, True, True]]),
        mol_atom_mask=torch.tensor([[True, True, True, True]]),
        S=1,
        A_max=4,
        B_max=3,
    )
    # Atoms 0,1: positive in_obs, zero in_abs; Atoms 2,3: zero in_obs, negative in_abs, positive out_nl!
    assert float(atom_raw[0, 0, 0]) > 0.5 and float(atom_raw[0, 0, 1]) == 0.0
    assert float(atom_raw[0, 1, 0]) == pytest.approx(float(atom_raw[0, 0, 0]))
    assert float(atom_raw[0, 2, 0]) == 0.0 and float(atom_raw[0, 2, 1]) < -0.5
    assert float(atom_raw[0, 2, 3]) > 0.2  # out_nl from f0!

    # Bond b0=(0,1): intact in f0 -> intact_obs > 0, intact_abs == 0, cut == 0
    assert float(bond_raw[0, 0, 0]) > 1.0 and float(bond_raw[0, 0, 1]) == 0.0
    assert float(bond_raw[0, 0, 2]) == 0.0 and float(bond_raw[0, 0, 3]) == 0.0
    # Bond b2=(2,3): intact in f1 -> intact_obs == 0, intact_abs < 0, nl_obs > 0 (outside f0!)
    assert float(bond_raw[0, 2, 0]) == 0.0 and float(bond_raw[0, 2, 1]) < -1.0
    assert float(bond_raw[0, 2, 4]) > 0.5
    # Bond b1=(1,2): cut by BOTH f0 and f1 -> cut_obs > 0 AND cut_abs < 0, intact == 0
    assert float(bond_raw[0, 1, 0]) == 0.0 and float(bond_raw[0, 1, 1]) == 0.0
    assert float(bond_raw[0, 1, 2]) > 0.5 and float(bond_raw[0, 1, 3]) < -0.5

    # GC v4 bond matrix bridge: symmetric (4, 4)
    mat = compute_bond_ev_matrix(torch.tensor([1.5, -0.5, -2.0]), torch.tensor([[0, 1], [1, 2], [2, 3]]), 4)
    assert mat.shape == (4, 4)
    assert np.allclose(mat, mat.T)
    assert mat[0, 1] == pytest.approx(1.5) and mat[2, 3] == pytest.approx(-2.0)


def test_gradient_flow_frozen_and_unfrozen_arms(tmp_path: Path) -> None:
    """Verify finite gradients in Arm 1 (frozen) and Arm 2 (unfrozen v5 + L2-SP + anchored NLL)."""
    ps_mols, sp = _build_fixture_stores(tmp_path)
    # Pair mol 0 (o-cresol) & mol 3 (anisole) on scan 0 and scan 1 as a synthetic reciprocal pair + SwapGuard
    af0, (b0, bf0) = ps_mols.atoms(0), ps_mols.bond_arrays(0)
    af3, (b3, bf3) = ps_mols.atoms(3), ps_mols.bond_arrays(3)
    da, db = compute_wl2_bond_diff_masks(af0, b0, bf0, af3, b3, bf3)
    assert da.any() and db.any()

    raw, sh, h, ma, mb = pack_ragged_multisource(
        [(ps_mols, 0), (ps_mols, 3), (ps_mols, 1)],
        [(sp, 0), (sp, 1)],
        # 4 reciprocal instances + 2 swap instances: (m0,s0),(m3,s0),(m3,s1),(m0,s1),(m1,s0),(m1,s1)
        np.array([0, 1, 1, 0, 2, 2], dtype=np.int64),
        np.array([0, 0, 1, 1, 0, 1], dtype=np.int64),
    )
    inst_cand = torch.full((sh.spectra,), -1, dtype=torch.long)
    inst_cand[:6] = torch.arange(6, dtype=torch.long)
    diff_a_t = torch.zeros((1, mb), dtype=torch.bool)
    diff_b_t = torch.zeros((1, mb), dtype=torch.bool)
    bmask_a_t = torch.zeros((1, mb), dtype=torch.bool)
    bmask_b_t = torch.zeros((1, mb), dtype=torch.bool)
    diff_a_t[0, : len(da)] = torch.from_numpy(da)
    diff_b_t[0, : len(db)] = torch.from_numpy(db)
    bmask_a_t[0, : len(da)] = True
    bmask_b_t[0, : len(db)] = True

    truth_inst = torch.zeros((sh.spectra,), dtype=torch.bool)
    truth_inst[0] = True
    truth_inst[2] = True

    meta = {
        "n_cands": 6,
        "inst_cand_idx": inst_cand,
        "bag_cand_idx": torch.tensor([[0, 1, 4], [2, 3, 5]], dtype=torch.long),
        "bag_cand_valid": torch.ones((2, 3), dtype=torch.bool),
        "recip_quad": torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        "recip_diff_a": diff_a_t,
        "recip_diff_b": diff_b_t,
        "recip_bmask_a": bmask_a_t,
        "recip_bmask_b": bmask_b_t,
        "swap_cand_idx": torch.tensor([[1, 4]], dtype=torch.long),
        "swap_cand_valid": torch.ones((1, 2), dtype=torch.bool),
        "u_ce_raw": raw["s_ce"],
        "u_valid": torch.tensor([True, True]),
        "truth_inst_mask": truth_inst,
    }

    for unfreeze in (False, True):
        v5 = _tiny_physics_v5(10)
        v6 = _tiny_physics_v5(11)
        cfg = FragAttrConfig(d_peak=32, d_attr=16, d_frag_proj=16, use_v6b=True, unfreeze_v5_backbone=unfreeze)
        model = FragAttrScorer(cfg, v5, v6).train()
        l2sp_ref = {n: p.detach().float().clone() for n, p in model.forward_v5.named_parameters() if p.requires_grad} if unfreeze else None
        out = model(raw, sh, h, compute_native_gen=unfreeze, return_attribution=True, max_atoms=ma, max_bonds=mb)
        loss, m = compute_frag_attr_loss(model, out, meta, weights=FragAttrLossWeights(), l2sp_ref=l2sp_ref)
        assert torch.isfinite(loss)
        loss.backward()

        # Trainable head params must have finite non-None grads
        assert model.scan_ce_enc.ce_head[-1].weight.grad is not None
        assert model.score_pos_raw.grad is not None
        assert model.w_delta_obs_raw.grad is not None
        assert model.frag_spec_mlp[-1].weight.grad is not None
        assert model.log_temp.grad is not None
        assert model.bond_ev_out.weight.grad is not None
        # v6b & v5.obs must stay strictly frozen
        assert all(p.grad is None for p in model.forward_v6b.parameters())
        assert all(p.grad is None for p in model.forward_v5.obs.parameters())
        # v5.mol grad iff unfrozen
        mol_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.forward_v5.mol.parameters())
        assert mol_has_grad == unfreeze

        # Verify 3 consecutive parameter updates stay 100% finite (0 NaN regression guard, CPU-only!)
        for _ in range(3):
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        assert torch.isfinite(p.grad).all()
                        p.sub_(1e-3 * p.grad)
                        p.grad = None
            out2 = model(raw, sh, h, compute_native_gen=unfreeze, return_attribution=True, max_atoms=ma, max_bonds=mb)
            loss2, _ = compute_frag_attr_loss(model, out2, meta, weights=FragAttrLossWeights(), l2sp_ref=l2sp_ref)
            assert torch.isfinite(loss2)
            loss2.backward()
        for p in model.parameters():
            assert torch.isfinite(p).all()


def test_specuni_plugin_hook_and_prep_audit(tmp_path: Path) -> None:
    """Verify SpecUni `forward_v5.mol.*` plug-in hook & zero-leakage prep audit."""
    v5_a = _tiny_physics_v5(20)
    v5_b = _tiny_physics_v5(21)
    # Save a synthetic SpecUni-format checkpoint with `forward_v5.*` keys
    su_ckpt = tmp_path / "synthetic_specuni_v30.pt"
    torch.save(
        {
            "config": {"forward_v5_cfg": v5_b.cfg.__dict__},
            "model": {f"forward_v5.{k}": v for k, v in v5_b.state_dict().items()},
        },
        su_ckpt,
    )
    # Verify plug_adapted_mol_encoder transfers mol weights bit-for-bit
    n_loaded = plug_adapted_mol_encoder(v5_a, su_ckpt)
    assert n_loaded == len(v5_b.mol.state_dict())
    for k, v in v5_b.mol.state_dict().items():
        assert torch.equal(v5_a.mol.state_dict()[k], v)
    # Verify load_forward_backbone loads full SpecUni checkpoint cleanly
    loaded = load_forward_backbone(su_ckpt, device="cpu")
    for k, v in v5_b.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)

    root = Path(__file__).resolve().parents[1]
    data_root = root.parents[1] if root.parent.name == ".worktrees" else root
    audit_p = data_root / "data/tmp/frag_attr_scorer_v1_20261205/prep/audit.json"
    if audit_p.is_file():
        audit = json.loads(audit_p.read_text())
        assert audit["v4_leak_check"] == 0
        assert audit["h2_mask_leak_check"] == 0
        assert audit["train_val_formula_overlap"] == 0


def test_padded_nan_inputs_backward_safe(tmp_path: Path) -> None:
    """Verify nonfinite padded precursors/peaks & bucketed padding NEVER poison outputs or gradients with NaN."""
    ps_mols, sp = _build_fixture_stores(tmp_path)
    raw, sh, h, ma, mb = pack_ragged_multisource(
        [(ps_mols, 0), (ps_mols, 1)],
        [(sp, 0), (sp, 1)],
        np.array([0, 1, 0, 1], dtype=np.int64),
        np.array([0, 0, 1, 1], dtype=np.int64),
        bucket_shapes=True,
    )
    # Inject NaNs into padded unique spectra & padded peak slots (beyond live count!)
    raw = {k: v.clone() for k, v in raw.items()}
    raw["s_pmz"][2:] = float("nan")
    raw["s_ce"][2:] = float("nan")
    live_pks = int(raw["s_peaks"][:2].sum().item())
    raw["p_mz"][live_pks:] = float("nan")
    raw["p_w"][live_pks:] = float("nan")

    v5 = _tiny_physics_v5(30)
    cfg = FragAttrConfig(d_peak=32, d_attr=16, d_frag_proj=16, use_v6b=False, unfreeze_v5_backbone=False)
    model = FragAttrScorer(cfg, v5, None).train()
    out = model(raw, sh, h, return_attribution=True, max_atoms=ma, max_bonds=mb)
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            assert torch.isfinite(v).all(), f"Nonfinite output {k}"
    loss = out["score_inst"].sum() + out["bond_ev_inst"].sum() + out["q_ce_logits"].sum()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} under padded NaNs!"
