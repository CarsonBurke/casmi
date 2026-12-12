"""Unit tests for `SpecUni v35-Unfrozen-PeakXAttn` (PeakAtomCrossAttnV2, unfrozen GNN LRs, shared-scan CE fix, l_shuf_batch_var)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from casmi.specuni.config import SpecUniConfig  # noqa: E402
from casmi.specuni.data import _sample_ce_drop_mask, make_perm_bags  # noqa: E402
from casmi.specuni.losses import build_specuni_param_groups, compute_specuni_loss  # noqa: E402
from casmi.specuni.model import PeakAtomCrossAttnV2, SpecUni, SpecUniOut  # noqa: E402


def test_peak_atom_xattn_v2_zero_ulp_perm_invariance_and_grad_flow() -> None:
    torch.manual_seed(42)
    mod = PeakAtomCrossAttnV2(
        d_mol=32, d_spec=48, d_cross=32, d_duel=24, d_ap=32, n_layers=2, n_heads=4, topk=12, dropout=0.0
    ).eval()

    B, C, A, P, N_mol = 2, 8, 16, 20, 12
    mol_atoms = torch.randn(N_mol, A, 32, requires_grad=True)
    mol_atom_valid = torch.ones(N_mol, A, dtype=torch.bool)
    mol_atom_valid[:, 12:] = False
    qp = torch.randn(B, P, 48)
    peak_mz = torch.rand(B, P) * 300.0 + 50.0
    precursor_mz = torch.tensor([400.0, 380.0])[:, None].expand(B, P)
    w = torch.rand(B, P)
    peak_valid = torch.ones(B, P, dtype=torch.bool)
    peak_valid[:, 15:] = False
    resp_p = torch.rand(B, C, P)
    supp_p = (resp_p > 0.5).float()
    cand_mol = torch.randint(0, N_mol, (B, C))
    cand_valid = torch.ones(B, C, dtype=torch.bool)
    cand_valid[1, 6:] = False

    perm = torch.randperm(C)
    dh1, dz1 = mod(
        mol_atoms=mol_atoms, mol_atom_valid=mol_atom_valid, qp=qp, peak_mz=peak_mz,
        precursor_mz=precursor_mz, w=w, peak_valid=peak_valid, resp_p=resp_p, supp_p=supp_p,
        cand_mol=cand_mol, cand_valid=cand_valid,
    )
    dh2, dz2 = mod(
        mol_atoms=mol_atoms, mol_atom_valid=mol_atom_valid, qp=qp, peak_mz=peak_mz,
        precursor_mz=precursor_mz, w=w, peak_valid=peak_valid,
        resp_p=resp_p[:, perm], supp_p=supp_p[:, perm],
        cand_mol=cand_mol[:, perm], cand_valid=cand_valid[:, perm],
    )
    # Exact 0.0 ULP candidate-permutation equivariance
    assert torch.equal(dh1[:, perm], dh2)
    assert torch.equal(dz1[:, perm], dz2)
    assert torch.equal(dh1[1, 6:], torch.zeros_like(dh1[1, 6:]))
    assert torch.equal(dz1[1, 6:], torch.zeros_like(dz1[1, 6:]))

    # Zero-peak safety (exact 0 output when no valid peaks)
    dh0, dz0 = mod(
        mol_atoms=mol_atoms, mol_atom_valid=mol_atom_valid, qp=qp, peak_mz=peak_mz,
        precursor_mz=precursor_mz, w=w, peak_valid=torch.zeros_like(peak_valid), resp_p=resp_p, supp_p=supp_p,
        cand_mol=cand_mol, cand_valid=cand_valid,
    )
    assert torch.equal(dh0, torch.zeros_like(dh0))
    assert torch.equal(dz0, torch.zeros_like(dz0))

    # Backward gradient flow into BOTH mol_atoms (unfrozen GNN) and PeakAtomCrossAttnV2 params
    loss = dh1.square().sum() + dz1.square().sum()
    loss.backward()
    assert mol_atoms.grad is not None and float(mol_atoms.grad.abs().max()) > 1e-6
    assert mod.res_gate_h.grad is not None and float(mod.res_gate_h.grad.abs().max()) > 1e-6
    assert mod.res_gate_duel.grad is not None and float(mod.res_gate_duel.grad.abs().max()) > 1e-6
    assert mod.unexpl_v_projs[0].weight.grad is not None and float(mod.unexpl_v_projs[0].weight.grad.abs().max()) > 1e-6


def test_shared_scan_ce_drop_deduplication_exact_rate() -> None:
    torch.manual_seed(20261207)
    # Every unique scan is shared across 2 right bags! Legacy OR would give ~66.9%; deduplicated gives ~42.5%
    n_unique = 4000
    B_r = 2000
    S_max = 4
    scans_a = torch.arange(n_unique, dtype=torch.long).view(B_r // 2, S_max)
    bag_scans = torch.cat([scans_a, scans_a], dim=0)  # (B_r, S_max) with every scan shared by 2 bags
    bag_s_valid = torch.ones((B_r, S_max), dtype=torch.bool)

    drop_u = _sample_ce_drop_mask(
        n_unique, bag_scans, bag_s_valid, B_r, ce_drop_p=0.15, bag_ce_drop_p=0.35, device=torch.device("cpu")
    )
    emp_rate = float(drop_u.float().mean().item())
    assert 0.39 <= emp_rate <= 0.46, f"Shared-scan CE-drop rate {emp_rate:.4f} drifted from 0.425 (legacy OR gave ~0.669)"


def test_make_perm_bags_prefers_acquisition_match() -> None:
    bags = [
        {"bag_id": 0, "qid": 0, "rows": [1, 2], "formula_ids": [0, 0], "spectra": [10], "truth_idx": 0, "adduct": "[M+H]+"},
        {"bag_id": 1, "qid": 1, "rows": [3, 4], "formula_ids": [1, 1], "spectra": [20, 21], "truth_idx": 0, "adduct": "[M-H]-"},
        {"bag_id": 2, "qid": 2, "rows": [5, 6], "formula_ids": [2, 2], "spectra": [30], "truth_idx": 0, "adduct": "[M+H]+"},
    ]
    perm = make_perm_bags(bags, b_p=2)
    assert len(perm) == 2
    # Bag 0 (1-scan, [M+H]+) should prefer Bag 2 (1-scan, [M+H]+) over Bag 1 (2-scan, [M-H]-)
    assert perm[0]["spectra"] == [30]


def test_differential_lr_and_freeze_bottom_gnn_layers() -> None:
    cfg = SpecUniConfig(
        d_mol=32, mol_layers=6, mol_heads=4, d_pair=32, frag_layers=1, frag_heads=4,
        d_spec=32, spec_layers=1, spec_heads=4, d_cross=32, cross_layers=1, cross_heads=4,
        d_duel=24, duel_axial_layers=1, duel_heads=4,
        use_peak_atom_xattn=True, peak_atom_xattn_dim=32, peak_atom_xattn_heads=4,
        free_score_scales=True,
    )
    model = SpecUni(cfg)
    groups = build_specuni_param_groups(
        model,
        base_lr=3e-4,
        head_lr_scale=1.0,
        new_module_prefixes=("peak_atom_xattn.",),
        backbone_lr_scale=0.10,
        cascade_lr_scale=0.05,
        freeze_bottom_gnn_layers=3,
    )
    # Bottom 3 GNN layers + embeddings must be frozen
    for i in range(3):
        assert all(not p.requires_grad for p in model.forward_v5.mol.layers[i].parameters())
    assert all(not p.requires_grad for p in model.forward_v5.mol.atom_emb.parameters())
    # Top 3 GNN layers must be unfrozen at 3e-5
    for i in range(3, 6):
        assert all(p.requires_grad for p in model.forward_v5.mol.layers[i].parameters())
    lrs = sorted({round(g["lr"], 7) for g in groups})
    assert 1.5e-5 in lrs and 3e-5 in lrs and 3e-4 in lrs


def test_shuf_batch_var_loss_penalizes_foreign_variance() -> None:
    B, C = 4, 8
    score = torch.randn(B, C, requires_grad=True)
    score_perm = torch.randn(B, C, requires_grad=True)
    dummy = torch.zeros(B, C)
    out = SpecUniOut(
        score=score, ll_fwd=dummy, ll_ion=dummy, r_cross=dummy, s_duel=dummy,
        A_neural=torch.zeros(B, C, C), bag_spec_gate=torch.ones(B), z_absent=None, p_absent=None,
        h_cand=torch.zeros(B, C, 8), explained_bag=dummy, unmatched_bag=dummy,
    )
    loss_out = compute_specuni_loss(
        out,
        truth_idx=torch.zeros(B, dtype=torch.long),
        cand_valid=torch.ones(B, C, dtype=torch.bool),
        bag_has_truth=torch.ones(B, dtype=torch.bool),
        active=torch.ones(B, dtype=torch.bool),
        score_perm=score_perm,
        shuf_batch_var_weight=0.35,
        aux_rcross_weight=0.0,
        aux_duel_weight=0.0,
        absent_weight=0.0,
        bilat_gen_weight=0.0,
        s3_perm_weight=0.0,
        duel_null_weight=0.0,
    )
    assert loss_out.l_shuf_batch_var is not None
    assert float(loss_out.l_shuf_batch_var.item()) > 0.0
    loss_out.total.backward()
    assert score_perm.grad is not None and float(score_perm.grad.abs().max()) > 1e-5


def test_serve_loads_v35p1_peak_atom_xattn_strict_and_issuer_allowlist(tmp_path: Path) -> None:
    from dataclasses import asdict

    from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col

    cfg = SpecUniConfig(
        d_mol=32, mol_layers=2, mol_heads=4, d_pair=32, frag_layers=1, frag_heads=4,
        d_spec=32, spec_layers=1, spec_heads=4, d_cross=32, cross_layers=1, cross_heads=4,
        d_duel=24, duel_axial_layers=1, duel_heads=4,
        use_peak_atom_xattn=True, peak_atom_xattn_dim=32, peak_atom_xattn_heads=4,
        free_score_scales=True,
    )
    m0 = SpecUni(cfg).eval()
    ckpt_p = tmp_path / "v35p1_test.pt"
    torch.save({"config": asdict(cfg), "step": 2500, "model": m0.state_dict()}, ckpt_p)

    # Mirrors src/casmi/pipeline/v15_clean/serve.py strict loading path
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    su_cfg = SpecUniConfig(**ck["config"])
    m1 = SpecUni(su_cfg).eval()
    m1.load_state_dict(ck["model"], strict=True)
    assert m1.peak_atom_xattn is not None

    for col in ("su35p1_score", "su35p1_ll_fwd", "su35p1_r_cross", "su35p1_s_duel"):
        assert is_allowed_extra_physics_col(col, slim_engines=True)
    assert not is_allowed_extra_physics_col("su35p1_prior_leak", slim_engines=True)


def test_regime_score_scales_four_regimes_and_zero_ulp_perm_invariance() -> None:
    from casmi.specuni.model import compute_bag_regime_id

    # 4 bags covering all 4 (has_ce, is_multiscan) regimes:
    #   0: ce_present & multi_scan, 1: ce_present & 1_scan, 2: ce_absent & multi_scan, 3: ce_absent & 1_scan
    s_ce = torch.tensor(
        [
            [[20.0, float("nan")], [40.0, float("nan")]],
            [[30.0, float("nan")], [float("nan"), float("nan")]],
            [[float("nan"), float("nan")], [0.0, float("nan")]],
            [[float("nan"), float("nan")], [float("nan"), float("nan")]],
        ],
        dtype=torch.float32,
    )
    sv_in = torch.tensor([[True, True], [True, False], [True, True], [True, False]], dtype=torch.bool)
    rid = compute_bag_regime_id(s_ce, sv_in)
    assert rid.tolist() == [0, 1, 2, 3]

    cfg = SpecUniConfig(
        d_mol=32, mol_layers=2, mol_heads=4, d_pair=32, frag_layers=1, frag_heads=4,
        d_spec=32, spec_layers=1, spec_heads=4, d_cross=32, cross_layers=1, cross_heads=4,
        d_duel=24, duel_axial_layers=1, duel_heads=4,
        use_regime_score_scales=True,
    )
    m = SpecUni(cfg).eval()
    assert m.beta_regime is not None
    bf, bd = m.beta_regime(rid)
    assert abs(float(bf[0, 0]) - 1.0) < 1e-5
    assert all(abs(float(bf[i, 0]) - 0.40) < 1e-5 for i in (1, 2, 3))
    assert all(abs(float(bd[i, 0]) - 1.0) < 1e-5 for i in range(4))

    B, C = 4, 6
    ll = torch.randn(B, C)
    ion = torch.zeros(B, C)
    rc = torch.randn(B, C)
    sd = torch.randn(B, C)
    cv = torch.ones(B, C, dtype=torch.bool)
    perm = torch.randperm(C)

    sc1 = m.combine_scores(ll, ion, rc, sd, cv, regime_id=rid)
    sc2 = m.combine_scores(ll[:, perm], ion[:, perm], rc[:, perm], sd[:, perm], cv[:, perm], regime_id=rid)
    # Exact 0.0 ULP candidate-permutation equivariance + distinct regime scaling
    assert torch.equal(sc1[:, perm], sc2)
    assert not torch.allclose(bf[0], bf[2])

    sc1.sum().backward()
    assert m.beta_regime.beta_fwd_raw.grad is not None and float(m.beta_regime.beta_fwd_raw.grad.abs().min()) > 1e-4
    assert m.beta_regime.beta_duel_raw.grad is not None and float(m.beta_regime.beta_duel_raw.grad.abs().min()) > 1e-4


def test_score_no_duel_exact_per_regime_beta_duel() -> None:
    import math

    import numpy as np
    import polars as pl

    from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col
    from scripts.specworld.score_equal_stagea_physics import _compute_score_no_duel

    cfg = SpecUniConfig(
        d_mol=32, mol_layers=2, mol_heads=4, d_pair=32, frag_layers=1, frag_heads=4,
        d_spec=32, spec_layers=1, spec_heads=4, d_cross=32, cross_layers=1, cross_heads=4,
        d_duel=24, duel_axial_layers=1, duel_heads=4,
        use_regime_score_scales=True,
    )
    m = SpecUni(cfg).eval()
    assert m.beta_regime is not None
    # Set 4 distinct per-regime beta_duel values
    target_bds = [1.12, 0.94, 1.07, 0.85]
    with torch.no_grad():
        m.beta_regime.beta_duel_raw.copy_(torch.tensor([math.log(math.expm1(v)) for v in target_bds]))

    rid = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    ll = torch.randn(4, 3)
    ion = torch.randn(4, 3)
    rc = torch.randn(4, 3)
    sd = torch.randn(4, 3)
    cv = torch.ones(4, 3, dtype=torch.bool)

    sc_full = m.combine_scores(ll, ion, rc, sd, cv, regime_id=rid)
    sc_no_duel = m.combine_scores(ll, ion, rc, torch.zeros_like(sd), cv, regime_id=rid)

    qids = [100 + r for r in range(4) for _ in range(3)]
    df = pl.DataFrame(
        {
            "qid": qids,
            "specuni_score": sc_full.detach().reshape(-1).tolist(),
            "specuni_s_duel": sd.detach().reshape(-1).tolist(),
        }
    )
    bd_by_qid = {100 + r: target_bds[r] for r in range(4)}
    recovered = _compute_score_no_duel(df, beta_duel=target_bds[0], beta_duel_by_qid=bd_by_qid).to_numpy()
    expected = sc_no_duel.detach().reshape(-1).numpy()
    assert np.allclose(recovered, expected, atol=1e-6), f"Per-regime mismatch: {recovered} vs {expected}"

    for col in ("su36_score", "su36_ll_fwd", "su36_r_cross", "su36_s_duel"):
        assert is_allowed_extra_physics_col(col, slim_engines=True)

    # Verify forward_rag_from_base respects regime_id (no silent fallback to regime 0)
    out_r0 = m.forward_rag_from_base(
        h_base=torch.zeros(4, 3, 32), qp=torch.zeros(4, 4, 32), w=torch.ones(4, 4),
        peak_valid=torch.ones(4, 4, dtype=torch.bool), cand_valid=cv, cand_formula_id=None,
        ll_fwd=ll, ll_ion=ion, s_duel=sd, explained_bag=torch.zeros(4, 3), unmatched_bag=torch.zeros(4, 3),
        bag_spec_gate=torch.ones(4), library=None, regime_id=torch.zeros(4, dtype=torch.long),
    )
    out_rid = m.forward_rag_from_base(
        h_base=torch.zeros(4, 3, 32), qp=torch.zeros(4, 4, 32), w=torch.ones(4, 4),
        peak_valid=torch.ones(4, 4, dtype=torch.bool), cand_valid=cv, cand_formula_id=None,
        ll_fwd=ll, ll_ion=ion, s_duel=sd, explained_bag=torch.zeros(4, 3), unmatched_bag=torch.zeros(4, 3),
        bag_spec_gate=torch.ones(4), library=None, regime_id=rid,
    )
    assert torch.allclose(out_r0.score[0], out_rid.score[0])
    assert not torch.allclose(out_r0.score[2], out_rid.score[2])
