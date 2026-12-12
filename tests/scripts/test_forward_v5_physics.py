"""Unit tests for Forward-v5-Physics invariants: domain-blind chemistry, stepped-CE mixture,
grass-safe weighting, floor-calibrated bilateral censored-absence gradients, and BF16/FP16 safety."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    PhysicsV5Config,
    grass_safe_weights,
    safe_row_lse,
    segment_lse_1d,
)
from casmi.forward.train import hidden_matrices
from casmi.spectra import MAX_CE_VALUES
from casmi.training import make_optimizers


@dataclass
class _OptCfg:
    optimizer: str = "normuon"
    lr: float = 4e-4
    muon_lr: float = 5e-3
    weight_decay: float = 0.05
    muon_wd: float = 0.05
    min_lr_frac: float = 0.05
    ema_epochs: float = 0.5
    schedule: str = "cosine"


def _synthetic_batch(n_mols: int = 2, n_specs: int = 4, *, include_unmatched_spec: bool = False):
    """Build a small, valid, presorted synthetic expanded `(batch, matching)` pair on CPU."""
    torch.manual_seed(42)
    rows, row_len = 1, 16
    T = rows * row_len
    chunks, chunk_len = 1, 8
    SL = chunks * chunk_len
    n_formulas = 4  # 2 formulas per molecule
    S = n_specs + 1  # +1 dummy spectrum
    Q_per = 3
    Q = n_specs * Q_per + 1

    tok_feat = torch.zeros((T, 9), dtype=torch.uint8)
    tok_kind = torch.zeros(T, dtype=torch.uint8)
    tok_mol = torch.zeros(T, dtype=torch.int32)
    pair_code = torch.full((rows, row_len, row_len), 21 * 6 + 5, dtype=torch.uint8)
    for i in range(row_len):
        pair_code[0, i, i] = 20 * 6 + 5
    mol_tok = torch.tensor([0, 6], dtype=torch.int32)
    mol_atoms = torch.tensor([4, 4], dtype=torch.int32)
    for m, base in enumerate([0, 6]):
        tok_kind[base] = 1
        tok_mol[base] = m
        for a in range(4):
            tok_kind[base + 1 + a] = 2
            tok_mol[base + 1 + a] = m
            tok_feat[base + 1 + a, 0] = ELEMENT_INDEX["C"] if a < 3 else ELEMENT_INDEX["O"]
            tok_feat[base + 1 + a, 1] = 2
            tok_feat[base + 1 + a, 2] = 2
            pair_code[0, base, base + 1 + a] = 18 * 6 + 5
            pair_code[0, base + 1 + a, base] = 19 * 6 + 5
            for b in range(4):
                pair_code[0, base + 1 + a, base + 1 + b] = abs(a - b) * 6 + (1 if abs(a - b) == 1 else 0)

    bond_tok = torch.tensor([[1, 2], [2, 3], [7, 8], [8, 9]], dtype=torch.int32)
    bond_u = torch.tensor([0, 1, 0, 1], dtype=torch.uint8)
    bond_feat = torch.tensor([[1, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=torch.uint8)

    fv = torch.zeros((n_formulas, len(ELEMENTS)), dtype=torch.int16)
    # Mol 0 formulas: C2H4O (m~44), C3H6O (m~58); Mol 1 formulas: C2H6O (m~46), C3H8O (m~60)
    specs_f = [(2, 4, 1), (3, 6, 1), (2, 6, 1), (3, 8, 1)]
    fmass = torch.zeros(n_formulas, dtype=torch.float64)
    for i, (nc, nh, no) in enumerate(specs_f):
        fv[i, ELEMENT_INDEX["C"]] = nc
        fv[i, ELEMENT_INDEX["H"]] = nh
        fv[i, ELEMENT_INDEX["O"]] = no
        fmass[i] = float(fv[i].double().numpy() @ ELEMENT_MASSES)

    # Fragment slots: 2 fragments per molecule (one per formula)
    frag_lo = torch.zeros(SL, dtype=torch.int64)
    frag_hi = torch.zeros(SL, dtype=torch.int64)
    frag_base = torch.zeros(SL, dtype=torch.int32)
    frag_mol = torch.zeros(SL, dtype=torch.int32)
    frag_cuts = torch.zeros(SL, dtype=torch.uint8)
    frag_cut_bonds = torch.full((SL, 3), -1, dtype=torch.int32)
    frag_formula = torch.zeros(SL, dtype=torch.int32)
    # Mol 0 slots 0, 1; Mol 1 slots 2, 3
    frag_lo[:4] = torch.tensor([0b0011, 0b1111, 0b0011, 0b1111], dtype=torch.int64)
    frag_base[:4] = torch.tensor([1, 1, 7, 7], dtype=torch.int32)
    frag_mol[:4] = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    frag_cuts[:4] = torch.tensor([1, 0, 1, 0], dtype=torch.uint8)
    frag_cut_bonds[0, 0] = 1
    frag_cut_bonds[2, 0] = 3
    frag_formula[:4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    spec_mol = torch.tensor([0, 0, 1, 1, 0], dtype=torch.int32)
    spec_valid = torch.tensor([True, True, True, True, False], dtype=torch.bool)
    adduct_id = torch.tensor([6, 6, 9, 6, 0], dtype=torch.int32)
    lib_id = torch.tensor([0, 1, 2, 3, 0], dtype=torch.int32)
    domain_id = torch.tensor([0, 1, 2, 0, 0], dtype=torch.int32)
    mode = torch.tensor([1, 1, 1, 1, 0], dtype=torch.int32)
    ce = torch.full((S, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    ce[0, 0] = 30.0  # single CE
    ce[1, :3] = torch.tensor([20.0, 40.0, 60.0])  # stepped CE
    ce[2, :2] = torch.tensor([15.0, 45.0])  # 2-step CE
    # spec 3: missing CE (all NaN)
    precursor_mz = torch.tensor([fmass[1] + 1.007276, fmass[1] + 1.007276, fmass[3] + 22.98922, fmass[3] + 1.007276, 100.0], dtype=torch.float32)
    log_range = torch.log(precursor_mz + 2.0)

    row_spec = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4], dtype=torch.int32)
    row_f = torch.tensor([0, 1, 0, 1, 2, 3, 2, 3, 0], dtype=torch.long)
    row_mass = fmass[row_f]
    row_h = fv[row_f, ELEMENT_INDEX["H"]].long()
    row_o = fv[row_f, ELEMENT_INDEX["O"]].long()

    # Pairs presorted by pair_row
    pair_frag = torch.tensor([0, 1, 0, 1, 2, 3, 2, 3, 0, 0], dtype=torch.int32)
    pair_row = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 8], dtype=torch.int32)

    peak_spec = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4], dtype=torch.int32)
    peak_w = torch.tensor([0.5, 0.45, 0.05, 0.5, 0.45, 0.05, 0.5, 0.45, 0.05, 0.5, 0.45, 0.05, 0.0], dtype=torch.float32)
    # Match exact [M+H]+ / [M+Na]+ masses on specs 0..2, optionally leave spec 3 completely unmatched!
    peak_mz = torch.tensor(
        [
            fmass[0] + 1.007276,
            fmass[1] + 1.007276,
            30.0123,
            fmass[0] + 1.007276,
            fmass[1] + 1.007276,
            28.0055,
            fmass[2] + 22.98922,
            fmass[3] + 22.98922,
            35.0123,
            99.1234 if include_unmatched_spec else fmass[2] + 1.007276,
            88.1234 if include_unmatched_spec else fmass[3] + 1.007276,
            77.1234,
            100.0,
        ],
        dtype=torch.float64,
    )
    peak_feat = torch.randn((Q, N_PEAK_FEATURES), dtype=torch.float32) * 0.2
    peak_feat[-1] = 0.0

    batch = {
        "tok_feat": tok_feat,
        "tok_kind": tok_kind,
        "tok_mol": tok_mol,
        "pair_code": pair_code,
        "mol_tok": mol_tok,
        "mol_atoms": mol_atoms,
        "chunk_row": torch.zeros(chunks, dtype=torch.int32),
        "frag_lo": frag_lo,
        "frag_hi": frag_hi,
        "frag_base": frag_base,
        "frag_mol": frag_mol,
        "frag_cuts": frag_cuts,
        "frag_cut_bonds": frag_cut_bonds,
        "frag_formula": frag_formula,
        "bond_tok": bond_tok,
        "bond_u": bond_u,
        "bond_feat": bond_feat,
        "formula_vec": fv,
        "spec_mol": spec_mol,
        "spec_valid": spec_valid,
        "adduct_id": adduct_id,
        "lib_id": lib_id,
        "domain_id": domain_id,
        "mode": mode,
        "ce": ce,
        "precursor_mz": precursor_mz,
        "log_range": log_range,
        "row_spec": row_spec,
        "pair_frag": pair_frag,
        "pair_row": pair_row,
        "peak_spec": peak_spec,
        "peak_w": peak_w,
        "peak_feat": peak_feat,
    }
    matching = {
        "spec_charge": torch.tensor([1, 1, 1, 1, 0], dtype=torch.int64),
        "spec_carrier_mass": torch.tensor([float("nan"), float("nan"), 22.98976928, float("nan"), float("nan")], dtype=torch.float64),
        "spec_carrier_h": torch.tensor([0, 0, 0, 0, 0], dtype=torch.int64),
        "spec_pmz": precursor_mz.double(),
        "row_mass": row_mass,
        "row_h": row_h,
        "row_o": row_o,
        "peak_mz": peak_mz,
    }
    return batch, matching


def _tiny_cfg(**overrides) -> PhysicsV5Config:
    defaults = dict(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_pair=32,
        frag_layers=2,
        frag_heads=4,
        frag_cascade=True,
        frag_cascade_dag="hybrid",
        n_adducts=22,
        noise_dim=16,
        noise_layers=1,
        checkpoint_energies=False,
    )
    return PhysicsV5Config(**(defaults | overrides))


def test_domain_invariance_of_chemistry_and_noise():
    """Changing `domain_id` or `lib_id` must NOT alter chemistry logits or PeakNoise at fixed `ce_eff`."""
    torch.manual_seed(0)
    model = ForwardPhysicsV5(_tiny_cfg()).eval()
    batch, _ = _synthetic_batch()
    indexed_a = {k: v.long() if k in ("tok_feat", "tok_kind", "tok_mol", "pair_code", "mol_tok", "mol_atoms", "chunk_row", "frag_base", "frag_mol", "frag_cuts", "frag_cut_bonds", "frag_formula", "bond_tok", "bond_u", "bond_feat", "spec_mol", "adduct_id", "lib_id", "domain_id", "mode", "row_spec", "pair_frag", "pair_row", "peak_spec") else v for k, v in batch.items()}
    indexed_b = indexed_a | {
        "domain_id": torch.tensor([3, 2, 0, 1, 0], dtype=torch.long),
        "lib_id": torch.tensor([5, 4, 3, 2, 0], dtype=torch.long),
    }
    ce_eff = torch.tensor([[30.0, 0.0, 0.0], [20.0, 40.0, 60.0], [15.0, 45.0, 0.0], [30.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    has_ce = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])

    with torch.no_grad():
        rk_a, glob_a, cb_a = model.chem_energy_logits(indexed_a, ce_eff, has_ce)
        rk_b, glob_b, cb_b = model.chem_energy_logits(indexed_b, ce_eff, has_ce)
        t_a = model.noise_logits(indexed_a, cb_a)
        t_b = model.noise_logits(indexed_b, cb_b)

    assert torch.equal(rk_a, rk_b), "Chemistry logits must be bitwise invariant to domain_id and lib_id"
    assert torch.equal(glob_a, glob_b)
    assert torch.equal(cb_a, cb_b)
    assert torch.equal(t_a, t_b), "PeakNoise must be bitwise invariant to domain_id and lib_id"


def test_domain_only_changes_observation_head():
    """Untied obs params change outputs across domains; tying obs params restores exact domain invariance."""
    torch.manual_seed(1)
    model = ForwardPhysicsV5(_tiny_cfg()).eval()
    with torch.no_grad():
        model.energy_cond.net[-1].weight.normal_(0.0, 0.2)
        model.energy_cond.net[-1].bias.normal_(0.0, 0.1)
        model.obs.trans_w.normal_(0.0, 0.4)
        model.obs.floor_shift.normal_(0.0, 0.3)
        model.obs.offset_ppm.normal_(0.0, 1.0)
    batch_a, matching = _synthetic_batch()
    batch_b = batch_a | {"domain_id": torch.tensor([2, 3, 1, 2, 0], dtype=torch.int32)}

    with torch.no_grad():
        untied_a = model.forward_matched(batch_a, matching, edges=128, hits=4)
        untied_b = model.forward_matched(batch_b, matching, edges=128, hits=4)
    assert not torch.allclose(untied_a["spec_ll"], untied_b["spec_ll"], atol=1e-4), (
        "Untied observation head should differentiate domains"
    )

    with torch.no_grad():
        for p in model.obs.parameters():
            p.copy_(p[:1].expand_as(p))
        out_a = model.forward_matched(batch_a, matching, edges=128, hits=4)
        out_b = model.forward_matched(batch_b, matching, edges=128, hits=4)

    for k in ("spec_ll", "smooth_log_m", "bilateral_ll", "unmatched_mass", "explained"):
        assert torch.allclose(out_a[k], out_b[k], atol=1e-6), f"{k} leaked domain_id outside observation head"


def test_stepped_ce_mixture_and_permutation_invariance():
    """Stepped-CE mixture is permutation-invariant, matches K=1 on single-CE, handles n_ce>3, and normalizes to 1."""
    torch.manual_seed(2)
    model = ForwardPhysicsV5(_tiny_cfg(censored_floor=False)).eval()
    # Non-zero energy weights so energy modulation is active!
    with torch.no_grad():
        model.energy_cond.net[-1].weight.normal_(0.0, 0.2)
        model.energy_cond.net[-1].bias.normal_(0.0, 0.1)
    batch_a, matching = _synthetic_batch()
    # Permute stepped CE [20, 40, 60] -> [60, 20, 40] and [15, 45] -> [45, 15]
    ce_perm = batch_a["ce"].clone()
    ce_perm[1, :3] = torch.tensor([60.0, 20.0, 40.0])
    ce_perm[2, :2] = torch.tensor([45.0, 15.0])
    batch_b = batch_a | {"ce": ce_perm}

    with torch.no_grad():
        out_a = model.forward_matched(batch_a, matching, edges=128, hits=4)
        out_b = model.forward_matched(batch_b, matching, edges=128, hits=4)
    assert torch.allclose(out_a["spec_ll"], out_b["spec_ll"], atol=1e-6)
    assert torch.allclose(out_a["bilateral_ll"], out_b["bilateral_ll"], atol=1e-6)

    # Check exact single-CE equivalence between K=3 and K=1 on single-CE / missing-CE scans
    ce_eff, live, log_pi, has_ce = model.obs.calibrate_ce(batch_a["ce"], batch_a["precursor_mz"], batch_a["domain_id"])
    assert live[0].tolist() == [True, False, False]
    assert live[1].tolist() == [True, True, True]
    assert live[2].tolist() == [True, True, False]
    assert live[3].tolist() == [True, False, False]
    assert math.isclose(log_pi[0, 0].item(), 0.0, abs_tol=1e-6)
    assert math.isclose(log_pi[1, 0].item(), -math.log(3.0), abs_tol=1e-6)
    assert math.isclose(log_pi[2, 0].item(), -math.log(2.0), abs_tol=1e-6)

    model_k1 = ForwardPhysicsV5(_tiny_cfg(censored_floor=False, n_energies=1)).eval()
    model_k1.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        out_k1 = model_k1.forward_matched(batch_a, matching, edges=128, hits=4)
    assert torch.allclose(out_a["spec_ll"][[0, 3]], out_k1["spec_ll"][[0, 3]], atol=1e-5)
    assert torch.allclose(out_a["bilateral_ll"][[0, 3]], out_k1["bilateral_ll"][[0, 3]], atol=1e-5)

    # Verify n_ce > 3 picks [min, mid, max]
    ce5 = torch.full((1, MAX_CE_VALUES), float("nan"))
    ce5[0, :5] = torch.tensor([50.0, 10.0, 40.0, 20.0, 30.0])
    ce_eff5, live5, log_pi5, _ = model.obs.calibrate_ce(ce5, torch.tensor([500.0]), torch.tensor([2]))
    assert live5[0].tolist() == [True, True, True]
    assert torch.allclose(log_pi5[0], torch.full((3,), -math.log(3.0)), atol=1e-6)
    # Calibrated energies are strictly ascending with exact midpoint spacing
    assert ce_eff5[0, 0] < ce_eff5[0, 1] < ce_eff5[0, 2]
    assert math.isclose((ce_eff5[0, 1] - ce_eff5[0, 0]).item(), (ce_eff5[0, 2] - ce_eff5[0, 1]).item(), rel_tol=1e-4)

    # Verify combine_energies_and_observe probability conservation (sum exp(log_p) == 1) for both raw & censored_floor
    from casmi.e2s.gpumatch import match
    from casmi.forward.model import INDEX_FIELDS

    full = batch_a | matching
    indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch_a.items()}
    fields, _ = match(full, 128, 4)
    with torch.no_grad():
        rk, _, _ = model.chem_energy_logits(indexed, ce_eff, has_ce)
        _, f_obs = grass_safe_weights(batch_a["peak_w"], batch_a["peak_spec"], batch_a["spec_valid"], 0.01)
        for cf in (False, True):
            model.cfg.censored_floor = cf
            log_p, valid_mask = model.combine_energies_and_observe(
                rk,
                fields["item_valid"],
                full["row_mass"],
                full["spec_pmz"],
                full["row_spec"],
                full["domain_id"],
                live,
                log_pi,
                f_obs,
            )
            probs = torch.where(valid_mask, torch.exp(log_p), torch.zeros_like(log_p)).sum(dim=-1)
            for s in range(4):
                tot = probs[full["row_spec"] == s].sum().item()
                assert math.isclose(tot, 1.0, abs_tol=1e-5), f"cf={cf} spec {s} prob sum={tot}"

    # Verify transmission anchor T(0.5) == 0 identically for arbitrary trans_w
    with torch.no_grad():
        model.obs.trans_w.normal_(0.0, 1.0)
    t_mid = model.obs.transmission(
        torch.tensor([100.0, 250.0]),
        torch.tensor([200.0, 500.0]),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0, 2], dtype=torch.int32),
    )
    assert torch.allclose(t_mid, torch.zeros_like(t_mid), atol=1e-7)


def test_config_validation_rejects_invalid_settings():
    """PhysicsV5Config rejects invalid ce_param_temp, frag_cascade=False, and unsupported modes."""
    with pytest.raises(ValueError, match="ce_param_temp"):
        _tiny_cfg(ce_param_temp=0.0)
    with pytest.raises(ValueError, match="frag_cascade"):
        _tiny_cfg(frag_cascade=False, frag_layers=2)
    with pytest.raises(ValueError, match="frag_cascade_modes"):
        _tiny_cfg(frag_cascade_modes=2)
    with pytest.raises(ValueError, match="rearrangement_terms"):
        _tiny_cfg(rearrangement_terms=2)


def test_grass_safe_weights_suppress_grass_and_preserve_real():
    """<1% relative-intensity grass is heavily suppressed while >=10% peaks keep full shape."""
    # Spectrum 0: 1 base peak (I=1.0), 1 real peak (I=0.25), 100 grass peaks (I=0.0004)
    intens = torch.tensor([1.0, 0.25] + [0.0004] * 100, dtype=torch.float32)
    pw = intens.sqrt()
    pw = pw / pw.sum()
    ps = torch.zeros(len(pw), dtype=torch.int32)
    sv = torch.tensor([True, False], dtype=torch.bool)

    w_safe, f_obs = grass_safe_weights(pw, ps, sv, tau=0.01)
    assert math.isclose(w_safe.sum().item(), 1.0, abs_tol=1e-5)
    raw_grass_share = pw[2:].sum().item()
    safe_grass_share = w_safe[2:].sum().item()
    assert raw_grass_share > 0.50
    assert safe_grass_share < 0.06, f"Expected >10x grass suppression, got {safe_grass_share:.4f}"
    assert 1e-4 <= f_obs[0].item() <= 0.25


@pytest.mark.parametrize("use_bf16", [False, True])
def test_bilateral_censored_gradients_and_zero_nans(use_bf16: bool):
    """Bilateral censored-absence loss produces finite non-NaN gradients even with 0-match scans and BF16."""
    torch.manual_seed(3)
    model = ForwardPhysicsV5(_tiny_cfg(checkpoint_energies=True)).train()
    batch, matching = _synthetic_batch(include_unmatched_spec=True)

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
        out = model.forward_matched(batch, matching, edges=128, hits=4)
    loss = -out["bilateral_ll"].sum()
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    # Unmatched spec 3 must still have finite smooth_log_m near absence_floor_nats
    assert torch.isfinite(out["smooth_log_m"]).all()
    assert out["smooth_log_m"][3].item() <= -5.5
    assert out["smooth_log_m"][4].item() == 0.0  # dummy spectrum exact zero

    loss.backward()
    bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"Non-finite gradients in {bad}"
    # Key observation & chemistry parameters must receive non-zero gradient
    for name in ("obs.trans_w", "obs.floor_shift", "obs.log_detect_slope", "obs.offset_ppm", "obs.log_sigma_ppm", "item_out.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum().item() > 0, f"Zero/missing grad for {name}"


def test_optimizer_partitioning_covers_all_params():
    """hidden_matrices + make_optimizers covers 100% of ForwardPhysicsV5 parameters with zero overlap."""
    model = ForwardPhysicsV5(_tiny_cfg())
    hidden = [p for p in hidden_matrices(model) if p.requires_grad]
    opts = make_optimizers(model, hidden, _OptCfg(), stacked=False)
    seen = []
    for opt in opts:
        for g in opt.param_groups:
            for p in g["params"]:
                seen.append(id(p))
    all_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(seen) == len(set(seen)) == len(all_ids)
    assert set(seen) == set(all_ids)


def test_step2_ce_calibration_and_fp16_inference():
    """Once energy_cond leaves zero-init, CE calibration params get finite non-zero grads; FP16 eval is finite."""
    torch.manual_seed(4)
    model = ForwardPhysicsV5(_tiny_cfg(checkpoint_energies=False)).train()
    with torch.no_grad():
        model.energy_cond.net[-1].weight.normal_(0.0, 0.1)
    batch, matching = _synthetic_batch(include_unmatched_spec=False)
    out = model.forward_matched(batch, matching, edges=128, hits=4)
    (-out["bilateral_ll"].sum()).backward()
    for name in ("obs.ce_scale_raw", "obs.ce_gamma_raw", "obs.ce_shift_raw", "obs.ce_default_raw"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0, (
            f"Expected finite non-zero grad for {name}, got {p.grad}"
        )
    # FP16 inference check (Kaggle T4 parity)
    model.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        out16 = model.forward_matched(batch, matching, edges=128, hits=4)
    for k in ("spec_ll", "smooth_log_m", "bilateral_ll", "unmatched_mass", "explained"):
        assert torch.isfinite(out16[k]).all(), f"Non-finite {k} under FP16"


def test_safe_lse_helpers_empty_groups_zero_grad():
    """Empty rows and empty segments yield -inf with exact zero finite gradient."""
    x = torch.randn((4, ITEMS), requires_grad=True)
    mask = torch.zeros((4, ITEMS), dtype=torch.bool)
    mask[0, :3] = True
    mask[2, 5] = True
    r = safe_row_lse(x, mask)
    assert torch.isfinite(r[0]) and torch.isfinite(r[2])
    assert r[1] == -torch.inf and r[3] == -torch.inf
    idx = torch.tensor([0, 0, 2, 2], dtype=torch.long)
    s = segment_lse_1d(r, idx, 3, presorted=True)
    assert torch.isfinite(s[0]) and s[1] == -torch.inf and torch.isfinite(s[2])
    (s[0] + s[2]).backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[1].abs().sum().item() == 0.0
    assert x.grad[3].abs().sum().item() == 0.0


def test_resume_state_roundtrip_matches_uninterrupted(tmp_path, monkeypatch):
    """Saving and loading resume state matches uninterrupted NorMuon+AdamW+EMA training bit-for-bit on CPU."""
    from casmi.training import EMA, set_lr_scale
    from scripts.forward_v5.train import load_resume_state, save_resume_state

    # Skip Dynamo CPU compile overhead (~40s) inside this unit test; math is identical.
    monkeypatch.setattr("casmi.optim._compiled", lambda fn, tuned=False: fn)

    cfg = _tiny_cfg(checkpoint_energies=False)
    batch, matching = _synthetic_batch(include_unmatched_spec=False)

    def _build():
        torch.manual_seed(11)
        m = ForwardPhysicsV5(cfg).train()
        params = [p for p in m.parameters() if p.requires_grad]
        hidden = [p for p in hidden_matrices(m) if p.requires_grad]
        opts = make_optimizers(m, hidden, _OptCfg(), stacked=False)
        ema = EMA(params, decay=0.9, fused=False)
        return m, opts, ema

    def _step(m, opts, ema, scale):
        for o in opts:
            o.zero_grad(set_to_none=True)
        set_lr_scale(opts, scale)
        out = m.forward_matched(batch, matching, edges=128, hits=4)
        (-out["bilateral_ll"].sum()).backward()
        for o in opts:
            o.step()
        ema.update()

    # Reference: 2 uninterrupted steps
    m_ref, opts_ref, ema_ref = _build()
    _step(m_ref, opts_ref, ema_ref, 0.5)
    _step(m_ref, opts_ref, ema_ref, 0.25)

    # Split: 1 step -> save -> reload -> 1 step
    m_split, opts_split, ema_split = _build()
    _step(m_split, opts_split, ema_split, 0.5)
    resume_pt = tmp_path / "resume_ep1.pt"
    dummy_cfg = {"format": "casmi-forward-v5-physics-v1", "test": True}
    save_resume_state(
        resume_pt,
        config=dummy_cfg,
        net=m_split,
        opts=opts_split,
        ema=ema_split,
        step=1,
        next_epoch=1,
        draws=[4],
        warm=[10.0],
        waits=[0.1],
        wall_s=1.0,
    )

    m_res, opts_res, ema_res = _build()
    ckpt = load_resume_state(resume_pt, config=dummy_cfg, net=m_res, opts=opts_res, ema=ema_res, device=torch.device("cpu"))
    assert ckpt["step"] == 1 and ckpt["next_epoch"] == 1
    _step(m_res, opts_res, ema_res, 0.25)

    for (n, p_ref), (_, p_res) in zip(m_ref.named_parameters(), m_res.named_parameters(), strict=True):
        assert torch.allclose(p_ref, p_res, atol=1e-6), f"Parameter mismatch after resume on {n}"
    for a_ref, a_res in zip(ema_ref.avg, ema_res.avg, strict=True):
        assert torch.allclose(a_ref, a_res, atol=1e-6), "EMA mismatch after resume"
    assert float(ema_res.n) == float(ema_ref.n) == 2.0


def test_physics_v2_config_domain_invariance_and_verify_optimizers(monkeypatch):
    """v2 config (v4.0 cascade, energy_before_hidden, ce_noise_summary, censored_floor=False) passes domain invariance & verify_optimizers."""
    from casmi.training import EMA
    from scripts.fwd_cascade.train import verify_optimizers

    monkeypatch.setattr("casmi.optim._compiled", lambda fn, tuned=False: fn)
    torch.manual_seed(17)
    cfg = _tiny_cfg(
        frag_cascade_dag=False,
        grass_tau=0.0005,
        censored_floor=False,
        absence_weight=0.15,
        energy_before_hidden=True,
        ce_noise_summary=True,
        ce_param_temp=4.0,
        checkpoint_energies=True,
    )
    model = ForwardPhysicsV5(cfg).train()
    params = [p for p in model.parameters() if p.requires_grad]
    hidden = [p for p in hidden_matrices(model) if p.requires_grad]
    opts = make_optimizers(model, hidden, _OptCfg(), stacked=False)
    ema = EMA(params, decay=0.9, fused=False)
    batch, matching = _synthetic_batch(include_unmatched_spec=True)

    # 2 training steps verify every trained AdamW & NorMuon param receives finite grads and steps cleanly.
    for step in (1, 2):
        for o in opts:
            o.zero_grad(set_to_none=True)
        out = model.forward_matched(batch, matching, edges=128, hits=4)
        (-out["bilateral_ll"].sum()).backward()
        for o in opts:
            o.step()
        ema.update()
        res = verify_optimizers(opts, ema, step)
        assert res["adamw_step"] == step and res["ema"] == step

    # Domain invariance check when observation head is unified across domains
    model.eval()
    with torch.no_grad():
        for p in model.obs.parameters():
            p.copy_(p[:1].expand_as(p))
        batch_b = batch | {"domain_id": torch.tensor([2, 3, 1, 2, 0], dtype=torch.int32)}
        out_a = model.forward_matched(batch, matching, edges=128, hits=4)
        out_b = model.forward_matched(batch_b, matching, edges=128, hits=4)
    for k in ("spec_ll", "smooth_log_m", "bilateral_ll", "unmatched_mass", "explained"):
        assert torch.allclose(out_a[k], out_b[k], atol=1e-6), f"v2 leaked domain_id in {k}"


def test_physics_v3_quadrature_and_stepped_weights(monkeypatch):
    """v3 quadrature (has_ce==0) and learned stepped-CE weights are permutation-invariant, normalized, differentiable, and domain-clean."""
    from casmi.training import EMA
    from scripts.fwd_cascade.train import verify_optimizers

    monkeypatch.setattr("casmi.optim._compiled", lambda fn, tuned=False: fn)
    torch.manual_seed(23)
    cfg = _tiny_cfg(
        frag_cascade_dag=False,
        grass_tau=0.0005,
        censored_floor=False,
        absence_weight=0.15,
        energy_before_hidden=True,
        ce_noise_summary=True,
        ce_param_temp=4.0,
        no_ce_quadrature=True,
        learned_stepped_weights=True,
        checkpoint_energies=True,
    )
    model = ForwardPhysicsV5(cfg).train()
    # Non-zero energy weights + stepped weights so all energy paths are active from step 1
    with torch.no_grad():
        model.energy_cond.net[-1].weight.normal_(0.0, 0.15)
        model.obs.step_pi_w.normal_(0.0, 0.4)
        model.obs.quad_pi_logits.normal_(0.0, 0.3)

    batch, matching = _synthetic_batch(include_unmatched_spec=False)
    ce_eff, live, log_pi, has_ce = model.obs.calibrate_ce(batch["ce"], batch["precursor_mz"], batch["domain_id"])
    # Spec 0: single CE -> live [T, F, F], log_pi[0, 0] == 0.0 identically
    assert live[0].tolist() == [True, False, False]
    assert math.isclose(log_pi[0, 0].item(), 0.0, abs_tol=1e-6)
    # Spec 1: 3 stepped CEs -> live [T, T, T], normalized weights sum to 1
    assert live[1].tolist() == [True, True, True]
    assert math.isclose(torch.exp(log_pi[1]).sum().item(), 1.0, abs_tol=1e-5)
    # Spec 2: 2 stepped CEs -> live [T, T, F], normalized weights sum to 1
    assert live[2].tolist() == [True, True, False]
    assert math.isclose(torch.exp(log_pi[2, :2]).sum().item(), 1.0, abs_tol=1e-5)
    # Spec 3: missing CE -> ALL 3 quadrature nodes live, strictly ascending >= 5 eV, normalized
    assert live[3].tolist() == [True, True, True]
    assert ce_eff[3, 1] - ce_eff[3, 0] >= 5.0 - 1e-4
    assert ce_eff[3, 2] - ce_eff[3, 1] >= 5.0 - 1e-4
    assert math.isclose(torch.exp(log_pi[3]).sum().item(), 1.0, abs_tol=1e-5)

    # Permutation invariance on stepped-CE scans with non-zero step_pi_w
    model.eval()
    ce_perm = batch["ce"].clone()
    ce_perm[1, :3] = torch.tensor([60.0, 20.0, 40.0])
    ce_perm[2, :2] = torch.tensor([45.0, 15.0])
    with torch.no_grad():
        out_a = model.forward_matched(batch, matching, edges=128, hits=4)
        out_p = model.forward_matched(batch | {"ce": ce_perm}, matching, edges=128, hits=4)
    assert torch.allclose(out_a["spec_ll"], out_p["spec_ll"], atol=1e-6)
    assert torch.allclose(out_a["bilateral_ll"], out_p["bilateral_ll"], atol=1e-6)

    # Verify non-zero gradients into ce_quad_raw, quad_pi_logits, step_pi_w and full verify_optimizers pass
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    hidden = [p for p in hidden_matrices(model) if p.requires_grad]
    opts = make_optimizers(model, hidden, _OptCfg(), stacked=False)
    ema = EMA(params, decay=0.9, fused=False)
    for step in (1, 2):
        for o in opts:
            o.zero_grad(set_to_none=True)
        out = model.forward_matched(batch, matching, edges=128, hits=4)
        (-out["bilateral_ll"].sum()).backward()
        if step == 1:
            for pname in ("obs.ce_quad_raw", "obs.quad_pi_logits", "obs.step_pi_w"):
                p = dict(model.named_parameters())[pname]
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0, (
                    f"Expected finite non-zero grad for {pname}"
                )
        for o in opts:
            o.step()
        ema.update()
        res = verify_optimizers(opts, ema, step)
        assert res["adamw_step"] == step and res["ema"] == step

    # Domain invariance when obs parameters are tied
    model.eval()
    with torch.no_grad():
        for p in model.obs.parameters():
            p.copy_(p[:1].expand_as(p))
        batch_b = batch | {"domain_id": torch.tensor([2, 3, 1, 2, 0], dtype=torch.int32)}
        out_1 = model.forward_matched(batch, matching, edges=128, hits=4)
        out_2 = model.forward_matched(batch_b, matching, edges=128, hits=4)
    for k in ("spec_ll", "smooth_log_m", "bilateral_ll", "unmatched_mass", "explained"):
        assert torch.allclose(out_1[k], out_2[k], atol=1e-6), f"v3 leaked domain_id in {k}"
