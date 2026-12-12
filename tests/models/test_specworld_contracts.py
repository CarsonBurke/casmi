"""Contract validation tests for SpecWorld's unified four-module interfaces."""

from __future__ import annotations

import pytest
import torch

from casmi.specworld import (
    EditProposal,
    JudgeOut,
    MolBatch,
    MolState,
    PhysicsOut,
    SpecAnalogBatch,
    SpecAnalogState,
    SpecWorldConfig,
    SpecWorldOut,
)


def test_specworld_contracts_roundtrip() -> None:
    cfg = SpecWorldConfig()
    B, K, A, P, T, S_max = 2, 16, 20, 32, 8, 4

    mol_batch = MolBatch(
        atom_feat=torch.zeros(B, K, A, 16),
        atom_mask=torch.ones(B, K, A, dtype=torch.bool),
        bond_type=torch.zeros(B, K, A, A, dtype=torch.long),
        wl_hash=torch.zeros(B, K, A, cfg.wl_radii, dtype=torch.long),
        cand_valid=torch.ones(B, K, dtype=torch.bool),
        formula_id=torch.zeros(B, K, dtype=torch.long),
        source_feat=torch.zeros(B, K, 3),
    )
    mol_batch.validate()

    mol_state = MolState(
        h_atom=torch.zeros(B, K, A, cfg.d_model),
        h_mol=torch.zeros(B, K, cfg.d_model),
        psi_slots=torch.zeros(B, K, cfg.k_slots, cfg.d_slot),
        atom_mask=mol_batch.atom_mask,
        cand_valid=mol_batch.cand_valid,
        formula_id=mol_batch.formula_id,
        wl_hash=mol_batch.wl_hash,
    )
    mol_state.validate(cfg)

    spec_batch = SpecAnalogBatch(
        peak_mz=torch.linspace(50.0, 400.0, P).expand(B, P),
        peak_intensity=torch.full((B, P), 1.0 / P),
        peak_scan_id=torch.zeros(B, P, dtype=torch.long),
        peak_valid=torch.ones(B, P, dtype=torch.bool),
        scan_adduct=torch.zeros(B, S_max, dtype=torch.long),
        scan_ce=torch.full((B, S_max, 3), 20.0),
        scan_pmz=torch.full((B, S_max), 420.0),
        scan_polarity=torch.ones(B, S_max, dtype=torch.long),
    )
    spec_batch.validate()

    spec_state = SpecAnalogState(
        h_peak=torch.zeros(B, P, cfg.d_model),
        h_query=torch.zeros(B, cfg.d_model),
        phi_query=torch.zeros(B, P, cfg.d_slot),
        peak_shift_ev=torch.zeros(B, P, 4),
        peak_valid=spec_batch.peak_valid,
        peak_mz=spec_batch.peak_mz,
        peak_intensity=spec_batch.peak_intensity,
        precursor_mz=torch.full((B,), 420.0),
    )
    spec_state.validate(cfg)

    physics = PhysicsOut(
        ll_2cut=torch.zeros(B, K),
        ll_unexplained=torch.zeros(B, K),
        ll_total=torch.zeros(B, K),
        peak_hit_prob=torch.zeros(B, K, P),
        peak_residual=torch.zeros(B, K, P),
        atom_error=torch.zeros(B, K, A),
        missing_mass=torch.zeros(B, K),
    )
    physics.validate(B, K, P, A)

    raw = torch.randn(B, T, T)
    skew = raw - raw.transpose(-1, -2)
    judge = JudgeOut(
        spec_logits=torch.zeros(B, K),
        total_logits=torch.zeros(B, K),
        absent_logit=torch.zeros(B),
        p_absent=torch.full((B,), 0.2),
        diff_matrix=skew,
        diff_indices=torch.arange(T).expand(B, T),
        pred_tanimoto=torch.full((B, K), 0.5),
    )
    judge.validate(B, K, T)

    out = SpecWorldOut(
        spec_state=spec_state,
        mol_state=mol_state,
        physics=physics,
        judge=judge,
        edits=EditProposal(
            smiles=[["CCO"] * 4 for _ in range(B)],
            seed_indices=torch.zeros(B, 4, dtype=torch.long),
            log_probs=torch.zeros(B, 4),
            valid=torch.ones(B, 4, dtype=torch.bool),
        ),
    )
    assert out.judge.p_absent.shape == (B,)


def test_judge_out_rejects_non_antisymmetric_diff_matrix() -> None:
    B, K, T = 1, 8, 4
    bad = torch.ones(B, T, T)
    judge = JudgeOut(
        spec_logits=torch.zeros(B, K),
        total_logits=torch.zeros(B, K),
        absent_logit=torch.zeros(B),
        p_absent=torch.full((B,), 0.1),
        diff_matrix=bad,
        diff_indices=torch.arange(T).expand(B, T),
    )
    with pytest.raises(ValueError, match="antisymmetry"):
        judge.validate(B, K, T)
