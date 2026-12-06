"""Focused unit tests for SpecDelta v1 fragment-aligned delta-spectrum analog physics."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.molstore import atom_features, bond_features, process_smiles
from casmi.specworld.specdelta import (
    PROTON_MASS,
    N_PAIR_FEATURES,
    atom_conservation_scores,
    score_candidate_against_analogs,
    wl_atom_hashes,
)


def _pack_mol(smiles: str):
    rec = process_smiles(smiles)
    assert rec.status != 2, f"Failed to featurise {smiles}"
    # Sort formulas by mass (as PackedStore(sort_formulas=True) does)
    order = np.argsort(rec.formula_mass)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    f_mass = rec.formula_mass[order]
    f_form = inv[rec.frag_formula].astype(np.int32)
    mol = Chem.MolFromSmiles(smiles)
    mass = float(Descriptors.ExactMolWt(mol))
    return rec, f_form, f_mass, mass


def test_wl_atom_hashes_permutation_invariance() -> None:
    smi = "Cc1ccc(C(=O)c2ccc(O)cc2)cc1"
    mol = Chem.MolFromSmiles(smi)
    af = atom_features(mol)
    b, bf = bond_features(mol)
    h1 = wl_atom_hashes(af, b, bf)

    # Permute atom indices and reverse bond order
    rng = np.random.default_rng(7)
    perm = rng.permutation(af.shape[0])
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    af_p = af[perm]
    b_p = np.column_stack([inv[b[:, 1]], inv[b[:, 0]]])[::-1].astype(np.int16)
    bf_p = bf[::-1].copy()
    h2 = wl_atom_hashes(af_p, b_p, bf_p)

    np.testing.assert_array_equal(h2, h1[perm])


def test_synthetic_isomer_conserved_vs_shifted_separation() -> None:
    """Two exact-same-formula positional isomers C1 vs C2 relative to analog A.

    Analog A: 4-hydroxybenzophenone (`O=C(c1ccccc1)c1ccc(O)cc1`), mass ~198.068 Da.
      - Ring 1 (phenyl) acylium ion: [C7H5O]+ (~105.0335 Da)
      - Ring 2 (4-hydroxyphenyl) acylium ion: [C7H5O2]+ (~121.0284 Da)
    True isomer C1: methyl on Ring 2 (`Cc1cc(O)ccc1C(=O)c1ccccc1`), +CH2 (+14.01565 Da):
      - Ring 1 peak CONSERVED at 105.0335
      - Ring 2 peak SHIFTED to 121.0284 + 14.01565 = 135.0441
    Rival isomer C2: methyl on Ring 1 (`Cc1ccc(C(=O)c2ccc(O)cc2)cc1`), exact same formula & mass!
      - C2 puts the modification on Ring 1 instead of Ring 2 -> contradicts BOTH peaks!
    """
    smi_a = "O=C(c1ccccc1)c1ccc(O)cc1"
    smi_c1 = "Cc1cc(O)ccc1C(=O)c1ccccc1"
    smi_c2 = "Cc1ccc(C(=O)c2ccc(O)cc2)cc1"

    rec_a, _, _, mass_a = _pack_mol(smi_a)
    rec_c1, ff1, fm1, mass_c1 = _pack_mol(smi_c1)
    rec_c2, ff2, fm2, mass_c2 = _pack_mol(smi_c2)
    assert abs(mass_c1 - mass_c2) < 1e-6

    delta_m = mass_c1 - mass_a  # +14.01565 Da
    h_a = wl_atom_hashes(rec_a.atom_feat, rec_a.bonds, rec_a.bond_feat)

    # Analog spectrum S_A: peaks at 105.0335 (Ring1-CO+) and 121.0284 (Ring2-CO+)
    mz_a = np.array([105.03349, 121.02841], dtype=np.float64)
    w_a = np.array([0.5, 0.5], dtype=np.float32)

    # Query spectrum S_Q (of C1): Ring 1 CONSERVED (105.0335), Ring 2 SHIFTED (+14.01565 -> 135.0441)
    mz_q = np.array([105.03349, 121.02841 + delta_m], dtype=np.float64)
    w_q = np.array([0.5, 0.5], dtype=np.float32)
    pmz_q = mass_c1 + PROTON_MASS

    def _run(rec, ff, fm, mass, mirror=False):
        return score_candidate_against_analogs(
            mz_q,
            w_q,
            pmz_q,
            PROTON_MASS,
            mass,
            rec.atom_feat,
            rec.bonds,
            rec.bond_feat,
            rec.frag_lo,
            rec.frag_hi,
            rec.frag_cuts,
            ff,
            fm,
            np.array([1], dtype=np.uint8),
            np.array([0.85], dtype=np.float32),
            np.array([mass_a], dtype=np.float64),
            mz_a,
            w_a,
            np.array([0, len(mz_a)], dtype=np.int32),
            h_a,
            np.array([0, h_a.shape[0]], dtype=np.int32),
            mirror,
            0,
        )[0]

    f1 = _run(rec_c1, ff1, fm1, mass_c1)
    f2 = _run(rec_c2, ff2, fm2, mass_c2)
    f1_mir = _run(rec_c1, ff1, fm1, mass_c1, mirror=True)

    assert f1.shape == (N_PAIR_FEATURES,)
    # Both see 1 conserved peak and 1 shifted peak
    assert f1[4] == pytest.approx(1.0)
    assert f1[5] == pytest.approx(1.0)
    # True isomer C1 must strictly beat rival C2 on conserved, shifted, and exact_delta_score!
    assert f1[13] > f2[13], f"Expected C1 cons_centered_sum > C2: {f1[13]} vs {f2[13]}"
    assert f1[14] > f2[14], f"Expected C1 shift_centered_sum > C2: {f1[14]} vs {f2[14]}"
    assert f1[25] > f2[25], f"Expected C1 exact_delta_score > C2: {f1[25]} vs {f2[25]}"
    assert f1[25] > 0.0 and f2[25] < 0.0
    # Mirror-shift control destroys shifted peak match
    assert f1_mir[5] == pytest.approx(0.0)
    assert f1[25] > f1_mir[25]


def test_exact_match_masking_and_vanished_peak() -> None:
    smi_a = "O=C(c1ccccc1)c1ccc(O)cc1"
    smi_c1 = "Cc1cc(O)ccc1C(=O)c1ccccc1"
    smi_c2 = "Cc1ccc(C(=O)c2ccc(O)cc2)cc1"

    rec_a, _, _, mass_a = _pack_mol(smi_a)
    rec_c1, ff1, fm1, mass_c1 = _pack_mol(smi_c1)
    rec_c2, ff2, fm2, mass_c2 = _pack_mol(smi_c2)
    h_a = wl_atom_hashes(rec_a.atom_feat, rec_a.bonds, rec_a.bond_feat)

    # Analog has 105.0335 and 121.0284; Query ONLY has 105.0335 (121.0284 VANISHED!)
    mz_a = np.array([105.03349, 121.02841], dtype=np.float64)
    w_a = np.array([0.5, 0.5], dtype=np.float32)
    mz_q = np.array([105.03349], dtype=np.float64)
    w_q = np.array([1.0], dtype=np.float32)
    pmz_q = mass_c1 + PROTON_MASS

    # Masked exact match (ana_valid = [0]) must return all zeros
    f_masked = score_candidate_against_analogs(
        mz_q, w_q, pmz_q, PROTON_MASS, mass_c1,
        rec_c1.atom_feat, rec_c1.bonds, rec_c1.bond_feat,
        rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
        np.array([0], dtype=np.uint8), np.array([0.99], dtype=np.float32),
        np.array([mass_a], dtype=np.float64), mz_a, w_a, np.array([0, 2], dtype=np.int32),
        h_a, np.array([0, h_a.shape[0]], dtype=np.int32), False, 0,
    )[0]
    np.testing.assert_array_equal(f_masked, np.zeros(N_PAIR_FEATURES, dtype=np.float32))

    # Vanished peak 121.0284: C2 left Ring 2 intact -> contradicts vanished peak (vanish_centered_contra > C1)!
    f1 = score_candidate_against_analogs(
        mz_q, w_q, pmz_q, PROTON_MASS, mass_c1,
        rec_c1.atom_feat, rec_c1.bonds, rec_c1.bond_feat,
        rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
        np.array([1], dtype=np.uint8), np.array([0.85], dtype=np.float32),
        np.array([mass_a], dtype=np.float64), mz_a, w_a, np.array([0, 2], dtype=np.int32),
        h_a, np.array([0, h_a.shape[0]], dtype=np.int32), False, 0,
    )[0]
    f2 = score_candidate_against_analogs(
        mz_q, w_q, pmz_q, PROTON_MASS, mass_c2,
        rec_c2.atom_feat, rec_c2.bonds, rec_c2.bond_feat,
        rec_c2.frag_lo, rec_c2.frag_hi, rec_c2.frag_cuts, ff2, fm2,
        np.array([1], dtype=np.uint8), np.array([0.85], dtype=np.float32),
        np.array([mass_a], dtype=np.float64), mz_a, w_a, np.array([0, 2], dtype=np.int32),
        h_a, np.array([0, h_a.shape[0]], dtype=np.int32), False, 0,
    )[0]
    # C1 modified Ring 2 (so vanishes 121.0284 naturally), C2 kept Ring 2 conserved -> higher contradiction
    assert f2[24] > f1[24], f"Expected C2 vanish_centered_contra > C1: {f2[24]} vs {f1[24]}"
    assert f1[25] > f2[25]


def test_specdelta_net_masking_and_mu_cons_invariance() -> None:
    """Verify SpecDeltaNetV1 all-masked zero output and strict mu_cons invariance of shift_align head."""
    import torch

    from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col
    from casmi.specworld.specdelta_model import SpecDeltaConfig, SpecDeltaNetV1

    torch.manual_seed(0)
    model = SpecDeltaNetV1(SpecDeltaConfig(d_model=32, n_heads=2, n_layers=1, d_shift=16)).eval()

    x = torch.randn(2, 4, 6, N_PAIR_FEATURES)
    valid = torch.ones(2, 4, 6, dtype=torch.bool)
    valid[0, 1, :] = False  # candidate with zero valid non-exact analogs

    s_full, s_shift = model(x, valid)
    assert s_full.shape == (2, 4) and s_shift.shape == (2, 4)
    assert torch.isfinite(s_full).all() and torch.isfinite(s_shift).all()
    # All-masked candidate must output exact 0.0
    assert float(s_full[0, 1].item()) == 0.0
    assert float(s_shift[0, 1].item()) == 0.0

    # Perturbing mu_cons (index 3) MUST NOT change sdelta_shift_align (0.0 ULP invariant!)
    x2 = x.clone()
    x2[..., 3] = x2[..., 3] + 10.0
    _, s_shift2 = model(x2, valid)
    assert torch.allclose(s_shift, s_shift2, atol=0.0, rtol=0.0)

    # Pure-physics allowlist check for Clean Slim-Stack Issuer v2
    assert is_allowed_extra_physics_col("sdelta_score")
    assert is_allowed_extra_physics_col("sdelta_shift_align")
    assert not is_allowed_extra_physics_col("sdelta_in_library")
    assert not is_allowed_extra_physics_col("sdelta_pc_sids")

