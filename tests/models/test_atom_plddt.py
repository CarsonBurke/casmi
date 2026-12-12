"""Unit tests for Track G: Atom-pLDDT MCS labels, head architecture, anti-shortcut loss, and 2-switch search."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem

from casmi.generate.switch import from_smiles, switches, units
from casmi.plddt.mcs_data import assign_mass_matched_shuffles, compute_mcs_atom_mask
from casmi.plddt.model import AtomPLDDTConfig, AtomPLDDTHead
from casmi.plddt.search import score_switches_plddt_refined
from casmi.plddt.train import compute_plddt_loss, top_k_wrong_hit_rate, within_molecule_auroc


def test_compute_mcs_atom_mask_regioisomer() -> None:
    # Ortho-cresol vs para-cresol: methyl shifts position -> 1 atom outside MCS on 8 heavy atoms (fw = 0.125)
    # Use a 2-group regioisomer: 2-ethylphenol vs 4-ethylphenol (2/9 = 0.222 wrong)
    m_cand = Chem.MolFromSmiles("CCc1ccccc1O")
    m_true = Chem.MolFromSmiles("CCc1ccc(O)cc1")
    out = compute_mcs_atom_mask(m_cand, m_true, timeout=1)
    assert out is not None
    y_atom, fw, n_m = out
    assert y_atom.shape == (m_cand.GetNumAtoms(),)
    assert 0.10 <= fw <= 0.40
    assert n_m >= 1
    assert np.all((y_atom >= 0.0) & (y_atom <= 1.0))
    # At least one atom in MCS and at least one outside
    assert (y_atom >= 0.5).any() and (y_atom < 0.5).any()


def test_assign_mass_matched_shuffles_respects_owner_and_split() -> None:
    pmz = np.array([300.1, 300.2, 300.15, 500.0, 500.3, 300.12, 300.25], dtype=np.float32)
    mids = np.array([10, 10, 11, 12, 13, 20, 21], dtype=np.int64)
    split = np.array([0, 0, 0, 0, 0, 1, 1], dtype=np.int8)
    shuf = assign_mass_matched_shuffles(pmz, mids, split, max_delta_da=1.5, seed=7)
    for i in range(len(pmz)):
        j = int(shuf[i])
        assert split[j] == split[i]
        assert mids[j] != mids[i]
    # Pairs 0, 1 (pmz ~300) should match pair 2 (pmz 300.15), not 500 Da!
    assert shuf[0] == 2 and shuf[1] == 2
    assert shuf[5] == 6 and shuf[6] == 5


def test_atom_plddt_head_forward_backward_and_padding_safety() -> None:
    torch.manual_seed(0)
    cfg = AtomPLDDTConfig(d_mol=32, d_spec=48, d_head=32, n_heads=4, n_graph_layers=2, a_max=12)
    head = AtomPLDDTHead(cfg)

    B, C, A, P = 3, 2, 12, 16
    atom_states = torch.randn(2 * B, C, A, 32)
    atom_valid = torch.zeros(2 * B, C, A, dtype=torch.bool)
    atom_valid[:, :, :8] = True
    # Also test a completely empty molecule slot (0 valid atoms) to guarantee zero NaNs
    atom_valid[0, 1, :] = False
    atom_ev = torch.randn(2 * B, C, A, 20)
    qp = torch.randn(2 * B, P, 48)
    peak_valid = torch.zeros(2 * B, P, dtype=torch.bool)
    peak_valid[:, :10] = True
    peak_valid[1, :] = False  # empty spectrum edge case
    peak_cand_feat = torch.randn(2 * B, C, P, 4)
    atom_peak_bias = torch.rand(2 * B, C, A, P)
    bond_adj = torch.zeros(2 * B, C, A, A, dtype=torch.long)
    for i in range(7):
        bond_adj[:, :, i, i + 1] = 1
        bond_adj[:, :, i + 1, i] = 1

    out = head(atom_states, atom_valid, atom_ev, qp, peak_valid, peak_cand_feat, atom_peak_bias, bond_adj)
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Non-finite values in {k}"
    assert out["atom_logit"].shape == (2 * B, C, A)
    assert out["mol_score"].shape == (2 * B, C)
    # Padded atoms must be strictly zeroed
    assert (out["atom_logit"][~atom_valid] == 0.0).all()
    assert (out["p_atom"][~atom_valid] == 0.0).all()

    # Restore valid atoms on slot (0,1) for loss backward test
    atom_valid[0, 1, :8] = True
    out2 = head(atom_states, atom_valid, atom_ev, qp, peak_valid, peak_cand_feat, atom_peak_bias, bond_adj)
    y_mcs = torch.zeros(B, A)
    y_mcs[:, :5] = 1.0
    loss, stats_vec = compute_plddt_loss(out2, atom_valid, y_mcs)
    assert torch.isfinite(loss)
    assert stats_vec.shape == (8,) and torch.isfinite(stats_vec).all()
    loss.backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_within_molecule_metrics_and_refined_switch_scoring() -> None:
    y = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    perfect = np.array([0.1, 0.1, 0.2, 0.2, 0.9, 0.8], dtype=np.float32)
    inverted = 1.0 - perfect
    assert within_molecule_auroc(perfect, y) == pytest.approx(1.0)
    assert within_molecule_auroc(inverted, y) == pytest.approx(0.0)
    any3, p3 = top_k_wrong_hit_rate(perfect, y, k=3)
    assert any3 == 1.0 and p3 == pytest.approx(2.0 / 3.0)

    # Refined switch scoring prioritizes switches touching high p_wrong atoms
    g = from_smiles("CC(=O)Oc1ccccc1C(=O)O")
    assert g is not None
    sw = switches(g.bonds, g.hs, units(g.bonds, g.hs))
    assert sw.shape[0] > 0
    p_wrong = np.full(len(g), 0.1, dtype=np.float32)
    p_wrong[0] = 0.95
    p_wrong[1] = 0.90
    order, scores = score_switches_plddt_refined(sw, g.bonds, p_wrong, top_k_atoms=4, strain_penalty=0.25)
    assert len(order) > 0
    assert scores[0] >= scores[-1]
    top_ends = sw[order[0], 3:7]
    assert 0 in top_ends or 1 in top_ends
