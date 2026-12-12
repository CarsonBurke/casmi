"""Unit tests for SpecUni Error-Map Guided 1-Edit Search (`casmi.absent.error_map_edit`)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.absent import error_map_edit as eme
from casmi.chem import metric_key
from casmi.generate.switch import from_smiles, switches, units


def _synthetic_error_map_fixture(abs_p_sub1: float = 0.85, abs_p_intact: float = 0.90):
    """Build a minimal 6-atom molecule fixture with 3 formulas:
    - formula 0: atoms {0, 1, 2} (mask 0b000111 = 7)  -> bright ABSENT ion
    - formula 1: atoms {3, 4, 5} (mask 0b111000 = 56) -> SUPPORTED observed peak
    - formula 2: atoms {0..5}    (mask 0b111111 = 63) -> intact precursor (excluded when exclude_intact=True)
    """
    raw = {
        "n": torch.tensor([6], dtype=torch.long),
        "m_atoms": torch.tensor([6], dtype=torch.long),
        "m_frags": torch.tensor([3], dtype=torch.long),
        "m_formulas": torch.tensor([3], dtype=torch.long),
        "frag_lo": torch.tensor([0b000111, 0b111000, 0b111111], dtype=torch.int64),
        "frag_hi": torch.zeros(3, dtype=torch.int64),
        "frag_formula": torch.tensor([0, 1, 2], dtype=torch.long),
    }
    physical = {
        "formula_mol": torch.tensor([0, 0, 0], dtype=torch.long),
        "row_formula": torch.tensor([0, 1, 2], dtype=torch.long),
        "n_formulas": 3,
    }
    meta = {
        "cand_mol": torch.tensor([[0]], dtype=torch.long),
        "cand_valid": torch.tensor([[True]], dtype=torch.bool),
        "inst_to_bag": torch.tensor([0], dtype=torch.long),
        "inst_to_cand": torch.tensor([0], dtype=torch.long),
        "inst_valid": torch.tensor([True], dtype=torch.bool),
    }
    fwd_ev = {
        "top_p": torch.tensor([[abs_p_sub1, abs_p_intact]], dtype=torch.float32),
        "top_valid": torch.tensor([[True, True]], dtype=torch.bool),
        "top_row": torch.tensor([[0, 2]], dtype=torch.long),
        "e_peak": torch.tensor([0], dtype=torch.long),
        "e_row": torch.tensor([1], dtype=torch.long),
        "ew": torch.tensor([1.0], dtype=torch.float32),
        "real_e": torch.tensor([True], dtype=torch.bool),
        "peak_w": torch.tensor([0.75], dtype=torch.float32),
        "peak_spec": torch.tensor([0], dtype=torch.long),
        "supported": torch.tensor([1.0], dtype=torch.float32),
        "bilateral_ll": torch.tensor([-2.5], dtype=torch.float32),
    }
    return fwd_ev, raw, physical, meta


def test_per_atom_error_map_finiteness_and_absent_ion_sensitivity():
    fwd_lo, raw, physical, meta = _synthetic_error_map_fixture(abs_p_sub1=0.20, abs_p_intact=0.95)
    fwd_hi, _, _, _ = _synthetic_error_map_fixture(abs_p_sub1=0.90, abs_p_intact=0.95)

    e_lo, ea_lo, es_lo, ll_lo = eme.compute_per_atom_error_maps(
        fwd_lo, raw, physical, meta, a_max=10, lam=1.0, exclude_intact=True
    )
    e_hi, ea_hi, es_hi, ll_hi = eme.compute_per_atom_error_maps(
        fwd_hi, raw, physical, meta, a_max=10, lam=1.0, exclude_intact=True
    )

    for t in (e_lo, ea_lo, es_lo, ll_lo, e_hi, ea_hi, es_hi, ll_hi):
        assert torch.isfinite(t).all()

    # Absent ion probability strictly increases e_abs on atoms {0,1,2} and leaves {3,4,5} at 0
    assert torch.allclose(ea_lo[0, 0, :3], torch.full((3,), 0.20), atol=1e-5)
    assert torch.allclose(ea_hi[0, 0, :3], torch.full((3,), 0.90), atol=1e-5)
    assert torch.allclose(ea_hi[0, 0, 3:6], torch.zeros(3), atol=1e-5)

    # Supported peak protects atoms {3,4,5}
    assert torch.allclose(es_hi[0, 0, :3], torch.zeros(3), atol=1e-5)
    assert torch.allclose(es_hi[0, 0, 3:6], torch.full((3,), 0.75), atol=1e-5)

    # Combined error e(a) = e_abs(a) - lam * e_supp(a) strictly separates wrong vs verified core
    assert float(e_hi[0, 0, :3].min()) > float(e_hi[0, 0, 3:6].max())
    # Padded atoms >= 6 are zeroed out
    assert torch.allclose(e_hi[0, 0, 6:], torch.zeros(4))
    assert torch.allclose(ll_hi, torch.tensor([[-2.5]]))


@pytest.mark.parametrize(
    "smiles",
    [
        "CC(=O)Oc1ccccc1C(=O)O",
        "COc1ccc(CC(=O)O)cc1O",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    ],
)
def test_exact_formula_conservation_and_guided_site_restriction(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    expected_formula = CalcMolFormula(mol)
    seed_mk = metric_key(smiles)
    g = from_smiles(smiles)
    assert g is not None

    n_atoms = len(g)
    atom_error = np.linspace(1.0, -1.0, n_atoms, dtype=np.float32)

    # Verify site restriction: every guided switch touches at least one of top-4 atoms
    us = units(g.bonds, g.hs)
    sw = switches(g.bonds, g.hs, us)
    order, scores = eme.score_switch_sites(sw, atom_error, top_k_atoms=4, mode="guided")
    assert len(order) > 0
    assert np.all(np.diff(scores) <= 1e-6)
    hot = set(np.argsort(-atom_error)[:4].tolist())
    for idx in order[:32]:
        ends = {int(x) for x in sw[idx, 3:7] if x >= 0}
        assert ends & hot, f"switch {ends} did not touch top-4 atoms {hot}"

    # Verify exact formula conservation, dedup, seed exclusion, and budget cap for BOTH modes
    for mode in ("guided", "uniform"):
        props = eme.propose_edits_for_query(
            [(smiles, atom_error)], budget=32, top_k_atoms=4, mode=mode, seed_rng=42
        )
        assert 0 < len(props) <= 32
        seen_mk = set()
        for p in props:
            m = Chem.MolFromSmiles(p.smiles)
            assert m is not None
            assert CalcMolFormula(m) == expected_formula
            assert p.mkey != seed_mk
            assert p.mkey not in seen_mk
            seen_mk.add(p.mkey)


def test_zero_pc_sids_and_compliance():
    import ast

    src = inspect.getsource(eme)
    tree = ast.parse(src)
    # Strip module/function/class docstrings so only executable code and string literals are checked
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                if isinstance(node.body[0].value.value, str):
                    node.body = node.body[1:]
    code_only = ast.unparse(tree).lower()
    assert "pc_sids" not in code_only
    assert "nist" not in code_only
    assert "h2_frozen" not in code_only
