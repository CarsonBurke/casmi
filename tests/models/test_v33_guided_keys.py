"""Never reuse an InChI key across a changed graph or an unprovable comparison."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest
from rdkit import Chem

from casmi.v32 import c3


def _key(mol, seen=()):
    return c3._fast_guided_metric_key(
        mol, "", c3.metric_key, use_fast_mk=True, seen_mk=set(seen), mk_to_c3_row={}, seed_mks=set()
    )


@pytest.mark.parametrize(
    "smi",
    [
        "c1ccccc1",
        "CC(=O)CC(C)=O",
        "C=C(O)CC(C)=O",
        "[13CH3]C(=O)N",
        "[O-]C(=O)c1ccccc1.[Na+]",
        "NC1=NC=NC2=C1NC=N2",
    ],
)
def test_key_and_skip_flags_match_full_enumeration(smi):
    mol = Chem.MolFromSmiles(smi)
    with patch.object(c3, "_guided_graph_bytes", lambda _: None):
        expected = _key(mol)
    assert _key(mol) == expected
    ik = Chem.MolToInchiKey(mol)[:14]
    assert _key(mol, [ik]) == (ik, True)


def test_only_identical_noncoordinate_graphs_skip_second_inchi(monkeypatch):
    mol = Chem.MolFromSmiles("c1ccccc1")
    clone = Chem.Mol(mol)
    te = Mock()
    helpers = dict(c3._guided_rdkit_helpers(), fast_te=te, bounded_te=te)
    monkeypatch.setattr(c3, "_guided_rdkit_helpers", lambda: helpers)
    real = Chem.MolToInchiKey
    tracker = Mock(wraps=real)
    monkeypatch.setattr(Chem, "MolToInchiKey", tracker)
    te.Canonicalize.return_value = clone
    assert _key(mol) == (real(mol)[:14], False)
    assert tracker.call_count == 1

    changed = Chem.MolFromSmiles("C1=CC=CCC1")
    te.Canonicalize.return_value = changed
    tracker.reset_mock()
    assert _key(mol) == (real(changed)[:14], False)
    assert tracker.call_count == 2

    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
    te.Canonicalize.return_value = Chem.Mol(mol)
    tracker.reset_mock()
    assert _key(mol) == (real(mol)[:14], False)
    assert tracker.call_count == 2


def test_unavailable_serialization_falls_back():
    mol = Mock()
    mol.GetNumConformers.return_value = 0
    mol.ToBinary.side_effect = RuntimeError("unsupported")
    assert c3._guided_graph_bytes(mol) is None
