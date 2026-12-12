"""Synthetic permutations of the exact native RDKit v1 target."""

from __future__ import annotations

import pickle
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem

from casmi.inverse import invariant_torsion as tt
from casmi.inverse.fingerprint import fingerprint_mol
from casmi.structure import graph


def legacy(mol):
    idx, _ = fingerprint_mol(mol)
    result = np.zeros(7168, np.uint8)
    result[idx] = 1
    return np.r_[np.arange(256, dtype=np.uint8), np.packbits(result)]


def fixture(monkeypatch, mols):
    atoms, ends, features = zip(*(graph.drawn_graph(m) for m in mols), strict=True)
    col = dict(
        status=np.zeros(len(mols), np.uint8),
        atom_off=np.cumsum([0, *map(len, atoms)]),
        bond_off=np.cumsum([0, *map(len, ends)]),
        atom=np.concatenate(atoms),
        bond=np.concatenate(ends),
        bond_feat=np.concatenate(features),
    )
    fake = SimpleNamespace(root=Path(tt.STORE), columns=lambda: col)
    monkeypatch.setattr(graph, "graph_cache", lambda: fake)
    return np.stack([legacy(m) for m in mols]), np.arange(len(mols)), col


def encoded(values, rows, strict=False):
    return tt.project(values, rows, channels=tt.V1_CHANNELS, strict=strict)


@pytest.mark.slow(reason="one-time compilation of the production Numba graph traversal")
@pytest.mark.parametrize("source", ["CC1CO1", "C1C2OC12", "C1CC1", "C1OC1", "CCO", "CC1CCC1"])
def test_all_orders_and_all_three_non_torsion_families_preserved(source, monkeypatch):
    mol = Chem.MolFromSmiles(source)
    mols = [Chem.RenumberAtoms(mol, list(order)) for order in permutations(range(mol.GetNumAtoms()))]
    raw, ids, _ = fixture(monkeypatch, mols)
    before = raw.copy()
    packet = encoded(raw, ids)
    trusted, binding = tt.for_fit(packet)
    strict = tt.for_retrieval(encoded(raw, ids, True), binding)
    np.testing.assert_array_equal(trusted, strict)
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(trusted[:, :1024], raw[:, :1024])
    assert np.all(trusted[:, 1024:] == trusted[0, 1024:])
    if source == "CC1CO1":
        assert packet.triangle_rows == packet.triangles == 24
        assert packet.changed_rows > 0
        assert np.unique(raw[:, 1024:], axis=0).shape[0] > 1
        # C with degree two has the smallest torsion atom code on the ring.
        np.testing.assert_array_equal(trusted[0], legacy(Chem.RenumberAtoms(mol, [0, 2, 1, 3])))
    if source in ("C1CC1", "CC1CCC1", "CCO"):
        assert packet.changed_rows == 0


def test_triangle_hash_shared_with_a_simple_path_survives(monkeypatch):
    # Both components contain the same C3-C2-O2-C3 torsion code.
    mol = Chem.MolFromSmiles("CC1CO1.CC(C)COC(C)C")
    alternate = Chem.RenumberAtoms(mol, [0, 2, 1, *range(3, mol.GetNumAtoms())])
    raw, ids, _ = fixture(monkeypatch, [mol, alternate])
    fixed, _ = tt.for_fit(encoded(raw, ids))
    old = np.unpackbits(raw[0, 1024:])
    new = np.unpackbits(fixed[0, 1024:])
    assert old[6395 - 6144] == new[6395 - 6144] == 1
    np.testing.assert_array_equal(fixed[0], fixed[1])
    np.testing.assert_array_equal(fixed[0], raw[1])


@pytest.mark.parametrize(
    "text",
    [
        "C1CC2OC12",
        "c1ccccc1C1ON1",
        "O=P(O)(O)C1CN1",
        "[NH3+]C1CO1",
        "CCC1=CC=C1",
        "O=C1CCC1",
        "CS(=O)(=O)C1CO1",
        "C#CC1NC1",
        "O",
    ],
)
def test_real_v1_chemistry_and_repeated_caller_order(text, monkeypatch):
    mol = Chem.MolFromSmiles(text)
    rev = Chem.RenumberAtoms(mol, list(range(mol.GetNumAtoms()))[::-1])
    raw, ids, _ = fixture(monkeypatch, [mol, rev])
    order = [1, 0, 1]
    packet = encoded(raw[order], ids[order], True)
    result, fit = tt.for_fit(packet)
    assert not result.flags.writeable and fit["rows"] == len(order)
    assert np.all(result == result[0])
    raw[:] = 0
    np.testing.assert_array_equal(result, tt.for_retrieval(packet, fit))


def test_legacy_or_unsupported_inputs_rejected(monkeypatch):
    raw, ids, col = fixture(monkeypatch, [Chem.MolFromSmiles("CC1CO1")])
    packet = encoded(raw, ids)
    _, fit = tt.for_fit(packet)
    for invalid in [
        raw,
        None,
        {},
        {"contract": tt.contract()},
        dict(fit, contract={"channels": list(tt.V1_CHANNELS)}),
        dict(fit, graph_rows="z" * 64),
        dict(fit, rows=True),
        dict(fit, changed_rows=5),
        dict(fit, extra=1),
        dict(fit, contract=dict(tt.contract(), source="0" * 64)),
    ]:
        with pytest.raises(ValueError, match="matched v2"):
            tt.for_retrieval(packet, invalid)
    with pytest.raises(ValueError, match="matched v2"):
        tt.for_retrieval(raw, fit)
    with pytest.raises(ValueError, match="fit requires"):
        tt.for_fit(raw)
    with pytest.raises(ValueError, match="nonempty"):
        tt.for_fit(encoded(raw[:0], ids[:0]))
    with pytest.raises(ValueError, match="issuer"):
        replace(packet, _payload=raw.tobytes())
    with pytest.raises(TypeError, match="ephemeral"):
        pickle.dumps(packet)
    with pytest.raises(ValueError, match="use project"):
        tt.Packet(None, raw.tobytes(), "0" * 64, "0" * 64, 0, 0, 0)
    with pytest.raises(ValueError, match="legacy v1"):
        tt.project(raw, ids, channels=tt.CHANNELS)
    for wrong in [np.array([-1]), np.array([1]), np.array([0.0])]:
        with pytest.raises(ValueError):
            encoded(raw, wrong)
    raw[0, -1] ^= 1
    with pytest.raises(ValueError, match="legacy torsion"):
        encoded(raw, ids)
    raw[0, -1] ^= 1
    col["status"][0] = 1
    with pytest.raises(ValueError, match="unavailable"):
        encoded(raw, ids)


def test_bad_cache_header_or_triangle_flag_rejected(monkeypatch):
    raw, ids, col = fixture(monkeypatch, [Chem.MolFromSmiles("CC1CO1")])
    col["atom"][:, 6] = 0
    with pytest.raises(ValueError, match="three-ring"):
        encoded(raw, ids, True)
    col["bond_off"][-1] += 1
    with pytest.raises(ValueError, match="offsets"):
        encoded(raw, ids)
