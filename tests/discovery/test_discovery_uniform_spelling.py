"""Synthetic traversal checks, including an independent stereo-free chemistry oracle."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from casmi.denovo.tokens import Vocab
from casmi.structure import certify, graph
from scripts.discovery import uniform_spelling as u

VOCAB = Vocab(
    tuple(
        [
            "<pad>",
            "<bos>",
            "<eos>",
            "#",
            "%10",
            "%11",
            "%12",
            "(",
            ")",
            "-",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "=",
            "Br",
            "C",
            "Cl",
            "F",
            "I",
            "N",
            "O",
            "P",
            "S",
            "[C-]",
            "[CH2-]",
            "[CH]",
            "[C]",
            "[N+]",
            "[N-]",
            "[NH+]",
            "[NH2+]",
            "[NH3+]",
            "[N]",
            "[O-]",
            "[O]",
            "[P+]",
            "[S+]",
            "[S-]",
            "[c-]",
            "[n+]",
            "[nH]",
            "c",
            "n",
            "o",
            "p",
            "s",
        ]
    )
)
LAW, PUNCT, READ = u._tables(VOCAB)


def arrays(mol):
    atom, ends, bonds = graph.drawn_graph(mol)
    labels = u._labels(graph.clipped(atom), LAW)
    return (
        labels,
        ends.astype(np.int16),
        bonds[:, 0].copy(),
        np.array([0, len(labels)]),
        np.array([0, len(bonds)]),
    )


def serialize(mol, limit=162):
    a = arrays(mol)
    tokens, length, status = u._serialize(*a, PUNCT, READ, limit)
    return VOCAB.decode(tokens[0]), int(length[0]), int(status[0])


@pytest.mark.parametrize(
    "source",
    [
        "O",
        "BrCCCl",
        "CCN(CC)CC",
        "CC(=O)O",
        "N#CC=C",
        "C#CC#C",
        "c1#ccccc1",
        "c1ccccc1-c1ccncc1",
        "CC1CCC1",
        "C1CC2CCC1C2",
        "C12C3C4C1C5C2C3C45",
        "C1=CNC=C1",
        "c1ccc2ccccc2c1",
        "O=c1cc[nH]cc1",
        "[N+](=O)([O-])c1ccccc1",
        "C[NH2+]C",
        "OP(=O)(O)O",
        "CS(=O)(=O)C",
        "C[N+]1=CC=CC=C1",
        "S=C1NC=CN1",
        "C1=CCC2(C1)CCOC2",
        "C1CCC2C3(C4CC2CC4)CCC13",
        "N1CCCC1C(=O)O",
    ],
)
def test_independent_synthetic_round_trip_and_atom_permutation(source):
    mol = Chem.MolFromSmiles(source)
    assert mol is not None
    text, size, status = serialize(mol)
    assert status == 0 and size == len(VOCAB.encode(text))
    seen = Chem.MolFromSmiles(text)
    assert seen is not None
    assert Chem.MolToSmiles(seen, isomericSmiles=False) == Chem.MolToSmiles(mol, isomericSmiles=False)
    other = Chem.RenumberAtoms(mol, list(range(mol.GetNumAtoms()))[::-1])
    assert serialize(other) == (text, size, status)


def test_degree_ties_and_canonical_input_order():
    assert serialize(Chem.MolFromSmiles("CCO")) == serialize(Chem.MolFromSmiles("OCC"))
    assert serialize(Chem.MolFromSmiles("c1ccccc1")) == serialize(Chem.MolFromSmiles("C1=CC=CC=C1"))
    assert serialize(Chem.MolFromSmiles("c1ccccc1-c1ccccc1"))[0].count("-") == 1


def test_overlength_disconnected_and_unknown_atoms_have_no_tokens():
    assert serialize(Chem.MolFromSmiles("C")) == ("", 0, 1)
    assert serialize(Chem.MolFromSmiles("CCO"), 4) == ("", 0, 5)
    assert serialize(Chem.MolFromSmiles("CC.O")) == ("", 0, 3)
    assert serialize(Chem.MolFromSmiles("[Na+]")) == ("", 0, 1)


def test_independent_reader_rejects_branch_bond_or_ring_corruption():
    labels, ends, kinds, _, _ = arrays(Chem.MolFromSmiles("OC1CCC(=O)CC1"))
    off, nbr, bond = certify.csr_of(len(labels), ends, kinds)
    cert = certify.certificate(labels, off, nbr, bond)
    seq, perm, why = u._write(cert, PUNCT)
    assert not why and u._verified(cert, seq, perm, PUNCT, READ)
    for old, new in [("1", "2"), ("(", "1"), ("O", "C"), ("=", "#")]:
        broken = seq.copy()
        broken[np.flatnonzero(broken == VOCAB.index[old])[0]] = VOCAB.index[new]
        assert not u._verified(cert, broken, perm, PUNCT, READ)
    assert not u._verified(cert, seq, np.zeros_like(perm), PUNCT, READ)


def tiny():
    raw = VOCAB.encode("CO")
    tok = np.zeros((2, 162), np.uint8)
    tok[0, : len(raw)] = raw
    formula = np.zeros((2, 16), np.int16)
    formula[0, [0, 1, 3]] = [1, 4, 1]
    return u.original.Inputs(np.array([1, 0]), formula, tok, np.array([4, 0]), u.SLOTS, u.ORDER)


def test_corrupt_release_and_symlinks_rejected(tmp_path, monkeypatch):
    root = tmp_path / "release"
    root.mkdir()
    monkeypatch.setattr(u, "ROOT", root)
    monkeypatch.setattr(u, "N", 2)
    monkeypatch.setattr(u.original, "_manifest", lambda: (VOCAB, None, None))
    monkeypatch.setattr(u, "_base", tiny)
    sha = u._save(root, tiny(), {}, u._binding())
    np.testing.assert_array_equal(u.load(sha).tokens, tiny().tokens)
    with pytest.raises(ValueError, match="binding"):
        u.load("unexpected")
    outside = tmp_path / "tokens.npy"
    (root / "tokens.npy").rename(outside)
    (root / "tokens.npy").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        u.load(sha)
    (root / "tokens.npy").unlink()
    (root / "tokens.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="binding"):
        u.load(sha)


def test_endpoints_preserve_neutral_h_and_support(monkeypatch):
    monkeypatch.setattr(u, "N", 2)
    data = tiny()
    data.formula[0, 1] += 1
    result = u._validate(data, data.tokens, data.length, VOCAB)
    assert result.formula[0, 1] == data.formula[0, 1]
    t = data.tokens.copy()
    t[0, 1] = VOCAB.index["O"]
    with pytest.raises(ValueError, match="element"):
        u._validate(data, t, data.length, VOCAB)
    with pytest.raises(ValueError, match="framing"):
        u._validate(data, t[::-1], data.length[::-1], VOCAB)
