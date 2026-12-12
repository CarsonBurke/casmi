"""Test against the actual training writer on synthetic molecules only."""

import numpy as np
import pytest
from rdkit import Chem

from casmi.aligned import pack
from casmi.denovo.tokens import Vocab
from casmi.molstore import atom_features, bond_features
from scripts.discovery import canonical_spelling as c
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
TABLES = u._tables(VOCAB)


def _graph(mol):
    atom = atom_features(mol)
    ends, feat = bond_features(mol)
    return u.Graphs(
        atom,
        ends.astype(np.int16),
        feat[:, 0].copy(),
        np.array([0, len(atom)]),
        np.array([0, len(ends)]),
        np.array([0]),
        np.array([0]),
    )


def _key(mol):
    return c._keys(_graph(mol))[0][0]


@pytest.mark.parametrize(
    "text",
    [
        "CC(=O)O",
        "O",
        "ClCCBr",
        "C[C@@H](O)F",
        "F/C=C\\F",
        "C[N+](C)(C)C",
        "C1=CC=C(C=C1)C(=O)[O-]",
        "N#Cc1ccccc1-c1ccncc1",
        "O=P(O)(O)OC",
        "c1cc[nH]c1",
        "C1CC2CCC1C2",
        "C12C3C4C1C5C2C3C45",
        "c1#ccccc1",
        "C1=CC=C[N-]1",
    ],
)
def test_matches_pack_spell_canonical_and_atom_renumbering(text, monkeypatch):
    mol = Chem.MolFromSmiles(text)
    key = _key(mol)
    assert key == _key(Chem.RenumberAtoms(mol, list(range(mol.GetNumAtoms()))[::-1]))
    monkeypatch.setattr(pack, "_VOCAB", VOCAB, raising=False)
    monkeypatch.setattr(pack, "_DRAWING", False, raising=False)
    _, spellings, canonical, _ = pack._spell((1, text, 0))
    value = c._emit(key)
    assert value[2] == "ok"
    seq, status = c._verify(key, value, VOCAB, TABLES, 162)
    if canonical:
        assert status == "ok" and len(spellings) == 1
        assert np.array_equal(seq, spellings[0])
    else:
        assert status == "lexeme" and seq is None and not spellings


def test_hydrogen_bond_charge_and_drawing_distinct():
    assert len({_key(Chem.MolFromSmiles(text)) for text in ("OC=C", "O=CC", "OCC", "[O-]CC", "[O]CC")}) == 5
    with pytest.raises(ValueError, match="outside lossless"):
        _key(Chem.MolFromSmiles("C"))


def test_property_cached_once_on_distinct_keys_and_no_parses(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "STORE", tmp_path / "cache")
    key = _key(Chem.MolFromSmiles("OCC"))
    reverse = _key(Chem.MolFromSmiles("CCO"))
    assert key == reverse
    monkeypatch.setattr(Chem, "MolFromSmiles", lambda *a: pytest.fail("parsed"))
    count = []
    original = c._emit

    def counted(key):
        count.append(key)
        return original(key)

    monkeypatch.setattr(c, "_emit", counted)
    first = c._property([key, reverse], 1)
    assert c._property([key], 1) == first and count == [key]
    assert first[key][0] == "CCO"


def test_legacy_identity_and_framing(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "STORE", tmp_path / "cache")
    monkeypatch.setattr(c, "_compute", lambda *a: pytest.fail("ignored existing property"))
    mol = Chem.MolFromSmiles("CCO")
    g = _graph(mol)
    seq = VOCAB.encode("CCO")
    tokens = np.zeros((2, 162), np.uint8)
    tokens[0, : len(seq)] = seq
    length = np.array([len(seq), 0])
    base = u.original.Inputs(np.array([0, 0]), np.zeros((2, 16), np.int16), tokens, length, "", "")
    out, n, stats = c._projection(g, base, VOCAB, {"CCO"}, 1)
    assert stats["fixed"] == 1
    assert np.array_equal(tokens, out) and np.array_equal(length, n)
    tokens[0, : len(seq)] = VOCAB.encode("OCC")
    keys, _ = c._keys(g)
    assert not c._fixed(g, keys, base, VOCAB, TABLES, {"OCC"})


def test_no_wrong_bonds_atoms_or_output_order():
    key = _key(Chem.MolFromSmiles("CCO"))
    text, order, status = c._emit(key)
    for bad in [("C=CO", order, status), ("CCN", order, status), (text, order[::-1], status)]:
        with pytest.raises(ValueError, match="graph mismatch"):
            c._verify(key, bad, VOCAB, TABLES, 162)
    assert c._verify(key, (text, order, status), VOCAB, TABLES, 4) == (None, "length")


def test_bundle_authenticated_before_use(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    root.mkdir()
    monkeypatch.setattr(c, "ROOT", root)
    data = u.original.Inputs(
        np.array([0]),
        np.zeros((1, 16), np.int16),
        np.zeros((1, 162), np.uint8),
        np.zeros(1, np.int64),
        "",
        "",
    )
    sha = u._save(root, data, {}, c._binding())
    with pytest.raises(ValueError, match="binding differs"):
        c.load("0" * 64)
    monkeypatch.setattr(u.original, "_manifest", lambda: (VOCAB, None, None))
    monkeypatch.setattr(u, "_base", lambda: data)
    (root / "tokens.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="binding differs"):
        c.load(sha)
    (root / "tokens.npy").unlink()
    (root / "tokens.npy").symlink_to(root / "length.npy")
    with pytest.raises(ValueError, match="symlink"):
        c.load(sha)
