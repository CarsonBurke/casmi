"""Formula and adduct parsing."""

import numpy as np
import polars as pl
import pytest

from casmi.chem import adduct_carrier, metric_key, parse_adduct, parse_formula, skeleton_key


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("C6H12O6", {"C": 6, "H": 12, "O": 6}),
        ("C30H60N3O3+3", {"C": 30, "H": 60, "N": 3, "O": 3}),
        ("C5H6N+", {"C": 5, "H": 6, "N": 1}),
        ("C2H3O2-", {"C": 2, "H": 3, "O": 2}),
        ("C10H14N2-2", {"C": 10, "H": 14, "N": 2}),
        ("CHCl3", {"C": 1, "H": 1, "Cl": 3}),
    ],
)
def test_parse_formula(formula, expected):
    assert parse_formula(formula) == expected


def test_parse_formula_rejects_garbage():
    with pytest.raises(ValueError):
        parse_formula("C6H12O6x")


def test_adducts():
    assert parse_adduct("[M+H]+").charge == 1
    assert parse_adduct("[2M+Na]+").n_mol == 2
    assert parse_adduct("foo") is None
    assert adduct_carrier("[M+Na]+") == (0, {"Na": 1})
    assert adduct_carrier("[M-2H2O+H]+") == (2, None)
    assert adduct_carrier("[M+CH2O2-H]-") == (0, {"C": 1, "H": 1, "O": 2})


@pytest.mark.parametrize("a, b", [("Oc1ccccn1", "O=c1cccc[nH]1"),  # tautomers
                                  ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"),  # stereoisomers
                                  ("[NH3+]CC(=O)[O-]", "NCC(=O)O")])  # a zwitterion: charges and hydrogens ignored
def test_drawings_of_one_metric_key_share_a_skeleton(a, b):
    assert skeleton_key(a) == skeleton_key(b)


def test_a_skeleton_keeps_elements_and_neighbours_but_not_bond_orders():
    assert skeleton_key("C=CCO") == skeleton_key("CCCO") and metric_key("C=CCO") != metric_key("CCCO")
    assert skeleton_key("CCOC") != skeleton_key("CCCO") and skeleton_key("CCN") != skeleton_key("CCO")
    assert skeleton_key("not a smiles") is None

SMILES = ["CC(=O)C", "CC(C)=O", "OC1=CC=CC=N1", "O=c1cccc[nH]1", "C[C@H](N)C(=O)O", "not a smiles", "",
          "[NH3+]CC(=O)[O-]", "CC(=O)NC(C)C(=O)NC(C)C(=O)O"]


def test_metric_keys_equal_metric_key_computed_or_read(tmp_path, monkeypatch):
    from casmi import chem

    query = [*SMILES, None, SMILES[0], SMILES[3]]
    want = np.array([(chem.metric_key(s) or "") if s is not None else "" for s in query], "S14")
    store = chem.MetricKeys(tmp_path / "keys")
    store.COMMIT_ROWS = 2
    assert (store.keys(query[:4], workers=1) == want[:4]).all()
    assert (store.keys(query, workers=2, chunk=1) == want).all()  # a pool, committing as tasks finish
    assert len(store) == len(SMILES)  # each distinct SMILES once; nulls are not stored

    def unreachable(smiles):
        raise AssertionError(f"recomputed {smiles}")

    monkeypatch.setattr(chem, "_key_column", unreachable)
    assert (store.keys(query[::-1], workers=2) == want[::-1]).all()  # read from the store
    assert store.keys([], workers=1).shape == (0,)


def test_a_drawing_is_of_the_structure_whatever_its_spelling():
    from casmi.chem import drawing_smiles, structure_smiles

    assert structure_smiles("OCC") == structure_smiles("C(O)C") == "CCO"
    assert drawing_smiles("Oc1ccccn1") == drawing_smiles("n1c(O)cccc1") == "O=c1cccc[nH]1"  # the canonical tautomer
    assert drawing_smiles("CN(=O)=O") == "C[N+](=O)[O-]" and drawing_smiles("CS(C)=O") == "C[S+](C)[O-]"  # normalised
    assert drawing_smiles("C[C@H](O)CCN") == "C[C@H](O)CCN"  # stereo kept, but where a tautomer moves a hydrogen:
    assert drawing_smiles("C[C@H](N)C(=O)O") == "CC(N)C(=O)O"  # RDKit's enumerator drops it there
    assert drawing_smiles("not a smiles") is None and drawing_smiles("") is None and drawing_smiles(None) is None


def test_canonical_drawings_equal_drawing_smiles_computed_or_read_and_draw_a_structure_once(tmp_path, monkeypatch):
    from casmi import chem

    query = [*SMILES, None, "C(C)(C)=O", "n1c(O)cccc1", SMILES[0]]
    want = [chem.drawing_smiles(s, 256) for s in query]
    store = chem.CanonicalDrawings(256, tmp_path / "drawings")
    store.COMMIT_ROWS = 2
    assert store.drawings(query[:4], workers=1) == want[:4]
    assert store.drawings(query, workers=2, chunk=1) == want  # a pool, committing as tasks finish
    structures = {chem.structure_smiles(s) for s in query} - {None}
    assert len(store) == len(structures) < len(set(query) - {None})  # one row a structure, however it was spelled

    def unreachable(*task):
        raise AssertionError(f"redrew {task}")

    monkeypatch.setattr(chem, "_drawing_task", unreachable)
    assert store.drawings(query[::-1], workers=2) == want[::-1]  # read from the store
    assert store.drawings([], workers=1) == []
    assert chem.CanonicalDrawings(None, tmp_path / "full").root.name == "full"
    assert chem.CanonicalDrawings(256).root.name == "canonical_drawings_t256"
    assert chem.CanonicalDrawings().root.name == "canonical_drawings"


def test_a_cache_adds_rows_of_an_offsets_group_and_skips_those_held(tmp_path):
    from casmi.cache import CSRCache

    store = CSRCache(tmp_path / "c", None, {"off": {"v": (np.dtype(np.uint8), ())}})
    assert store.add(["a", "b"], {"v": np.array([1, 2, 3], np.uint8)}, {"off": np.array([1, 2])}) == 2
    assert store.add(["b", "c", "d"], {"v": np.array([9, 9, 4, 5, 6], np.uint8)}, {"off": np.array([2, 0, 3])}) == 2
    cols = store.columns()
    rows = dict(store.found(pl.Series(["a", "b", "c", "d"])).iter_rows())
    got = {k: cols["v"][cols["off"][r]:cols["off"][r + 1]].tolist() for k, r in rows.items()}
    assert got == {"a": [1], "b": [2, 3], "c": [], "d": [4, 5, 6]}
