from types import SimpleNamespace

import numpy as np
import pytest

from casmi.chem import ELEMENT_INDEX, PROTON, formula_mass, formula_vector, parse_formula
from scripts.discovery import member_structures as audit
from scripts.discovery import member_structures_chem as chem


def test_issued_order_preserves_first_drawing_and_requires_ledger():
    rows = [
        {"mk": "", "smiles": "ignored"},
        {"mk": "a", "smiles": "first"},
        {"mk": "a", "smiles": "other"},
        {"mk": "b", "smiles": "answer"},
    ]
    r = audit.issue(rows, "b", expected=["a", "b"])
    assert (r["n"], r["rr"], r["top_smiles"], r["offered_truth"]) == (2, 0.5, "first", "answer")
    with pytest.raises(ValueError, match="mismatched historical"):
        audit.issue(rows, "b", expected=["b", "a"])


def test_support_survives_rank_cutoff_but_absence_has_no_ranking_charge():
    r = audit.issue([dict(mk=i, smiles=str(i)) for i in range(1, 27)], 26)
    assert r["rr"] == 0.0 and r["rank"] == 26
    assert audit.stage(False, 26, 26, True) == "same_formula"
    assert audit.stage(False, 2, 3, False) == "different_formula"
    assert audit.stage(False, None, 8, True) == "missing"
    assert audit.stage(False, None, 0, None) == "empty"
    assert audit.issue([], "x", expected=[])["top_key"] is None


def test_correct_alias_gets_credit_without_claiming_graph_equality():
    row = {"correct": True, "smiles": "CCO", "top_smiles": "OCC"}
    assert audit._alias(row, True) == "same_graph"
    assert audit._alias(row, None) == "unverified"
    assert audit._alias(row, False) == "different_drawing"
    assert audit._alias({**row, "correct": False}, True) == "wrong"


def alkane(edges):
    edges = np.array(edges, np.uint8)
    atoms = np.zeros((int(edges.max()) + 1, 9), np.int8)
    atoms[:, 0] = ELEMENT_INDEX["C"]
    atoms[:, 1] = np.bincount(edges.ravel())
    atoms[:, 2] = 4 - atoms[:, 1]
    kinds = np.zeros((len(edges), 3), np.int8)
    kinds[:, 0] = 1
    return atoms, edges, kinds


def test_exact_endpoint_and_atom_order_independence():
    linear = alkane([(0, 1), (1, 2), (2, 3)])
    reindexed = alkane([(1, 0), (2, 1), (3, 0)])
    branched = alkane([(0, 1), (1, 2), (1, 3)])
    assert chem.neighbourhoods(linear) == chem.neighbourhoods(reindexed)
    first = chem.describe(linear, branched, False, False)
    assert first == chem.describe(reindexed, branched, False, False)
    assert first["moved_group"] == "CH3"
    assert first["change"] == "one_end" and not first["local0"]
    assert chem.describe(linear, reindexed, True, True)["change"] == "same_drawn_graph"


def molecule(formula, *, max_cuts=3, count=1):
    atoms = parse_formula(formula)
    paths = np.zeros((1, 10), np.float32)
    paths[:, 0] = paths[:, 2] = count
    return chem.Fragments(formula_vector(atoms)[None], np.array([formula_mass(atoms)]), paths, max_cuts)


def test_fragment_support_distinct_from_path_count_and_incomplete_store():
    a = molecule("C3H6O")
    b = molecule("C3H6O", count=2)
    fields = chem.collisions(a, b)
    assert fields["set1"] and fields["set3"]
    assert not fields["paths3"] and not fields["counts1"]
    b.max_cuts = 2
    assert "set3" not in chem.collisions(a, b)
    assert chem.observed(a, b, []) == {}


def test_shifted_peak_and_intensity_control():
    a, b = molecule("C3H6O"), molecule("C7H14")
    mz = np.array([a.mass[0] + PROTON, b.mass[0] + PROTON])
    scan = SimpleNamespace(raw_mzs=mz, raw_ints=np.array([0.5, 0.01]), precursor_mz=150.0, adduct="[M+H]+")
    fields = chem.observed(a, b, [scan])
    assert fields["truth"] == fields["n_peaks"] == 1
    assert fields["rival"] == fields["shift_truth"] == fields["shift_rival"] == 0
    assert fields["weak_peaks"] == fields["weak_rival"] == 1
    assert fields["truth_mz"] == mz[0]
    assert chem.observed(b, a, [scan])["rival"] == 1
    scan.precursor_mz = mz[0] + 0.1
    assert chem.observed(a, b, [scan]) == {}


def test_morgan_store_bit_order_and_disagreement():
    # Bits zero and seven are at opposite ends of the first packed byte.
    idx = np.array([0, 7, 8], np.uint16)
    packed = chem.pack_morgan(idx, np.array([0, 1, 3]), np.array([0, 1]))
    db = {"a": 0x80}
    chem.merge_morgan(db, ["a", "b"], packed)
    assert db == {"a": 0x80, "b": 0x8001}
    with pytest.raises(ValueError, match="Morgan stores disagree"):
        chem.merge_morgan(db, ["b", "a"], packed)
