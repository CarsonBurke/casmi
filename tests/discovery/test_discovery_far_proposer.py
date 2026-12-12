"""Tiny chemistry fixtures. Production uses the drawn graph store, never reparses a product."""

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.chem import MONOISOTOPIC
from casmi.structure.graph import drawn_graph
from scripts.discovery.far_proposer_grammar import cuts, index


def graph(smiles):
    return tuple(v.astype(np.int64) for v in drawn_graph(Chem.MolFromSmiles(smiles)))


def test_parts_distinguish_attachments_without_multiplying_donor_frequency():
    a, b = graph("CCCO"), graph("OCCC")
    one, _ = index([a])
    two, stats = index([a, b, None])
    assert one.drop("owners").equals(two.drop("owners"))
    assert stats["unknown"] == 1
    assert stats["occurrences"] == 20
    assert all(item == [0, 1] for item in two["owners"].to_list())
    # Four inequivalent hydrogens can be exchanged in these unlabeled drawings.
    assert len(one.filter(pl.col("mass") > 58)) == 4


def test_ring_edges_are_never_cut_and_judge_checks_other_bridge_orders():
    benzene, _ = index([graph("c1ccccc1")])
    assert len(benzene) == 1
    assert np.isclose(benzene["mass"][0], 72 + 5 * MONOISOTOPIC["H"])
    assert not list(cuts(graph("c1ccccc1"), judge=True))
    assert len(list(cuts(graph("C=C"), judge=True))) == 1
    parts, _ = index([graph("C=C")])
    assert len(parts) == 1 and parts["mass"][0] > 26


def test_neutral_pair_requires_uncharged_sides():
    parts, stats = index([graph("[NH3+]CC(=O)[O-]")])
    assert stats["charged_parts"] == 6
    assert len(parts) == 2


def test_corrupt_ring_flag_refuses_to_split():
    atoms, ends, feats = graph("C1CC1")
    feats[0, 2] = 0
    with pytest.raises(ValueError, match="invalid cut"):
        list(cuts((atoms, ends, feats)))


def test_exact_mass_pairs_match_brute_force_with_multiple_precursors():
    from scripts.discovery.far_proposer import _pair_ranges, windows

    mass = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 3.003, 3.008, 5.0, 101.0])
    centres = np.array([3.001, 3.008, 6.0, 102.0])
    want = [
        (i, j)
        for i, x in enumerate(mass)
        for j, y in enumerate(mass)
        if j >= i and (abs(x + y - centres) <= windows(centres)).any()
    ]
    ranges, count = _pair_ranges(mass, centres)
    assert [(a, b) for a, lo, hi in ranges for b in range(lo, hi)] == want
    assert count == len(want)


@pytest.mark.parametrize(
    "smiles", ["C1CCC(O)CC1", "Cc1ccc2ccccc2c1", "O=C(O)CC", "C[N+](=O)[O-]", "c1[nH]cc(C)c1"]
)
def test_reconstruction_recovers_structure_from_directed_cuts(smiles):
    from scripts.discovery.far_proposer import identity, product

    parent = Chem.MolFromSmiles(smiles)
    found = []
    for cut in cuts(graph(smiles)):
        if len(cut) != 2 or any(part[3] for part, _ in cut):
            continue
        a, b = (part[0].tobytes() for part, _ in cut)
        rebuilt = Chem.MolFromSmiles(product(a, b))
        assert Chem.MolToSmiles(rebuilt) == Chem.MolToSmiles(parent)
        assert identity(a, b) == identity(b, a)
        found.append(identity(a, b))
    assert len(set(found)) == 1


def test_blind_search_no_answer_inputs_and_missing_adduct_abstains():
    from casmi.chem import parse_adduct
    from scripts.discovery.far_proposer import Search, spectra

    measured = pl.DataFrame(
        {
            "molecule_id": ["query"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [parse_adduct("[M+H]+").ion_mz(24 + 6 * MONOISOTOPIC["H"])],
            "ms2_mzs": [[15.023, 16.01]],
            "ms2_normalized_intensities": [[0.5, 0.1]],
        }
    )
    assert np.isclose(spectra(measured).power(2).sum(), 1.0)
    parts, _ = index([graph("CO")])
    search = Search(parts)
    pred, count = search.propose(measured, np.array([0.2]))
    assert count == len(pred) == 1
    assert Chem.MolToSmiles(Chem.MolFromSmiles(pred[0])) == "CC"
    assert search.propose(measured.with_columns(adduct=pl.lit("unknown")), np.array([0.2])) == ([], 0)


def test_factored_judge_finds_every_structural_reconstruction():
    from scripts.discovery.far_proposer import product
    from scripts.discovery.far_proposer_judge import Closure

    donors = ["C", "CC", "O", "CCC", "CCO", "c1ccccc1"]
    parts, _ = index([graph(x) for x in donors])
    judge = Closure(parts)
    # Compare to exhaustive products on this small grammar only.
    for a in range(len(parts)):
        for b in range(a, len(parts)):
            generated = product(judge.drawings[a], judge.drawings[b])
            centres = np.array([judge.mass[a] + judge.mass[b]])
            _, _, witnesses = judge.candidates(graph(generated), centres)
            assert (a, b) in witnesses


def test_skeleton_without_compatible_mass_and_unsupported_ring():
    from scripts.discovery.far_proposer_judge import Closure

    parts, _ = index([graph("CO")])
    judge = Closure(parts)
    assert judge.candidates(graph("C=C"), np.array([28.0313])) == (1, 1, [])
    assert judge.candidates(graph("C1CC1"), np.array([42.047])) == (0, 0, [])


def test_obligation_to_grade_both_arms_before_opening_answers(tmp_path, monkeypatch):
    from scripts.discovery import far_proposer_judge as judge

    monkeypatch.setattr(judge, "DEST", tmp_path)
    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises(ValueError, match="unsigned issue"):
        judge.lock()
