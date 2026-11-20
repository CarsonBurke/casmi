"""Compare bounded chemistry selection against exhaustive metric-key selection."""
import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi.chem import metric_key, parse_formula
from casmi.denovo.chemistry import select_valid
from casmi.denovo.tokens import stereo_free


def exhaustive(entries, formula, limit):
    expected, found = parse_formula(formula), {}
    for smiles, score in entries.items():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or parse_formula(rdMolDescriptors.CalcMolFormula(mol)) != expected:
            continue
        canonical = Chem.MolToSmiles(stereo_free(mol))
        key = metric_key(canonical)
        if key is not None and (key not in found or score > found[key][2]):
            found[key] = (canonical, key, score)
    return sorted(found.values(), key=lambda row: row[2], reverse=True)[:limit]


def test_score_bound_skips_only_nonreturnable_chemistry(monkeypatch):
    from casmi.denovo import chemistry

    original, seen = Chem.MolFromSmiles, []

    def parse(smiles, *args, **kwargs):
        seen.append(smiles)
        return original(smiles, *args, **kwargs)

    monkeypatch.setattr(chemistry.Chem, 'MolFromSmiles', parse)
    entries = {'CCCCO': -1., 'bad0': -100., 'CC': -101., 'CCOCC': -102.}
    actual = select_valid(entries, 'C4H10O', 1)
    assert 'bad0' not in seen and 'CC' not in seen and 'CCOCC' not in seen
    assert actual == exhaustive(entries, 'C4H10O', 1)


def test_cutoff_tie_outside_returned_list_requires_earlier_identity_variant():
    # The low-scoring variant inserts B before A in exhaustive input order.
    # Top1 itself has no score tie, but a discarded key ties its cutoff.
    entries = {'OCCCC': -100., 'CCC(C)O': -5., 'CCCCO': -5.}
    actual = select_valid(entries, 'C4H10O', 1)
    assert actual == exhaustive(entries, 'C4H10O', 1)
    assert actual[0][1] == metric_key('CCCCO')


def test_higher_score_ties_keep_original_metric_insertion_order():
    entries = {'OCCCC': -100., 'CCC(C)O': -5., 'CCCCO': -5., 'CCOCC': -7.}
    assert select_valid(entries, 'C4H10O', 3) == exhaustive(entries, 'C4H10O', 3)


def test_tautomers_keep_equal_max_winner_and_low_variant_tie_order():
    acetone, enol, propanal = 'CC(C)=O', 'C=C(C)O', 'CCC=O'
    assert metric_key(acetone) == metric_key(enol) != metric_key(propanal)
    for entries, winner in (
        ({enol: -5., acetone: -5., propanal: -9.}, enol),
        ({acetone: -5., enol: -5., propanal: -9.}, acetone),
        ({acetone: -100., propanal: -5., enol: -5.}, enol),
        ({enol: -100., propanal: -5., acetone: -5.}, acetone),
    ):
        actual = select_valid(entries, 'C3H6O', 1)
        assert actual == exhaustive(entries, 'C3H6O', 1)
        assert actual[0][0] == Chem.MolToSmiles(Chem.MolFromSmiles(winner))


def test_randomized_exhaustive_parity_for_invalids_hydrogens_variants_and_ties():
    strings = ['CCCCO', 'OCCCC', 'CCC(C)O', 'CC(C)CO', 'CC(C)(C)O', 'CCOCC',
               'COCCC', 'COC(C)C', 'C[C@H](O)CC', 'C[C@@H](O)CC',
               '[13CH3]CCCO', 'bad', 'CC', 'CCCC=O', '[Na+]']
    rng = np.random.default_rng(20261012)
    for _ in range(80):
        order = rng.permutation(len(strings))
        scores = rng.integers(-10, 0, len(strings)).astype(float)
        entries = {strings[i]: scores[i] for i in order}
        for limit in (0, 1, 2, 3, 5, 20, -1):
            assert select_valid(entries, 'C4H10O', limit) == exhaustive(entries, 'C4H10O', limit)


def test_nonfinite_scores_use_exhaustive_order():
    for values in ((math.inf, -1., -math.inf), (math.nan, -1., -math.inf)):
        entries = dict(zip(('CCCCO', 'CCC(C)O', 'CCOCC'), values, strict=True))
        actual, expected = select_valid(entries, 'C4H10O', 2), exhaustive(entries, 'C4H10O', 2)
        assert [row[:2] for row in actual] == [row[:2] for row in expected]
        assert all(a[2] == b[2] or math.isnan(a[2]) and math.isnan(b[2])
                   for a, b in zip(actual, expected, strict=True))


def test_cached_chemistry_shares_canonical_identity_but_not_formula_scores_or_order(monkeypatch):
    from casmi.denovo import chemistry

    chemistry._canonical_formula.cache_clear()
    chemistry._canonical_key.cache_clear()
    original, seen = chemistry.metric_key, []

    def identify(smiles):
        seen.append(smiles)
        return original(smiles)

    monkeypatch.setattr(chemistry, 'metric_key', identify)
    # Different traversals have the same stereo-free canonical spelling. Formula
    # rejection must remain outside the cached identity, including on warm hits.
    first = {'CCO': -2., 'OCC': -1., 'COC': -3.}
    assert select_valid(first, 'C2H6O', 3) == exhaustive(first, 'C2H6O', 3)
    assert len(seen) == 2
    assert select_valid(first, 'C2H4O', 3) == []
    changed = {'COC': -1., 'OCC': -8., 'CCO': -9.}
    assert select_valid(changed, 'OH6C2', 3) == exhaustive(changed, 'OH6C2', 3)
    assert len(seen) == 2
    assert chemistry._canonical_formula.cache_info().hits >= 3
    chemistry._canonical_formula.cache_clear()
    chemistry._canonical_key.cache_clear()


def test_stereo_free_clears_the_bond_directions_remove_stereochemistry_keeps():
    # an exocyclic double bond to an aromatic ring: RDKit keeps its neighbours' directions (/ and \)
    smiles = "CCN1C(=C)S/C(=C/2\\N(C(=O)C(=CC)S2)CC(=O)O)/C1=O"
    drawn = Chem.MolToSmiles(stereo_free(Chem.MolFromSmiles(smiles)))
    assert "/" not in drawn and "\\" not in drawn
    assert metric_key(drawn) == metric_key(smiles)
    assert Chem.MolToSmiles(stereo_free(Chem.MolFromSmiles("C/C=C/C[C@H](N)O"))) == "CC=CCC(N)O"
