from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.action_evidence.chemistry import (
    canonical_molecule,
    relation_features,
    relocate,
    selected_fragments,
)
from casmi.action_evidence.data import sparse_evidence
from casmi.action_evidence.export import BoundedMolStore, export_estimate
from casmi.action_evidence.runtime import ranking_metrics
from casmi.chem import PROTON, formula_mass, formula_vector, metric_key, parse_formula
from casmi.forward.data import BatchShape, Collator, MoleculeSource, item_costs
from casmi.fragments import fragment, mol_graph
from casmi.molstore import process_smiles
from casmi.spectra import AdductVocab


def mapped_bonds(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
            for b in mol.GetBonds()}


def test_mapped_relocation_is_a_real_conserved_graph_change():
    actions = relocate("CCCO")
    assert actions
    assert any(a.product_smiles == "CC(C)O" for a in actions)
    for action in actions:
        parent, product = Chem.MolFromSmiles(action.mapped_parent), Chem.MolFromSmiles(action.mapped_product)
        assert CalcMolFormula(parent) == CalcMolFormula(product) == "C3H8O"
        assert {a.GetAtomMapNum(): a.GetSymbol() for a in parent.GetAtoms()} == {
            a.GetAtomMapNum(): a.GetSymbol() for a in product.GetAtoms()}
        before, after = mapped_bonds(action.mapped_parent), mapped_bonds(action.mapped_product)
        assert before - after == {tuple(sorted(action.removed_bond))}
        assert after - before == {tuple(sorted(action.added_bond))}
        assert metric_key(action.parent_smiles) != metric_key(action.product_smiles)


def test_stereochemistry_is_explicitly_unsupported_for_first_repair_family():
    assert relocate("C[C@H](O)CC") == []
    assert relocate("C/C=C/CO") == []


def test_fragment_selection_is_input_spelling_and_atom_permutation_invariant():
    mol = Chem.MolFromSmiles("CCCOC(C)C")
    reversed_mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    spellings = [Chem.MolToSmiles(mol, canonical=False), Chem.MolToSmiles(reversed_mol, canonical=False)]
    supports = []
    for spelling in spellings:
        canonical = canonical_molecule(spelling)
        frags = fragment(mol_graph(canonical), max_k=2, max_fragments=512)
        chosen = selected_fragments(frags.lo, frags.hi, frags.n_cuts, 8)
        supports.append((frags.lo[chosen], frags.hi[chosen]))
    assert all(np.array_equal(a, b) for a, b in zip(*supports, strict=True))


def test_relations_preserve_atom_renumbering_and_fragment_order():
    member = np.array([[1, 1, 0], [0, 0, 1], [1, 1, 1], [1, 0, 0]], bool)
    relation = relation_features(member)
    assert relation[0, 1, 2] == 1  # complementary atom sets
    assert relation[0, 2, 1] == 1  # containment
    np.testing.assert_array_equal(relation, relation_features(member[:, ::-1]))
    order = [3, 1, 2, 0]
    np.testing.assert_array_equal(relation[order][:, order], relation_features(member[order]))


def test_alias_mass_matches_do_not_duplicate_observed_peak_weight():
    formula = parse_formula("C2H6O")
    formulas = np.stack([formula_vector(formula), formula_vector(formula)])
    masses = np.full(2, formula_mass(formula))
    evidence = sparse_evidence(formulas, masses, np.array([masses[0] + PROTON]), np.array([1.]),
                               "[M+H]+", np.array([20.]))
    assert evidence.shape == (2, 8)
    np.testing.assert_allclose(evidence[:, 0], [.5, .5])
    assert evidence[:, 0].sum() == 1
    assert not evidence[:, 4].any()


def test_unsupported_adduct_fails_explicitly():
    with pytest.raises(ValueError, match="unsupported adduct"):
        sparse_evidence(np.zeros((1, 16)), np.zeros(1), np.ones(1), np.ones(1), "[2M+H]+", np.zeros(1))


def test_missing_and_unrepresentable_truth_stay_in_evaluation_denominator():
    queries = [{"query_id": q, "split": "evaluation", "cell": "np/C3", "truth_key": "truth"}
               for q in ("missing", "unsupported", "present")]
    rows = [{"query_id": "unsupported", "metric_key": "truth", "action_score": -np.inf, "supported": False},
            {"query_id": "present", "metric_key": "rival", "action_score": 2., "supported": True},
            {"query_id": "present", "metric_key": "truth", "action_score": 1., "supported": True}]
    metrics = ranking_metrics(queries, rows)
    assert [row["rr"] for row in metrics] == [0., 0., .5]
    assert [row["pool_recall"] for row in metrics] == [False, True, True]


def test_export_budget_has_constant_inode_count():
    estimate = export_estimate(240000, 128, 256)
    assert estimate["array_files"] == 9
    assert estimate["array_bytes_upper_bound"] == 240000 * (128 * (512 + 16 + 32 + 8 + 4) + 6)


def test_export_caps_fragments_before_projection_preserving_original_correspondence():
    class Store:
        frag_off = np.array([0, 5])

        def fragments(self, index):
            assert index == 0
            return (np.arange(1, 6, dtype=np.uint64), np.zeros(5, np.uint64),
                    np.array([0, 1, 1, 2, 2]), np.arange(15).reshape(5, 3), np.arange(5))

        def __len__(self):
            return 1

    source = Store()
    bounded = BoundedMolStore(source, 3)
    assert bounded.frag_off.tolist() == [0, 3]
    assert len(bounded) == 1
    chosen = bounded.chosen(0)
    for original, selected in zip(source.fragments(0), bounded.fragments(0), strict=True):
        np.testing.assert_array_equal(selected, original[chosen])


def test_chemistry_only_export_collation_has_identical_chemical_fields(monkeypatch):
    record = process_smiles("CCO")
    class Store:
        atom_off = np.array([0, len(record.atom_feat)])
        bond_off = np.array([0, len(record.bonds)])
        frag_off = np.array([0, len(record.frag_lo)])
        formula_off = np.array([0, len(record.formulas)])

        def atoms(self, _):
            return record.atom_feat

        def bond_arrays(self, _):
            return record.bonds, record.bond_feat

        def fragments(self, _):
            return record.frag_lo, record.frag_hi, record.frag_cuts, record.frag_cut_bonds, record.frag_formula

        def formula_table(self, _):
            return record.formulas, record.formula_mass

    store = Store()
    spectra = SimpleNamespace(adducts=AdductVocab(["[M+H]+"]), adduct_id=np.array([0]),
                              precursor_mz=np.array([47.]), lib_id=np.array([0]), domain_id=np.array([0]),
                              ce=np.array([[20., np.nan, np.nan, np.nan, np.nan, np.nan]]),
                              peaks=lambda _: (np.array([31.018]), np.array([1.])))
    costs = item_costs(store, np.array([1]), [(0, [0])], 128)
    shape = BatchShape.fit(costs, 128, 1., 256, 64, 32.)
    collator = Collator(spectra, shape)
    with_spectrum = shape.views(collator([(MoleculeSource(store, 0), [0])])["buf"].numpy())
    def forbidden_matching(*_args, **_kwargs):
        raise AssertionError("chemistry-only export must never perform spectral matching")

    monkeypatch.setattr(collator, "peaks", forbidden_matching)
    monkeypatch.setattr("casmi.forward.data.item_table", forbidden_matching)
    monkeypatch.setattr("casmi.forward.data.match_peaks", forbidden_matching)
    chemistry_only = collator([(MoleculeSource(store, 0), [])])
    assert chemistry_only["n_spectra"] == 0
    empty = shape.views(chemistry_only["buf"].numpy())
    for name in ("tok_feat", "tok_kind", "tok_mol", "pair_code", "mol_tok", "mol_atoms", "chunk_row",
                 "frag_lo", "frag_hi", "frag_base", "frag_mol", "frag_cuts", "frag_cut_bonds", "frag_formula",
                 "bond_tok", "bond_u", "bond_feat", "formula_vec"):
        np.testing.assert_array_equal(with_spectrum[name], empty[name], err_msg=name)
