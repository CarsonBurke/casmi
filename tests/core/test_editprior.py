"""Chemistry provenance and leave-out contracts for the edit prior."""
import numpy as np
import polars as pl
from rdkit import Chem

from casmi.generate.editprior import (
    EDIT_INDEX,
    atom_environments,
    corpus,
    count_edits,
    edit_scores,
    flat_smiles,
    site_products,
)
from casmi.generate.edits import EDITS, apply_edit


def test_site_products_match_generator_for_every_edit():
    seeds = ["CC(O)Cc1ccc(OC)c(O)c1", "CC=CC(=O)C", "OC1OC(CO)C(O)C(O)C1O", "C1=CC=CCC1"]
    for seed in seeds:
        for edit in EDITS:
            wanted = {flat_smiles(s) for s in apply_edit(flat_smiles(seed), edit)} - {flat_smiles(seed)}
            assert set(site_products(seed, edit)) == wanted, (seed, edit.name)


def test_site_keys_ignore_drawing_order_stereo_and_atom_maps():
    edit = EDITS[EDIT_INDEX["attach:hydroxyl"]]
    assert site_products("C[C@H](O)CC", edit) == site_products("CC[C@@H](O)C", edit)
    mol = Chem.MolFromSmiles("CC(O)CC")
    other = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    for atom in other.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 80)
    assert np.array_equal(atom_environments(mol), atom_environments(other)[:, ::-1])


def test_stereo_aliases_count_once_and_leave_own_route_out():
    seeds = ["C[C@H](O)CC", "C[C@@H](O)CC"]
    edit = EDITS[EDIT_INDEX["attach:methyl"]]
    products = site_products(seeds[0], edit)
    member = next(iter(products))
    one = count_edits(seeds[:1], [member])
    aliases = count_edits(seeds, [member])
    assert one.cells.equals(aliases.cells)
    scores = edit_scores(pl.DataFrame({"seed_smiles": [seeds[0]], "edit_name": [edit.name], "smiles": [member]}), one)
    cell = one.cells.filter((pl.col("level") == 0) & (pl.col("key") == EDIT_INDEX[edit.name]))
    expected = np.log((cell["real"].item() - 1 + .5) / cell["gen"].item())
    assert np.isclose(scores["edit_prec"].item(), expected)


def test_missing_invalid_and_unregenerated_routes_remain_null():
    prior = count_edits(["CCO"], ["CCCO"])
    routes = pl.DataFrame({"seed_smiles": ["CCO", None, "CCO"], "edit_name": ["attach:methyl", "attach:methyl", "unknown"],
                           "smiles": ["c1ccccc1", "CCCO", "CCCO"]})
    scores = edit_scores(routes, prior)
    assert scores.null_count().row(0) == (3, 3)


def test_all_metric_equivalent_truths_removed_from_corpus(tmp_path):
    from casmi.chem import metric_key
    # Distinct standard keys, one metric tautomer identity.
    keto, enol, unrelated = "CC(=O)CC", "CC(O)=CC", "CCCO"
    assert metric_key(keto) == metric_key(enol)
    nat = pl.DataFrame({"ik14": [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in (keto, enol, unrelated)],
                        "smiles": [keto, enol, unrelated], "formula": ["C4H8O", "C4H8O", "C3H8O"],
                        "in_coconut": [True]*3, "in_lotus": [False]*3})
    nat.write_parquet(tmp_path / "db.parquet")
    pl.DataFrame({"key": [metric_key(keto)], "formula": ["C4H8O"], "smiles": [keto]}).write_parquet(tmp_path / "queries.parquet")
    found = corpus(tmp_path / "db.parquet", set(), tmp_path / "queries.parquet")
    assert found["smiles"].to_list() == [unrelated]


def test_ranker_clears_only_np_seeded_prior_with_np_annotations():
    from casmi.rank import NP_DB, as_non_np
    table = pl.DataFrame({"is_true": [True, False], "edit_prec_np": [1., 2.], "site_prec_np": [3., 4.],
                          "edit_prec_g": [5., 6.], "site_prec_g": [7., 8.]})
    cleared = as_non_np(table)
    assert cleared["edit_prec_np"].to_list() == [None, 2.]
    assert cleared["site_prec_np"].to_list() == [None, 4.]
    assert cleared["edit_prec_g"].equals(table["edit_prec_g"])
    assert "edit_prec_np" in NP_DB and "site_prec_np" in NP_DB


def test_empty_and_missing_provenance_score_tables():
    prior = count_edits([], [])
    routes = pl.DataFrame(schema={"seed_smiles": pl.String, "edit_name": pl.String, "smiles": pl.String})
    assert edit_scores(routes, prior).shape == (0, 2)
    routes = routes.vstack(pl.DataFrame({"seed_smiles": [None], "edit_name": [None], "smiles": [None]}, schema=routes.schema))
    assert edit_scores(routes, prior).null_count().row(0) == (1, 1)


def test_metric_equivalent_charged_tautomer_cannot_escape_formula_gate(tmp_path):
    from casmi.chem import metric_key
    acid, charged_enol = "CC(=O)O", "C=C(O)[O-]"
    assert metric_key(acid) == metric_key(charged_enol)
    truth_key = Chem.MolToInchiKey(Chem.MolFromSmiles(acid))[:14]
    other_key = Chem.MolToInchiKey(Chem.MolFromSmiles(charged_enol))[:14]
    assert truth_key != other_key
    pl.DataFrame({"ik14": [other_key], "smiles": [charged_enol], "formula": ["C2H3O2-"],
                  "in_coconut": [True], "in_lotus": [False]}).write_parquet(tmp_path / "db.parquet")
    pl.DataFrame({"key": [metric_key(acid)], "smiles": [acid], "formula": ["C2H4O2"]}).write_parquet(tmp_path / "q.parquet")
    assert corpus(tmp_path / "db.parquet", {truth_key}, tmp_path / "q.parquet").is_empty()


def test_named_np_scores_read_and_clear_through_generation_flag():
    from test_rank import _synthetic

    from casmi.rank import as_non_np, features, np_features
    table, _ = _synthetic(n_q=1, n_c=2)
    table = table.with_columns(generated=pl.lit(True), **{"edit.edit_prec_np": pl.lit(-2.), "edit.site_prec_np": pl.lit(-3.)})
    assert "edit.edit_prec_np" in features(table)[1]
    assert "edit.edit_prec_np" in np_features(table)
    actual=features(as_non_np(table))[0]["edit.edit_prec_np"].to_list()
    assert actual == [None if v else -2. for v in table["is_true"].to_list()]


def test_isotope_variants_cannot_escape_identity_composition(tmp_path):
    from casmi.chem import metric_key
    base = "CCO"
    variants = ["[2H]OCC", "[13CH3]CO", "[CH3:8]CO"]
    for s in variants:
        assert metric_key(s) == metric_key(base)
    pl.DataFrame({"ik14": [f"ALIAS{i:09d}" for i in range(len(variants))], "smiles": variants,
                  "formula": ["C2H6O"]*len(variants), "in_coconut": [True]*len(variants),
                  "in_lotus": [False]*len(variants)}).write_parquet(tmp_path / "db.parquet")
    pl.DataFrame({"key": [metric_key(base)], "smiles": [base]}).write_parquet(tmp_path / "q.parquet")
    assert corpus(tmp_path / "db.parquet", set(), tmp_path / "q.parquet").is_empty()


def test_tautomer_plus_metal_disconnection_cannot_escape_leaveout(tmp_path):
    from casmi.chem import metric_key
    truth, alias = "[Na+].CC(=O)[O-]", "[Na]OC(O)=C"
    assert metric_key(truth) == metric_key(alias)
    truth_standard = Chem.MolToInchiKey(Chem.MolFromSmiles(truth))[:14]
    alias_standard = Chem.MolToInchiKey(Chem.MolFromSmiles(alias))[:14]
    assert truth_standard != alias_standard
    pl.DataFrame({"ik14": [alias_standard], "smiles": [alias], "formula": ["C2H3NaO2"],
                  "in_coconut": [True], "in_lotus": [False]}).write_parquet(tmp_path / "db.parquet")
    pl.DataFrame({"key": [metric_key(truth)], "smiles": [truth]}).write_parquet(tmp_path / "q.parquet")
    assert corpus(tmp_path / "db.parquet", {truth_standard}, tmp_path / "q.parquet").is_empty()
