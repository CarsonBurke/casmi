"""Per-query withholding for held-out rehearsals: retrieval drops what a hidden-test query could not find, and
generation keeps what it could still make."""

import polars as pl
import pytest

from casmi.chem import metric_key
from casmi.eval import candidates
from casmi.eval.pool import merge_generated
from casmi.exclusions import SCHEMA, Exclusions

QUERIES = pl.DataFrame({"qid": [0, 1], "molecule_id": ["m0", "m1"]}, schema={"qid": pl.UInt32, "molecule_id": pl.String})
ACETONE, ENOL, PROPANAL = "CC(=O)C", "C=C(O)C", "CCC=O"


def table(rows: list[dict]) -> pl.DataFrame:
    defaults = {"withheld_spectra": [], "withheld_mols": [], "absent": [], "fold": None}
    return pl.DataFrame([defaults | row for row in rows], schema=SCHEMA)


def absent(smiles: str, formula: str) -> dict:
    return {"key": metric_key(smiles), "smiles": smiles, "formula": formula}


def test_table_maps_molecules_onto_queries_and_rejects_ambiguity():
    excl = Exclusions.from_table(table([{"molecule_id": "m1", "withheld_spectra": [7, 3], "withheld_mols": [5],
                                         "absent": [absent(ACETONE, "C3H6O")], "fold": 4}]), QUERIES)
    assert excl.spectra.rows() == [(1, 3), (1, 7)]
    assert excl.mols.rows() == [(1, 5)]
    assert excl.absent.select("qid", "smiles").rows() == [(1, ACETONE)]
    searched = excl.analog_queries(QUERIES.with_columns(spectra=pl.Series([[0], [1, 2]])))
    assert searched.select("qid", "exclude_mols", "exclude_spectra").rows() == [(0, [], []), (1, [5], [3, 7])]
    assert excl.seed_truth(pl.UInt32).rows() == [(1, metric_key(ACETONE), ACETONE)]
    assert excl.held_out(pl.Series([1, 0, 1], dtype=pl.UInt32)).tolist() == [4, -1, 4]
    nothing = Exclusions.from_table(table([{"molecule_id": "m0"}]), QUERIES)
    assert nothing.seed_truth(pl.UInt32) is None and nothing.held_out(pl.Series([0, 1], dtype=pl.UInt32)) is None
    for bad in (table([{"molecule_id": "unknown"}]), table([{"molecule_id": "m0"}, {"molecule_id": "m0"}]),
                table([{"molecule_id": "m0", "withheld_mols": [5, 5]}]),
                table([{"molecule_id": "m0", "absent": [{"key": None, "smiles": ACETONE, "formula": "C3H6O"}]}]),
                table([{"molecule_id": "m0", "fold": -1}]), table([{"molecule_id": "m0"}]).drop("absent")):
        with pytest.raises(ValueError):
            Exclusions.from_table(bad, QUERIES)


@pytest.fixture
def retrieved(monkeypatch):
    """Two queries at the C3H6O mass: acetone under two tautomeric records, and propanal; library structures
    5 (acetone) and 6 (propanal) attach to both."""
    db = pl.DataFrame({"qid": [0, 0, 0, 1, 1], "ik14": ["ACE", "ENOL", "PROP", "ACE", "PROP"],
                       "smiles": [ACETONE, ENOL, PROPANAL, ACETONE, PROPANAL], "formula": ["C3H6O"] * 5,
                       "mono": [58.04] * 5, "cid": [1, 2, 3, 1, 3], "in_pubchem": [True] * 5,
                       "in_coconut": [True, False, False, True, False], "in_lotus": [None] * 5,
                       "pc_n_cids": [1] * 5, "pc_literature": [9, 1, 2, 9, 2], "pc_patents": [0] * 5,
                       "pc_synonyms": [3] * 5}, schema_overrides={"qid": pl.UInt32, "in_lotus": pl.Boolean})
    library = pl.DataFrame({"smiles": [ACETONE, PROPANAL], "formula": ["C3H6O"] * 2, "mono": [58.04] * 2,
                            "lib_mol_id": [5, 6], "train_ik14s": [["ACE"], ["PROP"]]})
    lib = pl.DataFrame({"qid": [0, 0, 1, 1], "smiles": [ACETONE, PROPANAL] * 2, "formula": ["C3H6O"] * 4,
                        "mono": [58.04] * 4, "lib_mol_id": [5, 6, 5, 6]}, schema_overrides={"qid": pl.UInt32})
    monkeypatch.setattr(candidates, "retrieve", lambda *args, **kwargs: (db, lib))
    masses = pl.DataFrame({"qid": [0, 1], "query_mass": [58.04] * 2}, schema={"qid": pl.UInt32, "query_mass": pl.Float64})
    return masses, library


def test_retrieval_withholds_library_structures_and_every_record_of_an_absent_one(retrieved):
    masses, library = retrieved
    plain = candidates.build_candidates(masses, library, 10.0, threads=1)
    assert plain.equals(candidates.build_candidates(masses, library, 10.0, threads=1, exclusions=None))
    # Query 0 simulates class 3 (acetone, known under two records, is absent everywhere); query 1 class 2
    # (propanal keeps its database record but loses its library spectra).
    excl = Exclusions.from_table(table([
        {"molecule_id": "m0", "withheld_mols": [5], "absent": [absent(ACETONE, "C3H6O")]},
        {"molecule_id": "m1", "withheld_mols": [6]}]), QUERIES)
    held = candidates.build_candidates(masses, library, 10.0, threads=1, exclusions=excl).sort("qid", "ik14")
    assert held.select("qid", "ik14", "in_library", "lib_mol_id").rows() == [
        (0, "PROP", True, 6), (1, "ACE", True, 5), (1, "PROP", False, None)]
    untouched = plain.filter(pl.col("qid") == 1, pl.col("ik14") == "ACE")
    assert held.filter(pl.col("qid") == 1, pl.col("ik14") == "ACE").select(untouched.columns).equals(untouched)


def test_generated_absent_structure_stays_as_a_novel_product(retrieved):
    masses, library = retrieved
    excl = Exclusions.from_table(table([{"molecule_id": "m0", "withheld_mols": [5],
                                         "absent": [absent(ACETONE, "C3H6O")]}]), QUERIES)
    cands = candidates.build_candidates(masses, library, 10.0, threads=1, exclusions=excl)
    gen = pl.DataFrame({"qid": [0], "smiles": [ACETONE], "edit_name": ["redox:alcohol_to_ketone"],
                        "seed_ik14": ["IPA"], "seed_np_likeness": [0.1], "seed_organisms": [4], "seed_literature": [7],
                        "n_routes": [2], "ik14": ["ACE"], "formula": ["C3H6O"], "mono": [58.04]},
                       schema_overrides={"qid": pl.UInt32, "n_routes": pl.UInt32})
    pool = merge_generated(cands.with_columns(is_true=pl.lit(False)), gen, None, 1)
    truth = pool.filter(pl.col("qid") == 0, pl.col("ik14") == "ACE")
    assert truth.select("generated", "in_pubchem", "in_coconut", "in_lotus", "in_library", "pc_literature",
                        "n_routes").rows() == [(True, False, False, False, False, 0, 2)]
    assert excl.absent_rows(pool, 1).to_list() == [(q, k) == (0, "ACE") for q, k in pool.select("qid", "ik14").rows()]
