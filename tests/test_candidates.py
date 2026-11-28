import polars as pl

from casmi.chem import metric_key
from casmi.eval.candidates import label_truth

TRUTH = "CC=C1C(OC2OC(CO)C(O)C(O)C2O)OC=C(C(=O)OC)C1"
STEREO = "C/C=C\\1/C(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)OC=C(C(=O)OC)C1"


def test_label_truth_stereo_tautomer_and_isomer():
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 1],
        "smiles": [STEREO, "CC(=O)C", "CCC(=O)C", "C=C(O)C"],  # stereo form; wrong-query isomer; isomer; enol
        "formula": ["C17H24O10", "C3H6O", "C4H8O", "C3H6O"],
    })
    truth = pl.DataFrame({
        "qid": [0, 1], "true_key": [metric_key(TRUTH), metric_key("CC(=O)C")],
        "true_formula": ["C17H24O10", "C3H6O"], "true_smiles": [TRUTH, "CC(=O)C"],
    })
    assert label_truth(rows, truth, workers=1).to_list() == [True, False, False, True]


# A tautomer pair of one metric key drawn with an explicit hydrogen atom on one side: RDKit's ElementGraph hash
# (the skeleton before certificate-v1) kept that atom, so the old prefilter never compared their keys.
IMINE = "[H]/N=C1\\C2=C(NCCC2=O)C2=NC=CC3=C4C=CC=CC4=NC1=C23"
ENAMINE = "C1CN=C2C(=C(C3=NC4=CC=CC=C4C5=C3C2=NC=C5)N)C1=O"


def test_label_truth_matches_a_tautomer_drawn_with_a_hydrogen_atom():
    rows = pl.DataFrame({"qid": [0, 0, 0], "smiles": [IMINE, ENAMINE, "not a smiles"],
                         "formula": ["C18H12N4O", "C18H12N4O", "C18H12N4O"]})
    truth = pl.DataFrame({"qid": [0], "true_key": [metric_key(ENAMINE)], "true_formula": ["C18H12N4O"],
                          "true_smiles": [ENAMINE]})
    assert metric_key(IMINE) == metric_key(ENAMINE)
    # An unparsable row has no skeleton (0) and matches nothing, not even another without one.
    assert label_truth(rows, truth, workers=1).to_list() == [True, True, False]
    # Labelling gives evaluation-only structures no structure id: the stores are read, never extended.
    from casmi.structure.graph import graph_cache

    assert len(graph_cache()) == 0


def test_window_buckets_cover_boundaries():
    from casmi.eval.candidates import BUCKET, window_buckets

    w = pl.DataFrame({"qid": [0, 1], "lo": [100.0049, 200.0], "hi": [100.0151, 200.001]})
    b = window_buckets(w)
    assert b.filter(pl.col("qid") == 0)["bucket"].to_list() == [int(100.0049 * BUCKET), int(100.0151 * BUCKET)]
    assert b.filter(pl.col("qid") == 1)["bucket"].to_list() == [int(200.0 * BUCKET)]


def test_eval_masses_give_exact_precursor_pools_measured_errors():
    import numpy as np

    from casmi.eval.candidates import eval_masses

    # np queries measured at +2 ppm; pub queries recorded at the exact mass.
    mass = [300.0, 400.0, 500.0, 600.0]
    meta = pl.DataFrame({"adduct": "[M+H]+", "precursor_mz": [300.0 * (1 + 2e-6) + 1.007276, 400.0 * (1 + 2e-6) + 1.007276,
                                                               500.0 + 1.007276, 600.0 + 1.007276]})
    queries = pl.DataFrame({"qid": [0, 1, 2, 3], "pool": ["np", "np", "pub", "pub"], "mass": mass,
                            "spectra": [[0], [1], [2], [3]]})
    m = eval_masses(queries, meta).sort("qid")
    ppm = (m["query_mass"].to_numpy() - np.array(mass)) / np.array(mass) * 1e6
    assert np.allclose(ppm, 2.0, atol=0.01)  # np kept as measured, pub drawn from np's errors


def test_alternate_drawings_retrieve_and_issue_by_own_identity(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from casmi import receipt, submit
    from casmi.chem import PROTON, formula_mass, parse_formula
    from casmi.data import curated
    from casmi.data.catalogue_variants import FILENAME, FORMAT, publish
    from casmi.eval import candidates
    from casmi.exclusions import Exclusions

    primary, variant = "CCCC(=O)OC", "CCOC(=O)CC"
    old_key, new_key = metric_key(primary), metric_key(variant)
    formula = "C5H10O2"
    mass = formula_mass(parse_formula(formula))
    db = tmp_path / "structures.parquet"
    pl.DataFrame({
        "ik14": [old_key], "smiles": [primary], "formula": [formula], "mono": [mass],
        "in_pubchem": [True], "in_coconut": [False], "in_lotus": [False],
        "cid": [1], "pc_n_cids": [2], "pc_literature": [7], "pc_patents": [1], "pc_synonyms": [3],
    }).write_parquet(db)
    path = tmp_path / FILENAME
    publish(path, pl.DataFrame({
        "source_ik14": [old_key], "smiles": [variant], "primary_smiles": [primary], "formula": [formula], "mono": [mass],
        "provenance": [[{"source": "chebi", "accession": "CHEBI:2", "structure_id": "23"}]],
    }), {"inputs": {"database": receipt.file_digest(db)}, "config": {"format": FORMAT, "scope": "complete"}})
    library = pl.DataFrame({
        "smiles": [variant], "formula": [formula], "mono": [mass], "lib_mol_id": [11],
        "train_ik14s": [[old_key]], "lib_metric_key": [new_key],
    })
    masses = pl.DataFrame({"qid": [1, 2, 3], "query_mass": [mass, mass, mass + 1.]})
    monkeypatch.setattr(candidates, "DB", db)
    reader = candidates.drawing_variants()
    retrieved = candidates.build_candidates(masses, library, 10.0, threads=1, variants=reader)
    assert retrieved["qid"].to_list().count(3) == 0
    alt = retrieved.filter(pl.col("variant_provenance").is_not_null())
    assert alt.height == 2
    assert alt["ik14"].to_list() == ["v0000000000000"] * 2
    assert alt["source_ik14"].to_list() == [old_key] * 2 and alt["metric_key"].to_list() == [new_key] * 2
    assert alt["lib_mol_id"].to_list() == [11] * 2
    assert alt["pc_literature"].to_list() == [0] * 2
    assert retrieved.filter(pl.col("ik14") == old_key)["in_library"].to_list() == [False] * 2

    member_path = tmp_path / "curated.parquet"
    pl.DataFrame({"ik14": [old_key], "in_hmdb": [True], "in_chebi": [False],
                  "in_lipidmaps": [False], "in_npatlas": [False]}).write_parquet(member_path)
    alt_flags = curated.flags(retrieved, member_path).filter(pl.col("ik14").str.starts_with("v"))
    assert alt_flags["in_chebi"].all() and not alt_flags["in_hmdb"].any()
    exclusions = Exclusions(
        pl.DataFrame(), pl.DataFrame(schema={"qid": pl.Int64, "mol_id": pl.Int64}),
        pl.DataFrame({"qid": [2], "key": [new_key], "smiles": [variant], "formula": [formula]}), pl.DataFrame(),
    )
    strict = candidates.build_candidates(masses, library, 10.0, threads=1, variants=reader, exclusions=exclusions)
    assert strict.filter(pl.col("variant_provenance").is_not_null())["qid"].to_list() == [1]
    assert strict.filter(pl.col("qid") == 2)["lib_mol_id"].null_count() == 1

    scored = retrieved.filter(pl.col("qid") == 1).with_columns(score=pl.lit(1.0))
    duplicate = scored.filter(pl.col("variant_provenance").is_not_null()).with_columns(
        ik14=pl.lit(new_key), score=pl.lit(2.0),
    )
    answers = submit.top_answers(pl.concat([scored, duplicate]), "score", workers=1)
    assert answers["smiles"].to_list() == [[variant, primary]]

    monkeypatch.setattr(submit, "read_queries", lambda _: pl.DataFrame(
        {"qid": [1], "molecule_id": ["sample1"], "spectra": [[0]]},
    ))
    monkeypatch.setattr(submit, "SpectrumStore", lambda _: SimpleNamespace(meta=pl.DataFrame(
        {"adduct": ["[M+H]+"], "precursor_mz": [mass + PROTON]},
    )))
    monkeypatch.setattr(submit, "library_structures", lambda: library)
    sample, out = tmp_path / "sample.csv", tmp_path / "out.csv"
    sample.write_text("molecule_id,smiles\nsample1,\n")
    monkeypatch.setattr("sys.argv", ["submit", "--mode", "prior", "--sample", str(sample), "--out", str(out), "--workers", "1"])
    submit.main()
    assert set(pl.read_csv(out)["smiles"][0].split(";")) == {primary, variant}


def test_metric_key_preparation_binds_tape_order_and_refuses_cold_reads(tmp_path):
    import hashlib

    import pytest

    from casmi.eval.pool_keys import prepare

    input_path = tmp_path / "candidates.parquet"
    drawings = ["CCO", "not a smiles", "CCO", None, "Oc1ccccn1"]
    pl.DataFrame({"smiles": drawings}).write_parquet(input_path)
    with pytest.raises(ValueError, match="3 drawings were not precomputed"):
        prepare(input_path, 1, require_cached=True)
    built = prepare(input_path, 1)
    checked = prepare(input_path, 1, require_cached=True)
    raw = b"".join((metric_key(s) or "").encode().ljust(14, b"\0") if s else bytes(14) for s in drawings)
    assert checked["keys_sha256"] == built["keys_sha256"] == hashlib.sha256(raw).hexdigest()
    assert checked["store_generation"] == built["store_generation"]
    assert (built["rows"], built["misses"], built["empty_keys"]) == (5, 3, 2)
    assert (checked["hits"], checked["misses"]) == (3, 0)
