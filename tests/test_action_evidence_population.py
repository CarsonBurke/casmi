import json

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.action_evidence.chemistry import canonical_molecule
from casmi.action_evidence.data import load_groups, produce, sha256
from casmi.chem import metric_key


def test_real_producer_binds_lineage_excludes_holds_and_never_inserts_eval_truth(tmp_path, monkeypatch):
    root = tmp_path
    corpus = root / "data/corpus"
    store = corpus / "spectra_store"
    splits = root / "data/splits"
    decoys = root / "data/decoys"
    db = root / "data/db"
    raw = root / "data/raw/competition"
    for path in (store, splits, decoys, db, raw):
        path.mkdir(parents=True)
    smiles = ["CCO", "CCCO", "CCCCO", "CC(C)CO"]
    formulas = ["C2H6O", "C3H8O", "C4H10O", "C4H10O"]
    keys = [metric_key(s) for s in smiles]
    # Normalization's independent tests audit the actual source-pinned corpus.
    # This fixture supplies its own exact audited toy universe, without creating
    # or pretending to verify the historical production normalization artifact.
    def load_keys(_root, structures):
        return dict(structures.select("smiles", "key").iter_rows()), {}

    def normalize(values, cache, _workers, **_kwargs):
        result = {}
        for value in values:
            canonical = Chem.MolToSmiles(canonical_molecule(value))
            result[value] = {"canonical_smiles": canonical, "metric_key": metric_key(canonical),
                             "formula": CalcMolFormula(Chem.MolFromSmiles(canonical))}
        cache.mkdir(exist_ok=True)
        (cache / "manifest.json").write_text(json.dumps({"fixture": True}))
        (cache / "records.sqlite").write_bytes(b"fixture: normalization tested independently")
        return result

    monkeypatch.setattr("casmi.action_evidence.normalization.load_corpus_keys", load_keys)
    monkeypatch.setattr("casmi.action_evidence.normalization.normalize_many", normalize)
    pl.DataFrame({"mol_id": range(4), "smiles": smiles, "key": keys, "formula": formulas,
                  "charge": [0] * 4, "n_heavy": [3, 4, 5, 5],
                  "train_ik14s": [[k] for k in keys]}).write_parquet(corpus / "structures.parquet")
    # "nist" is a prohibited origin even though it occurs in the raw competition mapping.
    libs = ["mona", "mona", "mona", "nist"]
    # Raw competition IDs remain noncontiguous after corpus filtering. Query and
    # exclusion arrays refer to positional spectrum-store rows, not those IDs.
    pl.DataFrame({"spec_id": [0, 2, 4, 5], "mol_id": range(4), "lib": libs,
                  "high_res": [True] * 4, "adduct": ["[M+H]+"] * 4}).write_parquet(store / "meta.parquet")
    pl.DataFrame({"ingest_lib": ["mona", "discarded", "mona", "discarded", "mona", "nist"],
                  "inchikey14": [keys[0], "unused1", keys[1], "unused3", keys[2], keys[3]]}).write_parquet(
                      raw / "train.parquet")
    for name in ("mz", "intensity", "peak_off", "ce"):
        np.save(store / f"{name}.npy", np.zeros(4))
    (store / "adducts.txt").write_text("[M+H]+")
    pl.DataFrame({"mol_id": [1], "pool": ["np"], "cls": ["C3"], "spectra": [[1]],
                  "key": [keys[1]], "smiles": [smiles[1]], "formula": [formulas[1]]}).write_parquet(
                      splits / "queries.parquet")
    for name, value in (("train_excluded_mols", [1, 2]), ("train_excluded_spectra", [1]), ("val_spectra", [2])):
        np.save(splits / f"{name}.npy", value)
    wrong_formula = "CCC"
    pl.DataFrame({"mol_id": [0, 0, 3], "formula": ["C2H6O", "C2H6O", "C4H10O"],
                  "key": [metric_key("COC"), metric_key(wrong_formula), metric_key("CCCCO")],
                  "smiles": ["COC", wrong_formula, "CCCCO"], "tanimoto": [.8, .7, .8]}).write_parquet(
                      decoys / "hard.parquet")
    pl.DataFrame({"smiles": ["COC", wrong_formula, "CCCCO"], "in_pubchem": [True] * 3,
                  "in_coconut": [False] * 3, "in_lotus": [False] * 3}).write_parquet(db / "structures.parquet")
    candidates = root / "candidates.parquet"
    pl.DataFrame({"qid": [0], "smiles": ["CC(C)O"]}).write_parquet(candidates)
    attestation = root / "prepared_manifest.json"
    bound = (corpus / "structures.parquet", raw / "train.parquet", store / "meta.parquet")
    attestation.write_text(json.dumps({"inputs": {str(p.resolve()): sha256(p) for p in bound}}))
    packet = root / "packet"
    produce(root, packet, candidates, splits, source_attestation=attestation)
    queries, groups = load_groups(packet)
    assert {q["query_id"] for q in queries} == {"train:0", "eval:0"}
    assert next(q for q in queries if q["query_id"] == "train:0")["spectra"] == [0]
    assert {row["metric_key"] for row in groups["train:0"]} == {keys[0], metric_key("COC")}
    assert [row["metric_key"] for row in groups["eval:0"]] == [metric_key("CC(C)O")]
    assert keys[1] not in [row["metric_key"] for row in groups["eval:0"]]
    manifest = json.loads((packet / "manifest.json").read_text())
    assert manifest["evaluation_truth_inserted"] is False
    assert manifest["train_queries"] == 1
    # Corrupt a frozen output; no downstream consumer may silently accept it.
    with (packet / "queries.parquet").open("ab") as f:
        f.write(b"changed")
    import pytest

    with pytest.raises(ValueError, match="packet output changed"):
        load_groups(packet)
    # Validation itself must obey the source prohibition, preserving the query
    # denominator by failing explicitly instead of silently removing that query.
    original = pl.read_parquet(splits / "queries.parquet")
    original.with_columns(pl.lit([3], dtype=pl.List(pl.Int64)).alias("spectra")).write_parquet(splits / "queries.parquet")
    with pytest.raises(ValueError, match="prohibited or invalid spectrum positions"):
        produce(root, root / "blocked_packet", candidates, splits, source_attestation=attestation)
