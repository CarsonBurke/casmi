"""Generator holdouts stay metric-disjoint while repairs preserve aligned artifacts."""

from __future__ import annotations

import hashlib

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import metric_key
from casmi.denovo import corpus


def rows(smiles, excluded=None):
    return pl.DataFrame(
        {
            "erow": np.arange(len(smiles), dtype=np.uint32),
            "ik14": [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in smiles],
            "smiles": smiles,
            "formula": [CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles],
            "np": [True] * len(smiles),
            "tokens": [[1] for _ in smiles],
            "excluded": excluded if excluded is not None else [False] * len(smiles),
        }
    )


def holdout_tables(tmp_path):
    queries, recent, extra = [tmp_path / f"{name}.parquet" for name in ("queries", "recent", "extra")]
    q = rows(["CCO"])
    q.select("smiles", "formula").with_columns(key=pl.lit(metric_key("CCO"))).write_parquet(queries)
    rows(["CC(=O)C"]).select("smiles", "formula", "ik14").with_columns(set=pl.lit("recent")).write_parquet(
        recent
    )
    rows(["CCCC"]).select("smiles", "formula").write_parquet(extra)
    return queries, recent, extra


def test_b2_tautomer_and_additional_holdouts_are_excluded(tmp_path):
    queries, recent, extra = holdout_tables(tmp_path)
    table = rows(["CC(O)=C", "CCO", "CCCC", "CCN", "C"], [False, False, False, False, True])
    result = corpus.exclude_equivalents(table, *corpus.holdouts(queries, recent, extra))
    assert result["excluded"].to_list() == [True, True, True, False, True]
    assert result.drop("excluded").equals(table.drop("excluded"))
    assert corpus.exclude_equivalents(result, *corpus.holdouts(queries, recent, extra)).equals(result)


def test_metric_equivalence_screen_does_not_require_same_hydrogen_count():
    # InChIKey14 ignores protonation, and an explicit ik14 set need not be supplied.
    table = rows(["CC(=O)[O-]", "CCN"])
    result = corpus.exclude_equivalents(table, set(), {metric_key("CC(=O)O")}, {"C2H4O2"})
    assert result["excluded"].to_list() == [True, False]


def test_unsupported_inverse_graphs_tokens_and_fingerprints_are_excluded():
    table = rows(["C" * 129, "C", "CC", "CCC"])
    table = table.with_columns(tokens=pl.Series([[1], [], [1], [1]]))
    fps = np.array([[1], [1], [0], [1]], dtype=np.uint64)
    result = corpus.exclude_unsupported(table, fps)
    assert result["excluded"].to_list() == [True, True, True, False]
    with pytest.raises(ValueError, match="do not align"):
        corpus.exclude_unsupported(table, fps[:2])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_repair_preserves_alignment_and_is_idempotent(tmp_path, monkeypatch):
    queries, recent, extra = holdout_tables(tmp_path)
    out = tmp_path / "corpus"
    (out / "embed").mkdir(parents=True)
    table = rows(["CC(O)=C", "CCN", "CCCC"])
    table.write_parquet(out / "corpus.parquet")
    table.select("smiles").write_parquet(out / "embed/db.parquet")
    np.save(out / "fps.npy", np.ones((3, 32), dtype=np.uint64))
    (out / "vocab.json").write_text('{"tokens":["C"]}')
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"expected checkpoint")
    # Tests hash fixture sources, not the real 75.9M-row database.
    monkeypatch.setattr(corpus, "MINED", tmp_path / "missing")
    monkeypatch.setattr(corpus, "DB", tmp_path / "missing.parquet")
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    aligned = [out / "fps.npy", out / "vocab.json", out / "embed/db.parquet"]
    before = {p: sha(p) for p in aligned}
    manifest = corpus.repair(out, queries, recent, ckpt, additional_holdouts=extra)
    repaired = pl.read_parquet(out / "corpus.parquet")
    assert repaired["excluded"].to_list() == [True, False, True]
    assert repaired.drop("excluded").equals(table.drop("excluded"))
    assert {p: sha(p) for p in aligned} == before
    assert manifest["rows"] == 3 and manifest["usable"] == 1
    assert manifest["expected_checkpoint"]["sha256"] == sha(ckpt)
    assert manifest["embedding_metadata"] is None
    assert manifest["artifacts"]["embed/emb.f16.npy"]["exists"] is False
    first = sha(out / "corpus.parquet")
    again = corpus.repair(out, queries, recent, ckpt, additional_holdouts=extra)
    assert sha(out / "corpus.parquet") == first
    assert again == manifest
