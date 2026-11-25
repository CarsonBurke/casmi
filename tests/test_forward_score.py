"""Candidate scoring preserves row identity while sharing content-bound molecular records."""

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.forward import score
from casmi.molstore import mol_cache


@pytest.mark.parametrize("pair_budget", [None, 950_000])
def test_scoring_preserves_duplicate_candidates_queries_and_unsupported_rows(monkeypatch, pair_budget):
    # Existing unrelated entries ensure global cache rows are not shortlist-local indices.
    score.candidate_store(["CCC"], workers=2)
    candidates = pl.DataFrame({"qid": [7, 8, 7, 7], "ik14": ["a", "b", "bad", "copy"],
                               "smiles": ["CCO", "N", "not a smiles", "CCO"]})
    query_spectra = {7: [4, 9], 8: [2]}
    calls = []
    train_cfg = score.TrainConfig()
    expected_budget = train_cfg.pair_budget if pair_budget is None else pair_budget
    monkeypatch.setattr(score, "load_model", lambda *args: ("model", train_cfg))

    def evaluate(model, store, spectra, items, config, workers):
        assert model == "model" and config is train_cfg and workers == 2
        assert config.pair_budget == expected_budget
        rows = dict(mol_cache().index().collect().iter_rows())
        assert items == [(rows["CCO"], [4, 9]), (rows["N"], [2]), (rows["CCO"], [4, 9])]
        assert all(store.status[row] != 2 for row, _ in items)
        calls.append(items)
        return np.array([-13.0, -2.0, -13.0]), np.array([0.5, 0.8, 0.5])

    monkeypatch.setattr(score, "score_items", evaluate)
    result = score.forward_scores(Path("unused.pt"), candidates, query_spectra, None, workers=2, pair_budget=pair_budget)
    assert result.select("qid", "ik14").equals(candidates.select("qid", "ik14"))
    assert result["fwd_ll"].to_list() == [-13.0, -2.0, None, -13.0]
    assert result["fwd_explained"].to_list() == [0.5, 0.8, None, 0.5]
    assert len(calls) == 1


@pytest.mark.parametrize("smiles", [[], ["not a smiles"]])
def test_empty_or_unsupported_candidates_need_no_model(smiles, monkeypatch):
    candidates = pl.DataFrame({"qid": [7] * len(smiles), "ik14": ["bad"] * len(smiles), "smiles": smiles},
                               schema={"qid": pl.UInt32, "ik14": pl.String, "smiles": pl.String})
    monkeypatch.setattr(score, "load_model", lambda *args: pytest.fail("unnecessary model load"))
    result = score.forward_scores(Path("unused.pt"), candidates, {7: [0]}, None, workers=2)
    assert result.height == len(smiles)
    assert result["fwd_ll"].null_count() == len(smiles)
    assert result["fwd_explained"].null_count() == len(smiles)


def test_fcp_standalone_snapshots_reuse_and_preserve_prior_definition(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/fcp/prepare.py"
    spec = importlib.util.spec_from_file_location("fcp_prepare_test", path)
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)

    root = tmp_path / "standalone"
    first = prepare.standalone_store(["CCO"], root, workers=2)
    before = (first / "atom_feat.npy").read_bytes()
    original = prepare.build_store
    monkeypatch.setattr(prepare, "build_store", lambda *args: pytest.fail("recomputed existing snapshot"))
    assert prepare.standalone_store(["CCO"], root, workers=2) == first
    monkeypatch.setattr(prepare, "build_store", original)
    second = prepare.standalone_store(["CCO", "N"], root, workers=2)
    assert second != first and first.exists()
    assert (first / "atom_feat.npy").read_bytes() == before
    (first / "atom_feat.npy").write_bytes(before[:-1])
    with pytest.raises(ValueError, match="content changed"):
        prepare.standalone_store(["CCO"], root, workers=2)
