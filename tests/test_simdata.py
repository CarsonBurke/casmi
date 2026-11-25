from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import ELEMENTS, ELEMENT_MASSES
from casmi.forward.data import I_H, I_O, M_H
from scripts.simdata import prepare
from scripts.simdata.compact_eval import shard_queries
from scripts.simdata.compact_fit import acquisition_sample, cluster_sample
from scripts.simdata.evaluate import report
from scripts.simdata.palette import annotated_residual, palette_counts
from scripts.simdata.readout import read


def test_compact_sample_prefers_distinct_conditions_and_keeps_acyclic_owners():
    rng = np.random.default_rng(5)
    owner = np.array([0] * 5 + [1] * 4)
    condition = np.array([1, 1, 1, 2, 3, 4, 4, 4, 5])
    scans = acquisition_sample(np.arange(len(owner)), owner, condition, 3, rng)
    assert set(condition[scans[owner[scans] == 0]]) == {1, 2, 3}
    assert set(condition[scans[owner[scans] == 1]]) == {4, 5}
    assert len(acquisition_sample(np.empty(0, np.int64), owner, condition, 3, rng)) == 0

    scaffolds = np.array(["common"] * 64 + [""] * 20 + ["rare"] * 2)
    owners = np.arange(len(scaffolds))
    kept = cluster_sample(owners, scaffolds, 4, rng)
    assert (kept < 64).sum() == 32
    assert set(range(64, len(scaffolds))).issubset(kept)


def test_clean_z_core_veto_fails_closed_and_propagates_to_metric_aliases(tmp_path, monkeypatch):
    novel = tmp_path / "novel.parquet"
    pl.DataFrame({"mol_id": [1, 2], "kind": ["structure", "structure"], "cell": ["z", "z"],
                  "series_train": [False, True]}).write_parquet(novel)
    features = tmp_path / "features.parquet"
    pl.DataFrame({"mol_id": [1, 2], "cores": [["held"], ["unrelated"]]}).write_parquet(features)
    cuts = tmp_path / "cuts"
    cuts.mkdir()
    pl.DataFrame({"smiles": ["a", "b", "c"], "key": ["ka", "ka", "kc"],
                  "core": [["held"], [], ["unrelated"]]}).write_parquet(cuts / "cuts_0000.parquet")
    monkeypatch.setattr(prepare, "NOVEL", Path(novel.name))
    monkeypatch.setattr(prepare, "NOVEL_SHA", receipt.file_digest(novel)["sha256"])
    monkeypatch.setattr(prepare, "CORE_FEATURES", Path(features.name))
    monkeypatch.setattr(prepare, "CORE_STORE", Path(cuts.name))
    cand = pl.DataFrame({"smiles": ["a", "b", "c", "d"], "metric_key": ["ka", "ka", "kc", "kd"]})
    blocked, missing, _ = prepare.novel_series(tmp_path, cand)
    assert set(blocked) == {"ka", "kd"}
    assert missing == 1


def test_residual_palettes_require_distinct_owners_and_exclude_cut_mass():
    forms = np.zeros((2, len(ELEMENTS)), np.uint8)
    forms[:, 0] = 4
    forms[:, I_H] = (6, 12)
    forms[:, I_O] = (1, 2)
    cut_mass = forms[:1] @ ELEMENT_MASSES
    mz = forms @ ELEMENT_MASSES + M_H
    alt = forms[:, None]
    result = annotated_residual.py_func(
        np.array([0]), np.array([0]), np.array([0]), np.array([1]), np.array([0]), np.array([[M_H, np.nan]]),
        np.array([0, 2]), mz, np.ones(2, np.uint8), alt, np.zeros((2, 1), np.uint8), np.array([0]),
        forms[1:], cut_mass, forms[:1], np.array([0, 1]),
    )
    assert result[1].tolist() == [-1, 0]

    formula, n = palette_counts(forms[[0, 0, 0, 1, 1, 1]], np.array([0, 0, 1, 2, 3, 4]), np.ones(6), 8)
    np.testing.assert_array_equal(formula, forms[1:])
    assert n.tolist() == [3]


def test_matched_read_collapses_aliases_and_counts_absent_truths(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    receipt.write(stage / "manifest.json", {"panel": "fixture"})
    pl.DataFrame({"qid": [0, 1, 2]}).write_parquet(stage / "queries.parquet")
    scores = tmp_path / "scores"
    scores.mkdir()
    table = pl.DataFrame({"qid": [0, 0, 0, 1], "mkey": ["truth", "rival", "rival", "only_rival"],
                          "is_true": [True, False, False, False], "cut_only": [1.0, 1.0, 1.0, 1.0],
                          "fwd_ll": [0.0, 1.0, 1.0, 1.0]})
    table.write_parquet(scores / "scores.parquet")
    receipt.write(scores / "manifest.json", {"prep": receipt.file_digest(stage / "manifest.json"),
                                             "scores": receipt.file_digest(scores / "scores.parquet")})
    assert report(stage, scores)["mrr25"] == {"cut_only": .75 / 3, "fwd_ll": .5 / 3}


def test_held_shards_keep_queries_whole_and_count_empty_candidates():
    queries = pl.DataFrame({"qid": [1, 3, 9, 11]})
    candidates = pl.DataFrame({"qid": [1] * 8 + [3] * 4 + [9] * 4})
    parts = [shard_queries(queries, candidates, i, 2)["qid"].to_list() for i in range(2)]
    assert sorted(parts[0] + parts[1]) == queries["qid"].to_list()
    assert all(candidates["qid"].is_in(part).sum() == 8 for part in parts)


def test_matched_rollup_requires_each_declared_shard(tmp_path):
    parts = []
    for i in range(2):
        stage, run = (tmp_path / f"{label}-{i}" for label in ("stage", "run"))
        stage.mkdir()
        run.mkdir()
        qs, scores = stage / "queries.parquet", run / "scores.parquet"
        pl.DataFrame({"qid": [i]}).write_parquet(qs)
        pl.DataFrame({"qid": [i], "ik14": ["key"], "mkey": ["key"], "is_true": [True],
                      "rearrangement": [0.0]}).write_parquet(scores)
        receipt.write(stage / "manifest.json", {"panel": "np500", "shard": [i, 2], "queries": 1,
                      "candidates": 1, "inputs": {"queries.parquet": receipt.file_digest(qs)}})
        receipt.write(run / "manifest.json", {"prep": receipt.file_digest(stage / "manifest.json"),
                      "scores": receipt.file_digest(scores), "checkpoints": {"rearrangement": "bound"}})
        parts.append((stage, run))
    with pytest.raises(ValueError, match="complete held shard partition"):
        read(parts[:1])
    assert read(parts)["mrr25"] == {"rearrangement": 1.0}
