from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import MORGAN_BITS
from casmi.e2s.isomers import Group
from scripts.frag_physics.roster import Inputs
from scripts.specworld import nominate_union_v7_fold
from scripts.specworld.nominate_union_v7_fold import (
    BITS,
    SOURCE_FORMAT,
    _plans,
    _scope,
    nominate_part,
    paired_scores,
    parts_from_manifest,
    source_coefficients,
)
from scripts.specworld.substructure_multiformula import allocate
from scripts.specworld.substructure_nominate import QUERY, exclusions, score_bucket


class _Store:
    def __init__(self):
        self.keys = np.array([c.encode() * 14 for c in "ABCDE"], dtype="S14")
        self.db_row = np.array([4, 1, 2, 0, 3])
        self.fp = np.zeros((5, MORGAN_BITS // 64), dtype=np.uint64)
        self.fp[:, 0] = [1, 2, 4, 8, 16]

    def group(self, formula):
        return {"CH4": Group(0, 0, 3, 3), "H2O": Group(1, 3, 5, 2)}[formula]

    def metric_keys(self, rows, workers):
        return self.keys[rows]


class _Extra:
    ends = np.array([2, 5])

    def columns(self, shard):
        return {"off": np.arange(self.ends[shard] - (0 if shard == 0 else self.ends[shard - 1]) + 1),
                "idx": np.array([0, 7] if shard == 0 else [2, 6, 4], dtype=np.uint16)}


def _source(store, rows):
    return np.column_stack((np.ones(len(rows)), rows % 2 == 0, store.db_row[rows]))


@pytest.fixture
def candidate_views():
    store = _Store()
    catalogue = SimpleNamespace(store=store, identities=lambda g: np.arange(g.reps))
    physical = pl.DataFrame({"qid": [20, 30], "swap_qid": [30, None]})
    lanes = _scope(pl.DataFrame({
        "qid": [20, 20, 30], "formula": ["CH4", "H2O", "CH4"],
        "formula_rank": pl.Series([1, 2, 1], dtype=pl.UInt32), "formula_posterior": [.65, .30, .8],
    })).with_row_index("index")
    right, wrong = (np.zeros((len(lanes), BITS), dtype=np.float32) for _ in range(2))
    right[:, 3:8] = [1, 3, 2, 5, 9]
    right[:, MORGAN_BITS:MORGAN_BITS + 8] = np.arange(8, dtype=np.float32)
    wrong[:, 3:8] = [2, 6, 7, 1, 3]
    wrong[:, MORGAN_BITS:MORGAN_BITS + 8] = np.arange(8, dtype=np.float32)[::-1]
    beta = np.array([.3, 1.2, .55])
    return catalogue, physical, lanes, right, wrong, beta


def test_paired_drawings_reproduce_full_bucket_for_the_same_rows(candidate_views):
    catalogue, _, lanes, _, wrong, beta = candidate_views
    plan = _plans(catalogue.store, lanes)
    reference = pl.concat(score_bucket(
        catalogue, _Extra(), _source, beta, plan, wrong, {}, 5, 1,
    )).join(lanes.select(*QUERY, "formula", "index"), on=[*QUERY, "formula"]).reverse()
    ll, served = paired_scores(catalogue.store, _Extra(), reference["isomer_row"].to_numpy(),
                              reference["index"].to_numpy(), wrong, _source, beta)
    np.testing.assert_array_equal(ll, reference["substructure_ll"].to_numpy())
    np.testing.assert_array_equal(served, reference["substructure_score"].to_numpy())


def test_fold_nomination_uses_exact_ordinal_policy_and_mask_before_issuance(candidate_views):
    catalogue, physical, lanes, right, wrong, beta = candidate_views
    mask = _scope(pl.DataFrame({"qid": [20], "metric_key": ["A" * 14]}))
    masked = exclusions(mask, _scope(physical))
    actual, pairs = nominate_part(physical, lanes, (right, wrong), masked, catalogue, _Extra(), _source, beta, 2, 1)
    plan = _plans(catalogue.store, lanes)
    reference = allocate(lanes, pl.concat(score_bucket(
        catalogue, _Extra(), _source, beta, plan, right, masked, 2, 1,
    )), limit=2)["posterior_rank"].sort("qid", "metric_key")
    assert actual.select(reference.columns).equals(reference)
    assert pairs == 8
    assert actual.filter((pl.col("qid") == 20) & (pl.col("metric_key") == "A" * 14)).is_empty()
    assert actual.filter(pl.col("qid") == 30)["wrong_substructure_score"].null_count() == 2
    assert actual.filter(pl.col("qid") == 20)["wrong_source_rank"].sort().to_list() == [1, 2]


def test_parts_cannot_skip_queries_or_empty_formula_roles():
    parts = [{"number": 0, "folder": "parts/000000", "query_start": 0, "query_stop": 1,
              "lane_start": 0, "lane_stop": 2},
             {"number": 1, "folder": "parts/000001", "query_start": 1, "query_stop": 3,
              "lane_start": 2, "lane_stop": 2}]
    parts_from_manifest(parts, 3, 2)
    with pytest.raises(ValueError, match="complete measured"):
        parts_from_manifest(parts[:1], 3, 2)
    with pytest.raises(ValueError, match="split or omit"):
        parts_from_manifest([parts[0], parts[1] | {"query_start": 2}], 3, 2)


def test_source_law_is_fold_and_catalogue_bound(tmp_path, monkeypatch):
    store = SimpleNamespace(path=tmp_path)
    catalogue = SimpleNamespace(store=store)
    meta = tmp_path / "meta.json"
    flags = tmp_path / "flags.parquet"
    prep = tmp_path / "prep.json"
    for path in (meta, flags):
        path.write_bytes(path.name.encode())
    monkeypatch.setattr(nominate_union_v7_fold, "TABLE", flags)
    scope = {"excluded_fold": 0}
    candidates = {"bytes": 100, "sha256": "candidate"}
    receipt.write(prep, {
        "fold_scope": scope, "outputs": {"candidates.npz": candidates},
        "inputs": {str(path): receipt.file_digest(path) for path in (meta, flags)},
    })
    encoder = {"scope": scope, "checkpoint": {"bytes": 500, "sha256": "weights"}}
    source = {
        "format": SOURCE_FORMAT, "features": list(nominate_union_v7_fold.FEATURES),
        "fold_scope": scope, "checkpoint": encoder["checkpoint"], "coef": [.1, -.3, 1.2],
        "inputs": {str(prep): receipt.file_digest(prep), "candidates.npz": candidates},
    }
    np.testing.assert_array_equal(source_coefficients(source, encoder, catalogue, Inputs()), source["coef"])
    with pytest.raises(ValueError, match="same recipient"):
        source_coefficients(source, encoder | {"scope": {"excluded_fold": 1}}, catalogue, Inputs())
    flags.write_bytes(b"new flags")
    with pytest.raises(ValueError, match="signed input changed"):
        source_coefficients(source, encoder, catalogue, Inputs())
