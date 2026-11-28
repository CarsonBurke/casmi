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
    _blocks,
    _partition_result,
    _plans,
    _scope,
    joint_frontier,
    nominate_part,
    ordinal,
    paired_scores,
    parts_from_manifest,
    source_coefficients,
    training_slate,
)
from scripts.specworld.substructure_multiformula import _allocation_rows, allocate
from scripts.specworld.substructure_nominate import (
    QUERY,
    exclusions,
    frontier_offers,
    nominate_batch,
    score_bucket,
)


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


def test_joint_frontier_refills_masks_and_exact_aliases_in_global_tie_order():
    qid = 20
    keys = np.array([b"M" * 14, b"", b"A" * 14, b"B" * 14, b"B" * 14, b"D" * 14, b"E" * 14,
                     b"A" * 14, b"C" * 14, b"F" * 14], dtype="S14")
    lanes = _scope(pl.DataFrame({"qid": [qid, qid], "formula": ["CH4", "H2O"],
                                "formula_rank": [1, 2], "formula_posterior": [.75, .25]}))
    scored = []
    for query, (start, stop) in zip(lanes.iter_rows(named=True), ((0, 7), (7, 10)), strict=True):
        rows = np.arange(start, stop)
        # Physically ascending is the stable drawing tie order.
        score = np.ones(len(rows), np.float32)
        scored.append((query, rows, score / 2, score))
    identity = ("v4", qid, qid)
    blocked = {b"M" * 14}
    touched = set()

    def read(rows):
        touched.update(rows.tolist())
        return keys[rows]

    def allocate_prefix(blocks):
        return ordinal(_allocation_rows(lanes, pl.concat(blocks), 4), 4)

    exact = allocate_prefix(joint_frontier(iter(scored), {identity: blocked}, read, 4))
    reference = nominate_batch([(rows, served, blocked) for _, rows, _, served in scored], lambda rows: keys[rows], 4)
    expected = allocate_prefix([frontier_offers(*item, rows, names)
                                for item, (rows, names) in zip(scored, reference, strict=True)])
    assert exact.equals(expected)
    assert exact["metric_key"].to_list() == [c * 14 for c in "ABDC"]
    assert exact["isomer_row"].to_list() == [2, 3, 5, 8]
    assert touched == {0, 1, 2, 3, 4, 5, 7, 8}


def test_joint_frontier_scores_each_lane_once_with_fixed_wrong_spectrum(candidate_views, monkeypatch):
    catalogue, physical, lanes, right, wrong, beta = candidate_views
    args = (physical, lanes, (right, wrong), {}, catalogue, _Extra(), _source, beta, 2, 1)
    expected, n = nominate_part(*args, frontier="independent")
    seen = []
    score_once = nominate_union_v7_fold.score_frontiers

    def score(catalogue, extra, feature, beta, bucket, weights):
        for _, queries in bucket:
            seen.extend(q["index"] for q in queries)
        return score_once(catalogue, extra, feature, beta, bucket, weights)

    monkeypatch.setattr(nominate_union_v7_fold, "PAIR_BUDGET", 2)
    monkeypatch.setattr(nominate_union_v7_fold, "score_frontiers", score)
    actual, count = nominate_part(*args, frontier="joint")
    assert count == n and sorted(seen) == list(range(len(lanes)))
    assert actual.equals(expected)


def test_training_tail_sample_preserves_absolute_ranks_across_query_shards():
    depths = {10: 20, 20: 36, 30: 40, 40: 41, 50: 512, 60: 512}
    rows = pl.DataFrame([(qid, rank, f"key-{qid}-{rank}") for qid, depth in depths.items()
                         for rank in range(1, depth + 1)],
                        schema={"qid": pl.Int64, "source_rank": pl.UInt32, "metric_key": pl.String}, orient="row")
    sampled = training_slate(rows).sort("qid", "source_rank")
    sharded = pl.concat([training_slate(part.reverse()) for part in rows.partition_by("qid")])
    assert sampled.equals(sharded.sort("qid", "source_rank"))
    assert sampled.join(rows, on=rows.columns, how="anti").is_empty()
    for (qid,), group in sampled.group_by("qid"):
        assert len(group) == min(depths[qid], 40)
        assert group["source_rank"].n_unique() == len(group)
        assert group["source_rank"].head(32).to_list() == list(range(1, min(depths[qid], 32) + 1))
    tails = sampled.filter(pl.col("source_rank") > 32)
    assert tails.filter(pl.col("qid") == 50)["source_rank"].to_list() != (
        tails.filter(pl.col("qid") == 60)["source_rank"].to_list()
    )
    assert training_slate(rows.clear()).schema == rows.schema


def test_sampled_training_reaches_past_masked_aliases_and_scores_only_retained_wrong_draws(monkeypatch):
    rows = np.arange(600)
    numbers = rows.copy()
    numbers[300] = 0
    numbers[301] = 1
    keys = np.asarray([f"{'A' * 11}{chr(65 + i // 676)}{chr(65 + i // 26 % 26)}{chr(65 + i % 26)}"
                       for i in numbers], dtype="S14")
    store = SimpleNamespace(group=lambda formula: {"CH4": Group(0, 0, 300, 300),
                                                  "H2O": Group(1, 300, 600, 300)}[formula],
                            metric_keys=lambda rows, workers: keys[rows])
    catalogue = SimpleNamespace(store=store)
    physical = pl.DataFrame({"qid": [20], "swap_qid": [30]})
    lanes = _scope(pl.DataFrame({"qid": [20, 20], "formula": ["CH4", "H2O"], "formula_rank": [1, 2],
                                "formula_posterior": [.5, .5]})).with_row_index("index")

    def score(catalogue, extra, feature, beta, bucket, weights):
        for group, queries in bucket:
            for q in queries:
                at = rows[group.start:group.stop]
                served = -at.astype(np.float32)
                yield q, at, served.copy(), served

    wrong_calls = []

    def wrong(store, extra, rows, lane, slopes, feature, beta):
        wrong_calls.append(rows.copy())
        return rows.astype(np.float32), -rows.astype(np.float32)

    monkeypatch.setattr(nominate_union_v7_fold, "score_frontiers", score)
    monkeypatch.setattr(nominate_union_v7_fold, "paired_scores", wrong)
    mask = exclusions(_scope(pl.DataFrame({"qid": [20], "metric_key": [keys[0].decode()]})), _scope(physical))
    full, _ = nominate_part(physical, lanes, (None,), mask, catalogue, None, None, None, 512, 1, frontier="joint")
    sampled, _ = nominate_part(physical, lanes, (None, None), mask, catalogue, None, None, None, 512, 1,
                               frontier="joint", training_sample=True)
    assert len(full) == 512 and len(sampled) == 40
    assert sampled.select(full.columns).equals(training_slate(full).sort("qid", "metric_key"))
    assert len(wrong_calls) == 1
    np.testing.assert_array_equal(np.sort(wrong_calls[0]), np.sort(sampled["isomer_row"].to_numpy()))
    assert not np.isin(wrong_calls[0], [0, 300]).any()
    assert sampled["wrong_source_rank"].sort().to_list() == list(range(1, 41))
    with pytest.raises(ValueError, match="through rank 512"):
        nominate_part(physical, lanes, (None,), mask, catalogue, None, None, None, 128, 1, training_sample=True)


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


def test_profile_accepts_only_its_signed_subset_of_encoder_parts():
    part = {"number": 2, "folder": "parts/000002", "query_start": 4, "query_stop": 6,
            "lane_start": 9, "lane_stop": 14}
    parts_from_manifest([part], 8, 19, profile=[2], queries_per_part=2)
    with pytest.raises(ValueError, match="split or omit"):
        parts_from_manifest([part | {"lane_stop": 16}], 8, 19, profile=[2], queries_per_part=2)
    with pytest.raises(ValueError, match="split or omit"):
        parts_from_manifest([part], 8, 19)


def test_parts_bind_complete_fifth_formula_lane():
    part = {"number": 0, "folder": "parts/000000", "query_start": 0, "query_stop": 1,
            "lane_start": 0, "lane_stop": 5}
    parts_from_manifest([part], 1, 5, formula_limit=5)
    with pytest.raises(ValueError, match="split or omit"):
        parts_from_manifest([part], 1, 5, formula_limit=3)


def test_grouped_formula_pass_preserves_each_part_and_its_fixed_wrong_view(candidate_views, monkeypatch):
    catalogue, physical, lanes, right, wrong, beta = candidate_views
    earlier = {"query_start": 0, "query_stop": 1, "lane_start": 0, "lane_stop": 2}
    later = {"query_start": 1, "query_stop": 2, "lane_start": 2, "lane_stop": 3}

    def load(encoder, part, queries, paired, inputs, *, formula_limit):
        assert formula_limit == 5
        first, end = part["lane_start"], part["lane_stop"]
        local = lanes.slice(first, end - first).drop("index").with_row_index("index")
        return local, (right[first:end], wrong[first:end])

    monkeypatch.setattr(nominate_union_v7_fold, "load_part", load)
    pieces, combined, views, offsets = _blocks((earlier, later), physical, None, True, None, formula_limit=5)
    plan = _plans(catalogue.store, combined)
    assert [len(lanes) for _, lanes in plan] == [2, 1]
    names = ("qid", "swap_qid")
    assert pl.concat(pieces).select(names).equals(physical)
    merged, count = nominate_part(physical, combined, views, {}, catalogue, _Extra(), _source, beta, 2, 1, plan=plan)
    assert count == 8
    for part, q, (result, pairs) in zip((earlier, later), pieces, _partition_result(merged, pieces, offsets, plan),
                                       strict=True):
        local, arrays = load(None, part, q, True, None, formula_limit=5)
        expected, expected_pairs = nominate_part(q, local, arrays, {}, catalogue, _Extra(), _source, beta, 2, 1)
        assert result.equals(expected)
        assert pairs == expected_pairs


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
