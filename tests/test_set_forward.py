import numpy as np
import polars as pl
import pytest

from casmi.studies.set_forward import (
    atomic_json,
    file_hash,
    formula_rr,
    merge_shards,
    prepare,
    shard_candidates,
    validated_parts,
)


def fixture():
    short = pl.DataFrame({"qid": [0, 0, 1, 1], "ik14": ["a", "b", "c", "d"],
                          "fwd_ll": [1., 2., 3., 4.]}, schema_overrides={"qid": pl.UInt32})
    raw = short.with_columns(pl.col("fwd_ll") * 2, pl.lit(.5).alias("fwd_explained"))
    return short, raw


def test_prepare_renames_and_checks_keys():
    short, raw = fixture()
    only, extra, coverage = prepare(short, raw)
    assert only.columns == ["qid", "ik14", "v3_ll", "v3_explained"]
    assert extra["v3_ll_diff"].to_list() == [-.5, .5, -.5, .5]
    assert coverage["extra_null_fraction"] == 0
    with pytest.raises(ValueError, match="omit"):
        prepare(short, raw.head(3))
    with pytest.raises(ValueError, match="outside"):
        prepare(short.head(3), raw)


def test_only_invalid_rows_are_neutralized_after_centering():
    short = pl.DataFrame({"qid": [0, 0, 0, 1, 1], "ik14": ["a", "b", "c", "d", "e"],
                          "fwd_ll": [1., 2., 3., 4., 5.]}, schema_overrides={"qid": pl.UInt32})
    raw = short.with_columns(pl.col("fwd_ll") * 2, pl.lit(.5).alias("fwd_explained"))
    raw = raw.with_columns(pl.when(pl.col("ik14") == "b").then(None).otherwise(pl.col("fwd_ll"))
                          .alias("fwd_ll"))
    _, extra, coverage = prepare(short, raw)
    assert coverage["queries_with_invalid_rows"] == [0]
    assert coverage["invalid_rows_by_feature"]["v3_ll"] == 1
    assert extra.filter(pl.col("qid") == 0)["v3_ll"].to_list() == [-2., 0., 2.]
    assert extra.filter(pl.col("qid") == 0)["v3_ll_diff"].to_list() == [-1., 0., 1.]
    assert extra["v3_ll"].null_count() == 0
    assert extra.filter(pl.col("qid") == 1)["v3_ll"].to_list() == [-1., 1.]


def test_v2_missing_does_not_erase_v3_evidence():
    short, raw = fixture()
    short = short.with_columns(pl.when(pl.col("ik14") == "a").then(None).otherwise(pl.col("fwd_ll"))
                               .alias("fwd_ll"))
    _, extra, coverage = prepare(short, raw)
    assert extra["v3_ll"].to_list() == [-1., 1., -1., 1.]
    assert coverage["invalid_rows_by_feature"]["v3_ll"] == 0
    assert coverage["invalid_rows_by_feature"]["v3_ll_diff"] == 1


def test_duplicate_scores_must_agree():
    short, raw = fixture()
    _, extra, coverage = prepare(short, pl.concat([raw, raw.head(1)]))
    assert extra.height == short.height
    assert coverage["raw_duplicate_rows_removed"] == 1
    with pytest.raises(ValueError, match="different"):
        prepare(short, pl.concat([raw, raw.head(1).with_columns(pl.lit(99.).alias("fwd_ll"))]))


def test_expected_ties_formula_filter_and_absent_truth():
    t = pl.DataFrame({"qid": [0, 0, 0, 1, 1, 2], "formula": ["A", "A", "B", "C", "C", "D"],
                      "is_true": [True, False, False, True, False, False],
                      "s": [1., 1., 10., 1., 2., 1.]})
    rr = formula_rr(t, "s", pl.Series("qid", [0, 1, 2]))
    np.testing.assert_allclose(rr["rr25"], [.75, .5, 0])
    np.testing.assert_allclose(rr["top1"], [.5, 0, 0])


def test_unsupported_query_is_counted_as_zero():
    t = pl.DataFrame({"qid": [0, 0, 1], "formula": ["A", "A", "B"],
                      "is_true": [True, False, True], "s": [None, None, 1.]})
    rr = formula_rr(t, "s", pl.Series("qid", [0, 1]))
    np.testing.assert_allclose(rr["rr25"], [0, 1])
    np.testing.assert_allclose(rr["top1"], [0, 1])


def test_invalid_false_row_is_imputed_without_discarding_truth():
    t = pl.DataFrame({"qid": [0, 0, 0], "formula": ["A", "A", "A"],
                      "is_true": [True, False, False], "s": [3., 1., None]})
    rr = formula_rr(t, "s", pl.Series("qid", [0]))
    np.testing.assert_allclose(rr["rr25"], [1.])
    np.testing.assert_allclose(rr["top1"], [1.])


def test_shards_are_query_disjoint_and_exhaustive():
    short, raw = fixture()
    parts = [shard_candidates(raw, i, 2) for i in range(2)]
    assert set(parts[0]["qid"]) == {0}
    assert set(parts[1]["qid"]) == {1}
    assert merge_shards(short, list(reversed(parts))).equals(raw)
    with pytest.raises(ValueError, match="overlap"):
        merge_shards(short, [parts[0], parts[0]])
    with pytest.raises(ValueError, match="omit"):
        merge_shards(short, [parts[0]])
    with pytest.raises(ValueError, match="n_shards"):
        shard_candidates(raw, 2, 2)


def test_merge_checks_recipe_and_output_bindings(tmp_path):
    _, raw = fixture()
    paths = [tmp_path / f"part_{i}.parquet" for i in range(2)]
    bindings = {"checkpoint": "frozen", "spectrum-store": "frozen"}
    for i, path in enumerate(paths):
        part = shard_candidates(raw, i, 2)
        part.write_parquet(path)
        atomic_json(path.with_suffix(".json"), {
            "state": "completed", "shard": i, "n_shards": 2,
            "rows": part.height, "completed_rows": part.height,
            "queries": part["qid"].n_unique(), "query_ids": part["qid"].unique().sort().to_list(),
            "bindings": bindings | {str(path.resolve()): file_hash(path)},
        })
    assert len(validated_parts(paths, bindings)) == 2
    with pytest.raises(ValueError, match="bindings"):
        validated_parts(paths, bindings | {"checkpoint": "changed"})
    raw.write_parquet(paths[0])
    with pytest.raises(ValueError, match="bindings"):
        validated_parts(paths, bindings)
