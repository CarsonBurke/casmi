"""`casmi.rank.aligned`: the sparse-table path equals the plain left join."""
import numpy as np
import polars as pl

from casmi import rank


def _join(cands, scores):
    return cands.join(scores, on=rank.KEYS, how="left", maintain_order="left")


def test_a_sparse_score_table_aligns_as_the_left_join_does():
    rng = np.random.default_rng(0)
    n = 4000
    cands = pl.DataFrame({"qid": np.repeat(np.arange(40, dtype=np.uint32), n // 40),
                          "ik14": [f"K{i:05d}" for i in range(n)], "x": rng.random(n)})
    pick = np.sort(rng.choice(n, 300, replace=False))
    scores = pl.DataFrame({"qid": cands["qid"].gather(pick), "ik14": cands["ik14"].gather(pick),
                           "lib_sim_max": rng.random(300), "lib_n": rng.integers(0, 9, 300).astype(np.uint32)})
    scores = pl.concat([scores, pl.DataFrame({"qid": pl.Series([999], dtype=pl.UInt32), "ik14": ["ZZ"],
                                              "lib_sim_max": [1.0], "lib_n": pl.Series([1], dtype=pl.UInt32)})])
    got = rank.aligned(cands, scores.sample(fraction=1.0, shuffle=True, seed=1))
    assert got.equals(_join(cands, scores))
    none = scores.filter(pl.col("qid") == 999)
    assert rank.aligned(cands, none).equals(_join(cands, none))  # nothing covered: all missing


def test_dense_or_duplicated_tables_keep_the_join():
    cands = pl.DataFrame({"qid": pl.Series([0, 0, 1], dtype=pl.UInt32), "ik14": ["A", "B", "A"]})
    dup = pl.DataFrame({"qid": pl.Series([0, 0], dtype=pl.UInt32), "ik14": ["A", "A"], "s": [1.0, 2.0]})
    assert rank.aligned(cands, dup).equals(_join(cands, dup))


def test_unsorted_candidates_and_odd_score_keys_align_as_the_join_does():
    rng = np.random.default_rng(2)
    n = 3000
    cands = pl.DataFrame({"qid": rng.integers(0, 30, n).astype(np.int64), "ik14": [f"K{i:05d}" for i in range(n)],
                          "x": rng.random(n)}).sample(fraction=1.0, shuffle=True, seed=3)
    pick = rng.choice(n, 200, replace=False)
    scores = pl.DataFrame({"qid": cands["qid"].gather(pick).cast(pl.Int32), "ik14": cands["ik14"].gather(pick),
                           "s": rng.random(200)})
    odd = pl.DataFrame({"qid": pl.Series([-1, 5, 5, None], dtype=pl.Int32), "ik14": ["K00001", "SHORT", None, "K1"],
                        "s": [1.0, 2.0, 3.0, 4.0]})
    scores = pl.concat([scores, odd])
    assert rank.aligned(cands, scores).equals(_join(cands, scores.cast({"qid": pl.Int64})))


def test_candidates_with_repeated_keys_keep_the_join():
    cands = pl.DataFrame({"qid": pl.Series([0, 0, 1, 0, 2, 3, 4, 5], dtype=pl.UInt32),
                          "ik14": ["A", "B", "A", "A", "A", "A", "A", "A"]})
    scores = pl.DataFrame({"qid": pl.Series([0], dtype=pl.UInt32), "ik14": ["A"], "s": [1.0]})
    assert rank.aligned(cands, scores).equals(_join(cands, scores))


def test_columns_and_keys_the_scatter_cannot_take_keep_the_join():
    cands = pl.DataFrame({"qid": pl.Series(np.repeat(np.arange(4), 3), dtype=pl.UInt32),
                          "ik14": [f"K{i:02d}" for i in range(12)]})
    scores = pl.DataFrame({"qid": pl.Series([1], dtype=pl.UInt32), "ik14": ["K04"], "l": [[1, 2]], "z": [None]})
    assert rank.aligned(cands, scores).equals(_join(cands, scores))
    cat = cands.with_columns(pl.col("ik14").cast(pl.Categorical))
    sc = scores.select("qid", pl.col("ik14").cast(pl.Categorical), s=pl.lit(1.0))
    assert rank.aligned(cat, sc).equals(_join(cat, sc))
    empty = cands.with_columns(ik14=pl.lit(""))
    blank = scores.select("qid", ik14=pl.lit(""), s=pl.lit(1.0))
    assert rank.aligned(empty, blank).equals(_join(empty, blank))


def test_chunked_and_sliced_frames_align_as_the_join_does():
    rng = np.random.default_rng(4)
    part = [pl.DataFrame({"qid": pl.Series(np.full(500, q), dtype=pl.UInt32), "ik14": [f"K{i:04d}" for i in range(500)],
                          "x": rng.random(500)}) for q in range(6)]
    cands = pl.concat(part, rechunk=False)[250:2750]
    scores = pl.concat([cands.select("qid", "ik14", s=pl.lit(1.0))[::40], cands.select("qid", "ik14", s=pl.lit(2.0))[7::40]],
                       rechunk=False)
    assert cands.n_chunks() > 1 and scores.n_chunks() > 1
    assert rank.aligned(cands, scores).equals(_join(cands, scores))


def test_same_keys_is_the_keys_equals_block_by_block():
    a = pl.DataFrame({"qid": pl.Series(np.repeat(np.arange(5), 7), dtype=pl.UInt32), "ik14": [f"K{i}" for i in range(35)],
                      "x": np.arange(35.0)})
    b = a.select("qid", "ik14")
    assert rank.same_keys(a, b, block=4) and rank.same_keys(a, b)
    late = b.with_columns(ik14=pl.when(pl.int_range(35) == 33).then(pl.lit("Z")).otherwise("ik14"))
    assert not rank.same_keys(a, late, block=4)
    assert not rank.same_keys(a, b.head(34))
    assert rank.same_keys(a, b.cast({"qid": pl.Int64}), block=4)  # as DataFrame.equals: values, not dtypes


def test_tables_read_whole_or_in_part_come_back_in_one_chunk(tmp_path):
    frame = pl.DataFrame({"qid": pl.Series(np.repeat(np.arange(6), 50), dtype=pl.UInt32),
                          "ik14": [f"K{i:04d}" for i in range(300)], "x": np.arange(300.0)})
    path = tmp_path / "t.parquet"
    frame.write_parquet(path, row_group_size=64)
    whole, part = rank.read_rows(path), rank.read_rows(path, rows=np.arange(10, 290, 3), span=64)
    assert whole.equals(frame) and part.equals(frame[10:290:3])
    assert all(c.n_chunks() == 1 for f in (whole, part) for c in f.iter_columns())
    sparse = pl.DataFrame({"qid": pl.Series([1, 4], dtype=pl.UInt32), "ik14": ["K0060", "K0201"], "s": [1.0, 2.0]})
    assert all(c.n_chunks() == 1 for c in rank.aligned(whole, sparse).iter_columns())


def test_file_has_keys_streams_the_tables_keys_and_stops_at_a_difference(tmp_path):
    keys = pl.DataFrame({"qid": [0, 0, 1, 2, 2], "ik14": ["A", "B", "A", "C", "D"]})
    path = tmp_path / "scores.parquet"
    keys.with_columns(pl.Series("s", [1.0, 2, 3, 4, 5])).write_parquet(path, row_group_size=2)
    assert rank.file_has_keys(path, keys, block=2)
    assert not rank.file_has_keys(path, keys.head(4), block=2)  # another length
    swapped = keys.with_columns(pl.Series("ik14", ["A", "B", "A", "D", "C"]))
    assert not rank.file_has_keys(path, swapped, block=2)  # a difference in the last batch
