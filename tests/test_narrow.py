import numpy as np
import polars as pl
import pytest

from casmi import narrow


def _ik14(rng, n):
    return ["".join(chr(65 + c) for c in row) for row in rng.integers(0, 26, (n, 14))]


def _pool(rng, queries=7, per=(0, 9)):
    """A small pool in (qid, ik14) order, with every kind of column a pool has."""
    rows = []
    for q in range(queries):
        for ik in sorted(set(_ik14(rng, int(rng.integers(*per))))):
            rows.append((q, ik))
    n = len(rows)
    nulls = rng.random(n) < 0.3
    return pl.DataFrame({
        "qid": pl.Series([q for q, _ in rows], dtype=pl.UInt32),
        "ik14": [ik for _, ik in rows],
        "smiles": [f"C{'C' * int(i)}O" for i in rng.integers(0, 40, n)],
        "formula": rng.choice(["C6H12O6", "C10H16", "C5H5N5"], n).tolist(),
        "edit_kind": pl.Series(np.where(nulls, None, rng.choice(["attach", "move"], n))),
        "mono": rng.uniform(100, 1400, n),
        "query_mass": rng.uniform(100, 1400, n),
        "pc_literature": rng.integers(0, 500_000, n).astype(np.float64),
        "np_likeness": pl.Series(np.round(rng.uniform(-3, 4, n), 2)).set(pl.Series(nulls), None),
        "pc_sids": rng.integers(0, 20_000, n),
        "delta": rng.integers(-5, 5, n),
        "n_routes": pl.Series(rng.integers(0, 70, n), dtype=pl.UInt32),
        "in_pubchem": rng.random(n) < 0.5,
    })


@pytest.fixture
def pool(tmp_path):
    frame = _pool(np.random.default_rng(0))
    src = tmp_path / "pool.parquet"
    frame.write_parquet(src, row_group_size=5)
    return frame, src, narrow.write(src, rows=16)


def test_columns_narrow_to_what_their_values_need_and_keep_their_values(pool):
    frame, src, path = pool
    assert path == src.with_suffix(".arrow")
    back = narrow.read(path)
    assert dict(back.schema) == {
        "qid": pl.UInt32, "ik14": pl.String, "smiles": pl.String, "formula": pl.Categorical,
        "edit_kind": pl.Categorical, "mono": pl.Float64, "query_mass": pl.Float64, "pc_literature": pl.Float32,
        "np_likeness": pl.Float32, "pc_sids": pl.UInt32, "delta": pl.Int32, "n_routes": pl.UInt32,
        "in_pubchem": pl.Boolean}
    # integral float32 values are exact, the rest within float32's rounding; dictionary columns read as their strings
    wide = back.with_columns(pl.col(pl.Categorical).cast(pl.String)).cast(dict(frame.schema))
    assert wide.drop("np_likeness").equals(frame.drop("np_likeness"))
    assert wide["np_likeness"].is_null().equals(frame["np_likeness"].is_null())  # nulls stay nulls, not NaN
    np.testing.assert_allclose(wide["np_likeness"].to_numpy(), frame["np_likeness"].to_numpy(), rtol=6e-8)
    assert narrow.source_types(path)["pc_sids"] == "int64"


def test_rows_by_slice_and_position_and_keys_as_numpy(pool):
    frame, _, path = pool
    want = frame.select("qid", "ik14", "pc_sids").cast({"pc_sids": pl.UInt32})
    at = np.array([frame.height - 1, 0, 17, 3, 25, 3])  # unsorted, repeated, from both record batches
    assert narrow.read(path, ["qid", "ik14", "pc_sids"], at).equals(want[at])
    mask = np.random.default_rng(2).random(frame.height) < 0.4
    assert narrow.read(path, ["qid", "ik14", "pc_sids"], mask).equals(want.filter(pl.Series(mask)))
    assert narrow.read(path, ["qid"], np.array([], np.int64)).height == 0
    with pytest.raises(IndexError):
        narrow.read(path, ["qid"], np.array([frame.height]))
    assert narrow.read(path, ["ik14"], slice(10, 30)).equals(frame.select("ik14").slice(10, 20))
    qid, ik = narrow.keys(path, slice(17, 23))  # across the record batch boundary at row 20
    assert ik.dtype == np.dtype("S14") and qid.tolist() == frame["qid"][17:23].to_list()
    assert ik.astype(str).tolist() == frame["ik14"][17:23].to_list()
    qid, ik = narrow.keys(path)
    assert (np.searchsorted(ik[qid == 3], ik[qid == 3]) == np.arange((qid == 3).sum())).all()  # sorted as strings
    with pytest.raises(ValueError, match="step 1"):
        narrow.read(path, rows=slice(0, 9, 2))


def test_query_starts_of_narrow_and_parquet_tables(pool):
    frame, src, path = pool
    starts = narrow.query_starts(path)
    assert (starts == narrow.query_starts(src)).all() and starts[-1] == frame.height
    sizes = frame.group_by("qid", maintain_order=True).len()["len"].to_numpy()
    assert (np.diff(starts) == sizes).all()
    frame.head(0).write_parquet(tmp_path := src.with_name("empty.parquet"))
    assert narrow.query_starts(tmp_path).tolist() == narrow.query_starts(narrow.write(tmp_path)).tolist() == [0]


def test_blocks_hold_whole_queries_of_aligned_tables_side_by_side(pool, tmp_path):
    frame, src, path = pool
    scores = frame.select("qid", "ik14", s=pl.col("mono") * 2)
    scores.write_parquet(tmp_path / "scores.parquet", row_group_size=4)
    got = list(narrow.blocks({path: ["qid", "ik14", "mono"], tmp_path / "scores.parquet": ["s"]}, size=10))
    assert len(got) > 2
    for b in got:  # no query split between blocks
        assert b.columns == ["qid", "ik14", "mono", "s"]
    qids = [set(b["qid"]) for b in got]
    assert all(not a & b for a in qids for b in qids if a is not b)
    assert pl.concat(got).equals(frame.select("qid", "ik14", "mono").with_columns(s=pl.col("mono") * 2))
    shuffled = scores.with_columns(pl.col("ik14").shuffle(seed=1))
    shuffled.write_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="not row-aligned"):
        list(narrow.blocks({path: ["qid"], tmp_path / "bad.parquet": ["s"]}, size=10))
    with pytest.raises(ValueError, match="holds"):
        scores.head(5).write_parquet(tmp_path / "short.parquet")
        list(narrow.blocks({path: ["qid"], tmp_path / "short.parquet": ["s"]}))
    # a parquet table's keys are checked as ik14s: a whole InChIKey sharing the first block is no match
    scores.with_columns(pl.col("ik14") + "-XXXXXXXXXX-N").write_parquet(tmp_path / "long.parquet")
    with pytest.raises(ValueError, match="14-byte"):
        list(narrow.blocks({path: ["qid"], tmp_path / "long.parquet": ["s"]}))


@pytest.mark.parametrize("at", [1, 2])  # rows at - 1 and at: inside the first record batch of 2 rows, or across
@pytest.mark.parametrize("fault", ["swapped", "repeated", "qid down"])  # the boundary between it and the next
def test_out_of_order_or_repeated_keys_are_refused(tmp_path, at, fault):
    frame = pl.DataFrame({"qid": pl.Series([0, 0, 1, 1, 2, 2], dtype=pl.UInt32), "ik14": [c * 14 for c in "ABCDEF"],
                          "x": np.arange(6.0)})
    frame.write_parquet(tmp_path / "ok.parquet", row_group_size=2)
    narrow.write(tmp_path / "ok.parquet", rows=2)
    if fault == "swapped":
        frame = pl.concat([frame.head(at - 1), frame.slice(at, 1), frame.slice(at - 1, 1), frame.slice(at + 1)])
    elif fault == "repeated":
        frame = pl.concat([frame.head(at), frame.slice(at - 1, 1), frame.slice(at + 1, 6 - at - 2)])
    else:
        frame = frame.with_columns(qid=pl.Series([1, 0, 1, 1, 2, 2] if at == 1 else [1, 1, 0, 2, 2, 2],
                                                 dtype=pl.UInt32))
    frame.write_parquet(tmp_path / "a.parquet", row_group_size=2)
    with pytest.raises(ValueError, match="strictly increase"):
        narrow.write(tmp_path / "a.parquet", rows=2)
    assert not list(tmp_path.glob("a.arrow")) and not list(tmp_path.glob(".*tmp"))


def test_narrow_types_keep_what_float32_or_the_source_cannot_hold(tmp_path):
    frame = pl.DataFrame({"qid": pl.Series([0, 1, 2], dtype=pl.Int32), "ik14": ["A" * 14, "B" * 14, "C" * 14],
                          "p": [1e-40, 0.5, 0.0], "q": [1e-30, 0.5, 0.0], "big": [2**32 - 1, 0, 7],
                          "neg": [-(2**31), 0, 2**31 - 1], "wide": [2**32, 0, 1]})
    frame.write_parquet(tmp_path / "t.parquet")
    back = narrow.read(narrow.write(tmp_path / "t.parquet"))
    assert dict(back.schema) == {"qid": pl.UInt32, "ik14": pl.String, "p": pl.Float64, "q": pl.Float32,
                                 "big": pl.UInt32, "neg": pl.Int32, "wide": pl.Int64}
    assert back.cast(dict(frame.schema)).drop("q").equals(frame.drop("q"))


def test_malformed_keys_are_refused(tmp_path):
    frame = _pool(np.random.default_rng(1))
    frame.with_columns(pl.col("ik14").str.slice(0, 13)).write_parquet(tmp_path / "b.parquet")
    with pytest.raises(ValueError, match="14 bytes"):
        narrow.write(tmp_path / "b.parquet")
