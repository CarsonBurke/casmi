from pathlib import Path

import numpy as np
import polars as pl
import pytest

import casmi.bench as bench_module
import casmi.molgraph
from casmi import receipt
from casmi.bench import READ_CACHE, Bench, build, full_pool, read_cache
from casmi.bench.__main__ import evaluate


def archive(data: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    queries = pl.DataFrame({
        "qid": [0, 1, 2, 3], "mol_id": [0, 1, 2, 3], "key": ["A" * 14, "B" * 14, "C" * 14, "D" * 14],
        "pool": ["pub"] * 4, "cls": ["C2", "C2", "C1", "C2"], "spectra": [[0], [1], [2], [3]],
        "formula": ["C2"] * 4, "w1_formula": ["C2", None, "C2", "C3"],
    }).cast({"qid": pl.UInt32})
    (data / build.LISTS).mkdir(parents=True)
    queries.write_parquet(data / full_pool.QUERIES)
    (data / full_pool.POOL).parent.mkdir()
    pool = pl.DataFrame({
        "qid": [0, 0, 0, 0, 1, 2, 3], "ik14": [chr(ord("J") + i) * 14 for i in range(7)],
        "formula": ["C3", "C2", "C2", "C2", "C2", "C2", "C3"],
        "smiles": ["other", "canon", "legacy", "unusable", "no formula", "C1", "miss"],
    }).cast({"qid": pl.UInt32})
    pool.write_parquet(data / full_pool.POOL, row_group_size=3)
    stage = pool.select("qid", "ik14").with_columns(rank_score=pl.Series([0., 2., 3., 4., 5., 6., 7.]))
    stage.write_parquet(data / build.STAGE_ONE, row_group_size=2)
    return queries, stage


class GraphIndex:
    def __init__(self, spelling: str, generation: str):
        self.spelling = spelling
        self._generation = generation

    def found(self, names: pl.Series) -> pl.DataFrame:
        return pl.DataFrame({"smiles": [self.spelling], "row": [0]}).filter(pl.col("smiles").is_in(names.implode()))

    def generation(self) -> str:
        return self._generation

    def columns(self) -> dict[str, np.ndarray]:
        return {"status": np.array([0], dtype=np.uint8), "atom_off": np.array([0, 1]),
                "bond_off": np.array([0, 0])}

    def arrays(self) -> tuple[np.ndarray, None, np.ndarray]:
        return np.array([1, 0, 0], dtype=np.uint8), None, np.array([0, 3])


def test_full_pool_keeps_empty_queries_and_uses_only_real_stage_one(tmp_path, monkeypatch):
    data = tmp_path / "data"
    archive(data)
    base, out = tmp_path / "base", tmp_path / "full"
    base.mkdir()
    (base / "peaks").mkdir()
    for name in ("mz", "intensity"):
        np.save(base / "peaks" / f"{name}.npy", np.arange(4))
    np.save(base / "peaks" / "peak_off.npy", np.arange(5))
    queries = build.dev_queries(data, None)
    scans = pl.DataFrame({"spectrum_row": range(4), "peak_row": range(4), "precursor_mz": [200.0] * 4}).cast(
        {"spectrum_row": pl.UInt32})
    rows = pl.DataFrame({"query_id": pl.Series([], dtype=pl.String), "candidate_formula": pl.Series([], dtype=pl.String),
                         **{name: pl.Series([], dtype=pl.String) if dtype == "S14" else np.empty(0, dtype=dtype)
                            for name, dtype in build.CANDIDATE_COLS.items()}})
    dev = build.pack_split(base / "dev", queries, rows, scans, "canonical-test")
    release = {"sha256": bench_module.RELEASE_SHA256}
    inputs = {str(build.RELEASE): release, str(build.STAGE_ONE): receipt.file_digest(data / build.STAGE_ONE)}
    receipt.write(base / "binding.json", {
        "request": {"data": str(data)}, "inputs": inputs, "dev": dev,
        "peaks": {p.name: receipt.file_digest(p) for p in (base / "peaks").iterdir()},
    })

    keys = tmp_path / "keys"
    keys.mkdir()
    np.save(keys / "pool_rows.npy", np.array([1, 2, 3, 6], dtype=np.uint32))
    np.save(keys / "metric_keys.npy", np.array(["A" * 14, "Z" * 14, "", "Y" * 14], dtype="S14"))
    receipt.write(keys / "binding.json", {
        "inputs": {str(p): receipt.file_digest(data / p) for p in (full_pool.POOL, full_pool.QUERIES)},
        "outputs": {p.name: receipt.file_digest(p) for p in keys.iterdir()},
    })
    monkeypatch.setattr(full_pool, "graph_cache", lambda _: GraphIndex("canon", "canonical-test"))
    monkeypatch.setattr(full_pool, "inverse_graph_cache", lambda _: GraphIndex("legacy", "legacy-test"))
    full_pool.build(base, keys, out)
    dev = Bench(out / "dev", data)
    assert dev.incumbents == ("stage1",)
    assert dev.queries["query_id"].to_list() == ["0", "1", "3"]
    np.testing.assert_array_equal(dev.query_off, [0, 3, 3, 4])
    np.testing.assert_array_equal(dev.rows["pool_row"], [1, 2, 3, 6])
    np.testing.assert_array_equal(dev.rows["sid"], [0, -1, -1, -1])
    np.testing.assert_array_equal(dev.rows["molgraph_row"], [-1, 0, -1, -1])
    first, *_ = dev.items()
    assert first[1].candidates["formula"].tolist() == ["C2", "C2"]
    np.testing.assert_array_equal(first[1].peaks[0][0], [0])
    assert dev.manifest["graph_unusable_in_both"] == 2
    assert (out / "dev" / "key.npy").samefile(keys / "metric_keys.npy")
    assert (out / "peaks" / "mz.npy").samefile(base / "peaks" / "mz.npy")
    ranked, report = evaluate(dev, dev.rows["stage1"], "predicted", 17)
    np.testing.assert_allclose(ranked["stage1"], [.5, 0, 0])
    assert [x["incumbent"] for x in report[0]["comparisons"]] == ["stage1"]
    with pytest.raises(ValueError, match="not available"):
        dev.row_mask("truth")

    monkeypatch.setattr(bench_module, "graph_cache", full_pool.graph_cache)
    monkeypatch.setattr(casmi.molgraph, "graph_cache", full_pool.inverse_graph_cache)
    read_cache.build(out)
    dev = Bench(out / "dev", data)
    dims = np.load(out / READ_CACHE / "dev_dimensions.npy")
    np.testing.assert_array_equal(dims, [[1, 0], [1, 0], [0, 0], [0, 0]])
    cached, cached_report = evaluate(dev, dev.rows["stage1"], "predicted", 17)
    assert cached.select(ranked.columns).equals(ranked)
    assert cached_report == report


def test_full_pool_rejects_omitted_roster_rows_and_misaligned_scores(tmp_path):
    data = tmp_path / "data"
    _, stage = archive(data)
    queries = (build.dev_queries(data, None).filter(pl.col("cls") == "C2").with_row_index("query_index")
               .with_columns(formula_code=pl.lit(1)))
    with pytest.raises(ValueError, match="physical W1-formula roster"):
        list(full_pool.ranked_blocks(data / full_pool.POOL, data / build.STAGE_ONE, queries, np.array([1, 3, 6])))

    stage.with_columns(pl.col("ik14").reverse()).write_parquet(data / build.STAGE_ONE)
    with pytest.raises(ValueError, match="native identity"):
        list(full_pool.ranked_blocks(data / full_pool.POOL, data / build.STAGE_ONE, queries, np.array([1, 2, 3, 6])))
