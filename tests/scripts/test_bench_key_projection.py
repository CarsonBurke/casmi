import duckdb
import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.bench.key_fill import POOL, QUERIES, cache_root, project


def test_partitioned_projection_preserves_oldest_cache_and_sparse_witness(tmp_path):
    data = tmp_path / "data"
    work = data / "work"
    plan = work / "plan"
    plan.mkdir(parents=True)
    cache = cache_root(data)
    cache.mkdir(parents=True)
    pl.DataFrame({"smiles": ["A", "C", "C"], "key": [None, "C" * 14, "X" * 14]}).write_parquet(cache / "00.parquet")
    pl.DataFrame({"smiles": ["A", "D"], "key": ["A" * 14, "D" * 14]}).write_parquet(cache / "01.parquet")
    wave = cache / "test-wave-00000.parquet"
    pl.DataFrame({"smiles": ["E"], "key": ["E" * 14]}).write_parquet(wave)
    with duckdb.connect(str(plan / "rows.duckdb")) as db:
        db.execute("""CREATE TABLE physical AS SELECT * FROM
                   (VALUES (27::UINTEGER, 'B'), (4, 'A'), (17, 'C'), (26, 'C'), (31, 'D'), (41, 'E')) p(pool_row, smiles)""")
        db.execute("""CREATE TABLE sparse AS SELECT * FROM
                   (VALUES ('B', 'BBBBBBBBBBBBBB'), ('D', 'XXXXXXXXXXXXXX')) s(smiles, key)""")
    pl.DataFrame({"smiles": ["E"]}).write_parquet(plan / "todo.parquet")
    inputs = {}
    for input_path in (POOL, QUERIES):
        (data / input_path).parent.mkdir(parents=True, exist_ok=True)
        (data / input_path).write_text("bound source")
        inputs[str(input_path)] = receipt.file_digest(data / input_path)
    outputs = {name: receipt.file_digest(plan / name) for name in ("rows.duckdb", "todo.parquet")}
    receipt.write(plan / "binding.json", {"source": {"inputs": inputs, "config": {"metric_cache": str(cache)}},
                                         "rows": {"physical": 6, "todo": 1}, "run": "test-wave",
                                         "outputs": outputs, "initial_cache_parts": ["00.parquet"]})
    receipt.write(work / "fill.json", {"worklist": outputs["todo.parquet"], "groups": 1, "todo": 1})
    (work / "done").mkdir()
    receipt.write(work / "done/00000.json", {"plan": outputs["todo.parquet"], "rows": 1,
                                            "part": receipt.file_digest(wave)})
    out = data / "keys"
    result = project(data, work, out)
    assert result["keyless"] == 1
    assert np.load(out / "pool_rows.npy").tolist() == [4, 17, 26, 27, 31, 41]
    assert np.load(out / "metric_keys.npy").tolist() == [b"", b"C" * 14, b"C" * 14, b"B" * 14, b"D" * 14, b"E" * 14]
    assert project(data, work, out) == result

    pl.DataFrame({"smiles": ["E"], "key": ["X" * 14]}).write_parquet(wave)
    with pytest.raises(ValueError, match="committed fill wave"):
        project(data, work, data / "invalid")
    assert not (data / "invalid").exists()
