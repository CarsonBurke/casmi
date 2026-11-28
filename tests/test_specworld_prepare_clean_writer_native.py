import json

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.specworld import prepare_clean_writer_native as native


def test_literal_ordinals_retain_distinct_drawings_on_one_metric_key():
    rows = pl.DataFrame({
        "qid": [3, 2, 1],
        "metric_key": ["A" * 14] * 3,
        "smiles": ["CC(C)=O", "C=C(C)O", "CC(C)=O"],
        "formula": ["C3H6O"] * 3,
    })
    slate, drawings = native.literal_layout(rows)
    assert slate["qid"].to_list() == [1, 2, 3]
    assert slate["isomer_row"].to_list() == [1, 0, 1]
    assert drawings.select("isomer_row", "smiles").rows() == [(0, "C=C(C)O"), (1, "CC(C)=O")]
    with pytest.raises(ValueError, match="conflicting metric keys"):
        native.literal_layout(rows.with_columns(
            pl.when(pl.col("qid") == 1).then(pl.lit("B" * 14)).otherwise("metric_key").alias("metric_key")
        ))


def test_native_plan_keeps_unsupported_rows_and_routes_both_matching_laws(tmp_path, monkeypatch):
    class Cache:
        computed = False
        graphs = None

        @staticmethod
        def generation():
            return "test-generation"

        @staticmethod
        def found(smiles):
            assert smiles.to_list() == ["C", "CC"]
            return pl.DataFrame({"smiles": smiles, "row": [1, 2]})

    def physical(data, panel, store, queries, inputs):
        assert data == tmp_path.resolve() and store == tmp_path.resolve() and panel == "np500-perm"
        assert queries.rows() == [(1, [8]), (4, [7, 6])]
        return {"verified": True}

    def checkpoint(data, producer, proof, inputs):
        return native._ref(proof)

    pool, out = tmp_path / "pool", tmp_path / "native"
    pool.mkdir()
    slate = pl.DataFrame({
        "qid": [4, 1, 4],
        "metric_key": ["A" * 14, "A" * 14, "B" * 14],
        "smiles": ["C", "C", "CC"],
        "formula": ["CH4", "CH4", "C2H6"],
    })
    slate.write_parquet(pool / "slate.parquet")
    pl.DataFrame({"qid": [4, 1], "spectra": [[7, 6], [8]]}).write_parquet(pool / "queries.parquet")
    receipt.write(pool / "manifest.json", {
        "panel": "np500-perm", "store": str(tmp_path),
        "outputs": {path.name: receipt.file_digest(path) for path in pool.iterdir()},
    })
    proof = tmp_path / "tmp/path_ion_full_20261126/audit.json"
    proof.parent.mkdir(parents=True)
    receipt.write(proof, {"v4": True})
    monkeypatch.setitem(native.ARCHIVED_INPUTS, "full_audit", receipt.file_digest(proof)["sha256"])
    monkeypatch.setattr(native, "_physical", physical)
    monkeypatch.setattr(native, "_checkpoint", checkpoint)
    monkeypatch.setattr(native, "mol_cache", lambda: Cache())
    monkeypatch.setattr(native, "MolStore", lambda cache: type("Store", (), {"status": np.array([2, 0, 2])})())

    spec = native.prepare(tmp_path, pool, out)
    assert spec["terms"] == 3 and spec["unsupported"] == 1 and spec["rows"] == 2
    assert pl.read_parquet(out / "unsupported.parquet")["smiles"].to_list() == ["CC"]
    assert np.load(out / "rows.npy").tolist() == [1]
    for producer, session in spec["sessions"].items():
        plan = json.loads((out / session["path"]).read_text())
        assert plan["format"] == native.SESSION
        request = json.loads((out / plan["requests"][0]["path"]).read_text())
        assert request["format"] == native.PAIRED_REQUEST and request["producer"] == producer
        assert request["checkpoint_scope"] == native.NP500_RAW_SCOPE
        assert pl.read_parquet(out / request["query_owners"]["path"])["qid"].to_list() == [1, 4]
        kept = pl.read_parquet(out / request["slate"]["path"])
        assert kept.rows() == [(1, "A" * 14, 0), (4, "A" * 14, 0)]
