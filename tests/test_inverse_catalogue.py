import hashlib
import json

import numpy as np
import polars as pl
import pytest
import rdkit

from casmi.cache import FingerprintCache, KeyIndex, write_part
from casmi.inverse.catalogue import ENV, FORMAT, FP, GRAPH, MANIFEST, PIN, open_catalogue, shard_columns
from casmi.receipt import file_digest
from scripts.pipefast import build_inverse_catalogue as exporter


def fingerprints(names):
    idx = np.array([ord(x) for name in names for x in name], np.uint16)
    return idx, (idx % 17).astype(np.uint8), np.array([len(name) for name in names], np.int64)


def graphs(names):
    idx, _, length = fingerprints(names)
    return idx.astype(np.uint8), None, length


def test_mount_preserves_writable_append_order_and_bytes(tmp_path, monkeypatch):
    release = tmp_path / "release"
    release.mkdir()
    shards, names = [], ["bbb", "c", "aa", "ddd"]
    for i in (0, 2):
        path = release / f"shard-{i}"
        path.mkdir()
        part = names[i:i + 2]
        for prefix, producer in (("fp", fingerprints), ("graph", graphs)):
            idx, val, lens = producer(part)
            np.save(path / f"{prefix}_off.npy", np.r_[0, np.cumsum(lens)])
            np.save(path / f"{prefix}_idx.npy", idx)
            if val is not None:
                np.save(path / f"{prefix}_val.npy", val)
        shards.append({"path": path.name, "rows": len(part)})
    source = tmp_path / "000000000000.parquet"
    write_part(pl.DataFrame({"smiles": names, "row": range(len(names))}), source)
    KeyIndex(release).refresh([source], len(names), "db-fixture", workers=1)
    manifest = {"format": FORMAT, "rdkit": rdkit.__version__, "catalogue_sha256": "db-fixture",
                "rows": len(names), "shards": shards,
                "files": {p.relative_to(release).as_posix(): file_digest(p) for p in release.rglob("*") if p.is_file()}}
    marker = release / MANIFEST
    marker.write_text(json.dumps(manifest))
    pin = hashlib.sha256(marker.read_bytes()).hexdigest()

    for name, kwargs in ((FP, {"fingerprint_chunk": fingerprints}),
                         (GRAPH, {"fingerprint_chunk": graphs, "idx_dtype": np.uint8, "val_dtype": None})):
        normal = FingerprintCache(tmp_path / "normal" / name, **kwargs)
        mounted = FingerprintCache(tmp_path / "mounted" / name, **kwargs)
        for query in (["c", "bbb", "e", "aa", "c"], ["g", "aa", "ddd", "e"]):
            series = pl.Series("smiles", query)
            old = normal.rows(series, workers=1, chunk=2)
            with monkeypatch.context() as context:
                context.setenv(ENV, str(release))
                context.setenv(PIN, pin)
                new = mounted.rows(series, workers=1, chunk=2)
            np.testing.assert_array_equal(old, new)
            assert mounted.index().collect().equals(normal.index().collect())
            for key, arr in normal.columns().items():
                np.testing.assert_array_equal(arr, mounted.columns()[key])

    with pytest.raises(ValueError, match="digest mismatch"):
        open_catalogue(release, "bad-pin")
    open_catalogue.cache_clear()
    shard_columns.cache_clear()
    (release / "shard-0/graph_idx.npy").write_bytes(b"")
    with pytest.raises(ValueError, match="payload mismatch"):
        open_catalogue(release, pin)


def test_exporter_resumes_shards_and_checks_content_before_sealing(tmp_path, monkeypatch):
    db = tmp_path / "db.parquet"
    pl.DataFrame({"smiles": ["a", "bb", "ccc", "dddd"]}).write_parquet(db, row_group_size=2)
    fp = FingerprintCache(tmp_path / FP, fingerprints)
    graph = FingerprintCache(tmp_path / GRAPH, graphs, idx_dtype=np.uint8, val_dtype=None)
    graph.drawn = FingerprintCache(tmp_path / "drawn", graphs, idx_dtype=np.uint8, val_dtype=None)
    monkeypatch.setattr(exporter, "fp_cache", lambda: fp)
    monkeypatch.setattr(exporter, "graph_cache", lambda: graph)
    out = tmp_path / "capsule"
    params = (db, tmp_path / "shared", out, 0, None, None, 1)
    result = exporter.build(*params, max_new_shards=1)
    assert not result["complete"] and result["rows"] == 2 and not out.exists()

    path = out.with_name(out.name + ".building") / "shard-000/fp_idx.npy"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="resumed catalogue shard changed"):
        exporter.build(*params)
    path.write_bytes(original)
    result = exporter.build(*params)
    assert result["complete"] and result["rows"] == 4
    manifest, _, _, ends = open_catalogue(out, result["manifest"]["sha256"])
    assert manifest["catalogue_sha256"] == file_digest(db)["sha256"]
    np.testing.assert_array_equal(ends, [2, 4])
