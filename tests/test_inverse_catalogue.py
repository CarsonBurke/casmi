import hashlib
import json
import shutil
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest
import rdkit

from casmi.cache import FingerprintCache, KeyIndex, write_part
from casmi.inverse.catalogue import (
    ENV,
    FORMAT,
    FP,
    GRAPH,
    MANIFEST,
    PIN,
    mirror,
    open_catalogue,
    shard_columns,
)
from casmi.receipt import file_digest
from scripts.pipefast import build_inverse_catalogue as exporter
from scripts.pipefast import package_inverse_catalogue as packager


def fingerprints(names):
    idx = np.array([ord(x) for name in names for x in name], np.uint16)
    return idx, (idx % 17).astype(np.uint8), np.array([len(name) for name in names], np.int64)


def graphs(names):
    idx, _, length = fingerprints(names)
    return idx.astype(np.uint8), None, length


@pytest.mark.parametrize("layout", ["plain", "expanded", "mirrored"])
def test_mount_preserves_writable_append_order_and_bytes(tmp_path, monkeypatch, layout):
    """The mounted catalogue's records fill the writable cache as computing them would. A mirror (`mirror`) holds
    only its spans' records, holes elsewhere: a hit outside them is computed, so the bytes are the same."""
    expanded = layout == "expanded"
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
    if expanded:
        (release / packager.METADATA).write_text("{}")
        packed = tmp_path / "upload"
        packager.package(release, packed)
        release = tmp_path / "kaggle"
        release.mkdir()
        shutil.copyfile(packed / MANIFEST, release / MANIFEST)
        for path in packed.glob("*.zip"):
            with ZipFile(path) as archive:
                archive.extractall(release / path.stem)
    if layout == "mirrored":  # rows 0 ("bbb") and 3 ("ddd"), one in each shard
        tally = mirror(release, tmp_path / "local", pin, np.array([[0, 1], [3, 4]]), threads=2, request=3)
        assert tally["rows"] == 2 and tally["spans"] == 2
        release = tmp_path / "local"
        assert not np.load(release / "shard-0/fp_idx.npy")[3:].any()  # "c" left a hole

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
    payload = release / "payload-000" if expanded else release
    (payload / "shard-0/graph_idx.npy").write_bytes(b"")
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


def test_upload_archives_keep_catalogue_paths_under_file_limit(tmp_path):
    source, dest = tmp_path / "sealed", tmp_path / "upload"
    shards = [{"path": f"shard-{i:03d}", "rows": 1} for i in range(92)]
    contents = {f"{s['path']}/fp_off.npy": s["path"].encode() for s in shards}
    contents["keys/000000000092/keys.json"] = b"fixture key index"
    for name, raw in contents.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = {"format": FORMAT, "shards": shards, "files": {name: file_digest(source / name) for name in contents}}
    (source / MANIFEST).write_text(json.dumps(manifest))
    (source / packager.METADATA).write_text("{}")

    report = packager.package(source, dest)

    assert report["archives"] == 47
    assert len(list(dest.iterdir())) == 49  # 48 data files plus CLI metadata
    assert (dest / MANIFEST).read_bytes() == (source / MANIFEST).read_bytes()
    paths = []
    for path in dest.glob("*.zip"):
        with ZipFile(path) as archive:
            for name in archive.namelist():
                paths.append(name)
                assert archive.read(name) == contents[name]
    assert sorted(paths) == sorted(contents)
    altered = source / "shard-000/fp_off.npy"
    altered.write_bytes(b"x" * altered.stat().st_size)
    with pytest.raises(ValueError, match="sealed catalogue payload changed"):
        packager.package(source, tmp_path / "bad-upload")


computed_morgan: list[str] = []


def morgan_bits(names):
    computed_morgan.extend(names)
    parts = [np.unique([(ord(x) * 37 + i) % 2048 for i, x in enumerate(name)]).astype(np.uint16) for name in names]
    return (np.concatenate(parts) if parts else np.zeros(0, np.uint16)), None, np.array([len(p) for p in parts], np.int64)


@pytest.mark.parametrize("store", ["bound", "other-database", "linked", "short-map"])
def test_morgan_records_unpack_from_the_isomer_store_by_database_row(tmp_path, monkeypatch, store):
    """Morgan bit records of catalogue drawings come from the packed isomer store, unpacked, equal to computing them;
    drawings off the catalogue, rows the store dropped, and everything when the store belongs to another database, is
    linked (Kaggle's input mount) or does not match its meta.json, are computed."""
    from casmi.chem import pack_morgan
    from casmi.generate import guided
    from casmi.inverse.catalogue import MORGAN

    release = tmp_path / "release"
    shard = release / "shard-0"
    shard.mkdir(parents=True)
    names = ["bbb", "c", "aa", "ddd"]
    for prefix, producer in (("fp", fingerprints), ("graph", graphs)):
        idx, val, lens = producer(names)
        np.save(shard / f"{prefix}_off.npy", np.r_[0, np.cumsum(lens)])
        np.save(shard / f"{prefix}_idx.npy", idx)
        if val is not None:
            np.save(shard / f"{prefix}_val.npy", val)
    source = tmp_path / "000000000000.parquet"
    write_part(pl.DataFrame({"smiles": names, "row": range(len(names))}), source)
    KeyIndex(release).refresh([source], len(names), "db-fixture", workers=1)
    manifest = {"format": FORMAT, "rdkit": rdkit.__version__, "catalogue_sha256": "db-fixture",
                "catalogue_rows": len(names), "first_group": 0, "rows": len(names),
                "shards": [{"path": "shard-0", "rows": len(names)}],
                "files": {p.relative_to(release).as_posix(): file_digest(p) for p in release.rglob("*") if p.is_file()}}
    (release / MANIFEST).write_text(json.dumps(manifest))
    pin = hashlib.sha256((release / MANIFEST).read_bytes()).hexdigest()

    isomers = tmp_path / "isomers"  # isomer order differs from database order; database row 1 ("c") dropped
    isomers.mkdir()
    order = [2, 0, 3]
    idx, _, lens = morgan_bits([names[i] for i in order])
    packed = isomers / ("fp-source.npy" if store == "linked" else "fp.npy")
    np.save(packed, pack_morgan(idx, np.r_[0, np.cumsum(lens)], np.arange(len(order))))
    if store == "linked":
        (isomers / "fp.npy").symlink_to(packed)
    np.save(isomers / "db_to_row.npy", np.array([1, -1, 0] if store == "short-map" else [1, -1, 0, 2], np.int32))
    (isomers / "meta.json").write_text(json.dumps({"fingerprint": "morgan2-2048 bits", "rows": len(order),
                                                   "database": {"sha256": "other" if store == "other-database" else "db-fixture",
                                                                "rows": len(names)}}))
    monkeypatch.setattr(guided, "ISOMERS", isomers)

    normal = FingerprintCache(tmp_path / "normal" / MORGAN, morgan_bits, val_dtype=None)
    mounted = FingerprintCache(tmp_path / "mounted" / MORGAN, morgan_bits, val_dtype=None)
    # computed: the new drawings the store does not serve ("c" dropped, "e" and "g" off the catalogue)
    served = [["c", "e"], ["g"]] if store == "bound" else [["aa", "bbb", "c", "e"], ["ddd", "g"]]
    for query, want in zip((["c", "bbb", "e", "aa", "c"], ["g", "aa", "ddd", "e"]), served, strict=True):
        series = pl.Series("smiles", query)
        old = normal.rows(series, workers=1, chunk=2)
        computed_morgan.clear()
        with monkeypatch.context() as context:
            context.setenv(ENV, str(release))
            context.setenv(PIN, pin)
            new = mounted.rows(series, workers=1, chunk=2)
        assert sorted(computed_morgan) == want
        np.testing.assert_array_equal(old, new)
        assert mounted.index().collect().equals(normal.index().collect())
        for key, arr in normal.columns().items():
            np.testing.assert_array_equal(arr, mounted.columns()[key])
