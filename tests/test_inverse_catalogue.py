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


NAMES = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccccc1", "OCC1OC(O)C(O)C(O)C1O"]  # the catalogue's rows, in order


@pytest.mark.parametrize("layout", ["plain", "expanded", "mirrored"])
def test_mount_preserves_writable_append_order_and_bytes(tmp_path, monkeypatch, layout):
    """The mounted catalogue's records fill the writable stores (each one's own `rows`, and fp with molgraph in one
    `featurise.ensure`) as computing them would, and are copied, not computed: only the structures it lacks are
    parsed. A mirror (`mirror`) holds only its spans' records, holes elsewhere: a hit outside them is computed, so
    the bytes are the same."""
    from casmi.graph_records import GraphCache
    from casmi.inverse.fingerprint import FpCache
    from casmi.structure import featurise
    from casmi.structure.graph import DrawnCache

    expanded = layout == "expanded"
    release = tmp_path / "release"
    release.mkdir()
    made = featurise.features(NAMES, ["fp", "molgraph"])
    shards = []
    for i in (0, 2):
        path = release / f"shard-{i}"
        path.mkdir()
        for prefix, store in (("fp", "fp"), ("graph", "molgraph")):
            values, lengths = made[store]
            ends = np.r_[0, np.cumsum(lengths["off"])]
            np.save(path / f"{prefix}_off.npy", ends[i:i + 3] - ends[i])
            for column in values:
                np.save(path / f"{prefix}_{column}.npy", values[column][ends[i]:ends[i + 2]])
        shards.append({"path": path.name, "rows": 2})
    source = tmp_path / "000000000000.parquet"
    write_part(pl.DataFrame({"smiles": NAMES, "row": range(len(NAMES))}), source)
    KeyIndex(release).refresh([source], len(NAMES), "db-fixture", workers=1)
    manifest = {"format": FORMAT, "rdkit": rdkit.__version__, "catalogue_sha256": "db-fixture",
                "rows": len(NAMES), "shards": shards,
                "files": {p.relative_to(release).as_posix(): file_digest(p) for p in release.rglob("*") if p.is_file()}}
    marker = release / MANIFEST
    marker.write_text(json.dumps(manifest))
    pin = hashlib.sha256(marker.read_bytes()).hexdigest()
    held = set(NAMES)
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
    if layout == "mirrored":  # rows 0 and 3, one in each shard
        tally = mirror(release, tmp_path / "local", pin, np.array([[0, 1], [3, 4]]), threads=2, request=3)
        assert tally["rows"] == 2 and tally["spans"] == 2
        release = tmp_path / "local"
        off, idx = np.load(release / "shard-0/fp_off.npy"), np.load(release / "shard-0/fp_idx.npy")
        assert idx[:off[1]].any() and not idx[off[1]:off[2]].any()  # row 0 copied, row 1 a hole
        held = {NAMES[0], NAMES[3]}

    parsed = []
    parse = featurise.Chem.MolFromSmiles
    monkeypatch.setattr(featurise.Chem, "MolFromSmiles", lambda s: parsed.append(s) or parse(s))

    def stores(name):
        drawn = DrawnCache(tmp_path / name / "drawn")
        return {"fp": FpCache(tmp_path / name / FP), "molgraph": GraphCache(tmp_path / name / GRAPH, drawn)}

    normal, mounted, together = stores("normal"), stores("mounted"), stores("together")
    for query in (["CCN", NAMES[1], "CCCC", NAMES[2], NAMES[0], NAMES[1]], ["CCO", NAMES[3], "c1ccncc1", "CCCC"]):
        series = pl.Series("smiles", query)
        old = {n: c.rows(series, workers=1, chunk=2) for n, c in normal.items()}
        with monkeypatch.context() as context:
            context.setenv(ENV, str(release))
            context.setenv(PIN, pin)
            parsed.clear()
            new = {n: c.rows(series, workers=1, chunk=2) for n, c in mounted.items()}
            lacking = {s for s in query if s not in held}
            assert set(parsed) <= lacking and len(parsed) <= 2 * len(lacking)  # each store parses only its misses
            parsed.clear()
            both = featurise.ensure(series, together, workers=1, chunk=2)
            assert set(parsed) <= lacking and len(parsed) <= len(lacking)  # one parse a miss, for both stores
        for n in normal:
            np.testing.assert_array_equal(old[n], new[n])
            np.testing.assert_array_equal(old[n], both[n])
            for other in (mounted, together):
                assert other[n].index().collect().equals(normal[n].index().collect())
                for key, arr in normal[n].columns().items():
                    np.testing.assert_array_equal(arr, other[n].columns()[key])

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
