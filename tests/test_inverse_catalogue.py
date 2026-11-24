import hashlib
import json
import os
import shutil
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest
import rdkit

from casmi.cache import FingerprintCache, KeyIndex, write_part
from casmi.inverse import catalogue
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


@pytest.mark.parametrize("layout", ["plain", "expanded", "mirrored", "mirrored-through", "mirrored-one-shard"])
def test_mount_preserves_writable_append_order_and_bytes(tmp_path, monkeypatch, layout):
    """The mounted catalogue's records fill the writable stores (each one's own `rows`, and fp with molgraph in one
    `featurise.ensure`) as computing them would, and are copied, not computed: only the structures it lacks are
    parsed. A mirror (`mirror`) holds only its spans' records, holes elsewhere: a hit outside them is computed, so
    the bytes are the same. A shard no span reaches is never read when mirrored nor opened when served."""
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
    one_shard = layout == "mirrored-one-shard"  # row 3 only: shard-0 untouched
    if layout.startswith("mirrored"):  # rows 0 and 3, one in each shard
        reads = []
        with monkeypatch.context() as context:
            pread = catalogue._pread
            context.setattr(catalogue, "_pread", lambda fd, buffer, at: (
                reads.append((os.readlink(f"/proc/self/fd/{fd}"), at, len(buffer))), pread(fd, buffer, at)))
            through = layout == "mirrored-through"  # gaps read through: the same answers, fewer requests
            tally = mirror(release, tmp_path / "local", pin, np.array([[3, 4]] if one_shard else [[0, 1], [3, 4]]),
                           request=3, gap=1 << 20 if through else 0)
        assert tally["rows"] == tally["spans"] == (1 if one_shard else 2)
        # one file at a time, each in rising offsets, no request over `request`
        files = [f for f, _, _ in reads]
        assert all(f not in files[:i] or files[i - 1] == f for i, f in enumerate(files)), files  # a file at a time
        for name in set(files):
            mine = [(at, n) for f, at, n in reads if f == name]
            assert all(a + n <= b for (a, n), (b, _) in zip(mine, mine[1:], strict=False)) and all(n <= 3 for _, n in mine)
        if one_shard:
            assert not any("/shard-0/" in f for f in files) and any("/shard-2/" in f for f in files)
            for f in (release / "shard-0").iterdir():  # holes of the shard's sizes: the manifest's receipts still hold
                local = tmp_path / "local/shard-0" / f.name
                assert local.stat().st_size == f.stat().st_size and not local.read_bytes().strip(b"\0")
        release = tmp_path / "local"
        if not through and not one_shard:
            off, idx = np.load(release / "shard-0/fp_off.npy"), np.load(release / "shard-0/fp_idx.npy")
            assert idx[:off[1]].any() and not idx[off[1]:off[2]].any()  # row 0 copied, row 1 a hole
        held = {NAMES[3]} if one_shard else {NAMES[0], NAMES[3]}
    opened = []
    open_columns = catalogue.shard_columns.__wrapped__
    monkeypatch.setattr(catalogue, "shard_columns", lambda path, *a: (opened.append(path.name), open_columns(path, *a))[1])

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
    assert ("shard-0" not in opened) if one_shard else ("shard-0" in opened)

    with pytest.raises(ValueError, match="digest mismatch"):
        open_catalogue(release, "bad-pin")
    open_catalogue.cache_clear()
    shard_columns.cache_clear()
    payload = release / "payload-000" if expanded else release
    (payload / "shard-0/graph_idx.npy").write_bytes(b"")
    with pytest.raises(ValueError, match="payload mismatch"):
        open_catalogue(release, pin)


def test_exporter_copies_cached_records_computes_misses_and_checks_shards_before_sealing(tmp_path, monkeypatch):
    """The steps export what the caches hold, byte for byte, and compute what they lack (only reading the caches);
    the catalogue's key index is the one `KeyIndex.refresh` writes over the database; a changed shard stops the seal."""
    names = ["a", "bb", "ccc", "dddd", "bb", "eeeee"]  # a repeated drawing maps to its first row, as a lookup does
    db = tmp_path / "db.parquet"
    pl.DataFrame({"smiles": names}).write_parquet(db, row_group_size=2)
    shared = tmp_path / "shared"
    fp = FingerprintCache(shared / "rdkit" / FP, fingerprints)
    graph = FingerprintCache(shared / "rdkit" / GRAPH, graphs, idx_dtype=np.uint8, val_dtype=None)
    fp.rows(pl.Series(["zz", "ccc", "a"]), workers=1)  # fp in its key index, graph in a tail part: both paths
    fp.refresh_keys(workers=1, min_tail=0)
    graph.rows(pl.Series(["dddd", "q", "bb"]), workers=1)
    monkeypatch.setattr(exporter, "CACHE", shared / "rdkit")
    monkeypatch.setattr(exporter, "fp_cache", lambda: FingerprintCache(tmp_path / FP, fingerprints))
    monkeypatch.setattr(exporter, "graph_cache",
                        lambda: FingerprintCache(tmp_path / GRAPH, graphs, idx_dtype=np.uint8, val_dtype=None))
    before = {p: p.read_bytes() for p in shared.rglob("*") if p.is_file()}
    out = tmp_path / "capsule"
    mapped = exporter.map_rows(out, db, shared, workers=1)
    assert mapped["rows"] == 6 and mapped["kinds"]["fp"]["misses"] == 4 and mapped["kinds"]["graph"]["misses"] == 3
    assert mapped["misses_per_group"] == {"fp": [1, 1, 2], "graph": [1, 1, 1]}
    for group in (0, 1):
        exporter.export_shard(out, group, workers=1)
    with pytest.raises(ValueError, match="shard-002 is not built"):
        exporter.seal(out)
    exporter.export_shard(out, 2, workers=1)
    assert exporter.export_shard(out, 2, workers=1)["resumed"]

    path = out.with_name(out.name + ".building") / "shard-000/fp_idx.npy"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="resumed catalogue shard changed"):
        exporter.seal(out, verify=True)
    path.write_bytes(original)
    result = exporter.seal(out, verify=True)
    assert result["complete"] and result["rows"] == 6
    assert {p: p.read_bytes() for p in shared.rglob("*") if p.is_file()} == before

    manifest, index, keys, ends = open_catalogue(out, result["manifest"]["sha256"])
    assert manifest["catalogue_sha256"] == file_digest(db)["sha256"]
    np.testing.assert_array_equal(ends, [2, 4, 6])
    source = tmp_path / "000000000000.parquet"
    write_part(pl.DataFrame({"smiles": names, "row": range(len(names))}), source)
    KeyIndex(tmp_path / "reference").refresh([source], len(names), manifest["catalogue_sha256"], workers=1)
    reference = tmp_path / "reference/keys/000000000006"
    for name in ("hash.npy", "check.npy", "row.npy", "keys.json"):
        assert (index.root / "000000000006" / name).read_bytes() == (reference / name).read_bytes()
    for prefix, producer in (("fp", fingerprints), ("graph", graphs)):
        idx, val, lens = producer(names)
        got = {k: np.concatenate([np.load(out / s["path"] / f"{prefix}_{k}.npy") for s in manifest["shards"]])
               for k in ("idx", "val") if prefix == "fp" or k == "idx"}
        np.testing.assert_array_equal(got["idx"], idx)
        if val is not None:
            np.testing.assert_array_equal(got["val"], val)
        np.testing.assert_array_equal(np.concatenate([np.diff(np.load(out / s["path"] / f"{prefix}_off.npy"))
                                                      for s in manifest["shards"]]), lens)
    assert not (out / "work").exists() and not list(out.glob(".shard-*"))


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


@pytest.mark.parametrize("store", ["bound", "other-database", "linked", "linked-map", "on-mount", "short-map",
                                   "map-outside", "bad-meta", "truncated"])
def test_morgan_records_unpack_from_the_isomer_store_by_database_row(tmp_path, monkeypatch, store):
    """Morgan bit records of catalogue drawings come from the packed isomer store, unpacked, equal to computing them;
    drawings off the catalogue, rows the store dropped, and everything when the store belongs to another database, is
    linked or lies on Kaggle's input mount, does not match its meta.json, maps rows outside its fingerprints, or is
    malformed or truncated, are computed."""
    # The module the cache's hook imports, also after test_kaggle_writer purges casmi from sys.modules.
    from casmi.chem import pack_morgan
    from casmi.inverse import catalogue as live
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
    if store == "truncated":
        packed.write_bytes(packed.read_bytes()[:-8])
    row_map = {"short-map": [1, -1, 0], "map-outside": [1, -1, 0, 3]}.get(store, [1, -1, 0, 2])
    mapped = isomers / ("map-source.npy" if store == "linked-map" else "db_to_row.npy")
    np.save(mapped, np.array(row_map, np.int32))
    if store == "linked-map":
        (isomers / "db_to_row.npy").symlink_to(mapped)
    meta = json.dumps({"fingerprint": "morgan2-2048 bits", "rows": len(order),
                       "database": {"sha256": "other" if store == "other-database" else "db-fixture", "rows": len(names)}})
    (isomers / "meta.json").write_text(meta[:-3] if store == "bad-meta" else meta)
    monkeypatch.setattr(live, "ISOMERS", isomers)
    monkeypatch.setattr(live, "INPUT_MOUNT", tmp_path if store == "on-mount" else tmp_path / "mount")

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


def test_unpacked_morgan_records_equal_rdkits(tmp_path):
    """`unpack_morgan` inverts the isomer store's packing of RDKit's own bits (`e2s.isomers` packs with
    `chem.pack_morgan`): the records `chem._morgan_bits_chunk` computes, an unparsable drawing's empty."""
    from casmi.chem import _morgan_bits_chunk, pack_morgan

    smiles = ["CCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "not a molecule", "C[C@H](N)C(=O)O"]
    idx, _, lens = _morgan_bits_chunk(smiles)
    got_idx, got_lens = catalogue.unpack_morgan(pack_morgan(idx, np.r_[0, np.cumsum(lens)], np.arange(len(smiles))))
    assert got_idx.dtype == idx.dtype and got_lens.tolist() == lens.tolist() and lens[3] == 0
    np.testing.assert_array_equal(got_idx, idx)


def test_coalesced_ranges_are_in_offset_order_with_near_ones_read_as_one():
    ranges = [(50, 60), (0, 10), (12, 20), (20, 20), (30, 35), (8, 11)]
    assert catalogue.coalesced(ranges, 0) == [(0, 11), (12, 20), (30, 35), (50, 60)]
    assert catalogue.coalesced(ranges, 2) == [(0, 20), (30, 35), (50, 60)]
    assert catalogue.coalesced(ranges, 14) == [(0, 35), (50, 60)]
    assert catalogue.coalesced(ranges, 15) == [(0, 60)]
    assert catalogue.coalesced([], 8) == []
