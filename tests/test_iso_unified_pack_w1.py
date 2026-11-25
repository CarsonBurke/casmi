import json

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.e2s.ktrain import keys_of
from casmi.omni.evaluate import count_basis
from scripts.iso_unified.pack_w1 import NOMINATION, PAYLOAD, SOURCES, build


def fixture(root):
    sdir = root / NOMINATION
    sdir.mkdir(parents=True)
    roster = pl.DataFrame({
        "qid": [0, 0, 1], "ik14": ["A", "B", "A"], "mkey": ["A", "B", "A"], "formula": ["F", "G", "F"],
        "source": [SOURCES[0], SOURCES[2], SOURCES[1]], "row": [0, 0, 0],
    }, schema_overrides={"qid": pl.UInt32})
    queries = pl.DataFrame({"qid": [0, 1], "scans": [[0, 1], [1]], "metric_key": ["B", "A"]},
                           schema_overrides={"qid": pl.UInt32})
    slate = sdir / "w1-union-top128-diagnostic.parquet"
    query_path = sdir / "w1-current-queries.parquet"
    roster.write_parquet(slate)
    queries.write_parquet(query_path)
    corpus = root / "corpus/spectra_store"
    corpus.mkdir(parents=True)
    queries.select("qid").write_parquet(corpus / "meta.parquet")
    np.save(corpus / "peak_off.npy", [0, 1, 3])
    binding = {"scan_meta": receipt.file_digest(corpus / "meta.parquet"), "queries": receipt.file_digest(query_path)}
    for j, name in enumerate(SOURCES):
        path = root / "e2s/omni" / name
        graph = path / "packed"
        graph.mkdir(parents=True)
        for group, cols in PAYLOAD.items():
            np.save(graph / f"{group}.npy", [0, 1])
            for col, (dtype, shape) in cols.items():
                np.save(graph / f"{col}.npy", np.full((1, *shape), 1 + (j == 2), dtype=dtype))
        np.save(graph / "status.npy", np.ones(1, np.int8))
        receipt.write(graph / "packed.json", {"molecules": 1, "formulas_sorted_by_mass": True})
        roster.filter(pl.col("source") == name).select("qid", "ik14", "formula", "row").with_columns(
            ok=pl.lit(True),
        ).write_parquet(path / "table.parquet")
        ids = [1] if j == 1 else [0, 1]
        scans = queries.filter(pl.col("qid") == (1 if j == 1 else 0))
        scans.select("qid", spectra="scans").write_parquet(path / "queries.parquet")
        spectra = PackedSpectra(
            mz=np.array([12., 15., 21.]) if j != 1 else np.array([15., 21.]),
            w=np.array([1., .5, .5], np.float32) if j != 1 else np.array([.5, .5], np.float32),
            off=np.array([0, 1, 3]) if j != 1 else np.array([0, 0, 2]), feat=None,
            adduct_id=np.zeros(2, np.int64), lib_id=np.zeros(2, np.int64), domain_id=np.zeros(2, np.int64),
            ce=np.ones((2, 6), np.float32), precursor_mz=np.ones(2), charge=np.ones(2, np.int64),
            carrier_mass=np.ones(2), carrier_h=np.ones(2, np.int64), kept=np.isin(np.arange(2), ids),
        )
        spectra.save(path / "spectra")
        np.savez(path / "edges.npz", keys=keys_of(np.zeros(len(ids)), ids), edges=np.array(ids) + 2 + (j == 2),
                 widest=np.int64(2), hits=np.int64(32))
        receipt.write(path / "build.json", {"inputs": {"queries": binding["queries"]}})
        receipt.write(path / "count.json", {"basis": count_basis(path, ("[M+H]+",)), "instances": len(ids), "widest": 2})
        for kind in ("queries", "table"):
            binding[f"{name}_{kind}"] = receipt.file_digest(path / f"{kind}.parquet")
    ready = {"binding": {"inputs": binding}, "outputs": {"w1-current-queries": receipt.file_digest(query_path)}}
    receipt.write(sdir / "w1-current.json", ready)
    receipt.write(sdir / "w1-union.json", ready | {"slate": receipt.file_digest(slate), "rows": 3, "all": {"queries": 2}})


def test_pack_reuses_exact_graphs_peaks_and_edges(tmp_path):
    fixture(tmp_path)
    out = tmp_path / "pack"
    out.mkdir()
    report = build(tmp_path, out)
    assert report["records"] == 2
    assert report["records_reused"] == 1
    assert report["duplicate_instances_verified"] == 1
    assert report["spectra_verified_in_multiple_sources"] == 2
    assert pl.read_parquet(out / "table.parquet").select("row", "is_true").rows() == [(0, False), (1, True), (0, True)]
    np.testing.assert_array_equal(PackedStore(out / "packed").code, [1, 2])
    np.testing.assert_array_equal(PackedSpectra.load(out / "spectra").mz, [12., 15., 21.])
    with np.load(out / "edges.npz") as z:
        np.testing.assert_array_equal(z["keys"], keys_of([0, 0, 1, 1], [0, 1, 0, 1]))
        np.testing.assert_array_equal(z["edges"], [2, 3, 3, 4])
    assert json.loads((out / "count.json").read_text())["basis"] == count_basis(out, ("[M+H]+",))


@pytest.mark.parametrize("conflict,match", [
    ("spectrum", "conflicting mz"), ("count", "different counted edges"), ("missing", "has no edge count"),
])
def test_pack_rejects_missing_or_conflicting_read_authority(tmp_path, conflict, match):
    fixture(tmp_path)
    out = tmp_path / "pack"
    out.mkdir()
    path = tmp_path / "e2s/omni" / SOURCES[1]
    if conflict == "spectrum":
        np.save(path / "spectra/mz.npy", [16., 21.])
    else:
        np.savez(path / "edges.npz", keys=keys_of([0], [0 if conflict == "missing" else 1]),
                 edges=np.array([9]), widest=np.int64(2), hits=np.int64(32))
    with pytest.raises(ValueError, match=match):
        build(tmp_path, out)


def test_signed_alternate_append_preserves_physical_prefix(tmp_path, monkeypatch):
    import shutil

    from scripts.iso_unified import pack_w1

    # Pytest's tmpfs has no reflinks. Only this small fixture uses a regular clone.
    def copy_fixture(src, dst, **_):
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, dst)

    monkeypatch.setattr(pack_w1.disk, "clone", copy_fixture)
    fixture(tmp_path)
    name = SOURCES[2]
    source = tmp_path / "e2s/omni" / name
    original = source / "table.parquet"
    previous = pl.read_parquet(original)
    new = previous.with_columns(ik14=pl.lit("C"), row=pl.lit(1, previous.schema["row"]))
    pl.concat([previous, new]).write_parquet(original)
    for group, cols in PAYLOAD.items():
        np.save(source / "packed" / f"{group}.npy", [0, 1, 2])
        for col, (dtype, shape) in cols.items():
            values = np.stack([np.full(shape, v, dtype=dtype) for v in (2, 3)])
            np.save(source / "packed" / f"{col}.npy", values)
    np.save(source / "packed/status.npy", np.ones(2, np.int8))
    receipt.write(source / "packed/packed.json", {"molecules": 2, "formulas_sorted_by_mass": True})
    np.savez(source / "edges.npz", keys=keys_of([0, 0, 1, 1], [0, 1, 0, 1]), edges=[3, 4, 7, 9],
             widest=np.int64(2), hits=np.int64(32))
    updated_count = json.loads((source / "count.json").read_text()) | {"instances": 4}
    receipt.write(source / "count.json", updated_count)
    authority = tmp_path / NOMINATION
    for name in ("w1-current.json", "w1-union.json"):
        path = authority / name
        body = json.loads(path.read_text())
        body["binding"]["inputs"][f"{SOURCES[2]}_table"] = receipt.file_digest(original)
        receipt.write(path, body)
    four = authority / "w1-union-top128-diagnostic.parquet"
    five, seal = tmp_path / "five.parquet", tmp_path / "five.json"
    slate = pl.read_parquet(four).with_columns(
        ik14=pl.when(pl.col("ik14") == "B").then(pl.lit("C")).otherwise(pl.col("ik14")),
        mkey=pl.when(pl.col("mkey") == "B").then(pl.lit("C")).otherwise(pl.col("mkey")),
        row=pl.when(pl.col("ik14") == "B").then(pl.lit(1)).otherwise(pl.col("row")))
    slate.write_parquet(five)
    receipt.write(seal, {"slate": receipt.file_digest(five), "four": receipt.file_digest(four),
                         "queries": receipt.file_digest(authority / "w1-current-queries.parquet")})
    prefix, joined = (tmp_path / n for n in ("prefix", "joined"))
    for p in (prefix, joined):
        p.mkdir()
    before = build(tmp_path, prefix)
    result = build(tmp_path, joined, extra=(five, seal), prefix=prefix)
    assert result["rows"] == 4 and result["records"] == before["records"] + 1
    assert result["extension"]["candidate_draws"] == 1 and result["extension"]["count_instances"] == 2
    assert pl.read_parquet(joined / "table.parquet").head(3).equals(pl.read_parquet(prefix / "table.parquet"))
    np.testing.assert_array_equal(PackedStore(joined / "packed").code, [1, 2, 3])
    np.testing.assert_array_equal(PackedStore(prefix / "packed").code, [1, 2])
    with np.load(joined / "edges.npz") as z:
        np.testing.assert_array_equal(z["edges"], [2, 3, 3, 4, 7, 9])
    np.save(source / "packed/status.npy", np.array([0, 1], np.int8))
    stale = tmp_path / "stale"
    stale.mkdir()
    with pytest.raises(ValueError, match="authority changed"):
        build(tmp_path, stale, extra=(five, seal), prefix=prefix)


def test_physical_union_rejects_changed_lineage_for_same_drawing():
    from scripts.iso_unified.pack_w1 import physical_union

    frame = pl.DataFrame({"qid": [0], "ik14": ["A"], "mkey": ["A"], "formula": ["F"],
                          "source": [SOURCES[0]], "source_row": [0]})
    with pytest.raises(ValueError, match="physical lineage"):
        physical_union(frame, frame.with_columns(source_row=pl.lit(1, pl.Int64)))
    with pytest.raises(ValueError, match="physical lineage"):
        physical_union(frame, frame.with_columns(qid=pl.lit(1, pl.Int64), mkey=pl.lit("B")))
    assert physical_union(frame, frame.head(0)).equals(frame)
