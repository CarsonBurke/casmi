"""`casmi.omni.serve`: fwd-v2's spectrum handling as the evaluation's, the queries' readable spectra, and a store
whose adduct ids would index other adducts refused before anything is packed."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.omni import serve


def test_the_fixed_packing_is_fwd_v2s():
    from casmi.e2s.kgroups import FWD_V2
    from casmi.forward.score import load_model

    if not FWD_V2.exists():
        pytest.skip("fwd-v2's checkpoint is not in this tree")
    _, cfg = load_model(FWD_V2, torch.device("cpu"))
    assert {k: getattr(cfg, k) for k in serve.FWD_V2_PACKING} == serve.FWD_V2_PACKING


def test_queries_keep_their_readable_spectra_sorted_and_take_the_tables_qid_type():
    adducts = SimpleNamespace(charge=np.array([1, 2, -1]))
    spectra = SimpleNamespace(adduct_id=np.array([0, 1, 2, -1, 0, 0]), adducts=adducts,
                              high_res=np.array([True, True, True, True, False, True]))
    q = pl.DataFrame({"qid": [3, 9], "spectra": [[5, 0, 1, 4], [2, 3]]})
    got = serve.readable_queries(q, spectra, pl.UInt32)
    assert got.schema["qid"] == pl.UInt32
    assert got["spectra"].to_list() == [[0, 5], [2]]  # 1 doubly charged, 4 low resolution, 3 no adduct


def test_a_store_with_another_adduct_vocabulary_is_refused(tmp_path, monkeypatch):
    import casmi.spectra

    torch.save({"omni": {"adducts": ["[M+H]+", "[M+Na]+"]}}, tmp_path / "ema.pt")
    store = SimpleNamespace(adducts=SimpleNamespace(names=("[M+Na]+", "[M+H]+")))
    monkeypatch.setattr(casmi.spectra, "SpectrumStore", lambda path: store)
    with pytest.raises(ValueError, match="adduct vocabulary is not the network's"):
        serve.serve(tmp_path / "t.parquet", tmp_path / "q.parquet", tmp_path / "store", tmp_path / "ema.pt",
                    tmp_path / "work", tmp_path / "c.parquet", None, 1)
    assert not (tmp_path / "work").exists()


def test_the_cli_hands_every_path_to_serve_resolved(tmp_path, monkeypatch):
    got = {}
    monkeypatch.setattr(serve, "serve", lambda **kw: got.update(kw) or {})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["serve", "--table", "t.parquet", "--queries", "q.parquet", "--spectra", "store",
                                     "--ckpt", "ema.pt", "--work", "w", "--out", "c.parquet", "--precision", "fp16"])
    serve.main()
    assert got["store"] == tmp_path / "store" and got["work"] == tmp_path / "w" and got["amp"] == torch.float16
    assert all(got[k].is_absolute() for k in ("table", "queries", "store", "ckpt", "work", "out"))


def test_retained_pack_keeps_the_incumbent_geometry_and_count(tmp_path, cache):
    from casmi.cache import generation_of
    table = pl.DataFrame({"qid": [3], "ik14": ["A"], "row": [0], "formula": ["CH4"], "ok": [True]})
    queries = pl.DataFrame({"qid": [3], "spectra": [[2]]})
    spectra = SimpleNamespace(save=lambda path: path.mkdir())
    prepared = serve.ev.Prepared(table, queries, cache, np.array([2]), spectra, {"store": "temporary"})
    count = {"widest": 5}
    edges = tmp_path / "edges.npz"
    np.savez(edges, keys=np.array([2]), edges=np.array([10]), widest=5, hits=32)
    original = edges.read_bytes()
    out = tmp_path / "retained"
    serve.retain_counted_pack(out, prepared, edges, np.array([11, 23, 513]), count, ("[M+H]+",),
                              generation_of(cache.root))
    assert np.load(out / "row_refs.npy").tolist() == [2]
    assert not (out / "packed").exists()
    assert pl.read_parquet(out / "table.parquet").equals(table)
    assert pl.read_parquet(out / "queries.parquet").equals(queries)
    assert np.load(out / "raw_peaks.npy").tolist() == [11, 23, 513]
    assert (out / "edges.npz").read_bytes() == original and not edges.exists()
    assert json.loads((out / "count.json").read_text()) == {**count, "basis": serve.ev.count_basis(out, ("[M+H]+",))}


def test_projected_union_has_the_same_graph_and_count_arrays_as_the_full_pack(tmp_path, cache, monkeypatch):
    from casmi import molstore
    from casmi.cache import CSRCache, generation_of
    from casmi.e2s.kpack import PackedStore, pack_store, rows_id
    from casmi.e2s.ktrain import keys_of
    from casmi.isoformer.kaggle_serve import materialize_nominees

    # Source rows and served rows differ. The selected rows share a molecule across queries.
    source_rows = np.array([4, 1, 5, 0], np.int64)
    table = pl.DataFrame({"qid": [1, 1, 1, 2, 2], "ik14": list("abcde"), "row": [0, 1, 2, 2, 3],
                          "formula": ["C"] * 5, "ok": [True] * 5})
    queries = pl.DataFrame({"qid": [1, 2], "spectra": [[0, 2], [3]]})
    prepared = serve.ev.Prepared(table, queries, cache, source_rows, SimpleNamespace(save=lambda p: p.mkdir()), {})
    keys = keys_of([0, 0, 1, 1, 2, 2, 2, 3], [0, 2, 0, 2, 0, 2, 3, 3])
    original = tmp_path / "source_edges.npz"
    np.savez(original, keys=keys, edges=np.arange(1, 9), widest=5, hits=32)
    retained = tmp_path / "retained"
    serve.retain_counted_pack(retained, prepared, original, np.array([9, 0, 23, 513]), {"widest": 5}, ("[M+H]+",),
                              generation_of(cache.root))
    monkeypatch.setattr(molstore, "mol_cache", lambda: CSRCache(cache.root, None, molstore.GROUPS))
    union = tmp_path / "union"
    union.mkdir()
    slate = table[[3, 1, 2, 4]].select("qid", "ik14")
    materialize_nominees(retained, union, slate, workers=1)

    full = tmp_path / "full"
    pack_store([(cache, row) for row in source_rows], full, threads=1)
    expected, actual = PackedStore(full), PackedStore(union / "packed")
    assert actual.status.tobytes() == expected.status[1:].tobytes()
    for (original, offsets), (picked, picked_offsets) in zip(expected._record_columns(), actual._record_columns(), strict=True):
        assert picked_offsets.tolist() == (offsets[1:] - offsets[1]).tolist()
        assert picked.tobytes() == original[offsets[1]:].tobytes()
    chosen = pl.read_parquet(union / "table.parquet")
    assert chosen.select("qid", "ik14").equals(slate)
    assert chosen["row"].to_list() == [1, 0, 1, 2]
    with np.load(union / "edges.npz") as picked:
        np.testing.assert_array_equal(picked["keys"], keys_of([0, 0, 1, 1, 1, 2], [0, 2, 0, 2, 3, 3]))
        np.testing.assert_array_equal(picked["edges"], [3, 4, 5, 6, 7, 8])
        assert int(picked["widest"]) == 5
    assert (union / "raw_peaks.npy").samefile(retained / "raw_peaks.npy")
    stamp = rows_id(union / "packed")
    assert stamp and json.loads((union / "build.json").read_text())["rows_id"] == stamp
    another = tmp_path / "other-union"
    another.mkdir()
    materialize_nominees(retained, another, slate.reverse(), workers=1)
    assert rows_id(another / "packed") == stamp

    add = CSRCache(cache.root, None, molstore.GROUPS).index().collect().sort("row")["smiles"]
    drawings = table.select("qid", "ik14").with_columns(smiles=add.gather(source_rows[table["row"].to_numpy()]))
    verified = tmp_path / "verified-union"
    verified.mkdir()
    materialize_nominees(retained, verified, slate, workers=1, drawings=drawings)
    changed = drawings.with_columns(smiles=pl.lit("unrelated drawing"))
    with pytest.raises(ValueError, match="differ from the counted nominee graphs"):
        materialize_nominees(retained, verified, slate, workers=1, drawings=changed)

    with (retained / "row_refs.npy").open("ab") as refs:
        refs.write(b"changed")
    with pytest.raises(ValueError, match="no longer bind the molecule cache"):
        materialize_nominees(retained, union, slate, workers=1)


@pytest.mark.parametrize(("q", "message"), [
    ({"qid": [1, 1, 2], "spectra": [[0], [1], [2]]}, "repeats a qid"),
    ({"qid": [1], "spectra": [[0]]}, "not in"),
    ({"qid": [1, 2], "spectra": [[0], [-1]]}, "outside"),
    ({"qid": [1, 2], "spectra": [[0], [3]]}, "outside"),
])
def test_queries_that_cannot_be_the_tables_are_refused_before_anything_is_packed(tmp_path, monkeypatch, q, message):
    import casmi.spectra

    names = ("[M+H]+",)
    torch.save({"omni": {"adducts": list(names)}}, tmp_path / "ema.pt")
    class Store:  # three readable spectra
        adducts = SimpleNamespace(names=names, charge=np.array([1]))
        adduct_id, high_res = np.zeros(3, int), np.ones(3, bool)

        def __len__(self):
            return 3

    monkeypatch.setattr(casmi.spectra, "SpectrumStore", lambda path: Store())
    pl.DataFrame({"qid": [1, 2], "ik14": ["A", "B"], "smiles": ["C", "CC"]}).write_parquet(tmp_path / "t.parquet")
    pl.DataFrame(q).write_parquet(tmp_path / "q.parquet")
    with pytest.raises(ValueError, match=message):
        serve.serve(tmp_path / "t.parquet", tmp_path / "q.parquet", tmp_path / "store", tmp_path / "ema.pt",
                    tmp_path / "work", tmp_path / "c.parquet", None, 1)
    assert not (tmp_path / "work").exists()


# A pool (`serve.Pool`): a built table's records read in place of the cache's where it is exactly the call's.
POOL_SMILES = ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O",
               "OCC1OC(O)C(O)C(O)C1O", "CS(=O)(=O)c1ccc(Cl)cc1Br", "c1ccc2ccccc2c1",
               "C[C@@H](N)C(=O)O", "NC(C)C(=O)O"]  # 6: 2's enantiomer (the same record); 7: 2 drawn otherwise
POOL_ORDER = [4, 1, 5, 0, 2, 3]  # the pool's packed row k is the cache's row POOL_ORDER[k]
POOL_KEYS = [(1, "A", 0), (1, "B", 1), (2, "C", 2), (2, "A", 0), (3, "D", 3), (3, "E", 4), (3, "F", 5)]


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    """The molecule cache as serve opens it (`MolStore` over its `CSRCache`: a root, so a pack names it)."""
    from casmi import molstore
    from casmi.cache import CSRCache

    out = tmp_path_factory.mktemp("cache") / "store"
    made = CSRCache(out, molstore._record_columns, molstore.GROUPS)
    for k, smiles in enumerate(POOL_SMILES):  # one at a time, so row k is POOL_SMILES[k]
        assert made.rows(pl.Series([smiles]), workers=1, chunk=1, commit_rows=1).tolist() == [k]
    return molstore.MolStore(CSRCache(out, None, molstore.GROUPS))


def built_pool(cache, out, keys=POOL_KEYS, build=None, sourced=True):
    """A built table's directory (`evaluate.pack`'s) over `cache`: keys (qid, ik14, cache row). `sourced` false: a
    pool built before packs named their rows' cache rows."""
    from casmi.e2s.kpack import _drop_source, pack_store

    pack_store([(cache, i) for i in POOL_ORDER], out / "packed")
    if not sourced:
        _drop_source(out / "packed")
    at = {c: k for k, c in enumerate(POOL_ORDER)}
    pl.DataFrame({"qid": [k[0] for k in keys], "ik14": [k[1] for k in keys], "row": [at[k[2]] for k in keys]},
                 schema={"qid": pl.UInt32, "ik14": pl.String, "row": pl.Int64}).write_parquet(out / "table.parquet")
    (out / "build.json").write_text(json.dumps(build or {}))
    return out


def call_of(keys, rows):
    """A prepared call (`ev.prepare`'s t, rows): keys (qid, ik14, the call's record), rows the records' cache rows."""
    t = pl.DataFrame({"qid": [k[0] for k in keys], "ik14": [k[1] for k in keys], "row": [k[2] for k in keys]},
                     schema={"qid": pl.Int32, "ik14": pl.String, "row": pl.Int64})
    return t, np.array(rows, np.int64)


@pytest.mark.parametrize(("sourced", "how"), [(True, "source rows"), (False, "graphs")])
def test_a_pools_records_gather_as_the_windows_byte_for_byte(cache, tmp_path, sourced, how):
    """The call's records read from the pool's packed store in place equal the window's (`molstore_window`), every
    packed column, the pair codes included, whether the pool names its rows' cache rows or not; a cache row two of
    the call's SMILES name is one pool row."""
    from casmi.e2s.graphtable import molstore_window
    from casmi.e2s.kpack import GatheredStore

    pool = serve.Pool(built_pool(cache, tmp_path, sourced=sourced))
    assert (pool.source is not None) == sourced
    t, rows = call_of([(2, "A", 0), (1, "B", 1), (2, "C", 2), (1, "A", 3), (3, "E", 4)], [0, 1, 2, 0, 4])
    at, checked = pool.rows(t, cache, rows)
    assert checked == how and at.tolist() == [POOL_ORDER.index(r) for r in rows]
    distinct, inverse = np.unique(rows, return_inverse=True)
    want = GatheredStore(molstore_window(cache, distinct, threads=1), inverse).copy(np.arange(len(rows)))
    got = GatheredStore(pool.store, at).copy(np.arange(len(rows)))
    assert not any(np.asarray(getattr(pool.store, n)).flags.writeable for n in pool.store._mapped)
    assert want.keys() == got.keys()
    for k in want:
        assert got[k].dtype == want[k].dtype and got[k].tobytes() == want[k].tobytes(), k


@pytest.mark.parametrize("sourced", [True, False])
@pytest.mark.parametrize(("keys", "rows", "message"), [
    ([(1, "A", 0), (9, "Z", 1)], [0, 1], "1 of the call's 2 rows are not the pool's"),
    ([(1, "A", 0), (1, "B", 0)], [0], "two of the pool's"),  # one of the call's records, two pool rows
    # The call's (2, C) is alanine drawn in another atom order than the pool's, so another record: one of many,
    # which no sample need land on.
    ([(1, "A", 0), (1, "B", 1), (2, "C", 2), (3, "D", 3), (3, "E", 4), (3, "F", 5)], [0, 1, 7, 3, 4, 5],
     "1 of the call's 6 records are other molecules"),
])
def test_a_pool_that_is_not_exactly_the_calls_is_refused(cache, tmp_path, monkeypatch, sourced, keys, rows, message):
    monkeypatch.setattr(serve.Pool, "SAMPLE", 1)  # every record checked, not a sample's luck
    pool, (t, rows) = serve.Pool(built_pool(cache, tmp_path, sourced=sourced)), call_of(keys, rows)
    with pytest.raises(ValueError, match=message):
        pool.rows(t, cache, rows)


@pytest.mark.parametrize(("sourced", "how"), [(True, "source rows, 1 by graphs"), (False, "graphs")])
def test_another_cache_row_holding_the_same_record_is_the_pools(cache, tmp_path, sourced, how):
    """The call's (2, C) is the pool's alanine's enantiomer: another cache row, the same graph arrays and so the same
    record, byte for byte; read from the pool."""
    pool, (t, rows) = serve.Pool(built_pool(cache, tmp_path, sourced=sourced)), call_of([(1, "A", 0), (2, "C", 1)],
                                                                                          [0, 6])
    assert pool.rows(t, cache, rows)[1] == how


def test_a_pool_over_a_rebuilt_cache_is_checked_by_its_graphs(cache, tmp_path):
    """A cache rewritten under a pool that names its rows (another generation of row numbers, `cache.generation_of`:
    a rebuild writes another first index part) is not trusted to hold them: every record is checked by its graph."""
    import os

    out = built_pool(cache, tmp_path)
    t, rows = call_of([(1, "B", 0)], [1])
    assert serve.Pool(out).rows(t, cache, rows)[1] == "source rows"
    first = sorted((cache.root / "index").glob("*.parquet"))[0]
    stat = first.stat()
    os.utime(first, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    try:
        assert serve.Pool(out).rows(t, cache, rows)[1] == "graphs"
    finally:
        os.utime(first, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_a_call_over_a_rebuilt_cache_takes_the_window_where_a_record_is_not_the_pools(cache, tmp_path):
    """Source rows of another generation are not trusted, and a record whose graph is not the pool's then sends the
    call to the window: the call's (2, C) is alanine drawn in another atom order, whose cache row the stale source
    rows cannot speak for."""
    import os

    out = built_pool(cache, tmp_path)
    first = sorted((cache.root / "index").glob("*.parquet"))[0]
    stat = first.stat()
    os.utime(first, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    try:
        server, (t, rows) = held_server([]), call_of([(1, "A", 0), (2, "C", 1)], [0, 7])
        _, pinned, served, refused, check = server.records(SimpleNamespace(t=t, mols=cache, rows=rows), out)
        assert served == "window" and pinned > 0 and check is None and "other molecules" in refused
        t, rows = call_of([(1, "A", 0), (2, "C", 1)], [0, 2])  # the pool's own records: read from it, by graphs
        assert server.records(SimpleNamespace(t=t, mols=cache, rows=rows), out)[2:] == ("pool", None, "graphs")
    finally:
        os.utime(first, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_a_pool_from_another_cache_is_checked_by_its_graphs(cache, tmp_path):
    """A pool naming another cache's rows (a copy of the cache elsewhere, as a kernel mounts it) is checked as one
    that names none: by every record's graph arrays."""
    out = built_pool(cache, tmp_path)
    meta = json.loads((out / "packed" / "packed.json").read_text())
    (out / "packed" / "packed.json").write_text(json.dumps(meta | {"source": str(tmp_path / "elsewhere")}))
    t, rows = call_of([(1, "B", 0)], [1])
    assert serve.Pool(out).rows(t, cache, rows)[1] == "graphs"


def test_a_pool_whose_status_is_not_the_caches_is_refused(cache, tmp_path):
    pool = serve.Pool(built_pool(cache, tmp_path))
    pool.store.status = np.asarray(pool.store.status).copy()
    pool.store.status[POOL_ORDER.index(1)] += 1
    t, rows = call_of([(1, "B", 0)], [1])
    with pytest.raises(ValueError, match="status"):
        pool.rows(t, cache, rows)


@pytest.mark.parametrize(("build", "keys", "edit", "message"), [
    ({"rows_id": "other"}, POOL_KEYS, None, "other row ids"),
    (None, [*POOL_KEYS, (1, "A", 2)], None, "repeats a"),
    (None, POOL_KEYS, "row", "outside its packed store"),
    (None, POOL_KEYS, "compact", "compact"),
    (None, POOL_KEYS, "empty", "empty"),
])
def test_a_pool_that_cannot_be_read_in_place_is_refused_when_opened(cache, tmp_path, build, keys, edit, message):
    out = built_pool(cache, tmp_path, keys, build)
    t = pl.read_parquet(out / "table.parquet")
    if edit == "row":
        t.with_columns(row=pl.col("row") + 6).write_parquet(out / "table.parquet")
    if edit == "empty":
        t.clear().write_parquet(out / "table.parquet")
    if edit == "compact":
        meta = json.loads((out / "packed" / "packed.json").read_text())
        (out / "packed" / "packed.json").write_text(json.dumps(meta | {"compact": True}))
    with pytest.raises(ValueError, match=message):
        serve.Pool(out)


def held_server(log):
    server = serve.OmniServer.__new__(serve.OmniServer)
    server.table, server.pools, server.log = True, {}, log.append
    return server


def test_a_call_falls_back_to_the_window_and_the_log_says_which_path_served_it(cache, tmp_path):
    from casmi.e2s.kpack import GatheredStore

    out = built_pool(cache, tmp_path)
    t, rows = call_of([(1, "A", 0), (3, "F", 1)], [0, 5])
    log = []
    server = held_server(log)
    p = SimpleNamespace(t=t, mols=cache, rows=rows)
    store, pinned, served, refused, check = server.records(p, out)
    assert (served, pinned, refused, check) == ("pool", 0, None, "source rows")
    assert log == [f"records: pool {out.resolve()} (every record checked: source rows)"]
    assert isinstance(store, GatheredStore) and store.store is server.pools[out.resolve()].store

    t, rows = call_of([(1, "A", 0), (7, "F", 1)], [0, 5])  # (7, F) is not the pool's
    p = SimpleNamespace(t=t, mols=cache, rows=rows)
    store, pinned, served, refused, check = server.records(p, out)
    assert served == "window" and pinned > 0 and "not the pool's" in refused and check is None
    assert log[-1] == f"records: window; the pool {out.resolve()} refused: {refused}"
    assert store.store.root is None  # the window, in memory

    empty = built_pool(cache, tmp_path / "empty")
    pl.read_parquet(empty / "table.parquet").clear().write_parquet(empty / "table.parquet")
    assert server.records(p, empty)[2] == "window"
    store, _, served, refused, _ = server.records(p, tmp_path / "absent")
    assert served == "window" and refused.startswith("FileNotFoundError")
    server.table = False
    assert server.records(p, None)[2:] == ("map", None, None)
    assert log[-1] == "records: map"


def test_a_held_pool_is_reopened_when_its_files_change(cache, tmp_path):
    out = built_pool(cache, tmp_path)
    server = held_server([])
    first = server.pool_of(out)
    assert server.pool_of(out) is first
    pl.read_parquet(out / "table.parquet").filter(pl.col("qid") != 3).write_parquet(out / "table.parquet")
    again = server.pool_of(out)
    assert again is not first and again.keys.height == len(POOL_KEYS) - 3
