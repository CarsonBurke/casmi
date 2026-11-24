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
               "OCC1OC(O)C(O)C(O)C1O", "CS(=O)(=O)c1ccc(Cl)cc1Br", "c1ccc2ccccc2c1"]
POOL_ORDER = [4, 1, 5, 0, 2, 3]  # the pool's packed row k is the cache's row POOL_ORDER[k]
POOL_KEYS = [(1, "A", 0), (1, "B", 1), (2, "C", 2), (2, "A", 0), (3, "D", 3), (3, "E", 4), (3, "F", 5)]


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    from casmi.molstore import MolStore, build_store

    out = tmp_path_factory.mktemp("cache")
    build_store(POOL_SMILES, out, workers=1)
    return MolStore(out)


def built_pool(cache, out, keys=POOL_KEYS, build=None):
    """A built table's directory (`evaluate.pack`'s) over `cache`: keys (qid, ik14, cache row)."""
    from casmi.e2s.kpack import pack_store

    pack_store([(cache, i) for i in POOL_ORDER], out / "packed")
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


def test_a_pools_records_gather_as_the_windows_byte_for_byte(cache, tmp_path):
    """The call's records read from the pool's packed store in place equal the window's (`molstore_window`), every
    packed column, the pair codes included; a record two of the call's SMILES name (one cache row) is one pool row."""
    from casmi.e2s.graphtable import molstore_window
    from casmi.e2s.kpack import GatheredStore

    pool = serve.Pool(built_pool(cache, tmp_path))
    t, rows = call_of([(2, "A", 0), (1, "B", 1), (2, "C", 2), (1, "A", 3), (3, "E", 4)], [0, 1, 2, 0, 4])
    at = pool.rows(t, cache, rows)
    assert at.tolist() == [POOL_ORDER.index(r) for r in rows]
    distinct, inverse = np.unique(rows, return_inverse=True)
    want = GatheredStore(molstore_window(cache, distinct, threads=1), inverse).copy(np.arange(len(rows)))
    got = GatheredStore(pool.store, at).copy(np.arange(len(rows)))
    assert not any(np.asarray(getattr(pool.store, n)).flags.writeable for n in pool.store._mapped)
    assert want.keys() == got.keys()
    for k in want:
        assert got[k].dtype == want[k].dtype and got[k].tobytes() == want[k].tobytes(), k


@pytest.mark.parametrize(("keys", "rows", "message"), [
    ([(1, "A", 0), (9, "Z", 1)], [0, 1], "1 of the call's 2 rows are not the pool's"),
    ([(1, "A", 0), (2, "A", 1)], [0, 1], "not one to one"),  # two of the call's records, one pool row
    ([(1, "A", 0), (1, "B", 0)], [0], "not one to one"),  # one of the call's records, two pool rows
    ([(1, "A", 0), (1, "B", 1)], [0, 4], "sampled record"),  # the pool's (1, B) is another molecule
])
def test_a_pool_that_is_not_exactly_the_calls_is_refused(cache, tmp_path, keys, rows, message):
    pool, (t, rows) = serve.Pool(built_pool(cache, tmp_path)), call_of(keys, rows)
    with pytest.raises(ValueError, match=message):
        pool.rows(t, cache, rows)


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
])
def test_a_pool_that_cannot_be_read_in_place_is_refused_when_opened(cache, tmp_path, build, keys, edit, message):
    out = built_pool(cache, tmp_path, keys, build)
    if edit == "row":
        pl.read_parquet(out / "table.parquet").with_columns(row=pl.col("row") + 6).write_parquet(out / "table.parquet")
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
    store, pinned, served, refused = server.records(SimpleNamespace(t=t, mols=cache, rows=rows), out)
    assert (served, pinned, refused) == ("pool", 0, None) and log == [f"records: pool {out.resolve()}"]
    assert isinstance(store, GatheredStore) and store.store is server.pools[out.resolve()].store

    t, rows = call_of([(1, "A", 0), (7, "F", 1)], [0, 5])  # (7, F) is not the pool's
    store, pinned, served, refused = server.records(SimpleNamespace(t=t, mols=cache, rows=rows), out)
    assert served == "window" and pinned > 0 and "not the pool's" in refused
    assert log[-1] == f"records: window; the pool {out} refused: {refused}"
    assert store.store.root is None  # the window, in memory

    store, _, served, refused = server.records(SimpleNamespace(t=t, mols=cache, rows=rows), tmp_path / "absent")
    assert served == "window" and refused.startswith("FileNotFoundError")
    server.table = False
    assert server.records(SimpleNamespace(t=t, mols=cache, rows=rows), None)[2:] == ("map", None)
    assert log[-1] == "records: map"


def test_a_held_pool_is_reopened_when_its_files_change(cache, tmp_path):
    out = built_pool(cache, tmp_path)
    server = held_server([])
    first = server.pool_of(out)
    assert server.pool_of(out) is first
    pl.read_parquet(out / "table.parquet").filter(pl.col("qid") != 3).write_parquet(out / "table.parquet")
    again = server.pool_of(out)
    assert again is not first and again.keys.height == len(POOL_KEYS) - 3
