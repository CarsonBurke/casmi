import numpy as np
import polars as pl
import pytest

from casmi import molstore, receipt
from casmi.e2s import kpack
from scripts.specworld.score_union_physics_v5 import (
    CountedPairs,
    _exact_drawing_map,
    _packed_store,
    aggregate,
    bounded_chunks,
    h1_count_keys,
    h1_order,
    h1_tables,
    pair_instances,
    query_views,
)

A, B = ("A" * 14, "B" * 14)


def _queries():
    return pl.DataFrame({
        "qid": [2, 1], "spectra": [[27], [14, 13]], "group": ["g2", "g1"],
        "family": ["f2", "f1"], "swap_qid": [1, 2],
    })


def _ancestry():
    return pl.DataFrame({"group": ["g3"], "family": ["f3"]})


def test_signed_swap_views_keep_exact_physical_scans_and_exclude_ancestry():
    queries = _queries()
    joined = query_views(queries, _ancestry()).sort("qid")
    assert joined.rows() == [(1, [13, 14], [27]), (2, [27], [13, 14])]
    with pytest.raises(ValueError, match="family was exposed"):
        query_views(queries, _ancestry().with_columns(family=pl.lit("f2")))
    with pytest.raises(ValueError, match="non-independent swap"):
        query_views(queries.with_columns(group=pl.lit("same")), _ancestry())


def test_bounded_terms_share_drawing_and_aggregate_each_view(tmp_path):
    bridge = pl.DataFrame({"isomer_row": [9, 4], "packed_row": [122, 111], "metric_key": [B, A]})
    slate = pl.DataFrame({"qid": [1, 1, 2], "metric_key": [A, B, B], "isomer_row": [4, 9, 9]})
    path = tmp_path / "slate.parquet"
    slate.write_parquet(path)
    chunks = list(bounded_chunks(path, bridge, query_views(_queries(), _ancestry()), max_terms=6))
    assert [chunk.height for chunk in chunks] == [2, 1]
    mol, scan, cell, wrong = pair_instances(chunks[0])
    np.testing.assert_array_equal(mol, [111, 111, 111, 122, 122, 122])
    np.testing.assert_array_equal(scan, [13, 14, 27, 13, 14, 27])
    np.testing.assert_array_equal(wrong, [False, False, True, False, False, True])
    scored = aggregate(chunks[0], np.arange(1, 7, dtype=np.float32), cell, wrong)
    assert scored.select("qid", "metric_key", "right_physics_v5", "wrong_physics_v5").rows() == [
        (1, A, 3., 3.), (1, B, 9., 6.),
    ]
    with pytest.raises(ValueError, match="chunk physical-pair bound"):
        list(bounded_chunks(path, bridge, query_views(_queries(), _ancestry()), max_terms=2))


def test_fixed_slate_rejects_a_different_metric_key_at_the_same_drawing(tmp_path):
    bridge = pl.DataFrame({"isomer_row": [4], "packed_row": [111], "metric_key": [A]})
    path = tmp_path / "slate.parquet"
    pl.DataFrame({"qid": [1], "metric_key": [B], "isomer_row": [4]}).write_parquet(path)
    with pytest.raises(ValueError, match="lacks exact packed geometry"):
        list(bounded_chunks(path, bridge, query_views(_queries(), _ancestry())))


def test_native_counts_reuse_and_require_exact_known_pairs(tmp_path):
    mol = np.array([11, 11, 23], np.int64)
    scan = np.array([4, 5, 6], np.int64)
    keys = (mol << 32) | scan
    native = tmp_path / "edges.npz"
    np.savez(native, keys=keys, edges=[8, 40, 13], widest=22)
    table = CountedPairs.open(tmp_path, {"archive": {"path": native.name, **receipt.file_digest(native)}, "widest": 22})
    np.testing.assert_array_equal(table.lookup(mol[::-1], scan[::-1]), [13, 40, 8])
    with pytest.raises(ValueError, match="new drawing/scan pairs"):
        table.lookup(np.array([11], np.int64), np.array([6], np.int64))
    with pytest.raises(ValueError, match="hit capacity"):
        CountedPairs.open(tmp_path, {"archive": {"path": native.name, **receipt.file_digest(native)}, "widest": 21})


def test_unpaired_queries_keep_their_right_likelihood(tmp_path):
    queries = _queries().with_columns(pl.lit(None, dtype=pl.Int64).alias("swap_qid"))
    path = tmp_path / "slate.parquet"
    pl.DataFrame({"qid": [1], "metric_key": [A], "isomer_row": [4]}).write_parquet(path)
    bridge = pl.DataFrame({"isomer_row": [4], "packed_row": [111], "metric_key": [A]})
    rows, = bounded_chunks(path, bridge, query_views(queries, _ancestry()))
    assert rows["wrong"].to_list() == [[]]
    _, _, cell, wrong = pair_instances(rows)
    scored = aggregate(rows, np.array([-1., -2.], np.float32), cell, wrong)
    assert scored.select("right_physics_v5", "wrong_physics_v5").rows() == [(-3., None)]


def test_cache_view_addresses_existing_rows_without_materializing_a_store(tmp_path, monkeypatch):
    class Cache:
        def generation(self):
            return "exiting-signed-row-space"

    class Store:
        computed = False

        def __len__(self):
            return 120

    cached = Store()
    monkeypatch.setattr(molstore, "mol_cache", Cache)
    monkeypatch.setattr(molstore, "MolStore", lambda _: cached)
    monkeypatch.setattr(kpack, "GatheredStore", lambda store, rows: (store, rows))
    path = tmp_path / "rows.npy"
    np.save(path, np.array([4, 111], np.int64))
    shape = {"kind": "cache_view", "rows": {"path": path.name, **receipt.file_digest(path)},
             "generation": Cache().generation()}
    (store, rows), binding = _packed_store(tmp_path, shape)
    assert store is cached
    assert isinstance(rows, np.memmap)
    np.testing.assert_array_equal(rows, [4, 111])
    assert binding["rows"] == receipt.file_digest(path)
    cached.computed = True
    with pytest.raises(ValueError, match="stored fragment records"):
        _packed_store(tmp_path, shape)


def test_h1_right_only_keeps_exact_candidate_drawing_and_native_scan_keys(tmp_path):
    physical = pl.DataFrame({"qid": [1, 2], "bag_id": [11, 12], "spectra": [[6, 4], [9]]})
    archived = physical.reverse().with_columns(pl.col("qid", "bag_id").cast(pl.UInt32))
    offers = pl.DataFrame({
        "qid": [2, 1, 1], "bag_id": [12, 11, 11], "formula": ["CH4", "CH4", "CH4"],
        "metric_key": [A, B, A], "isomer_row": [40, 10, 40], "panel": ["h1-k128"] * 3,
    })
    slate, drawings = h1_tables(offers, physical, archived)
    assert slate.rows() == [(1, A, 40), (1, B, 10), (2, A, 40)]
    bridge, cache_rows = _exact_drawing_map(drawings, np.array([555, 20]))
    assert bridge.rows() == [(10, B, 1), (40, A, 0)]
    np.testing.assert_array_equal(cache_rows, [20, 555])
    path = tmp_path / "slate.parquet"
    slate.write_parquet(path)
    right = query_views(physical, None)
    np.testing.assert_array_equal(h1_count_keys(path, bridge, right), [4, 6, 9, 2**32 + 4, 2**32 + 6])
    rows, = bounded_chunks(path, bridge, right)
    mol, scan, cells, wrong = pair_instances(rows)
    order = h1_order(mol, scan)
    score = (mol + scan).astype(np.float32)
    assert aggregate(rows, score, cells, wrong).equals(aggregate(rows, score[order], cells[order], wrong[order]))
    with pytest.raises(ValueError, match="only signed right"):
        query_views(physical.with_columns(swap_qid=pl.lit(2)), None)
    with pytest.raises(ValueError, match="archived scoring acquisition"):
        h1_tables(offers, physical, archived.with_columns(spectra=pl.lit([8])))
    counterfeit = offers.with_columns(pl.when(pl.col("isomer_row") == 10).then(pl.lit("C2H6")).otherwise(
        pl.col("formula")).alias("formula"))
    with pytest.raises(ValueError, match="one legacy-first formula"):
        h1_tables(counterfeit, physical, archived)
