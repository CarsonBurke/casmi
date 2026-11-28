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


def test_forward_count_receipt_requires_same_shard_and_embedded_matching_law(tmp_path):
    from scripts.specworld.score_union_forward_v4 import COUNTS, MATCHING, _check_counts

    archive = tmp_path / "mono.npz"
    np.savez(archive, keys=np.array([57]), edges=np.array([0]), widest=0)
    table = {"archive": {"path": archive.name, **receipt.file_digest(archive)}, "widest": 0,
             "matching_law": MATCHING}
    inputs = {"request": {"sha256": "original"}, "graph": "original exact drawing"}
    spec = {"format": COUNTS, "matching_law": MATCHING, "inputs": inputs, "counts": table}
    counts = _check_counts(spec, inputs, tmp_path)
    assert counts.hits == 1
    np.testing.assert_array_equal(counts.lookup(np.array([0]), np.array([57])), [0])
    with pytest.raises(ValueError, match="isotope native count layout"):
        CountedPairs.open(tmp_path, table)
    with pytest.raises(ValueError, match="exact Forward-v4.0 input shard"):
        _check_counts({**spec, "matching_law": "isotope"}, inputs, tmp_path)
    with pytest.raises(ValueError, match="exact Forward-v4.0 input shard"):
        _check_counts(spec, {**inputs, "graph": "changed exact drawing"}, tmp_path)
    with pytest.raises(ValueError, match="monoisotopic native count layout"):
        _check_counts({**spec, "counts": {**table, "matching_law": "isotope"}}, inputs, tmp_path)


def test_forward_binds_candidate_pair_to_signed_first_recipient_view(tmp_path, monkeypatch):
    from scripts.specworld import score_union_forward_v4 as forward

    base = tmp_path / forward.H1_ROOT
    routes, recipient = base / "family-routes", base / "formula-recipients"
    routes.mkdir(parents=True)
    recipient.mkdir()
    ancestry = tmp_path / "ancestry.parquet"
    _ancestry().write_parquet(ancestry)
    owners = _queries().select("qid", "group", "family").with_columns(fold=pl.lit(0))
    owners.write_parquet(routes / "keys.parquet")
    route_path = routes / "manifest.json"
    receipt.write(route_path, {"outputs": {"keys.parquet": receipt.file_digest(routes / "keys.parquet")}})
    selection = {"family_routes": receipt.file_digest(route_path)}
    physical = _queries().select("qid", "spectra")
    physical.write_parquet(recipient / "fold0.parquet")
    roster = recipient / "manifest.json"
    receipt.write(roster, {
        "raw": str(tmp_path / "raw"), "inputs": {str(route_path): selection["family_routes"]},
        "outputs": {"fold0.parquet": {"owners": 2, "scans": 3,
                                      "digest": receipt.file_digest(recipient / "fold0.parquet")}},
    })
    monkeypatch.setattr(forward, "RECIPIENT_SHA", receipt.file_digest(roster)["sha256"])
    views, _, _, _ = forward._recipient_views(tmp_path, 0, selection, ancestry)
    assert views.rows() == [(1, [13, 14]), (2, [27])]
    path = tmp_path / "slate.parquet"
    pl.DataFrame({"qid": [1, 2], "metric_key": [A, A], "isomer_row": [4, 4]}).write_parquet(path)
    bridge = pl.DataFrame({"isomer_row": [4], "packed_row": [11], "metric_key": [A]})
    np.testing.assert_array_equal(forward._ordered_keys(path, bridge, views), (11 << 32) + np.array([13, 14, 27]))
    first, = bounded_chunks(path, bridge, views)
    _, _, cell, wrong = pair_instances(first)
    assert aggregate(first, np.array([1., 2., 4.]), cell, wrong, feature="forward_v4_0").rows() == [
        (1, A, 4, 3.), (2, A, 4, 4.),
    ]
    monkeypatch.setattr(forward, "MAX_PAIRS", 2)
    with pytest.raises(ValueError, match="physical pair cap"):
        forward._ordered_keys(path, bridge, views)
    physical.with_columns(spectra=pl.lit([100])).write_parquet(recipient / "fold0.parquet")
    with pytest.raises(ValueError, match="differs from its receipt"):
        forward._recipient_views(tmp_path, 0, selection, ancestry)


def test_paired_native_scorer_checks_contiguous_signed_shard_even_without_offers(tmp_path):
    from scripts.specworld.score_union_forward_v4 import _ordered_keys, _slice_owner_bags

    roster = pl.DataFrame({"qid": [1, 2, 3, 4], "spectra": [[5, 3], [4], [8], [9]]})
    part = tmp_path / "owners.parquet"
    pl.DataFrame({"qid": [1, 2, 3]}).write_parquet(part)
    assert _slice_owner_bags(roster, part).rows() == [(1, [5, 3]), (2, [4]), (3, [8])]
    pl.DataFrame({"qid": [1, 3]}).write_parquet(part)
    with pytest.raises(ValueError, match="contiguous"):
        _slice_owner_bags(roster, part)

    path = tmp_path / "slate.parquet"
    pl.DataFrame({"qid": [1, 2], "metric_key": [A, B], "isomer_row": [4, 9]}).write_parquet(path)
    bridge = pl.DataFrame({"isomer_row": [4, 9], "packed_row": [7, 3], "metric_key": [A, B]})
    views = pl.DataFrame({"qid": [1, 2], "right": [[5, 3], [4]], "wrong": [[8], []]})
    np.testing.assert_array_equal(_ordered_keys(path, bridge, views, locality=True),
                                  [3 * 2**32 + 4, 7 * 2**32 + 3, 7 * 2**32 + 5, 7 * 2**32 + 8])


def test_native_session_reuses_only_one_unchanged_endpoint(tmp_path, monkeypatch):
    from scripts.specworld import score_union_forward_v4 as forward

    ckpt, proof = tmp_path / "ema_fixed.pt", tmp_path / "manifest.json"
    ckpt.write_bytes(b"weights")
    proof.write_bytes(b"proof")
    spec = {name: {"path": path.name, **receipt.file_digest(path)}
            for name, path in (("checkpoint", ckpt), ("fit_proof", proof))}
    calls = []
    live = object()

    def opened(data, checkpoint, fit_proof, key):
        calls.append((checkpoint, fit_proof, key))
        return live

    monkeypatch.setattr(forward, "_open_fold_source", opened)
    worker = forward.NativeSession()
    role = ("physics-v5", 0, True)
    assert worker.open_fold(tmp_path, tmp_path, spec, role) is live
    assert worker.open_fold(tmp_path, tmp_path, spec, role) is live
    assert calls == [(ckpt, proof, role)]
    with pytest.raises(ValueError, match="cannot change"):
        worker.open_fold(tmp_path, tmp_path, spec, ("forward-v4.0", 0, True))
    ckpt.write_bytes(b"changed")
    with pytest.raises(ValueError, match="immutable endpoint"):
        worker.open_fold(tmp_path, tmp_path, spec, role)


def test_native_disk_session_counts_then_scores_with_one_reused_worker(tmp_path, monkeypatch):
    from scripts.specworld import score_union_forward_v4 as forward

    requests = []
    for i in range(2):
        path = tmp_path / f"request-{i}.json"
        receipt.write(path, {"part": i})
        requests.append({"path": path.name, **receipt.file_digest(path)})
    plan = tmp_path / "session.json"
    receipt.write(plan, {"format": forward.SESSION, "requests": requests})
    calls = []

    def fake_run(data, request, out, counts_receipt=None, *, session=None):
        assert session is not None
        session.fold_key = ("physics-v5", 2, "fold_paired")
        calls.append((session, request.name, out.name, counts_receipt))
        out.mkdir(parents=True)
        receipt.write(out / "manifest.json", {"request": request.name})

    monkeypatch.setattr(forward, "run", fake_run)
    out = tmp_path / "session"
    seal = forward.run_session(tmp_path, plan, out)
    assert len({id(call[0]) for call in calls}) == 1
    assert [call[2] for call in calls] == ["count", "score", "count", "score"]
    assert calls[1][3] == out / "part-000000/count/manifest.json"
    assert calls[3][3] == out / "part-000001/count/manifest.json"
    assert seal["producer_fold"] == ["physics-v5", 2, True]
    assert len(seal["parts"]) == 2


def test_pinned_native_layout_preserves_separate_peak_offsets_and_flat_graph_bytes(monkeypatch):
    from contextlib import closing
    from dataclasses import replace
    from types import SimpleNamespace

    import torch

    from casmi.batchring import BatchRing
    from casmi.forward.data import N_PEAK_FEATURES
    from scripts.forward_v3.peak_features import PeakFeatureSidecar
    from scripts.specworld.score_union_physics_v5 import _NativeCollator

    shape = kpack.RaggedShape.from_caps({name: 16 for name in kpack.COSTS}, 32, 32)
    augmented = replace(shape, peak_feats=N_PEAK_FEATURES)

    class GraphCollator:
        def __init__(self, store, spectra, layout):
            self.layout = layout.layout()[0]

        def __call__(self, mol, scan, out):
            fields = kpack.views(out, self.layout)
            fields["n"][:] = (len(np.unique(mol)), len(scan))
            fields["p_mz"][:3] = [1.4, 5.2, 7.3]

    monkeypatch.setattr(kpack, "RaggedCollator", GraphCollator)
    original = np.arange(3 * N_PEAK_FEATURES, dtype=np.float32).reshape(3, N_PEAK_FEATURES)
    features = PeakFeatureSidecar(np.array([0, 0, 2, 3], dtype=np.int64), original, {})
    spectra = SimpleNamespace(off=np.array([0, 4, 6, 7], dtype=np.int64))
    collate = _NativeCollator(shape, augmented, None, spectra, features)

    def fill(i, buf):
        collate(np.array([2, 2, 8]), np.array([2, 1, 1]), buf)

    ring = BatchRing(np.array([collate.nbytes]), fill, 1, torch.device("cpu"))
    with closing(ring.uploads()) as batches:
        _, host, copied = next(batches)
        assert host.data_ptr() == copied.data_ptr()
        fields = augmented.views(host)
        np.testing.assert_array_equal(fields["n"].numpy(), [2, 3])
        np.testing.assert_array_equal(fields["p_mz"][:3].numpy(), [1.4, 5.2, 7.3])
        np.testing.assert_array_equal(fields["p_feat"][:3].numpy(), original)
        np.testing.assert_array_equal(fields["p_feat"][3:].numpy(), 0)
