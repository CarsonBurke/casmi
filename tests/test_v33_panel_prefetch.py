"""Panel host prefetch must be an implementation change only."""

import threading
from dataclasses import replace

import numpy as np
import pytest
from test_heavy_overlay import _base
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.compile_cache import grant
from casmi.v33.async_pack import AsyncJointBatchPrefetcher, prepack_joint_batch_host
from casmi.v33.joint_forward_pairformer import (
    ValidationPrefetch,
    audit_joint_same_formula_swap,
    take_bag_candidates,
)
from scripts.v33 import eval_joint_v33_panel as panel


def _metadata(bags):
    rows = []
    for bag in bags:
        n = len(bag.cand_mc_rows)
        rows.append(
            {
                "query_id": bag.owner_id,
                "metric_keys": list(bag.cand_ik14),
                "smiles": list(bag.cand_ik14),
                "formulas": list(map(str, bag.formula_ids)),
                "is_true": np.arange(n) == bag.target,
                "is_c3": bag.ctx_feat[:, 0].astype(bool),
            }
        )
    return rows


@pytest.mark.parametrize("mode", ["dual_stream", "context_in_trunk", "posthoc_pi_only"])
def test_full_and_policy_match_without_reusing_absent_axes(toy_world, mode):
    model = _make_joint_model(len(toy_world["adducts"]), context_mode=mode)
    full = toy_world["bags"][:3]
    short = [take_bag_candidates(b, np.array([1, 3, 0])) for b in full]
    short[1] = take_bag_candidates(full[1], np.array([2, 1]))  # Miss and unequal width.
    assert short[1].target == -1
    stream = ValidationPrefetch()
    calls = []
    for bags in (full, short):
        args = (model, bags, _metadata(bags), toy_world["ms"], toy_world["packed"])
        before, after = {}, {}
        reference = panel.run_joint_inference(*args, batch_size=2, cleared_metrics=before)

        def record(m, xs, kwargs):
            host = kwargs["prepacked_all"]
            assert host is not None and not host.training
            calls.append([len(b.cand_mc_rows) for b in host.eff_bags])

        hook = model.register_forward_pre_hook(record, with_kwargs=True)
        actual = panel.run_joint_inference(*args, batch_size=2, prefetch=stream, cleared_metrics=after)
        hook.remove()
        assert reference.equals(actual)
        assert before == after
    repeat = 2 if mode == "context_in_trunk" else 1
    assert calls == [batch for batch in ([6, 6], [6], [3, 2], [3]) for _ in range(repeat)]
    assert stream.bags == 6 and stream.batches == 4
    assert stream.max_buffer_bytes > 0 and stream.wait_s > 0


def test_derangement_matches_including_unequal_scan_counts_and_misses(toy_world):
    model = _make_joint_model(len(toy_world["adducts"]))
    bags = list(toy_world["bags"])
    bags[0] = replace(bags[0], scan_ids=bags[0].scan_ids[:1])
    bags[2] = replace(bags[2], target=-1)
    args = (model, bags, toy_world["ms"], toy_world["packed"])
    ref = audit_joint_same_formula_swap(*args, batch_size=2, n_perms=2)
    stream = ValidationPrefetch()
    actual = audit_joint_same_formula_swap(*args, batch_size=2, n_perms=2, prefetch=stream)
    assert model.training and actual == ref
    assert actual["n_pairs"] == stream.bags == 6
    assert stream.batches == 4


@pytest.mark.parametrize("fault", ["wrong_batch", "wrong_host", "early_end", "changed_scan"])
def test_mismatched_equal_width_batch_and_host_fail_closed(toy_world, monkeypatch, fault):
    model = _make_joint_model(len(toy_world["adducts"]))
    bags = [replace(b, scan_ids=b.scan_ids.copy()) for b in toy_world["bags"][:2]]
    original = AsyncJointBatchPrefetcher.__iter__

    def corrupted(self):
        (a, ah), (b, bh) = original(self)
        if fault == "early_end":
            return
        if fault == "changed_scan":
            a[0].scan_ids[:] = b[0].scan_ids
        yield (b if fault == "wrong_batch" else a), (bh if fault == "wrong_host" else ah)
        yield b, bh

    monkeypatch.setattr(AsyncJointBatchPrefetcher, "__iter__", corrupted)
    with pytest.raises(ValueError, match="slate|shorter"):
        panel.run_joint_inference(
            model, bags, _metadata(bags), toy_world["ms"], toy_world["packed"], prefetch=ValidationPrefetch()
        )


def test_static_store_read_only_and_persistent_request_fails(toy_world):
    store, persistent = panel._panel_store(toy_world["store_dir"], None, None)
    assert store._overlay is None and not persistent
    with pytest.raises(ValueError, match="generation"):
        panel._panel_store(toy_world["store_dir"], None, True)
    assert not (toy_world["store_dir"] / "heavy_3cut_v1").exists()


def test_shared_store_reuses_overlay_by_default(tmp_path, monkeypatch):
    cache = _base(tmp_path)
    monkeypatch.setattr(panel, "mol_cache", lambda: cache)
    store, persistent = panel._panel_store(None, None, None)
    assert persistent and store._overlay.manifest.exists()
    store, persistent = panel._panel_store(None, None, False)
    assert not persistent and store._overlay is None


def test_workers_bounded_by_admission_and_depth(monkeypatch):
    monkeypatch.setattr("casmi.compile_cache.grant", lambda: 2)
    assert ValidationPrefetch(10, 5).workers == 2
    assert ValidationPrefetch(10, 1).workers == 1
    with pytest.raises(ValueError, match="positive"):
        ValidationPrefetch(1, 0)


@pytest.mark.skipif(grant() < 2, reason="The overlap test needs two granted CPUs")
def test_read_ahead_overlaps_consumption_and_releases_workers(toy_world, monkeypatch):
    model = _make_joint_model(len(toy_world["adducts"]), k_total=3)
    bags = toy_world["bags"][:2]
    ms, spectra = toy_world["ms"], toy_world["packed"]
    args = (ms, spectra, model.joint_cfg, model.pairformer.cfg)
    expected = [prepack_joint_batch_host([b], *args, training=False) for b in bags]
    second_started, release = threading.Event(), threading.Event()
    workers = set()
    seen = []
    original = ms.read_ahead

    def record(rows, *, threads, compute):
        assert threads == 1 and compute is False
        workers.add(threading.current_thread())
        seen.append(tuple(rows))
        if np.array_equal(rows, expected[1].bag_cands[0]):
            second_started.set()
            assert release.wait(5)
        original(rows, threads=threads, compute=compute)

    monkeypatch.setattr(ms, "read_ahead", record)
    batches = [[b] for b in bags]
    with AsyncJointBatchPrefetcher(
        batches, *args, training=False, read_ahead=True, num_workers=2, prefetch_depth=2
    ) as stream:
        it = iter(stream)
        try:
            _, first = next(it)
            assert second_started.wait(5)
        finally:
            release.set()
        _, second = next(it)
    assert workers and not any(t.is_alive() for t in workers)
    assert sorted(seen) == sorted(tuple(h.bag_cands[0]) for h in expected)
    for ref, packed in zip(expected, (first, second), strict=True):
        np.testing.assert_array_equal(ref.inst_scan_ids, packed.inst_scan_ids)
        np.testing.assert_array_equal(ref.inst_mc_rows, packed.inst_mc_rows)
        assert ref.host_all.shape == packed.host_all.shape


def test_read_ahead_invalid_row_fails_before_access(toy_world, monkeypatch):
    model = _make_joint_model(len(toy_world["adducts"]))
    ms = toy_world["ms"]
    bag = toy_world["bags"][0]
    bad = replace(bag, cand_mc_rows=np.full_like(bag.cand_mc_rows, len(ms)))
    monkeypatch.setattr(ms, "read_ahead", lambda *a, **kw: pytest.fail("out-of-range disk hint"))
    with pytest.raises(ValueError, match="outside"):
        prepack_joint_batch_host(
            [bad],
            ms,
            toy_world["packed"],
            model.joint_cfg,
            model.pairformer.cfg,
            training=False,
            read_ahead=True,
        )
