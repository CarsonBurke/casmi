"""Exact agreement of observed, global, signed and per-ion paths."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v34.physical_grid import (
    GLOBAL_CHANNELS,
    OBS_CHANNELS,
    PhysicalGrid,
    PhysicalResponse,
    unique_instances,
    within_formula_pairs,
)
from casmi.v34.response import ResponseReader
from scripts.v33 import physical_grid as live
from scripts.v33 import response_physics as reference
from scripts.v33.response_physics_inputs import observations, peak_slots


def _grid():
    ids = np.array([4, 3, 3, 4, 3])
    rows = np.array([5, 3, 7, 7, 1])
    off = np.array([0, 0, 2, 4, 4, 6])
    obs = torch.randn(6, 16, generator=torch.Generator().manual_seed(101))
    g = torch.arange(20).view(5, 4).float() - 10
    obs[:, 4] = 0.2
    obs[:, 6] = 0
    obs[:, -2:] = g[[1, 1, 2, 2, 4, 4], :2].flip(1)
    return PhysicalGrid(ids, rows, off, obs, g)


def test_compact_transfer_recovery_query_order_and_repeated_graph_conflicts():
    grid = _grid()
    ids = np.array([3, 4, 3, 3])
    rows = np.array([[3, 7], [7, 5], [7, 3], [1, 7]])
    obs, g, off = grid.pairs(ids, rows, return_off=True)
    np.testing.assert_array_equal(off, [0, 2, 2, 4, 6])
    np.testing.assert_array_equal(grid.pair_offsets(ids, rows), off)
    assert torch.equal(g[1], grid.global_scores[[3, 0]])
    assert torch.equal(obs[2:4], obs[:2].flip(1))
    recovered = PhysicalGrid.from_pairs(ids, rows, off, obs, g)
    assert len(recovered.rows) == 5
    assert all(torch.equal(x, y) for x, y in zip(recovered.pairs(ids, rows), (obs, g), strict=True))
    for values in (obs[2], g[2]):
        values[0, 1] += 1
        with pytest.raises(ValueError, match="Conflicting"):
            PhysicalGrid.from_pairs(ids, rows, off, obs, g)
        values[0, 1] -= 1
    with pytest.raises(ValueError, match="Missing"):
        grid.pairs([4], [[7, 1]])
    with pytest.raises(ValueError, match="integer"):
        grid.pairs([3], [[0.2, 3.0]])
    with pytest.raises(ValueError, match="Repeated"):
        PhysicalGrid([3, 3], [1, 1], [0, 2, 4], obs[:4, 0], g[:2, 0])
    with pytest.raises(ValueError, match="inconsistent"):
        PhysicalGrid(grid.scan_ids, grid.rows, grid.off, grid.obs, grid.global_scores + 1)


def test_formula_tiles_never_compare_different_scans_or_formulas():
    ids = np.array([9, 8, 9, 8, 9, 9, 9, 8, 9])
    rows = np.array([4, 2, 1, 1, 7, 2, 1, 3, 5])
    formula = np.array(["A", "B", "A", "B", "A", "B", "A", "B", "A"])
    batches = list(within_formula_pairs(ids, rows, formula, max_votes=2))
    assert max(len(x) for x, _ in batches) == 2
    result = [(int(s), *pair) for x, y in batches for s, pair in zip(x, y, strict=True)]
    assert result == [
        (8, 2, 1),
        (8, 2, 3),
        (8, 1, 3),
        (9, 4, 1),
        (9, 4, 7),
        (9, 4, 5),
        (9, 1, 7),
        (9, 1, 5),
        (9, 7, 5),
    ]
    formula[6] = "B"
    with pytest.raises(ValueError, match="two different"):
        list(within_formula_pairs(ids, rows, formula))
    assert not list(within_formula_pairs(ids[:2], rows[:2], formula[:2]))


def test_ordinal_weights_ties_duplicate_masses_and_empty_selection():
    sp = SimpleNamespace(
        mz=np.r_[0.1, 2, 2, 2, np.arange(4.0, 52.0), 500.0, 9],
        w=np.r_[0.1, 0.0, 1.0, 1.0, np.ones(48), 1.0, 1.0],
        off=np.array([0, 53, 54]),
        kept=np.ones(2, bool),
        precursor_mz=np.array([500.0, 10.0]),
        check=lambda ids: None,
    )
    off, slots = live.peak_ordinals(sp, np.array([0, 1, 0]))
    np.testing.assert_array_equal(off, [0, 48, 48, 96])
    np.testing.assert_array_equal(slots, np.tile(np.arange(2, 50), 2))


def test_prefetch_uses_bounded_host_workers_and_restores_input_order(monkeypatch):
    main = threading.get_ident()
    seen = set()
    second_started = threading.Event()

    def prepare(ms, spectra, rows, ids):
        seen.add(threading.get_ident())
        if ids[0] == 0:
            assert second_started.wait(timeout=2)
        if ids[0] == 1:
            second_started.set()
        return int(rows[0])

    monkeypatch.setattr(live, "grant", lambda: 3)
    monkeypatch.setattr(live, "pack_mol_scan_host", prepare)
    ids = np.arange(6)
    chunks = [(i, i + 1) for i in ids]
    batches = list(live._prefetch(object(), None, ids, ids + 100, chunks, workers=16))
    assert batches == [(i, i + 1, i + 100) for i in ids]
    assert main not in seen and len(seen) == 2
    seen.clear()
    monkeypatch.setattr(live, "grant", lambda: 1)
    assert batches == list(live._prefetch(object(), None, ids, ids + 100, chunks, workers=16))
    assert seen == {main}


def test_graph_major_packing_preserves_cross_scan_identity(toy_world):
    store, sp = toy_world["ms"], toy_world["packed"]
    ids = np.array([b.scan_ids[0] for b in toy_world["bags"][:2]])
    rows = np.array([[3, 1], [1, 3]])
    model = _make_joint_model(len(toy_world["adducts"])).eval().forward_model
    normal = live.score_unique(model, store, sp, ids, rows, "cpu")
    grouped = live.score_unique(model, store, sp, ids, rows, "cpu", graph_first=True)
    np.testing.assert_array_equal(grouped.rows, [1, 1, 3, 3])
    np.testing.assert_array_equal(grouped.scan_ids, np.tile(np.sort(ids), 2))
    a, b = normal.pairs(ids, rows), grouped.pairs(ids, rows)
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y)


def test_forward_extract_matches_original_fields_on_the_same_output(toy_world, monkeypatch):
    assert GLOBAL_CHANNELS == reference.GLOBAL_CHANNELS and OBS_CHANNELS == reference.OBS_CHANNELS
    store, sp = toy_world["ms"], toy_world["packed"]
    ids = np.array([b.scan_ids[0] for b in toy_world["bags"][:2]])
    rows = np.array([[1, 3], [0, 4]])
    model = _make_joint_model(len(toy_world["adducts"])).eval().forward_model
    observed = observations(sp, ids)
    old_slots = peak_slots(sp, ids, observed)
    off, slots = live.peak_ordinals(sp, ids)
    np.testing.assert_array_equal(off, observed.off)
    np.testing.assert_array_equal(slots, old_slots)
    raw, g = reference.score_queries(model, store, sp, ids, rows, observed, torch.device("cpu"))
    seen = []
    old = live.score_bag_candidates_differentiable

    def observe(model, batch, matching, **kwargs):
        seen.append(int(batch["spec_valid"].sum()))
        return old(model, batch, matching, **kwargs)

    monkeypatch.setattr(live, "score_bag_candidates_differentiable", observe)
    grid = live.score_unique(model, store, sp, np.repeat(ids, 2), np.repeat(rows, 2, axis=0), "cpu")
    assert seen == [4]
    a, b = grid.pairs(ids, rows)
    np.testing.assert_array_equal(a.numpy(), raw)
    np.testing.assert_array_equal(b.numpy(), g)
    model.train()
    with pytest.raises(ValueError, match="frozen"):
        live.score_unique(model, store, sp, ids, rows, "cpu")


def test_singleton_odd_group_direct_forward_has_order_checks(toy_world):
    store, sp = toy_world["ms"], toy_world["packed"]
    sid = int(toy_world["bags"][0].scan_ids[0])
    ids, rows = unique_instances([sid, sid], [[1, 2], [3, 1]])
    assert rows.tolist() == [1, 2, 3]
    off, slots = live.peak_ordinals(sp, ids)
    host = live.pack_mol_scan_host(store, sp, rows, ids)
    batch, matching, meta = live.materialize_host_batch_to_device(host, torch.device("cpu"))
    model = _make_joint_model(len(toy_world["adducts"])).eval().forward_model
    with torch.no_grad():
        result = live.score_bag_candidates_differentiable(
            model,
            batch,
            matching,
            edges=meta["edges_cap"],
            hits=4,
            identical_numerics=False,
            return_pred_ions=False,
        )
    opts = dict(scan_ids=ids, rows=rows, off=off, slots=slots)
    grid = PhysicalGrid.from_forward(result, host, **opts)
    assert len(grid.rows) == 3
    with pytest.raises(ValueError, match="Molecule order"):
        PhysicalGrid.from_forward(result, meta, **opts)
    with pytest.raises(ValueError, match="Molecule order"):
        PhysicalGrid.from_forward(result, host, **(opts | dict(rows=rows[::-1])))
    with pytest.raises(ValueError, match="Acquisition order"):
        PhysicalGrid.from_forward(result, host, **(opts | dict(scan_ids=ids + 1)))
    with pytest.raises(ValueError, match="ordinals"):
        PhysicalGrid.from_forward(result, host, **(opts | dict(slots=slots + 999)))
    bad = result | {"obs_attrib_6": result["obs_attrib_6"][:, :5]}
    with pytest.raises(ValueError, match="misaligned"):
        PhysicalGrid.from_forward(bad, host, **opts)


def test_signed_reader_keeps_attribution_and_reuses_reversed_votes():
    grid = _grid()
    reader = ResponseReader(16, width=8, layers=1).eval()
    norm = (torch.zeros(16), torch.ones(16))
    q = torch.randn(2, 8)
    ids = np.array([3, 4, 3, 3])
    rows = np.array([[1, 7], [7, 5], [7, 1], [1, 7]])
    ctx = torch.cat([q, q, q])
    off = np.array([0, 2, 2, 4, 6])
    model = PhysicalResponse(grid, reader, norm, ids, off, ctx, amp_dtype=None, batch_size=2)
    calls = []
    with reader.register_forward_pre_hook(lambda mod, inputs: calls.append(len(inputs[0]))):
        response = model.score(ids, rows)
    assert calls == [2]
    for v in response:
        assert torch.equal(v[0], -v[2]) and torch.equal(v[0], v[3])
        assert not v[1].any()
    assert torch.equal(response.margin, response.contributions.sum(-1))
    assert not response.contributions[:, 2:].any()
    assert model.score(ids[:0], rows[:0]).direction.shape == (0, 48)
    assert sum(len(scan) for scan, _, _ in model.within_formula([0, 0, 0, 0, 0], max_votes=2)) == 4
    ctx[2, 0] += 1
    with pytest.raises(ValueError, match="Conflicting"):
        PhysicalResponse(grid, reader, norm, ids, off, ctx)
