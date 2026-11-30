import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_e2s_kpack import packed, ragged_of, setup  # noqa: F401
from test_forward import _shape

from casmi.chem import ELEMENTS
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import N_PEAK_FEATURES
from scripts.specworld.profile_fragment_reader import ProfileShape
from scripts.specworld.train_fragment_reader import (
    OWNERS,
    WIDTH,
    Feed,
    auditions,
    pack_owners,
    plateau_roles,
    prefetch,
    require_live_profile,
)


def test_quarter_plateau_reserves_complete_components():
    components = np.array(["abc", "abc", "def", "ghi", "ghi", "jkl"])
    held = plateau_roles(components, target=3)
    assert held.sum() == 3
    assert held[0] == held[1] and held[3] == held[4]
    np.testing.assert_array_equal(held, plateau_roles(components[::-1], target=3)[::-1])


def test_quarter_auditions_rotate_and_deduplicate_source_keys():
    offsets = np.array([0, 7, 8, 8])
    flags = np.array([1, 1, 1, 1, 3, 2, 4, 4], dtype=np.uint8)
    veto = np.array([False, True, False, False, False, False, False, False])
    owner = np.array([0, 1, 2])
    first = auditions(offsets, flags, 0, owner, veto)
    later = auditions(offsets, flags, 1, owner, veto)
    np.testing.assert_array_equal(first[0], [0, 2, 4, 5, 6, -1])
    np.testing.assert_array_equal(later[0], [3, 4, 5, 6, -1, -1])
    np.testing.assert_array_equal(later[1], [7, -1, -1, -1, -1, -1])
    assert (later[2] == -1).all()


def test_quarter_batches_keep_oversized_owner_whole():
    cost = np.array([[3, 1], [2, 3], [1, 4], [8, 3], [1, 1], [3, 3]])
    np.testing.assert_array_equal(pack_owners(cost, np.array([5, 5])), [2, 3, 4, 6])


def test_quarter_admission_requires_bound_busy_and_epoch_speed(tmp_path):
    path = tmp_path / "profile.json"
    report = {"fit_manifest": {"id": 1}, "profile": True, "plan": {"steps": 4800},
              "warm": {"warm_wall_ms_per_step": 30., "warm_gpu_busy_pct": 74.}}
    path.write_text(json.dumps(report))
    require_live_profile(path, {"id": 1})
    with pytest.raises(ValueError, match="another drawing"):
        require_live_profile(path, {"id": 2})
    report["warm"]["warm_gpu_busy_pct"] = 69.
    path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="69.0% warm GPU"):
        require_live_profile(path, {"id": 1})


def test_quarter_collation_keeps_all_right_scans_and_masks_exact_donor(packed):  # noqa: F811
    store, raw = packed
    bank = PackedSpectra.build(raw, max_peaks=64, features=True)
    fake = [(0, [0, 1, 3, 6]), (1, [0, 1]), (2, [0, 1, 3, 6])]
    shape = ragged_of(replace(_shape(store, raw, fake), peak_feats=N_PEAK_FEATURES), store, bank, fake)
    spec = ProfileShape(shape, OWNERS, WIDTH, 1, 4, with_source_flags=True)
    keys = np.array(["A" * 14, "B" * 14])
    draws = SimpleNamespace(store=store, qids=np.array([17, 23]), truth_rows=np.array([0, 1]),
                            proposal_rows=np.array([1, 2]), flags=np.array([1, 6], np.uint8),
                            proposal_keys=np.array([keys[1], "C" * 14], dtype="S14"))
    ann = np.ones((len(bank.mz), 2 * len(ELEMENTS) + 1), np.float32)
    acqs = SimpleNamespace(spectra=bank, annotations=ann, right_offsets=np.array([0, 2, 3]),
                           right_scans=np.array([0, 1, 3]), wrong_offsets=np.array([0, 2, 3]),
                           wrong_scans=np.array([3, 6, 1]), donor_keys=keys[::-1], donor_qids=draws.qids[::-1])
    feed = Feed(draws, acqs, keys, np.array([False, False]), (spec,))
    _, owners, (buf,) = feed.collate(feed.stage((0, np.array([0]), np.array([[0, 1]]), False, True)), False)
    values = spec.views(buf)
    assert owners == 1
    assert values["n"].tolist() == [3, 10]
    assert values["wrong_valid"][0, :3].tolist() == [True, False, True]
    assert values["source_flags"][0, :3].tolist() == [0, 1, 6]
    assert [(values["cell_right"] == i).sum().item() for i in range(3)] == [2, 2, 2]
    assert [(values["cell_wrong"] == i).sum().item() for i in range(3)] == [2, 0, 2]


def test_prefetch_stages_ahead_and_yields_every_tile_in_order():
    staged, lock = [], threading.Lock()

    class Fake:
        def stage(self, desc):
            with lock:
                staged.append(desc)
            return desc, desc * 10

        def collate(self, item, pin):
            desc, value = item
            assert pin and desc in staged
            return value

    with ThreadPoolExecutor(3) as pool:
        stream = prefetch(Fake(), range(40), pool, depth=4, ahead=5)
        assert next(stream) == 0
        assert [0, *stream] == [10 * i for i in range(40)]
    assert sorted(staged) == list(range(40))


def test_anchored_collation_reads_each_instance_from_the_anchor_layout(packed):  # noqa: F811
    from scripts.specworld.anchor_fragment_reader import expand

    store, raw = packed
    bank = PackedSpectra.build(raw, max_peaks=64, features=True)
    fake = [(0, [0, 1, 3, 6]), (1, [0, 1]), (2, [0, 1, 3, 6])]
    shape = ragged_of(replace(_shape(store, raw, fake), peak_feats=N_PEAK_FEATURES), store, bank, fake)
    spec = ProfileShape(shape, OWNERS, WIDTH, 1, 4, with_source_flags=True, anchored=True)
    keys = np.array(["A" * 14, "B" * 14])
    draws = SimpleNamespace(store=store, qids=np.array([17, 23]), truth_rows=np.array([0, 1]),
                            offsets=np.array([0, 2, 2]), proposal_rows=np.array([1, 2]),
                            flags=np.array([1, 6], np.uint8), proposal_keys=np.array([keys[1], "C" * 14], dtype="S14"))
    ann = np.ones((len(bank.mz), 2 * len(ELEMENTS) + 1), np.float32)
    acqs = SimpleNamespace(spectra=bank, annotations=ann, right_offsets=np.array([0, 2, 3]),
                           right_scans=np.array([0, 1, 3]), wrong_offsets=np.array([0, 2, 3]),
                           wrong_scans=np.array([3, 6, 1]), donor_keys=keys[::-1], donor_qids=draws.qids[::-1])
    # Owner 0: three candidates of four slots; owner 1: its truth alone, of two slots.
    anchor = np.arange(14, dtype=np.float32)
    feed = Feed(draws, acqs, keys, np.array([False, False]), (spec,), anchor=anchor)
    _, _, (buf,) = feed.collate(feed.stage((0, np.array([0]), np.array([[0, 1]]), False, True)), False)
    values = spec.views(buf)
    # The proposal sharing the donor's key loses its wrong slots (anchor rows 6, 7).
    assert values["anchor"][:10].tolist() == [0, 1, 2, 3, 4, 5, 8, 9, 10, 11]
    assert (values["anchor"][10:] == 0).all()
    mol, scan, at = expand(np.array([0, 1]), draws.truth_rows, draws.offsets, draws.proposal_rows,
                           acqs.right_offsets, acqs.right_scans, acqs.wrong_offsets, acqs.wrong_scans, feed.owner_off)
    assert at.tolist() == list(range(14))
    assert mol.tolist() == [0] * 4 + [1] * 4 + [2] * 4 + [1] * 2
    assert scan.tolist() == [0, 1, 3, 6] * 3 + [3, 1]


def test_near_proposals_sample_distinct_admissible_rivals_in_bank_order():
    from scripts.specworld.train_residual_fragment_reader import near_proposals

    offsets = np.array([0, 6, 8, 8])
    veto = np.zeros(8, bool)
    veto[2] = True
    owners = np.array([0, 1, 2])
    first = near_proposals(offsets, owners, 3, veto, 1)
    np.testing.assert_array_equal(first, near_proposals(offsets, owners, 3, veto, 1))
    row = first[0]
    assert (np.diff(row) > 0).all() and 2 not in row and row.min() >= 0 and row.max() < 6
    np.testing.assert_array_equal(first[1], [6, 7, -1])
    assert (first[2] == -1).all()
    seen = {tuple(near_proposals(offsets, owners, 3, veto, seed)[0]) for seed in range(40)}
    assert len(seen) > 1 and all(2 not in s for s in seen)


def test_owner_tiler_handles_empty_capacity_tier(monkeypatch):
    from scripts.specworld import train_fragment_reader

    feed = Feed.__new__(Feed)
    feed.base = np.array([5, 5])
    feed.wrong = np.zeros(3, dtype=bool)
    feed.draws, feed.acqs = None, None
    feed.specs = (SimpleNamespace(owners=3), SimpleNamespace(owners=3))
    owners = np.array([0, 1, 2])
    proposals = np.arange(3).reshape(-1, 1)
    for cap, expected_tier in ((2, 0), (8, 1)):
        monkeypatch.setattr(train_fragment_reader, "owner_costs", lambda *args, cap=cap: np.full((3, 2), cap))
        tiles = feed.tiles(owners, proposals, 0, validate=False)
        assert {tier for tier, *_ in tiles} == {expected_tier}
        assert sorted(q for _, rows, *_ in tiles for q in rows) == owners.tolist()
