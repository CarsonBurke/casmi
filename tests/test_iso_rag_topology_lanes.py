from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.iso_rag import topology_lanes as lanes


def test_acquisition_variants_share_certified_candidate_donor_slots():
    bags = pl.DataFrame({"bag_id": [3, 7], "spectra": [[5, 9], [5, 9]]})
    groups = lanes.acquisition_groups(bags, None)
    assert [g.tolist() for g in groups] == [[3, 7]]
    keys = np.array([[3, 10], [3, 11], [7, 10], [7, 13]], dtype=np.int64)
    tan = np.zeros((4, 25, 1), np.float32)
    tan[:, 24, 0] = [.8, .5, .8, .9]
    flash = np.zeros((2, 25), np.float32)
    flash[:, 24] = 1
    present = flash != 0
    physical = np.where(present, 91, -1)
    literal = np.zeros((4, 25), bool)
    ok = np.ones(4, bool)
    selected, report = lanes.nominate_groups(
        groups, bags["bag_id"].to_numpy(), keys, ok, tan, flash, present, literal, physical,
    )
    np.testing.assert_array_equal(selected, [[0, 24], [1, 24], [2, 24], [3, 24]])
    assert report["probe_count"] == 3 and report["projected_probe_count"] == 4
    empty_ok, empty_flash, empty_present = ok.copy(), flash.copy(), present.copy()
    empty_ok[2:] = False
    empty_flash[1] = 0
    empty_present[1] = False
    projected, _ = lanes.nominate_groups(
        groups, bags["bag_id"].to_numpy(), keys, empty_ok, tan, empty_flash, empty_present, literal, physical,
    )
    np.testing.assert_array_equal(projected, [[0, 24], [1, 24]])
    physical[1, 24] = 89
    with pytest.raises(ValueError, match="signed physical donor roster"):
        lanes.nominate_groups(groups, bags["bag_id"].to_numpy(), keys, ok, tan, flash, present, literal, physical)


def test_fit_uses_only_realized_rows_in_registered_updates(monkeypatch):
    monkeypatch.setattr(lanes, "FIT_UPDATES", 1)
    rs = SimpleNamespace(
        ends=np.array([1, 2]), u_off=np.array([0, 2, 3]), u_query=np.array([0, 1]),
        row=np.array([10, 20, 30]), batch=lambda i: (i, i + 1),
    )
    fit = SimpleNamespace(n_bags=2, query_to_bag=np.array([10, 11]), rs=rs)
    val = SimpleNamespace(query_to_bag=np.array([12]))
    monkeypatch.setattr(lanes.torch, "load", lambda *a, **k: (fit, val))
    got = lanes.realized_fit_rows(None, 2, np.array([98]))
    first = np.random.default_rng(lanes.FIT_ORDER_OFFSET).permutation(2)[0]
    expected = np.array([[10, 10], [10, 20]]) if first == 0 else np.array([[11, 30]])
    np.testing.assert_array_equal(got, expected)
    all_keys = np.array([[10, 10], [10, 20], [10, 21], [11, 30]])
    np.testing.assert_array_equal(all_keys[lanes.fit_candidate_mask(all_keys, got)], got)
    with pytest.raises(ValueError, match="validation bag"):
        lanes.realized_fit_rows(None, 2, np.array([10, 11]))


def test_sharded_nomination_preserves_global_donor_rotation():
    groups = [np.array([11]), np.array([29])]
    bags = np.array([11, 29])
    keys = np.array([[b, row] for b in bags for row in range(12)])
    tanimoto = np.full((24, 25, 1), .75, dtype=np.float32)
    flash = np.ones((2, 25), dtype=np.float32)
    present = np.ones_like(flash, dtype=bool)
    literal = np.zeros((24, 25), dtype=bool)
    ok = np.ones(24, dtype=bool)
    physical = np.broadcast_to(np.arange(25), (2, 25))
    arrays = (bags, keys, ok, tanimoto, flash, present, literal, physical)
    expected, _ = lanes.nominate_groups(groups, *arrays)
    left, _ = lanes.nominate_groups(groups[:1], *arrays)
    right, _ = lanes.nominate_groups(groups[1:], *arrays, stratum_offset=1)
    np.testing.assert_array_equal(np.concatenate((left, right)), expected)
    incorrect, _ = lanes.nominate_groups(groups[1:], *arrays)
    assert not np.array_equal(right, incorrect)
