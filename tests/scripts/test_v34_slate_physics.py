"""Authenticated projection and exact preservation of ordered scan–graph evidence."""

import json

import numpy as np
import pytest

from scripts.v34 import slate_physics as p


def fixture():
    # Scans 3,4,5 have two, zero, one selected peaks respectively. Same drawing on distinct scans.
    d = dict(
        scan_ids=np.array([3, 3, 3, 4, 4, 4, 5]),
        rows=np.array([1, 2, 7, 2, 3, 4, 2]),
        off=np.array([0, 2, 4, 6, 6, 6, 6, 7]),
        reuse=np.array([1, -1, 0, 2, -1, 3, -1]),
    )
    scores = np.arange(28, dtype=np.float32).reshape(7, 4)
    obs = np.arange(112, dtype=np.float32).reshape(7, 16)
    obs[:, 6] = 0
    obs[:, -2:] = scores[[0, 0, 1, 1, 2, 2, 6], 1::-1]
    old = dict(
        scan_ids=np.array([3, 4, 3]),
        rows=np.array([[7, 1], [2, 4], [1, 7]]),
        off=np.array([0, 2, 2, 4]),
        obs=obs[[[4, 0], [5, 1], [0, 4], [1, 5]]],
    )
    old["global"] = scores[[[2, 0], [3, 5], [0, 2]]]
    new = dict(
        scan_ids=np.array([3, 4, 5]),
        rows=np.array([2, 3, 2]),
        off=np.array([0, 2, 2, 3]),
        obs=obs[[2, 3, 6]],
    )
    new["global"] = scores[[1, 4, 6]]
    out = {"obs": np.empty_like(obs), "global": np.empty_like(scores)}
    return d, old, new, out, obs, scores


def test_merge_archived_reversals_and_new_instances_with_empty_and_repeated_scans():
    d, old, new, out, obs, scores = fixture()
    p.merge(d, old, new, out)
    np.testing.assert_array_equal(out["obs"], obs)
    np.testing.assert_array_equal(out["global"], scores)
    p.verify(d, old, out)
    old["obs"][-1, 0, 8] += 1
    with pytest.raises(ValueError, match="archived"):
        p.verify(d, old, out)


@pytest.mark.parametrize(
    "field,index,value", [("reuse", 2, -1), ("reuse", 0, 0), ("rows", 1, 1), ("off", 4, 7)]
)
def test_fail_closed_on_projection_drift(field, index, value):
    d, old, *_ = fixture()
    d[field][index] = value
    with pytest.raises(ValueError):
        p.plan(d, old)


def test_grouped_per_graph_restores_original_centroid_order():
    d, old, new, out, obs, scores = fixture()
    grouped = dict(
        graph_first=True,
        scan_ids=new["scan_ids"][[0, 2, 1]],
        rows=new["rows"][[0, 2, 1]],
        off=np.array([0, 2, 3, 3]),
        obs=new["obs"],
    )
    grouped["global"] = new["global"][[0, 2, 1]]
    p.merge(d, old, grouped, out)
    np.testing.assert_array_equal(out["obs"], obs)
    np.testing.assert_array_equal(out["global"], scores)


def test_reject_wrong_new_axis_or_broadcast_and_broken_support_flags():
    d, old, new, out, *_ = fixture()
    with pytest.raises(ValueError, match="misaligned"):
        p.merge(d, old, dict(new, rows=new["rows"][::-1] + 1), out)
    p.merge(d, old, new, out)
    for col in (6, 14):
        out["obs"][-1, col] += 1
        with pytest.raises(ValueError, match="channels"):
            p.verify(d, old, out)
        out["obs"][-1, col] -= 1


def test_receipt_binds_projection_and_both_physical_tensors(tmp_path):
    *_, obs, scores = fixture()
    meta = dict(
        schema=p.SCHEMA,
        projection="fixed",
        training=p.TRAINING,
        archive=p.ARCHIVE,
        forward=p.FORWARD,
        obs_channels=p.OBS,
        global_channels=p.GLOBAL,
        allow_promotion=False,
        instances=len(scores),
        observed=len(obs),
        files={},
        shapes={},
        dtypes={},
    )
    for name, a in (("global.npy", scores), ("obs.npy", obs)):
        np.save(tmp_path / name, a)
        meta["files"][name] = p.digest(tmp_path / name)
        meta["shapes"][name] = list(a.shape)
        meta["dtypes"][name] = str(a.dtype)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(meta))
    sha = p.digest(receipt)
    np.testing.assert_array_equal(p.load(sha, "fixed", tmp_path)["global"], scores)
    with pytest.raises(ValueError, match="projection"):
        p.load(sha, "other", tmp_path)
    np.save(tmp_path / "obs.npy", obs[::-1])
    with pytest.raises(ValueError, match="changed obs"):
        p.load(sha, "fixed", tmp_path)


def test_slot_check_restores_repeated_candidates_and_empty_acquisitions():
    from scripts.v34.slate_physics_check import check_slots

    d = dict(
        scan_ids=np.array([0, 0, 1, 1]),
        rows=np.array([2, 5, 2, 5]),
        mol_rows=np.array([5, 2]),
        slot_off=np.array([0, 2, 4]),
        owner=np.array([0, 0]),
        scan_owner=np.array([0, 0]),
        slot_instance=np.array([1, 3, 0, 2]),
        off=np.array([0, 1, 2, 2, 2]),
    )
    obs = np.zeros((2, 16), np.float32)
    obs[:, 7] = 0.8
    assert check_slots(d, obs) == dict(scans=2, slots=2, max_weight_spread=0.0)
    obs[1, 7] += 0.1
    with pytest.raises(ValueError, match="weights"):
        check_slots(d, obs)
    d["slot_instance"][0] = 0
    with pytest.raises(ValueError, match="expansion"):
        check_slots(d, obs)


def test_domains_correct_only_affected_scans_and_reconstruct_graph_major_order():
    from types import SimpleNamespace

    from scripts.v34 import slate_physics_domains as domains

    d = dict(
        scan_ids=np.repeat(np.arange(3), 2),
        rows=np.tile([4, 7], 3),
        mol_rows=np.array([4, 7]),
        slot_off=np.array([0, 3, 6]),
        owner=np.array([0, 0]),
        scan_owner=np.zeros(3, dtype=int),
        slot_instance=np.array([0, 2, 4, 1, 3, 5]),
        off=np.array([0, 1, 2, 4, 6, 6, 6]),
    )
    changed = np.array([False, True, True])
    obs = np.zeros((6, 16), np.float32)
    obs[:, 4] = 0.2
    obs[:, 7] = 1
    old = {"obs": obs, "global": np.zeros((6, 4), np.float32)}
    new = {k: a.copy() for k, a in old.items()}
    g = np.zeros((4, 4), np.float32)
    g[:, 0] = [3, 5, 4, 6]
    values = obs[2:].copy()
    values[:, 15] = [3, 3, 4, 4]

    def tensor(a):
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: a))

    fresh = SimpleNamespace(
        scan_ids=np.array([1, 2, 1, 2]),
        rows=np.array([4, 4, 7, 7]),
        off=np.array([0, 2, 2, 4, 4]),
        obs=tensor(values),
        global_scores=tensor(g),
    )
    domains.patch(d, changed, fresh, new)
    assert domains.verify(d, changed, old, new)["changed_likelihoods"] == 4
    np.testing.assert_array_equal(new["global"][:, 0], [0, 0, 3, 4, 5, 6])
    new["obs"][0, 3] = -0.0
    with pytest.raises(ValueError, match="observed change"):
        domains.verify(d, changed, old, new)
