import numpy as np
import pytest

from casmi import receipt
from scripts.iso_rag import topology_w1_full as full


def _columns(site_keys, ion_keys, masks, candidates=4):
    masks = np.asarray(masks, dtype=np.int64)
    return {
        "site_keys": np.asarray(site_keys, dtype=np.int64),
        "mcs_core": masks,
        "mcs_modified": np.zeros_like(masks),
        "ion_keys": np.asarray(ion_keys, dtype=np.int64),
        "ion": np.tile([[.5, 0., 0.]], (len(ion_keys), 1)).astype(np.float32),
        "exact_scan_score": np.zeros(candidates, dtype=np.float32),
        "exact_scan_valid": np.zeros(candidates, dtype=bool),
    }


def test_w1_shards_keep_acquisition_variants_and_global_offsets():
    groups = [np.array(x) for x in ([10, 12], [11], [13], [14], [15], [16, 17], [18])]
    parts = [full.partition(groups, i)[0] for i in range(full.SHARDS)]
    assert [(x["group_start"], x["group_stop"]) for x in parts] == [(0, 2), (2, 4), (4, 6), (6, 7)]
    assert parts[0]["bag_ids"] == [10, 12, 11]
    assert parts[2]["bag_ids"] == [15, 16, 17]
    assert sorted(bag for x in parts for bag in x["bag_ids"]) == list(range(10, 19))


def test_w1_replay_verifies_shard_receipts_and_bag_ownership(tmp_path):
    candidates = np.array([[10, 800], [11, 72], [12, 800], [13, 90]])
    partition = {"index": 0, "shard_count": 4, "group_start": 0, "group_stop": 1, "bag_ids": [10, 12]}
    inputs = {"base": {"sha256": "base", "bytes": 1}, "origin": {"sha256": "origin", "bytes": 1}}
    arrays = _columns([[0, 24], [2, 0]], [[10, 100, 3, 24], [12, 101, 3, 0]], [[14, 0], [21, 0]])
    config = {
        "lane": full.LANE, "sampled_bags": 2, "sampled_acquisitions": 1, "native_candidates": len(candidates),
        "bag_probe_cap": full.BAG_PROBE_CAP, "pair_cap": full.PAIR_CAP, "minimum_tanimoto": full.MIN_TANIMOTO,
        "exact_scan_valid": 0, "site_count": 2, "ion_count": 2,
    }

    def save():
        manifest = {
            "format": full.SHARD_FORMAT, "partition": partition, "config": config,
            "base_sha256": "base", "inputs": inputs, "outputs": full._columns(tmp_path, arrays),
        }
        receipt.write(tmp_path / "manifest.json", manifest)

    save()
    _, opened = full._load_shard(tmp_path, partition, inputs, candidates)
    np.testing.assert_array_equal(opened["mcs_core"], arrays["mcs_core"])
    with pytest.raises(ValueError, match="parent and partition"):
        full._load_shard(tmp_path, {**partition, "index": 1}, inputs, candidates)
    np.save(tmp_path / "site_keys.npy", arrays["site_keys"][1:])
    with pytest.raises(ValueError, match="array changed"):
        full._load_shard(tmp_path, partition, inputs, candidates)

    arrays["site_keys"][0, 0] = 1
    save()
    with pytest.raises(ValueError, match="outside its copy-qualified"):
        full._load_shard(tmp_path, partition, inputs, candidates)
    arrays["site_keys"][0, 0] = 0
    arrays["ion_keys"][0, 0] = 11
    save()
    with pytest.raises(ValueError, match="outside its copy-qualified"):
        full._load_shard(tmp_path, partition, inputs, candidates)
    arrays["ion_keys"][0, 0] = 10
    arrays["exact_scan_valid"][0] = True
    save()
    with pytest.raises(ValueError, match="must withhold"):
        full._load_shard(tmp_path, partition, inputs, candidates)


def test_w1_merge_sorts_matching_arrays_and_rejects_duplicate_keys():
    a = _columns([[0, 24], [2, 0]], [[10, 100, 3, 24], [12, 101, 3, 0]], [[14, 0], [21, 0]])
    b = _columns([[1, 0], [3, 24]], [[11, 100, 3, 0], [13, 101, 3, 24]], [[32, 0], [41, 0]])
    merged = full._merge_columns([a, b], candidates=4)
    np.testing.assert_array_equal(merged["site_keys"], [[0, 24], [1, 0], [2, 0], [3, 24]])
    np.testing.assert_array_equal(merged["mcs_core"][:, 0], [14, 32, 21, 41])
    np.testing.assert_array_equal(merged["ion_keys"][:, 0], [10, 11, 12, 13])
    assert not merged["exact_scan_valid"].any() and not merged["exact_scan_score"].any()
    with pytest.raises(ValueError, match="unique"):
        full._merge_columns([a, a], candidates=4)
