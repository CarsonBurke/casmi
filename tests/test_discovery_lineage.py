import numpy as np
import pytest

from scripts.discovery.lineage_core import filtered_index, nearest, occupied, same_context


@pytest.mark.slow(reason="cold Numba compilation of the exact blocked Tanimoto kernel")
def test_exact_threshold_parallel_slabs():
    left = np.zeros((3, 32), np.uint64)
    right = np.zeros((513, 32), np.uint64)
    left[0, 0], left[1, -1], left[2, 31] = 2**20 - 1, 2**64 - 1, 11
    right[:, 0] = 2**12 - 1
    right[511, 0] = 2**13 - 1
    right[-1] = left[-1]
    roles = np.zeros((4, len(right)), bool)
    roles[0] = True
    roles[1, 512] = True
    roles[2, 5] = True
    peak, blocked = nearest(left, right, roles)
    inter = np.bitwise_count(left[:, None] & right[None]).sum(-1)
    union = np.bitwise_count(left[:, None] | right[None]).sum(-1)
    expected = np.stack([(inter / union)[:, mask].max(axis=1, initial=0) for mask in roles])
    np.testing.assert_allclose(peak, expected)
    np.testing.assert_array_equal(blocked, np.max(inter / union, axis=0) >= 0.65)
    assert blocked.sum() == 2


def test_unknown_owner_never_silent():
    empty = np.zeros((1, 32), np.uint64)
    with pytest.raises(ValueError, match="unknown fingerprint"):
        nearest(empty, empty, np.ones((1, 1), bool))


def test_capacity_skips_before_slot_comparison():
    ids = np.array([[1, 3, 4, 0, -1, 2], [2, 0, 1, -1, -1, -1]])
    scores = np.arange(24, dtype=np.float32).reshape(*ids.shape, 2)
    owners, v = occupied(ids, scores, np.array([7, 0, 1, 129, 128]), 128)
    np.testing.assert_array_equal(owners, [[4, 0, 2, -1], [2, 0, -1, -1]])
    np.testing.assert_array_equal(v[0, :3], scores[0, [2, 3, 5]])
    changed = v.copy()
    changed[0, 0, 0] = np.nextafter(changed[0, 0, 0], np.float32(20))
    assert same_context((owners, v), (owners, changed)).tolist() == [False, True]


def test_filtered_posting_keeps_tie_order_and_empty_bins():
    index = (np.array([0, 0, 2, 3, 4]), np.array([1, 0, 1, 2]), np.arange(4), np.arange(4), np.ones(6))
    actual = filtered_index(index * 2, np.array([True, False, True]))
    for at in (0, 5):
        np.testing.assert_array_equal(actual[at], [0, 0, 1, 1, 2])
        np.testing.assert_array_equal(actual[at + 1], [0, 2])
        np.testing.assert_array_equal(actual[at + 2], [1, 3])
        np.testing.assert_array_equal(actual[at + 4], [1, 1, 0, 0, 1, 1])
    assert index[4].all()


def test_prior_heavy_composition_and_unknowns():
    import polars as pl

    from scripts.discovery.lineage_prior import OTHER, UNRESOLVED, Scaffolds, heavy

    forms = pl.Series(["C13H15O3+", "C13H14O3", "C2Hg", "C2H4", "C2H2K-"])
    assert heavy(forms).to_list() == ["C13O3", "C13O3", "C2Hg", "C2", "C2K"]
    store = object.__new__(Scaffolds)
    store.labels = pl.Series(["C1CO1", "C1COC1"])
    store.codes = np.arange(2, dtype=np.int16)
    assert store.classify(pl.Series(["C1CO1", None, "", "C1COC1", "C1CCC1"])).tolist() == [
        0,
        UNRESOLVED,
        OTHER,
        1,
        OTHER,
    ]


def test_exclusion_map_cannot_restore_training_owner():
    from scripts.discovery.lineage_report import validate_roles

    roles = dict(train=np.array([False, True]), donor_near=np.ones(2, bool), donor_strict=np.ones(2, bool))
    with pytest.raises(ValueError, match="donor eligibility"):
        validate_roles(roles, dict.fromkeys(roles, 2))
    roles["donor_strict"] = roles["train"].copy()
    validate_roles(roles, dict.fromkeys(roles, 2))
    with pytest.raises(ValueError, match="incomplete roles"):
        validate_roles(roles, {"train": 2})


@pytest.mark.slow(reason="compile the frozen order-independent key index on first call")
def test_database_mapping_uses_physical_keys_not_position():
    from scripts.discovery.lineage_topology import simulation_lookup

    base = np.array([b"A" * 14, b"B" * 14, b"C" * 14, b"D" * 14], dtype="S14")
    np.testing.assert_array_equal(simulation_lookup(base, base[[2, 0, 3]]), [1, -1, 0, 2])


def test_release_rejects_tampered_array_and_receipt(monkeypatch, tmp_path):
    from casmi import receipt
    from scripts.discovery import lineage_report

    monkeypatch.setattr(lineage_report, "ROOT", tmp_path)
    arrays, meta = tmp_path / "role.npz", tmp_path / "role.json"
    np.savez_compressed(arrays, train=np.array([True, False]))
    receipt.write(meta, {"arrays": receipt.file_digest(arrays)})
    digest = receipt.file_digest(meta)["sha256"]
    _, role = lineage_report.load("role", digest)
    assert role["train"].tolist() == [True, False]
    role.close()
    np.savez_compressed(arrays, train=np.array([False, True]))
    with pytest.raises(ValueError):
        lineage_report.load("role", digest)
    receipt.write(meta, {"arrays": receipt.file_digest(arrays)})
    with pytest.raises(ValueError):
        lineage_report.load("role", digest)
