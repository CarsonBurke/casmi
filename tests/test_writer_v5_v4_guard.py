import numpy as np

from casmi.inverse.annotate import formula_counts
from scripts.aligned.build_analog_store_v4_clean import N_CARRIERS
from scripts.aligned.writer_v5_v4_analogs import _owner_peak_indices, _qualify
from scripts.aligned.writer_v5_v4_prior import _formula_mask
from scripts.aligned.writer_v5_v4_roles import _set_mask


def test_guard_vetoes_same_heavy_atoms_even_with_a_different_hydrogen_count():
    index = formula_counts(["C2H6O", "C2H8O", "C2H7N", "C3H8O"])
    formula_ids = np.array([0, 2, 1, 2, 3, -1, len(index)])
    safe, counts = _formula_mask(index, ["C2H6O"], formula_ids)
    assert np.array_equal(safe, [False, True, False, True, True, False, False])
    assert counts["blocked_heavy_formulas"] == 2


def test_analog_slots_skip_shared_roots_and_keep_distinct_metric_keys():
    candidates = np.array([[1, 2, 3, 4], [0, 1, 2, 4]], dtype=np.int32)
    scores = np.arange(16, dtype=np.float32).reshape(2, 4, 2)
    owners = np.array([0, -1], dtype=np.int32)
    keys = np.array([10, 20, 30, 10, 30], dtype=np.uint64)
    roots = np.array([1, 2, 2, 3, 4, 5], dtype=np.int64)
    offsets = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)
    actual, sim = _qualify(candidates, scores, owners, keys, offsets, roots, 3)
    assert np.array_equal(actual, [[2, -1, -1], [0, 1, 2]])
    assert np.array_equal(sim[0, 0], scores[0, 1])
    assert np.array_equal(sim[1], scores[1, :3])


def test_packed_owner_carrier_indices_preserve_query_order():
    offsets = np.arange(1 + 3 * N_CARRIERS, dtype=np.int64)
    prefix, rows = _owner_peak_indices(np.array([2, 0]), offsets)
    assert np.array_equal(prefix, np.arange(1 + 2 * N_CARRIERS))
    assert np.array_equal(rows, np.r_[2 * N_CARRIERS:3 * N_CARRIERS, :N_CARRIERS])


def test_veto_membership_has_no_wraparound_for_missing_ordinals():
    assert np.array_equal(_set_mask(np.array([0, 1, 4, 8]), np.array([8, 1, 8])), [False, True, False, True])
