"""Exact rank geometry, subset invalidation and physical slate edge cases."""

from itertools import combinations

import numpy as np
import pytest
from test_v33_issue_physical import fixture_arrays
from test_v33_issue_physical import parameters as parameters

from scripts.v34 import calibration_geometry as geometry
from scripts.v34 import slate_model as fast


def tape():
    obs, g, off = fixture_arrays()
    # One two-key observation, a three-key observation and a singleton.
    stacked = np.concatenate((obs[:2].transpose(1, 0, 2), obs[2:4].transpose(1, 0, 2), obs[2:4, 0][None]))
    second = stacked.reshape(-1, 16).copy()
    ids = np.array([0, 0, 4, 4, 4, 9])
    rows = np.array([0, 1, 0, 1, 2, 3])
    bounds = np.array([0, 2, 4, 6, 8, 10, 10])
    global_scores = g.reshape(-1, 4)[[0, 1, 2, 3, 2, 0]].copy()
    return ids, rows, bounds, second, global_scores


def test_projection_is_centered_normal_equation_solution_and_cycle_energy_identity():
    rng = np.random.default_rng(111)
    for n in (2, 3, 6, 19):
        starts = np.array([0, n])
        i, j = geometry._edges(starts)
        np.testing.assert_array_equal(np.column_stack((i, j)), list(combinations(range(n), 2)))
        y = rng.normal(size=len(i))
        expected = np.linalg.lstsq(np.eye(n)[i] - np.eye(n)[j], y, rcond=None)[0]
        result = geometry.recover(i, j, y, starts)
        np.testing.assert_allclose(result, expected, atol=2e-14, rtol=0)
        assert abs(result.sum()) < 1e-13
        d = np.zeros((n, n))
        d[i, j] = y
        d[j, i] = -y
        sums = [d[a, b] + d[b, c] + d[c, a] for a, b, c in combinations(range(n), 3)]
        edges = geometry.EdgeCache(b"", starts, i, j, {"test": y})
        stats = geometry.diagnostics(edges, "test")
        assert stats["triangle_rms"] == pytest.approx(np.sqrt(np.mean(np.square(sums))) if sums else 0)


def test_stale_node_projection_cannot_be_reused_for_new_edge_set():
    # A beats B by one, B beats C by two, C beats A by four.
    starts = np.array([0, 3])
    i, j = geometry._edges(starts)
    cache = geometry.EdgeCache(b"", starts, i, j, {"cycle": np.array([1.0, -4.0, 2.0])})
    u = cache.project()["cycle"]
    assert u[0] < u[1]
    only = cache.project(np.array([True, True, False]))["cycle"]
    np.testing.assert_array_equal(only, [0.5, -0.5])
    assert geometry.diagnostics(cache, "cycle")["leaders_contradicted"] == 1
    assert geometry.diagnostics(cache, "cycle")["triangle_rms"] == pytest.approx(7, abs=1e-14)


def test_empty_observations_still_use_global_evidence_and_singletons_center(parameters):
    issuer, _ = parameters
    arrays = (
        np.array([0, 0, 0, 1]),
        np.array([0, 1, 2, 0]),
        np.zeros(5, np.int64),
        np.empty((0, 16), np.float32),
        np.arange(16, dtype=np.float32).reshape(4, 4),
    )
    cache = geometry.EdgeCache.compute(issuer, *arrays)
    compiled = fast.potentials(issuer, *arrays)
    direct = issuer.score(np.empty((0, 2, 16), np.float32), arrays[4][[0, 2]][None], np.array([0, 0]))
    subset = cache.project(np.array([True, False, True, False]))
    for arm, u in cache.project().items():
        assert u[3] == 0
        np.testing.assert_allclose(u, compiled[arm], atol=1e-12, rtol=0)
        assert subset[arm][0] - subset[arm][1] == pytest.approx(direct[arm][0], abs=1e-12)
    np.testing.assert_array_equal(compiled["raw"], [-4, 0, 4, 0])


def test_zero_row_cache_and_zero_survivors(parameters):
    issuer, _ = parameters
    empty = (
        np.zeros(0, np.int64),
        np.zeros(0, np.int64),
        np.array([0]),
        np.empty((0, 16), np.float32),
        np.empty((0, 4), np.float32),
    )
    assert all(v.shape == (0,) for v in geometry.reference(issuer, *empty).values())
    cache = geometry.EdgeCache.compute(issuer, *tape())
    assert all(len(v) == 0 for v in cache.project(np.zeros(6, bool)).values())


def test_cache_is_bound_to_source_and_exact_order_and_content(parameters):
    issuer, _ = parameters
    arrays = tape()
    cache = geometry.EdgeCache.compute(issuer, *arrays)
    cache.check(issuer, *[a.copy() for a in arrays])
    for axis in range(5):
        changed = list(arrays)
        changed[axis] = arrays[axis].copy()
        changed[axis].flat[0] += 1
        with pytest.raises(ValueError, match="stale"):
            cache.check(issuer, *changed)
    issuer.package += b"altered"
    with pytest.raises(ValueError, match="stale"):
        cache.check(issuer, *arrays)
    with pytest.raises(ValueError):
        cache.margins["conditional"][0] = 100


def test_duplicate_graph_or_different_peak_lengths_rejected(parameters):
    issuer, _ = parameters
    ids, rows, off, obs, g = tape()
    rows[1] = 0
    with pytest.raises(ValueError, match="unique"):
        geometry.reference(issuer, ids, rows, off, obs, g)
    rows[1] = 1
    off[1] -= 1
    with pytest.raises(ValueError, match="lengths"):
        geometry.reference(issuer, ids, rows, off, obs, g)
    with pytest.raises(ValueError, match="global"):
        geometry.reference(issuer, *tape()[:-1], g[::-1])


def test_expanded_tape_address_preserves_vote_order_and_signed_orientation():
    from scripts.v34.calibration_geometry_edges import positions

    boundaries = np.array([0, 1, 5, 7, 8, 15])
    left, right = geometry._edges(boundaries)
    order = np.random.default_rng(36917).permutation(len(left))
    rows = np.column_stack((left[order], right[order]))
    rows[1::2] = rows[1::2, ::-1]
    index, direction = positions(boundaries, rows)
    np.testing.assert_array_equal(index, order)
    np.testing.assert_array_equal(direction, 1 - 2 * (np.arange(len(left)) % 2))
    for pair in ((-1, 4), (2, 2), (6, 10), (12, 15)):
        with pytest.raises(ValueError, match="endpoint"):
            positions(boundaries, np.array([pair]))


def test_term_instrumentation_is_faithful_to_issuer(parameters):
    from scripts.v34.calibration_geometry_full import Observe

    issuer, _ = parameters
    a = tape()
    tracker = Observe(issuer)
    direct = geometry.EdgeCache.compute(issuer, *a)
    tracked = geometry.EdgeCache.compute(tracker, *a)
    for k, v in direct.margins.items():
        np.testing.assert_allclose(v, tracked.margins[k], atol=1e-12, rtol=0)
    stats = tracker.decomposition(tracked)
    assert stats["clipped_rms"] >= 0
