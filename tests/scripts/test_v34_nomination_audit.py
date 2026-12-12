import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v34 import nomination_audit as audit


def test_transitive_component_certified_independent_of_input_order():
    formula = ["B", "A", "C", "B", "D", "D"]
    sk = np.array([5, 6, 5, 6, 2, 4])
    c = audit.components(formula, sk)
    assert c.tolist() == [hashlib.sha256(x.encode()).hexdigest()[:16] for x in ["#5"] * 4 + ["#2"] * 2]
    assert np.array_equal(c, audit.components(formula[::-1], sk[::-1])[::-1])
    with pytest.raises(ValueError, match="unresolved"):
        audit.components(formula, sk * 0)


def grid():
    cells, width = audit.partition(["a", "a", "b", "b", "a", "a"])
    start = np.r_[0, width.cumsum()]
    candidate = np.array([0, 1, 4, 5] * 2 + [2, 3] * 2 + [0, 1, 4, 5] * 2)
    return cells, start, candidate


def test_mixed_cells_preserve_both_original_partners():
    cells, start, candidate = grid()
    query, stored = audit.verify_grid(cells, start, candidate)
    assert stored.sum() == 12
    assert np.array_equal(query[stored], np.repeat(np.arange(6), 2))
    with pytest.raises(ValueError, match="split"):
        audit.partition(["a", "b", "b", "a"])


@pytest.mark.parametrize("failure", ["swap", "duplicate", "outside", "offset"])
def test_candidate_drift_rejected(failure):
    cells, start, candidate = grid()
    if failure == "swap":
        candidate[[0, 1]] = candidate[[1, 0]]
    elif failure == "duplicate":
        candidate[1] = candidate[0]
    elif failure == "outside":
        candidate[0] = 2
    else:
        start[1] -= 1
    with pytest.raises(ValueError):
        audit.verify_grid(cells, start, candidate)


def test_closure_applies_before_near_filtering():
    cell, start, _ = grid()
    group = np.array([8, 8, 8, 8, 8, 8])
    affected = np.arange(6) == 0
    masks = audit.sensitivity(affected, cell, group)
    assert [int(v.sum()) for v in masks.values()] == [1, 4, 6]
    summary = audit.census_slice(np.arange(6) >= 2, np.diff(start), cell, group, masks)
    assert [v["queries"] for v in summary.values()] == [4, 4, 2, 0]
    assert summary["component"]["components"]["effective"] is None


def test_kish_uses_owner_weights():
    c = audit.concentration(np.array([0, 0, 0, 1, 2, 2]))
    assert c == {"groups": 3, "largest": 3, "effective": 36 / 14}


def test_copy_edges_adduct_aware_and_interleaved():
    from casmi.retrieval import reflib_v2 as lib

    delta = lib.COPY_ADDUCT_DELTAS_POS[-1]
    masses = np.array([301.0, 301.0 + delta, 546.0, 304.5, 301.0])
    bank = SimpleNamespace(
        precursor_mz=masses,
        is_neg=np.array([False, False, False, False, True]),
        peak_off=np.arange(6) * 5,
        peak_mz=np.tile(np.arange(5, dtype=np.float64) * 17 + 60, 5),
        peak_in=(np.tile(np.arange(5, dtype=np.float64) + 1, 5) + np.repeat([0, 0.001, 0, 0.002, 0.003], 5)),
    )
    bank._sims = lib.Reflib._sims.__get__(bank)
    edges, report = audit.copy_edges(bank, batch=2)
    assert [0, 1] in edges.tolist()
    assert [0, 2] in edges.tolist()
    assert report["exact_repetitions"] == 1
    assert 4 not in edges


def test_permutation_restore_rejects_rows_mixed_across_queries():
    from scripts.v34.nomination_audit_replay import restore

    canonical = np.array([0, 2, 5])
    anonymous = np.array([0, 3, 5])
    q = np.array([1, 0])
    slots = np.array([3, 2, 4, 1, 0])
    expected = np.arange(5) * 3.0
    result = restore(expected[slots], canonical, anonymous, q, slots)
    np.testing.assert_array_equal(result, expected)
    slots[[0, 3]] = slots[[3, 0]]
    with pytest.raises(ValueError, match="order"):
        restore(expected[slots], canonical, anonymous, q, slots)


def test_tie_averages_ranks_and_monotone_direction():
    from scripts.v34.nomination_audit_replay import payoffs

    target = np.array([True, False, False, False, True, False, False])
    start = np.array([0, 3, 7])
    score = np.array([1.0, 1.0, 0.0, 3.0, 1.0, 1.0, 1.0])
    values = payoffs(start, target, score)
    assert values[:, 0].tolist() == pytest.approx([0.75, (0.5 + 1 / 3 + 0.25) / 3])
    assert values[:, 1].tolist() == [0.5, 0.0]
    assert values[:, 2].tolist() == pytest.approx([np.log(2 + np.exp(-1)), np.log(3 + np.exp(2))])
    score[4] = 4.0
    assert payoffs(start, target, score)[1, 0] == 1.0
    target[3] = True
    with pytest.raises(ValueError, match="duplicated"):
        payoffs(start, target, score)


def test_query_weighted_group_removal():
    from scripts.v34.nomination_audit_replay import contrast

    result = contrast(np.array([-0.5, 0.0, 0.5, -0.5]), np.array([10, 10, 11, 12]))
    assert result["leave_one_out"] == pytest.approx([-1 / 3, 0.0])
    assert result["better"] == 1 and result["worse"] == 2 and result["changing"] == 3


def _projection():
    ids = np.array([4, 12, 9, 20])
    rows = np.array([11, 7, 3, 17])
    off = np.array([0, 0, 2, 3, 6])
    old = {
        "obs": np.arange(off[-1] * 2 * 16, dtype=np.float32).reshape(-1, 2, 16),
        "global": np.arange(4 * 2 * 4, dtype=np.float32).reshape(-1, 2, 4),
    }
    old["obs"][:, :, 7] = np.arange(1, off[-1] + 1)[:, None] * 0.1
    cand = np.tile(np.arange(4), 4)
    owner = np.repeat(np.arange(4), 4)
    pos = np.flatnonzero(owner // 2 != cand // 2)
    order = sorted(pos, key=lambda i: (rows[cand[i]], ids[owner[i]]))
    extra = {"position": np.array(order), "global": np.arange(8 * 4, dtype=np.float32).reshape(8, 4) + 80}
    all_g, all_obs = [], []
    for i, (a, b) in enumerate(zip(owner, cand, strict=True)):
        obs = old["obs"][off[a] : off[a + 1], b % 2].copy()
        if i in order:
            all_g.append(extra["global"][order.index(i)])
            obs[:, 0] += 500
        else:
            all_g.append(old["global"][a, b % 2])
        all_obs.append(obs)
    extra["obs"] = np.concatenate([all_obs[i] for i in order])
    data = {
        "candidate": cand,
        "start": np.arange(0, 17, 4),
        "obs": np.concatenate(all_obs),
        "ion_off": np.r_[0, np.cumsum(list(map(len, all_obs)))],
        "global": np.array(all_g),
    }
    return data, old, off, np.arange(4), ids, rows, extra


def test_equal_weights_and_small_source_vector_difference_are_separate():
    from scripts.v34.nomination_audit_replay import physical

    args = _projection()
    summary = physical(*args)
    assert summary["diagnostic"]["exact_consistency"]
    assert summary["reused"] == summary["extra"] == 8
    data, extra = args[0], args[-1]
    i = np.flatnonzero(np.diff(data["ion_off"])[extra["position"]] > 0)[0]
    j = data["ion_off"][extra["position"][i]]
    data["obs"][j, 7] = extra["obs"][0, 7] = np.nextafter(extra["obs"][0, 7], np.float32(1))
    summary = physical(*args)
    assert summary["close"] and summary["unequal_weight"] == 1
    assert summary["diagnostic"]["multi_difference"] == 1
    assert not summary["diagnostic"]["exact_consistency"]


@pytest.mark.parametrize("attack", ["centroid", "side", "fresh"])
def test_swapped_centroids_columns_or_supplemental_slots_fail(attack):
    from scripts.v34.nomination_audit_replay import physical

    args = _projection()
    data, extra = args[0], args[-1]
    if attack == "centroid":
        data["obs"][[0, 1]] = data["obs"][[1, 0]]
    elif attack == "side":
        data["global"][[0, 1]] = data["global"][[1, 0]]
    else:
        extra["position"][[0, 1]] = extra["position"][[1, 0]]
    with pytest.raises(ValueError):
        physical(*args)


def test_vector_frequency_and_shared_weight_intervention():
    from scripts.v34.nomination_audit_weight import weight_counts

    start = np.array([0, 2, 6])
    off = np.array([0, 0, 0, 2, 4, 6, 8])
    weights = np.array([1, 2, 1, 2, 1, 2, 1, 2], dtype=np.float32)
    weights[2] = np.nextafter(np.float32(1), np.float32(2))
    count, common = weight_counts(start, off, weights)
    assert count.tolist() == [2, 2, 3, 1, 3, 3]
    assert np.all(common.reshape(-1, 2) == [1, 2])
    count, _ = weight_counts(start, off, common)
    assert count.tolist() == [2, 2, 4, 4, 4, 4]
    with pytest.raises(ValueError, match="incompatible"):
        weight_counts(start, np.arange(7), weights)


def test_cluster_standard_error_uses_scan_denominator():
    from scripts.v34.nomination_audit_weight import summarize

    result = summarize(np.array([1.0, 1.0, -1.0, -1.0]), np.array([2, 2, 5, 5]))
    assert result["cluster_se"] == 1.0
    assert result["delta"] == 0.0
    assert result["normal95"] == [-1.96, 1.96]


def test_uniform_grid_modal_probe_detects_a_deliberately_encoded_answer():
    from scripts.v34.nomination_audit_uniform import diagnostic

    obs = np.zeros((16, 16), dtype=np.float32)
    obs[:, 7] = [1, 1, 2, 3, 9, 4, 4, 6, 3, 5, 2, 2, 8, 7, 9, 9]
    grid = dict(start=np.arange(0, 17, 4), ion_off=np.arange(17), candidate=np.tile(np.arange(4), 4), obs=obs)
    result = diagnostic(grid, np.repeat([4, 9], 2))
    assert result["top1"]["uniform"] == 0.25
    assert result["top1"]["mode"] == 0.5
    assert result["different"] == 4
