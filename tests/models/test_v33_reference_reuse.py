"""Adversarial tie and masking tests for the shared quota/template retrieval path."""

import numpy as np
import pytest
from test_reflib_v2 import _write_lib

from casmi.retrieval import reflib_v2 as rl
from casmi.v33.forward_scoring import retrieve_top_templates_pure_sim


def _mk_library(tmp_path, rows):
    _write_lib(
        tmp_path / "lib",
        [(i % 4, pmz, neg, np.array(m), np.array(y), 0) for i, (pmz, neg, m, y) in enumerate(rows)],
    )
    return rl.Reflib(tmp_path / "lib")


def _ids(rows):
    return [r["spec"] for r in rows]


def test_tied_analog_partition_keeps_distinct_cutoffs_and_dense_insertion_order(tmp_path, monkeypatch):
    lib = _mk_library(tmp_path, [(375.0, i >= 12, [100.0], [1.0]) for i in range(17)])
    scans = [rl.Scan(np.array([100.0]), np.ones(1), 300.0, False)] * 2

    # Equal overlaps for all rows. Two valid argpartition tie choices differ at
    # the boundary, just as dense and sparse calls may on different NumPy builds.
    def partition(values, k):
        return (
            np.argsort(values, kind="stable")
            if len(values) == 10
            else (len(values) - 1 - np.argsort(values[::-1], kind="stable"))
        )

    monkeypatch.setattr(np, "argpartition", partition)
    opts = dict(n_prefilter=4, exclude=np.array([1, 9]))
    refs, pool = rl.search_references(lib, scans, **opts)
    assert _ids(refs) == [11, 10, 8, 7]
    assert _ids(pool.select(8)) == [0, 2, 3, 4]
    assert refs == lib.refs(scans, **opts)
    assert pool.select(8) == retrieve_top_templates_pure_sim(lib, scans, **opts)


def test_quota_scores_full_templates_keep_best_fragment_and_filter_copies(tmp_path):
    peaks = [80.0, 120.0, 180.0, 240.0]
    query = rl.Scan(np.array([*peaks, 301.0]), np.ones(5), 301.0, False)
    lib = _mk_library(
        tmp_path,
        [
            (301.0, False, peaks, [1.0] * 4),
            (301.0, False, [*peaks, 301.0], [1.0] * 5),
            (301.0, False, [*peaks, 301.0], [1.0] * 5),
            (371.0, False, peaks, [1.0] * 4),
            (371.0, True, peaks, [1.0] * 4),
        ],
    )
    refs, pool = rl.search_references(lib, [query], exclude=np.array([2]), R=4)
    assert _ids(refs) == [1, 0, 3]
    assert refs[0]["sim"] > refs[1]["sim"]
    hits = pool.select(8)
    assert [(r["spec"], r["route"]) for r in hits] == [(0, "c1_isomer"), (1, "c1_isomer"), (3, "analog")]
    assert hits[0]["sim"] == hits[1]["sim"] == hits[2]["sim"]
    assert _ids(pool.select(8, filter_query_copies=True)) == [3]
    assert _ids(pool.select(8, min_abs_dm=0.05)) == [3]
    assert pool.select(0) == []


def test_entropy_scores_match_both_original_preparation_directions(tmp_path):
    # Centroid order, close intensity ties, peaks just below and above the
    # fragment boundary, and a shifted loss match with no shared fragments.
    peaks = np.array([50.0, 50.004, 50.009, 80.0, 201.0, 299.398, 299.401, 301.0])
    intens = np.array([0.1, 0.3, 0.4, 0.1, 0.1, 0.2, 0.9, 1.0])
    lib = _mk_library(
        tmp_path,
        [
            (301.0, True, peaks, intens),
            (340.0, True, peaks, intens[::-1]),
            (345.0, True, peaks + 44, intens),
            (345.0, True, [345.0], [1.0]),
        ],
    )
    scan = rl.Scan(peaks, intens, 301.0, True)
    q = rl.prepare([scan])
    ref = np.array([0, 3, 2, 1])
    gm, gy = peaks[:-2], intens[:-2]
    _, frag, _ = lib._sims(q, np.zeros(len(ref), np.int64), ref)
    lm, lp = rl._prep((301.0 - gm)[::-1], gy[::-1], np.inf)
    loss = rl._loss_sims(lm, lp, ref, lib.peak_off, lib.peak_mz, lib.peak_in, lib.precursor_mz)
    assert np.any(loss > frag) and np.any(frag > loss)
    np.testing.assert_array_equal(rl._analog_scores(lib, q, 0, gm, gy, ref), np.maximum(frag, loss))


@pytest.mark.parametrize("kind", ["empty", "wrong polarity", "excluded", "no fragments"])
def test_no_visible_reference_rows(kind, tmp_path):
    lib = _mk_library(tmp_path, [(400.0, False, [50.0], [1.0])])
    peaks = [300.0] if kind == "no fragments" else [50.0]
    scan = rl.Scan(np.array(peaks), np.ones(1), 300.0, kind == "wrong polarity")
    scans = [] if kind == "empty" else [scan]
    refs, pool = rl.search_references(lib, scans, exclude=np.array([0]) if kind == "excluded" else None)
    assert refs == [] and pool.select(8) == []


def test_late_scan_improves_previous_second_choice_to_tie_at_output_boundary():
    # Scan 1 sparse order [4, 2, 1], scores [.99, .9, .7], dense [1, 4, 2].
    # Scan 2 promotes 1 to .9. 4 already filled the C1 quota.
    selections = [
        rl._Prefilter(np.array([4, 2, 1]), np.array([]), lambda: np.array([1, 4, 2])),
        rl._Prefilter(np.array([1]), np.array([])),
    ]
    assert rl._quota_analogs({4: 0.99, 2: 0.9, 1: 0.9}, {4: "c1"}, 1, selections) == [(1, 0.9)]


def test_ties_outside_output_prefix_do_not_restore_dense_order():
    def forbidden():
        pytest.fail("dense order immaterial to the top row")

    selections = [rl._Prefilter(np.array([1, 2, 3]), np.array([]), forbidden)]
    assert rl._quota_analogs({1: 0.5, 2: 0.5, 3: 0.7}, {}, 1, selections) == [(3, 0.7)]


def test_quota_boolean_and_negative_masks_cover_both_routes(tmp_path):
    lib = _mk_library(tmp_path, [(301.0, False, [80.0], [1.0]), (400.0, False, [80.0], [1.0])])
    scan = rl.Scan(np.array([80.0]), np.ones(1), 301.0, False)
    assert _ids(lib.refs([scan], exclude=np.array([True, False]))) == [1]
    assert _ids(lib.refs([scan], exclude=np.array([-1]))) == [0]
    no_frag = rl.Scan(np.array([301.0]), np.ones(1), 301.0, False)
    with pytest.raises(IndexError):
        lib.refs([no_frag], exclude=np.array([2]))


def test_deferred_order_matches_dense_across_overlapping_scan_ties():
    rng = np.random.default_rng(119)
    for _ in range(100):
        selections = []
        sparse = {}
        dense = {}
        for _ in range(4):
            ids = rng.choice(14, 8, replace=False)
            values = rng.integers(4, size=14)
            reordered = rng.permutation(ids)
            selections.append(rl._Prefilter(ids, ids, lambda order=reordered: order))
            for order, best in [(ids, sparse), (reordered, dense)]:
                for r in order:
                    best[r] = max(values[r], best.get(r, -1))
        blocked = dict.fromkeys(rng.choice(14, 3, replace=False))
        expected = sorted(((r, v) for r, v in dense.items() if r not in blocked), key=lambda x: -x[1])
        for k in (1, 2, 5, 9):
            assert rl._quota_analogs(sparse, blocked, k, selections) == expected[:k]
