from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.bench.series_copies import Reference
from scripts.editproposer.copy_screen import Selection
from scripts.iso_rag.stage_fit import choose_pivots, cohort_exposures, compact, copy_replay, self_exclusions


def test_blinded_fit_pivots_and_same_owner_exclusions_ignore_target_labels():
    bags = pl.DataFrame({
        "bag_id": [0, 1, 2, 3],
        "spectra": [[1, 0], [0, 1], [6], []],
        "truth_key": ["A", "B", "C", "A"],
        "bag_has_truth": [True, False, True, False],
    })
    counts = np.array([10, 10, 8, 9, 11, 4, 12])
    pivots = choose_pivots(bags, counts)
    assert pivots["spectra"].to_list() == [[0], [0], [6], []]
    assert pivots.equals(choose_pivots(bags.with_columns(bag_has_truth=~pl.col("bag_has_truth")), counts))
    store = SimpleNamespace(lib_id=np.array([0, 1, 0, 1, 1, 1, 0]),
                            adduct_id=np.array([3, 3, 3, 3, 7, 3, 2]),
                            precursor_mz=np.array([100., 100., 100., 100., 100., 100.5, 100.]))
    class Sized:
        def __len__(self):
            return len(store.lib_id)

        def __getattr__(self, field):
            return getattr(store, field)

    keys = np.array([11, 11, 11, 11, 11, 11, 8])
    refs = np.array([2, 3, 4, 5])
    excluded = self_exclusions(pivots, Sized(), keys, refs, np.array([2, 3, 4, 5]))
    assert excluded["exclude_spectra"].to_list() == [[2, 4, 5], [2, 4, 5], [], []]


def test_replayed_copy_components_remove_unqualified_rows_and_repack_twin_slots():
    donors = pl.DataFrame({
        "bag_id": np.repeat([2, 3, 8], 6),
        "rank": np.tile(np.arange(6), 3),
        "lib_row": np.tile([1, 8, 3, 4, 5, 7], 3),
        "exact_eligible": np.tile([True, False, True, True, True, True], 3),
    })
    components = np.array([0, 1, 2, 3, 4, 5, 6, 7, 6])
    retained = compact(donors, components, np.array([6]), pl.Series([8]))
    assert retained["bag_id"].unique().sort().to_list() == [2, 3]
    for subset in retained.partition_by("bag_id"):
        assert subset["lib_row"].to_list() == [1, 3, 4, 5]
        assert subset["rank"].to_list() == [0, 1, 2, 3]


def test_wide_fit_tail_never_replaces_legacy_copy_replayed_slots():
    donors = pl.DataFrame({"bag_id": np.repeat([2, 3], 11), "rank": np.tile(np.arange(11), 2),
                           "lib_row": np.r_[np.arange(11), np.arange(12, 23)],
                           "key": list("ABCDEFGHIJK") * 2, "exact_eligible": [True] * 22,
                           "in_prefix": [True] * 9 + [False] * 2 + [True] * 9 + [False] * 2})
    banned = np.array([1, 3, 5, 6, 9, 13, 15, 17, 18, 19])
    got = compact(donors, np.arange(23), banned, pl.Series([], dtype=pl.Int64), donor_width=25)
    assert got.filter(bag_id=2).select("rank", "lib_row", "exact_eligible").rows() == [
        (0, 0, True), (1, 2, True), (2, 4, True), (3, 7, True), (4, 8, False), (5, 10, False),
    ]
    assert got.filter(bag_id=3)["lib_row"].to_list() == [12, 14, 16]


def test_cohort_diagnostics_include_joined_sealed_backbone_scan_counts():
    witnesses = pl.DataFrame({"panel": ["w1", "w1", "np500"], "fit_row": [2, 3, 6]})
    components = np.array([0, 1, 2, 2, 2, 2, 6, 6])
    result = cohort_exposures(witnesses, components, np.array([2, 4, 6]), np.array([2, 4, 5, 7]))
    assert result == [
        {"panel": "np500", "direct_scans": 1, "native_fit_scans": 1, "native_fit_scans_in_backbone": 0,
         "all_sealed_backbone_fit_scans": 1},
        {"panel": "w1", "direct_scans": 2, "native_fit_scans": 2, "native_fit_scans_in_backbone": 2,
         "all_sealed_backbone_fit_scans": 3},
    ]


def test_copy_replay_preserves_native_rows_for_contained_and_short_external_copies(monkeypatch):
    def reference(precursor, peaks):
        counts = np.array([len(row) for row in peaks])
        offsets = np.r_[0, counts.cumsum()]
        meta = pl.DataFrame({"mode": ["positive"] * len(peaks), "precursor_mz": precursor})
        intensity = np.ones(sum(counts), dtype=np.float32)
        return Reference(meta, np.asarray(precursor), np.concatenate(peaks), intensity, offsets)

    backbone = reference([100., 200., 100., 300., 200.],
                         [np.arange(1., 9.), [51.], np.arange(1., 9.), [77.], [51.]])
    held_short = reference([200.], [[51.]])
    monkeypatch.setattr("scripts.iso_rag.stage_fit.grant", lambda: 1)
    candidates = np.array([2, 3])
    active = np.array([0, 1])
    reserved = [Selection("selection", backbone, np.array([4]))]
    external = [Selection("np500", held_short, np.array([0]))]
    found, blocked, witnesses, counts = copy_replay(backbone, reserved, external, active, candidates, 20)
    assert found.tolist() == [[0, 2]]
    assert blocked.tolist() == [1]
    assert witnesses.select("panel", "fit_row", "evidence").rows() == [("np500", 1, "equal_count")]
    assert counts["external_exact_reference_rows"] == 1
