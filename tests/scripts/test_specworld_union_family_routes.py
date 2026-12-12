import polars as pl
import pytest
from polars.testing import assert_frame_equal

from scripts.specworld.union_family_routes import assign


def inputs():
    # A and B share a scaffold. B and C share a copy component.
    key = ["A", "B", "C", "D", "E", "F", "G"]
    scans = pl.DataFrame({
        "scan": [10, 11, 12, 13, 14, 15, 16, 17],
        "mol_id": [0, 1, 2, 3, 4, 5, 6, 2],
        "metric_key": [*key, "C"],
        "copy_root": [10, 11, 11, 13, 14, 15, 16, 17],
        "fold": [1, 2, 2, 3, 0, 1, 2, 2],
        "e180_scan": [False] * 8,
    })
    keys = pl.DataFrame({"metric_key": key, "component_key": ["A", "B", "B", "D", "E", "F", "G"]})
    scaffolds = pl.DataFrame({
        "mol_id": range(7),
        "scaffold": ["cyclic1", "cyclic1", "", "", "cyclic2", "cyclic3", "cyclic4"],
    })
    return scans, keys, scaffolds


def test_groups_and_scaffold_families_close_transitively():
    scans, keys, scaffolds = inputs()
    routed, owners, report = assign(scans, keys, scaffolds)
    assert_frame_equal(routed.select(scans.drop("fold").columns), scans.drop("fold"))
    assert owners["component_key"].to_list() == ["A", "A", "A", "D", "E", "F", "G"]
    assert owners["family"].to_list()[2:4] == ["acyclic:C", "acyclic:D"]
    assert report["largest_component_owners"] == 3
    assert report["largest_component_scans"] == 4
    assert report["counts"]["components"] == 5
    assert list(report["overlap"].values()) == [0, 0, 0]
    assert sum(fold["scans"] for fold in report["folds"]) == 8

    _, reversed_owners, reversed_report = assign(scans.reverse(), keys.reverse(), scaffolds.reverse())
    assert_frame_equal(owners, reversed_owners)
    assert reversed_report == report


def test_missing_scaffold_is_distinct_from_acyclic():
    scans, keys, scaffolds = inputs()
    with pytest.raises(ValueError, match="scaffold archive disagree"):
        assign(scans, keys, scaffolds.filter(pl.col("mol_id") != 2))
