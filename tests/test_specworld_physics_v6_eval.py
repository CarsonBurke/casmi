from types import SimpleNamespace

import polars as pl
import pytest

from scripts.specworld.evaluate_physics_v6 import (
    E2E,
    FORWARD_BLEND,
    LATTICE_BLEND,
    check_matching,
    measure,
    two_sided,
    verified_drawings,
)


def panel_fixture():
    rows = pl.DataFrame({
        "panel": ["w1"] * 4,
        "bag_id": [0, 0, 1, 1],
        "qid": [10, 10, 11, 11],
        "ik14": ["a", "b", "c", "d"],
        "row": [2, 3, 4, 5],
        "key": ["truth0", "rival0", "truth1", "rival1"],
        "scan_count": [2, 2, 1, 1],
        "forward_v4": [1., 0., 0., 1.],
    })
    return SimpleNamespace(name="w1", rows=rows)


def test_verified_drawings_preserves_physical_identity_and_scan_count():
    panel = panel_fixture()
    scores = panel.rows.select("panel", "bag_id", "qid", "ik14", "row", "scan_count").with_columns(
        pl.Series("physics", [1., 2., 3., 4.]),
    )
    result = verified_drawings(panel, scores.reverse())
    assert result["physics"].to_list() == [1., 2., 3., 4.]
    with pytest.raises(ValueError, match="multiplicities"):
        verified_drawings(panel, scores.with_columns(scan_count=pl.col("scan_count") + 1))
    with pytest.raises(ValueError, match="physical row sets"):
        verified_drawings(panel, scores.with_columns(row=pl.col("row") + 1))
    with pytest.raises(ValueError, match="nonfinite or relabelled"):
        verified_drawings(panel, scores.with_columns(physics=pl.lit(float("nan"))))


def test_blend_freezes_weight_and_reach_includes_empty_bags():
    # Three live candidates keep the standardized incumbent margin between
    # the top two smaller than the fixed lattice improvement.
    bags = pl.DataFrame({
        "bag_id": [0, 1, 2],
        "qid": [10, 11, 12],
        "truth_key": ["t0", "t1", "t2"],
        "truth_formula": ["C4H6", "C4H8", "C4H10"],
    })
    rows = pl.DataFrame({
        "bag_id": [0, 0, 0, 1, 1, 1],
        "qid": [10, 10, 10, 11, 11, 11],
        "ik14": ["a", "b", "c", "d", "e", "f"],
        "key": ["t0", "r0", "w0", "t1", "r1", "w1"],
        "physics": [0., 1., 0., 1., 0., 0.],
        "forward_v4": [1., 0., 0., 0., 1., 0.],
    })
    e2e = rows.select("bag_id", "qid", "ik14").with_columns(
        pl.Series(E2E, [1., .9, -10., .9, 1., -10.]),
    )
    _, query = measure(bags, rows, e2e)
    assert query[E2E].to_list() == [1., .5, 0.]
    assert query[LATTICE_BLEND].to_list() == [.5, 1., 0.]
    assert query[FORWARD_BLEND].to_list() == [1., .5, 0.]
    assert query["reached_truth"].to_list() == [True, True, False]
    blend = two_sided(query)
    assert blend["E2E_HIT"][LATTICE_BLEND]["hurt"] == 1
    assert blend["E2E_HIT"][LATTICE_BLEND]["delta_formula_ci95"]["delta"] == -.5
    assert blend["E2E_MISS"][LATTICE_BLEND]["improved"] == 1
    assert blend["E2E_MISS"][LATTICE_BLEND]["delta_formula_ci95"]["delta"] == .25
    assert blend["E2E_MISS_reachable"][LATTICE_BLEND]["delta_formula_ci95"]["delta"] == .5
    with pytest.raises(ValueError, match="physical row sets"):
        measure(bags, rows, e2e.head(5))


def test_matching_rejects_overflow_or_empty_support():
    valid = {"isotope_edges": 100, "edge_overflow": 0, "hit_overflow": 0}
    check_matching("w1", valid)
    for invalid in ({"edge_overflow": 1}, {"hit_overflow": 1}, {"isotope_edges": 0}):
        with pytest.raises(ValueError, match="invalid or incomplete"):
            check_matching("w1", valid | invalid)
