"""Tiny counterfactuals for the acquisition-to-retrieval judge."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.chem import formula_vector, parse_formula
from casmi.retrieval.precursor_hypotheses import PrecursorHypothesis
from casmi.v32.input import group_rows_to_bags
from casmi.v33.serve_pipeline import ServeSpectraPacker
from scripts.discovery.upstream_loss import constraints, losses, stages
from scripts.discovery.upstream_loss_physics import Target, hypotheses, matches, packed_evidence, window


def hyp(name="declared", m=100.0, elem=None):
    return PrecursorHypothesis(name, name != "declared", m, "[M+H]+", 0, elem, 0, 8)


def vector(formula):
    return formula_vector(parse_formula(formula))


def test_edges_minimum_da_and_ppm():
    assert matches(100.004, 100.0)
    assert not matches(np.nextafter(100.004, np.inf), 100.0)
    assert matches(500.01, 500.0)
    assert not matches(np.nextafter(500.01, np.inf), 500.0)
    assert not matches(100.0, None)
    assert not matches(100.0, float("nan"))


def test_alt_path_requires_correct_elements_and_injection_permission():
    target = Target([(100.0, vector("C11H14")), (101.1, vector("C14H5Cl"))], [102.0])
    assert target.eligible(hyp("iso_m1", 100.0, "c10"))
    assert not target.eligible(hyp("iso_m2_hal", 100.0, "hal"))
    assert target.eligible(hyp("iso_m2_hal", 101.1, "hal"))
    assert not target.eligible(hyp("iso_m2_hal", 102.0, "hal"))
    assert target.eligible(hyp("na_h_swap", 102.0049))
    assert not target.eligible(hyp("na_h_swap", 102.0051))


def test_window_physical_masks_clipped_and_overlaps_count_once():
    idx = SimpleNamespace(
        group_mass=np.array([99.996, 100.0, 100.004, 100.007]),
        group_formula=np.stack([vector(f) for f in ["C4H2Cl", "C5H4", "C7H2Br", "C10H20"]]),
        group_off=np.array([0, 5, 7, 17, 19]),
    )
    banned = np.array([0, 3, 5, 16, 17])
    assert window(idx, [hyp()], 20, banned) == (13, 13)
    assert window(idx, [hyp(), hyp(m=100.005)], 20, banned) == (14, 23)
    assert window(idx, [hyp("iso_m2_hal", 100, "hal")], 20, banned) == (12, 8)
    assert window(idx, [], 20, banned) == (0, 0)


def test_dynamic_cap_for_large_window():
    idx = SimpleNamespace(
        group_mass=np.array([100.0]),
        group_formula=np.array([vector("C7H16")]),
        group_off=np.array([0, 8193]),
    )
    assert window(idx, [hyp()], 20, np.array([1])) == (8192, 384)


def test_alias_truth_and_hypothesis_policy():
    rows = pl.DataFrame(
        {
            "uid": ["A", "B", "A", "A", "B"],
            "metric_key": ["wrong", "other", "alias", "t", "t"],
            "mk": ["wrong", "other", "t", "t", "t"],
            "route": ["db", "guided", "db", "db", "db"],
            "is_alt_precursor_hyp": [0, 0, 0, 1, 1],
            "formula": ["C7H8", "C6H10", "C6H5", "C6H5", "C6H5"],
        }
    )
    queries = pl.DataFrame({"uid": ["A", "B"], "truth_key": ["t", "t"], "formula": ["C6H5+", "C6H5"]})
    a, b = stages(rows, queries, "x").sort("uid").to_dicts()
    assert a["x_db"] and a["x_primary"] and not a["x_stored"] and a["x_formula"]
    assert b["x_hit"] and not b["x_primary"] and not b["x_db"] and not b["x_formula"]
    with pytest.raises(ValueError):
        stages(rows, queries.head(1), "x")


def test_disjoint_loss_priority():
    def case(**flags):
        keys = [
            "v32_iss",
            "v32_post",
            "v32_pre",
            "base_hit",
            "final_formula",
            "declared_formula",
            "alt_formula",
            "catalogue",
            "base_db",
            "base_curated",
            "declared_key",
            "alt_key",
            "post_ship_raw",
            "post_ship_oracle",
            "native_hit",
            "native_final_primary",
        ]
        return {**dict.fromkeys(keys, False), "v13_cls": "C2", **flags}

    df = losses(
        pl.DataFrame(
            [
                case(v32_iss=True, v32_post=True, final_formula=True),
                case(v32_post=True, base_hit=True),
                case(v32_pre=True, base_hit=True, alt_key=True, catalogue=True),
                case(base_hit=True, final_formula=True),
                case(final_formula=True, declared_formula=True, catalogue=True, v13_cls="C3"),
                case(declared_formula=True, catalogue=True, declared_key=True),
                case(alt_formula=True),
                case(native_hit=True, post_ship_raw=True),
            ]
        )
    )
    assert df["locus"].to_list() == [
        "issued",
        "outside_top25",
        "drop_alt",
        "base_only",
        "same_formula_no_key",
        "in_window_no_formula",
        "alt_window_no_formula",
        "outside_formula_windows",
    ]
    assert df["catalogue_locus"].to_list()[4:6] == ["withheld", "declared_eligible_missing"]
    assert df["mask_removed"].sum() == df["lost_v13_raw"].sum() == 1


def test_multi_cluster_recruitment_precedes_four_scan_model_limit():
    scans = [
        {
            "molecule_id": "q",
            "adduct": "[M+H]+" if i < 4 else "[M+Na]+",
            "ms2_mzs": [45.0 + i, 62.0 + i],
            "ms2_normalized_intensities": [1.0, 0.2],
            "precursor_mz": 101.007276 if i < 4 else 222.98922,
            "collision_energy_ev": [10 + i],
        }
        for i in range(5)
    ]
    (bag,) = group_rows_to_bags(scans)
    assert any(matches(200.0, h.neutral_mass) for h in hypotheses(bag) if not h.is_alt)
    audit = packed_evidence(bag, 200.0, ServeSpectraPacker())
    assert audit["over_four"] and audit["first_lost_support"]
    assert audit["first_lost_channel"] and not audit["coverage_lost_channel"]
    assert not audit["coverage_lost_support"]


def test_capacity_isolated_from_isorefine_and_score_sort():
    rows = pl.DataFrame(
        {
            "uid": ["a"] * 579,
            "route": ["db"] * 560 + ["brics"] * 16 + ["isorefine"] * 3,
            "s_ret": list(range(579)),
            "metric_key": [str(j) for j in range(579)],
            "is_truth": [j == 558 for j in range(579)],
            "is_alt_precursor_hyp": [int(j < 47) for j in range(579)],
        }
    )
    result = constraints(rows).row(0, named=True)
    assert result["retained_db_sret_rank"] == 2
    assert result["guided_blocked"] and result["p2_full"]
    assert result["guided_slots_608"] == 32 and result["guided_slots_no_alt"] == 47
    assert not result["iso_full"]
    with pytest.raises(ValueError, match="cap"):
        constraints(pl.concat([rows, rows.head(1)]))
