import polars as pl
import pytest

from scripts.specworld.build_union_reduced_held import project_union


def examples():
    legacy = pl.DataFrame({
        "qid": [1, 1, 1, 1, 1, 1], "metric_key": ["A", "A", "B", "C", "C", "E"],
        "ik14": ["legacy-a", "twin-a", "legacy-b", "catalogue-c", "generated-c", "legacy-e"],
        "row": [11, 12, 13, 14, 15, 17], "rank": [0, 1, 2, 3, 4, 5], "formula": ["CH2O"] * 6,
        "catalogue": [True, True, True, True, False, True],
        "generated_offer": [False, False, False, True, True, False],
        "physics_v5": [.1, .2, .3, 7., .5, .7],
    })
    v7 = pl.DataFrame({
        "qid": [1, 1, 1, 1, 1], "metric_key": ["A", "B", "C", "D", "E"],
        "isomer_row": [101, 102, 103, 104, 105], "source_rank": [1, 2, 3, 4, 5],
        "substructure_ll": [10., 20., 30., 40., 50.], "physics_v5": [1., 2., 3., 4., 5.],
        "formula": ["CH2O"] * 5,
    })
    literal = pl.DataFrame({"qid": [1, 1], "metric_key": ["A", "E"], "ik14": ["twin-a", "legacy-e"],
                            "isomer_row": [101, 105]})
    mask = pl.DataFrame({"qid": [1], "metric_key": ["C"]})
    return legacy, v7, literal, mask


def test_legacy_winner_retains_physics_and_requires_its_own_v7_witness():
    rows, coverage = project_union(*examples())
    a, b, _, d, e = rows.to_dicts()
    assert (a["legacy_ik14"], a["legacy_row"], a["legacy_rank"], a["physics_v5"]) == ("legacy-a", 11, 1, .1)
    assert (a["substructure_rank"], a["v7_isomer_row"], a["substructure_ll"], a["isomer_row"]) == (1, 101, None, None)
    assert not b["v7_drawing_witness"]
    assert (d["legacy_rank"], d["isomer_row"], d["substructure_ll"], d["physics_v5"]) == (None, 104, 40., 4.)
    assert (e["isomer_row"], e["substructure_ll"], e["physics_v5"]) == (105, 50., .7)
    assert coverage["shared_literal_drawings"] == 1


def test_c3_veto_runs_before_choosing_a_drawing_and_preserves_certified_edit():
    rows, coverage = project_union(*examples())
    hit = rows.filter(metric_key="C").row(0, named=True)
    assert (hit["legacy_ik14"], hit["legacy_rank"], hit["legacy_generated_rank"], hit["physics_v5"]) == (
        "generated-c", None, 5, .5,
    )
    assert hit["issued_legacy_generated_rank"] and not hit["from_v7"]
    assert (coverage["legacy_vetoes"], coverage["v7_vetoes"], coverage["retained_c3_generated_drawings"]) == (1, 1, 1)


def test_nonfinite_v7_physics_fails_closed():
    old, v7, literal, mask = examples()
    v7 = v7.with_columns(pl.lit(None, pl.Float64).alias("physics_v5"))
    with pytest.raises(ValueError, match="finite drawing evidence"):
        project_union(old, v7, literal, mask)


def test_unknown_origin_h1_preserves_combined_legacy_rank_without_catalogue_claim():
    old, v7, literal, mask = examples()
    old = old.with_columns(pl.lit(None, pl.Boolean).alias("catalogue"), pl.lit(False).alias("generated_offer"))
    rows, _ = project_union(old, v7, literal, mask.head(0))
    selected = rows.filter("from_legacy")
    assert selected["legacy_catalogue"].null_count() == len(selected)
    assert selected["legacy_rank"].equals(selected["legacy_order_rank"], check_names=False)
    assert not selected["issued_legacy_generated_rank"].any()
