import polars as pl

from scripts.lotus_eb.cohorts import group_cohorts


def _query_fixture():
    queries = pl.DataFrame({
        "panel": ["h1"] * 10 + ["np"] * 10,
        "qid": list(range(20)),
        "truth_key": [f"metric{i}" for i in range(20)],
        "truth_ik14": [f"annotated{i}" for i in range(20)],
    })
    taxonomy = pl.DataFrame({
        "ik14": queries["truth_ik14"],
        "family": [["a"]] * 5 + [["b"]] * 3 + [["a", "b"], ["c"]]
                  + [["a"]] * 4 + [["b"]] * 5 + [["c"]],
        "phylum": [["streptophyta"]] * 19 + [["chlorophyta"]],
        "class": [["magnoliopsida"]] * 20,
    })
    return queries, taxonomy


def test_single_family_and_mix_share_queries_and_per_batch_panel_counts():
    queries, taxonomy = _query_fixture()
    repeated = queries.head(1).with_columns(panel=pl.lit("xx"), qid=pl.lit(100, pl.Int64))
    assignments, census = group_cohorts(pl.concat([queries, repeated]), taxonomy)
    assert assignments.columns == ["panel", "qid", "single_batch", "mix_batch"]
    assert assignments.height == 16
    assert census["eligible_families"] == {"a": 9, "b": 8}
    assert census["duplicate_metric_queries"] == 1
    assert census["multiple_exact_families"] == 1
    assert census["outside_unambiguous_land_plant_lineage"] == 1
    assert census["below_min_family_keys"] == 1
    assert census["excluded_to_equalize"] == 1
    assert census["control_valid"]
    single = assignments.group_by("panel", "single_batch").len().sort("panel", "single_batch")
    mixed = assignments.group_by("panel", "mix_batch").len().sort("panel", "mix_batch")
    assert single.rename({"single_batch": "mix_batch"}).equals(mixed)


def test_no_single_family_only_control_and_no_unmapped_molecule_completion():
    queries, taxonomy = _query_fixture()
    taxonomy = taxonomy.filter(pl.col("family").list.first() == "a")
    assignments, census = group_cohorts(queries, taxonomy)
    assert assignments.is_empty()
    assert census["eligible_families"] == {"a": 9}
    assert census["without_exact_family"] == 10
    assert not census["control_valid"]
