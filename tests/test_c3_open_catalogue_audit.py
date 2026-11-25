import polars as pl

from casmi.chem import formula_mass, parse_formula
from scripts.editsearch.c3_open_catalogue_audit import (
    BAG,
    IDENTITY,
    _fill_missing_formulas,
    _formula_map,
    _normalize,
    catalogue_windows,
    query_results,
    rank_windows,
    summarize,
)


def test_formula_mass_uses_neutral_canonical_source_labels():
    table = _formula_map(pl.Series(["H6C2O", "C2H6O", "C2H5O-", "C2H7O+2", "C2H6O?", None]))
    assert set(table["reported"]) == {"H6C2O", "C2H6O"}
    assert table["formula"].to_list() == ["C2H6O", "C2H6O"]
    assert table["mono"].n_unique() == 1


def test_windows_distinguish_formula_exact_key_and_incremental_reach():
    key = "AAAAAAAAAAAAAA"
    source = pl.DataFrame([
        ("coconut-2026-10", "CCO", None, key, "C2H6O"),
        ("coconut-2026-11", "CCO", None, key, "C2H6O"),
        ("massspecgym_v1_5", "COC", None, "BBBBBBBBBBBBBB", "C2H6O"),
        ("db_variants", "CCO", None, key, "C2H6O"),
        ("npatlas", "C=C[O]", None, key, "C2H3O"),
    ], schema={column: pl.String for column in IDENTITY}, orient="row")
    source = _normalize(source, require_admission=False)
    query = pl.DataFrame({"panel": ["clean_z", "clean_z"], "qid": [10, 11], "pool": ["z_np", "z_np"],
                          "query_mass": [formula_mass(parse_formula("C2H6O")), None],
                          "issued_formula": ["C2H3O", None], "truth_formula": ["C2H6O", "C2H6O"],
                          "truth_key": [key, key], "archived_reach": [False, True],
                          "prior_raw_db_present": [False, False]})
    external, formulae = catalogue_windows(source, query.select(*BAG, "query_mass"))
    assert external.filter(source="coconut_union")["drawings"].to_list() == [1]
    assert external.filter(source="open_structures")["drawings"].to_list() == [2]
    # Native rows arrive in the index's column order, independent of the
    # source-table projection order.
    native = external.filter(source="db_variants").with_columns(source=pl.lit("db_index")).select(
        *BAG, "mono", "abs_ppm", "source", "formula", "drawings")
    windows = rank_windows(external, native)
    assert windows.filter(source="db_live_index")["formula_rank"].to_list() == [1]
    read = query_results(query, windows, formulae, source.select("source", "smiles", "metric_key", "formula"))
    assert read.filter(qid=10, source="massspecgym_v1_5").select("formula_rank", "exact_present").row(0) == (1, False)
    assert read.filter(qid=10, source="npatlas").select("exact_present", "exact_in_window").row(0) == (True, False)
    assert read.filter(qid=11, source="coconut_union").select("formula_present", "exact_present", "formula_rank").row(0) == (
        True, True, None)
    values = summarize(read).filter(source="coconut_union").row(0, named=True)
    assert values["formula_10ppm_over_issued"] == 1
    assert values["exact_10ppm_over_np_index"] == 1
    assert values["exact_10ppm_over_live_index"] == 0
    assert values["archive_union_10ppm"] == 2
    assert values["exact_10ppm_unique_family"] == 1


def test_screened_label_with_no_formula_uses_the_exact_drawing():
    rows = pl.DataFrame([
        ("gnps_nist14_matches", "CC(=O)Oc1ccccc1", None, None, None),
        ("massspecgym_v1_5", "COC", None, "BBBBBBBBBBBBBB", "C2H6O"),
    ], schema={column: pl.String for column in IDENTITY}, orient="row")
    out = _fill_missing_formulas(rows, workers=1)
    drawn = out.filter(source="gnps_nist14_matches").row(0, named=True)
    assert drawn["formula"] == "C8H8O2"
    assert len(drawn["metric_key"]) == 14
    assert out.filter(source="massspecgym_v1_5").equals(rows.filter(source="massspecgym_v1_5"))



def test_omissions_use_the_stored_mass_and_keep_other_formula_aliases():
    from scripts.editsearch.c3_open_catalogue_omissions import label_raw, raw_formula_windows

    raw = pl.DataFrame({"formula": ["C8H8O2", "C8H10O2"], "mono": [136.0, 138.0],
                        "metric_key": ["AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA"]})
    base = pl.DataFrame({"qid": [7, 8, 9], "query_mass": [136.0, 138.0, 137.0],
                         "truth_key": ["AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
                         "truth_formula": ["C8H8O2", "C8H8O2", "C8H10O2"]})
    windows = raw_formula_windows(raw, base)
    got = label_raw(base, raw, windows, raw)
    assert got["raw_formula_present"].to_list() == [True, True, True]
    assert got["raw_formula_10ppm"].to_list() == [True, False, False]
    assert got["raw_exact_key_10ppm"].to_list() == [True, True, False]
    assert got["raw_exact_formula_10ppm"].to_list() == [True, False, False]
