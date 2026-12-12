import polars as pl

from scripts.discovery.isolation_dating import conflicts, parse, strata


def test_doi_alias_and_missing_preserved():
    key = "AAAAAAAAAAAAAA-BBBBBBBBBB-C"
    x = parse(
        pl.DataFrame(
            dict(
                key=[key] * 4,
                doi=[" HTTPS://DOI.org/10.9999/ABC ", "doi:10.9999/abc", "other", None],
                work=["Q1", "Q2", "Q3", "Q4"],
            )
        )
    )
    assert x["doi"].to_list() == ["10.9999/abc", "10.9999/abc", None, None]
    assert conflicts(x, "work")["doi"].to_list() == ["10.9999/abc"]


def test_distinct_genus_unknown_date_and_gap():
    x = pl.DataFrame(
        dict(
            key=list("AABBCCDD"),
            doi=list("abcdefgh"),
            lotus=[True] * 8,
            year=[2009, 2012, None, 2013, 2010, 2013, 2008, 2014],
            genera=[["x"], ["y"], [], ["z"], [], [], [], ["w"]],
        )
    )
    report = strata(x, pl.DataFrame(dict(key=["D"])))[0]
    assert (report["n"], report["recurrent"], report["other_genus"]) == (4, 2, 1)
    assert (report["first_upper"], report["first_strict"]) == (1, 0)
