import polars as pl

from scripts.editsearch.c3_formula_site_archive import append


def test_archive_append_keeps_all_incumbents_and_respects_absolute_width():
    incumbent = pl.DataFrame({
        "qid": [7] * 24, "arm": ["guard_msg"] * 24, "mkey": [str(i) for i in range(24)],
        "rank": pl.Series(range(1, 25), dtype=pl.UInt8),
    })
    site = pl.DataFrame({
        "qid": [7, 7, 7], "arm": ["atom"] * 3, "mkey": ["1", "new", "extra"], "rank": [1, 2, 3],
    })
    got = append(incumbent, site)
    assert got.filter(arm="atom")["mkey"].to_list() == [*incumbent["mkey"], "new"]
    assert got.filter(arm="atom")["rank"].to_list() == list(range(1, 26))
    assert got.filter(arm="shuffle")["mkey"].to_list() == incumbent["mkey"].to_list()
