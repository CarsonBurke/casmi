import polars as pl

from scripts.discovery.isolation_resolution import derive


def test_stereo_assignment_and_article_footprint():
    words = [f"ABCDEFGHIJKLM{t}-UHFFFAOYSA-N" for t in "ABCDEFGHI"]
    coconut = pl.DataFrame(
        dict(stereo=words, level=["5"] * 9, cas=["50-00-0"] * 9, name=["Simple"] * 9, iupac=["S"] * 9)
    )
    extra = words[0].replace("UHFFFAOYSA", "AAAAAAAAAA")
    lotus = pl.DataFrame(
        dict(
            stereo=words + [extra, words[1], words[2], words[2]],
            doi=["10.1234/whole"] * 9 + ["10.1234/one", "10.1234/two", "10.1234/three", "10.1234/three"],
            manual=["NA"] * 10 + ["Y", "NA", "NA"],
            total=["2"] * 13,
            unspecified=["0"] * 10 + ["2", "0", "0"],
        )
    )
    result, stats = derive(coconut, lotus)
    assert stats["narrow"] == 3 and stats["reports"] == 4
    assert result["strict"].to_list() == [False, False, True] + [False] * 6
    assert result["manual"].sum() == 1
    assert result["union"].sum() == 2
    assert result["quality"].all() and result["unqualified"].all()
