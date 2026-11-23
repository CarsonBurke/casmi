import math

import numpy as np
import polars as pl
import pytest

from casmi.eval import spectrum_info as si


def _scores(rows):
    return pl.DataFrame(rows, schema=["qid", "ik14", "is_true", "score"], orient="row")


def test_truth_ranks_mid_rank_ties_and_unscored():
    s = _scores([
        (1, "t", True, 2.0), (1, "a", False, 3.0), (1, "b", False, 2.0), (1, "c", False, 1.0), (1, "d", False, None),
        (2, "t", True, 5.0), (2, "a", False, 1.0), (2, "b", False, float("nan")), (2, "c", False, 3.0),
        (3, "t", True, None), (3, "a", False, 1.0),                     # truth unscored: dropped
        (4, "t", True, 1.0), (4, "u", True, 2.0), (4, "a", False, 0.0),  # two truths: dropped
    ])
    r = si.truth_ranks(s, "score")
    assert r["qid"].to_list() == [1, 2]
    q1, q2 = r.row(0, named=True), r.row(1, named=True)
    assert q1["N"] == 4 and q1["r"] == 2.5 and not q1["rank1"]      # one above, one tied, null decoy excluded
    assert q1["info"] == pytest.approx(math.log(4 / 2.5))
    assert q1["margin"] == pytest.approx(-1.0)
    assert q2["N"] == 3 and q2["r"] == 1 and q2["rank1"]             # NaN decoy excluded
    assert q2["info"] == pytest.approx(math.log(3))
    assert q2["margin"] == pytest.approx(2.0)
    assert q2["margin_z"] == pytest.approx(2.0 / np.std([1.0, 3.0]))


def test_truth_ranks_single_decoy_has_no_margin_z():
    r = si.truth_ranks(_scores([(1, "t", True, 1.0), (1, "a", False, 0.0)]), "score")
    assert r["margin"].to_list() == [1.0] and r["margin_z"].to_list() == [None]


def _queries():
    return pl.DataFrame({
        "qid": [10, 11, 12, 13, 20, 21],
        "stratum": [0, 0, 0, 0, 1, 1],
        "formula": ["C6H6", "C7H8", "C6H6", "C9H9", "C6H6", "C8H8"],
        "mass": [78.0, 92.0, 78.0, 117.0, 78.0, 104.0],
        "spectra": [[1], [2], [3], [4], [5], [6]],
    })


def test_permutation_partners():
    p = {r["qid"]: r for r in si.permutation_partners(_queries()).iter_rows(named=True)}
    assert p[10]["partner"] == 12 and p[10]["same_formula"] and p[10]["mass_gap"] == 0
    assert p[12]["partner"] == 10
    assert p[11]["partner"] in (10, 12) and not p[11]["same_formula"] and p[11]["mass_gap"] == 14
    assert p[13]["partner"] == 11 and p[13]["mass_gap"] == 25
    assert p[20]["partner"] == 21 and not p[20]["same_formula"]      # C6H6 in another stratum doesn't count
    assert all(r["qid"] != r["partner"] for r in p.values())


def test_permutation_partners_rejects_a_lone_stratum_and_duplicates():
    with pytest.raises(ValueError, match="stratum"):
        si.permutation_partners(_queries().with_columns(stratum=pl.Series([0, 0, 0, 0, 1, 2])))
    with pytest.raises(ValueError, match="duplicate"):
        si.permutation_partners(pl.concat([_queries(), _queries().head(1)]))


def test_permute_spectra_swaps_only_the_spectra():
    q = _queries().with_columns(pool=pl.col("qid") * 100)
    out = si.permute_spectra(q, si.permutation_partners(q))
    assert out.columns == q.columns
    assert out["qid"].to_list() == q["qid"].to_list() and out["pool"].to_list() == q["pool"].to_list()
    assert dict(zip(out["qid"], out["spectra"].to_list(), strict=True))[10] == [3]


def test_spectrum_information_and_compare():
    right = _scores([(1, "t", True, 3.0), (1, "a", False, 1.0), (1, "b", False, 2.0),
                     (2, "t", True, 0.0), (2, "a", False, 1.0), (2, "b", False, 2.0)])
    perm = right.with_columns(score=pl.Series([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]))
    info = si.spectrum_information(right, perm, "score")
    assert info["spectrum"].to_list() == pytest.approx([math.log(3), 0.0])
    assert info["rank1"].to_list() == [True, False]
    c = si.compare(info, info.with_columns(spectrum=pl.col("spectrum") - 1))
    assert c["n"] == 2 and c["mean"] == pytest.approx(1.0) and c["positive"] == 1.0


def test_spectrum_information_requires_the_same_pool():
    right = _scores([(1, "t", True, 3.0), (1, "a", False, 1.0), (1, "b", False, 2.0)])
    with pytest.raises(ValueError, match="same pool"):
        si.spectrum_information(right, right.with_columns(score=pl.Series([1.0, None, 2.0])), "score")


def test_summarise_ignores_non_finite():
    s = si.summarise(np.array([1.0, 2.0, 3.0, np.nan, np.inf]))
    assert s["n"] == 3 and s["median"] == 2.0 and s["lo"] <= 2.0 <= s["hi"] and s["positive"] == 1.0
    assert si.summarise([])["n"] == 0 and si.summarise([])["median"] is None


def test_soft_information_recovers_the_temperature():
    rng = np.random.default_rng(1)
    t_true, rows = 0.5, []
    for q in range(400):
        s = rng.normal(size=20)
        truth = rng.choice(20, p=np.exp(s / t_true) / np.exp(s / t_true).sum())
        rows += [(q, f"c{i}", bool(i == truth), float(s[i])) for i in range(20)]
    scores = _scores(rows)
    folds = si.stratified_folds(pl.DataFrame({"qid": range(400)}), stratum=None)
    assert sorted(folds.values()).count(0) == 200
    out = si.soft_information(scores, "score", folds)
    assert out.height == 400 and out["T"].n_unique() == 2
    assert out["T"].to_numpy() == pytest.approx(t_true, rel=0.2)
    assert out["soft"].mean() > 0                                   # informative: beats the uniform ln N


def test_stratified_folds_are_balanced_within_strata_and_reproducible():
    q = pl.DataFrame({"qid": range(10), "stratum": [0] * 6 + [1] * 4})
    f = si.stratified_folds(q)
    assert f == si.stratified_folds(q.reverse())
    assert sum(f[i] for i in range(6)) == 3 and sum(f[i] for i in range(6, 10)) == 2


def test_inputs_are_validated():
    good = [(1, "t", True, 2.0), (1, "a", False, 1.0)]
    with pytest.raises(ValueError, match="duplicate"):
        si.truth_ranks(_scores([*good, (1, "a", False, 1.0)]), "score")
    with pytest.raises(ValueError, match="null is_true"):
        si.truth_ranks(_scores([*good, (1, "b", None, 3.0)]), "score")
    q = _queries().with_columns(mass=pl.Series([78.0, None, 78.0, 117.0, 78.0, 104.0]))
    with pytest.raises(ValueError, match="non-finite"):
        si.permutation_partners(q)
    with pytest.raises(ValueError, match="not among the queries"):
        si.permute_spectra(_queries(), si.permutation_partners(_queries()).with_columns(
            partner=pl.when(pl.col("qid") == 10).then(99).otherwise("partner")))


def test_pool_check_treats_nan_as_unscored_and_compares_the_truth():
    right = _scores([(1, "t", True, 3.0), (1, "a", False, float("nan")), (1, "b", False, 2.0)])
    with pytest.raises(ValueError, match="same pool"):
        si.spectrum_information(right, right.with_columns(score=pl.Series([3.0, 5.0, 2.0])), "score")
    with pytest.raises(ValueError, match="same pool"):
        si.spectrum_information(right, right.with_columns(is_true=pl.Series([False, False, True])), "score")


def test_partners_exclude_the_same_truth():
    q = _queries().with_columns(ik=pl.Series(["X", "Y", "X", "Z", "W", "V"]))
    p = dict(si.permutation_partners(q, identity="ik").select("qid", "partner").iter_rows())
    assert p[10] not in (10, 12) and p[12] not in (10, 12)


def test_temperature_is_scale_free_and_folds_must_cover():
    rng = np.random.default_rng(2)
    lists = []
    for _ in range(300):
        s = rng.normal(size=10)
        k = rng.choice(10, p=np.exp(s) / np.exp(s).sum())
        lists.append(np.concatenate([[s[k]], np.delete(s, k)]))
    t1 = si.fit_temperature(lists)
    assert si.fit_temperature([v * 1e5 for v in lists]) == pytest.approx(t1 * 1e5, rel=1e-3)
    s = _scores([(1, "t", True, 2.0), (1, "a", False, 1.0), (2, "t", True, 1.0), (2, "a", False, 2.0)])
    with pytest.raises(ValueError, match="no query"):
        si.soft_information(s, "score", {1: 0, 2: 0})
    with pytest.raises(ValueError, match="fold"):
        si.soft_information(s, "score", {1: 0})


def test_compare_with_no_overlap():
    a = pl.DataFrame({"qid": [1], "spectrum": [1.0]})
    assert si.compare(a, a.with_columns(qid=pl.lit(2)))["n"] == 0
