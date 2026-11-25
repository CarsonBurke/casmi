import numpy as np
import polars as pl
import pytest

from scripts.omni_np.evaluate import (
    exact_frontier,
    h1_groups,
    h1_query_conditions,
    hit64,
    join_score,
    query_rr,
    spearman,
    summaries,
)


def test_duplicate_drawing_ties_and_missing_queries():
    q = pl.DataFrame({"qid": [1, 2, 3]})
    rows = pl.DataFrame({
        "qid": [1, 1, 1, 1, 2, 2],
        "mkey": ["truth", "duplicate", "duplicate", "unscored", "truth", "rival"],
        "is_true": [True, False, False, False, True, False],
        "score": [2., 2., 2., None, None, 3.],
    })
    per = query_rr(q, rows, ("score",))
    assert per["score"].to_list() == [.75, 0., 0.]
    assert per["truth_present"].to_list() == [True, True, False]
    assert per["score_scored"].to_list() == [True, False, False]
    assert summaries(per, {"all": pl.lit(True)}, ("score",))["all"]["mrr_at_25"] == {"score": .25}


def test_exact_frontier_only_resolves_score_relevant_drawings(monkeypatch):
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 0, 1, 1, 1],
        "is_true": [True, False, False, False, True, False, False],
        "isomer_row": [-1, 7, 8, 9, -1, 7, 10],
        "mkey": ["A" * 14, None, None, None, "B" * 14, None, None],
        "omni_np": [2., 2., 1., None, None, 4., None],
    })
    monkeypatch.setattr("scripts.omni_np.evaluate.grant", lambda: 1)

    class Keys:
        def metric_keys(self, ids, workers):
            np.testing.assert_array_equal(ids, [7])
            assert workers == 1
            return np.array(["C" * 14])

    assert exact_frontier(rows, Keys())["mkey"].to_list() == [
        "A" * 14, "C" * 14, None, None, "B" * 14, "C" * 14, None,
    ]
    remembered = {7: "C" * 14}
    new = rows.with_columns(paired=pl.Series([2., 1., 3., None, None, 4., None]))

    class AdditionalKeys:
        def metric_keys(self, ids, workers):
            np.testing.assert_array_equal(ids, [8])
            return np.array(["D" * 14])

    assert exact_frontier(new, AdditionalKeys(), "paired", remembered)["mkey"].to_list() == [
        "A" * 14, None, "D" * 14, None, "B" * 14, "C" * 14, None,
    ]
    assert remembered == {7: "C" * 14, 8: "D" * 14}


def test_nomination_and_spearman_use_distinct_metric_identities():
    n = 66
    rows = pl.DataFrame({
        "qid": [0] * n,
        "ik14": [str(i).zfill(2) for i in range(n)],
        "mkey": [str(0), *map(str, range(n - 1))],
        "is_true": [i == 64 for i in range(n)],
        "right": np.arange(n, 0, -1).astype(float),
        "perm": np.arange(n, 0, -1).astype(float),
    })
    assert hit64(rows, "right")["right_top64"].item() is True
    assert spearman(rows, ("right", "perm")) == {"queries": 1, "median": 1.0, "iqr": [1.0, 1.0]}


def test_read_requires_physical_row_even_when_score_is_null(tmp_path):
    roster = pl.DataFrame({"qid": [0, 0], "ik14": ["a", "b"]})
    path = tmp_path / "score.parquet"
    source = roster.with_columns(score=pl.Series([1., None]))
    source.head(1).write_parquet(path)
    with pytest.raises(ValueError, match="omits a frozen"):
        join_score(roster, path, "read")
    source.write_parquet(path)
    assert join_score(roster, path, "read").sort("ik14")["read"].to_list() == [1., None]


def test_h1_diagnostics_use_physical_modal_adduct_and_fixed_mass_boundary():
    queries = pl.DataFrame({"qid": [1, 2, 3], "mol_id": [6, 7, 8],
                            "spectra": [[0, 1, 2], [3, 4], [6, 5]], "n_scans": [3, 2, 2]})
    meta = pl.DataFrame({"mol_id": [6, 6, 6, 7, 7, 8, 8],
                         "adduct": ["[M+Na]+", "[M+H]+", "[M+H]+", "[M-H]-", "[M-H]-", "[M+Cl]-", "[M+Na]+"]})
    masses = pl.DataFrame({"qid": [1, 1, 2, 3], "query_mass": [350., 350., 550., 710.]})
    q = h1_query_conditions(queries, meta, masses).sort("qid")
    assert q["adduct"].to_list() == ["[M+H]+", "[M-H]-", "[M+Cl]-"]
    slices = h1_groups(q)
    for group, expected in {"all": [1, 2, 3], "dominant_adducts": [1, 2], "minor_adducts": [3],
                            "mass_lt550": [1], "mass_ge550": [2, 3], "adduct_[M+Cl]-": [3]}.items():
        assert q.filter(slices[group])["qid"].to_list() == expected

    with pytest.raises(ValueError, match="frozen measured owners"):
        h1_query_conditions(queries, meta.with_columns(mol_id=pl.col("mol_id") + 1), masses)


def test_exact_frontier_cutoff_preserves_truth_aliases_ties_and_scored_reach(monkeypatch):
    n = 66
    truth_key = "A" * 14
    scores = [*np.arange(n, 0, -1, dtype=float)]
    keys = [
        [f"{i:014d}" for i in range(n - 1)] + [truth_key],
        ["D" * 14] * 64 + [truth_key, "E" * 14],
        [f"{i:014d}" for i in range(n)],
        [truth_key] + [f"{i:014d}" for i in range(1, n)],
        [f"{i:014d}" for i in range(n - 1)] + [truth_key],
    ]
    db_scores = [scores, scores, [1.] * n, scores, scores]
    truth_scores = [0., 0., 1., 0., None]
    # A real pack can start with a long run of unresolved null keys.
    data = [(0, False, 5 * n + i, None, -1000.) for i in range(150)]
    exact = {5 * n + i: f"{5 * n + i:014d}" for i in range(150)}
    for qid, (db_keys, db, truth) in enumerate(zip(keys, db_scores, truth_scores, strict=True)):
        data.append((qid, True, -1, truth_key, truth))
        for i, (key, score) in enumerate(zip(db_keys, db, strict=True)):
            row = qid * n + i
            exact[row] = key
            data.append((qid, False, row, None, score))
    rows = pl.DataFrame(data, schema=["qid", "is_true", "isomer_row", "mkey", "omni_np"],
                         schema_overrides={"mkey": pl.String}, orient="row")
    queries = rows.select("qid").unique().sort("qid")
    seen = set()
    monkeypatch.setattr("scripts.omni_np.evaluate.grant", lambda: 1)

    class Keys:
        def metric_keys(self, ids, workers):
            assert workers == 1
            seen.update(ids)
            return np.array([exact[i] for i in ids])

    adaptive = exact_frontier(rows, Keys())
    full = rows.with_columns(mkey=pl.Series([exact.get(i, truth_key) for i in rows["isomer_row"]]))
    adaptive, full = [q.with_columns(is_true=(pl.col("mkey") == truth_key).fill_null(False)) for q in (adaptive, full)]
    assert n - 1 not in seen
    assert (3 + 1) * n - 1 not in seen
    assert 2 * n - 2 in seen
    assert 3 * n - 1 in seen
    assert 5 * n - 1 in seen
    assert query_rr(queries, adaptive, ("omni_np",)).equals(query_rr(queries, full, ("omni_np",)))
