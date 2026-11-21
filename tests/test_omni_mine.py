"""`casmi.omni.mine`: a round's lists (hard rows by margin, uniform rows weighted for the pool they stand for, the
per-group budget, near marks), the margins they read, the universe table and the scoring table, on hand-built
tables."""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl

from casmi.e2s.kgroups import NEAREST, REACH_GEN
from casmi.omni.data import MINED
from casmi.omni.mine import margins, round_lists, table, tanimoto_max, universe_table

# Group 3: two list rows (a NEAREST pair of owner 7, a generated one), four near and four uniform pool rows.
POOL = pl.DataFrame({
    "cand": list(range(10)), "group": [3] * 10,
    "src": ["list", "list", "list", "near", "near", "uniform", "uniform", "uniform", "uniform", "uniform"],
    "kind": [NEAREST, NEAREST, REACH_GEN] + [MINED] * 7, "owner": [7, 7, 7] + [-1] * 7,
    "row": [100, 101, 102, 200, 201, 300, 301, 302, 303, 304], "key": list("ABCDEFGHIJ"),
    "prow": [-1, -1, -1, 50, 51, 60, 61, 62, 63, 64],
    "featurised": [True] * 9 + [False]})
GROUPS_T = pl.DataFrame({"group": [3], "formula": ["C6H6O"], "pool": [1000]})


def mg(**m) -> pl.DataFrame:
    return pl.DataFrame({"group": [3] * len(m), "cand": [int(c[1:]) for c in m], "margin": list(m.values()),
                         "beats": [int(v > 0) for v in m.values()], "queries": [1] * len(m)})


def test_round_lists_take_hard_rows_by_margin_then_weighted_uniform_rows():
    budget = np.zeros(4, np.int64)
    budget[3] = 4
    t, stats = round_lists(budget, POOL, GROUPS_T, mg(c0=2.0, c1=-1.0, c2=3.0, c5=1.0, c9=9.0), hard_share=0.5)
    assert t.columns == ["group", "row", "kind", "key", "near", "logw"]
    # Two hard rows (the unfeaturised c9 never enters), highest margin first; then two uniform rows not hard.
    assert t["row"].head(2).to_list() == [102, 100] and (t["logw"].head(2) == 0).all()
    uni = t.tail(2)
    assert set(uni["row"].to_list()) <= {300, 301, 302, 303} and uni["kind"].to_list() == [MINED, MINED]
    # The generated row is no catalogue row: only c0 leaves the mass, so N_rest = 999 over m = 2.
    assert np.allclose(uni["logw"].to_numpy(), math.log(999 / 2))
    assert t["near"].to_list() == [-1, 7, -1, -1]  # c0 is owner 7's first NEAREST row listed
    assert stats["hard"] == 2 and stats["uniform"] == 2 and stats["hard_beaters"] == 2


def test_hard_rows_beyond_the_margins_cut_the_budget_to_uniform_rows():
    """With fewer scored rows than the hard share, the rest of the budget is uniform; when the uniform rows run
    short, the group says so and the list is shorter."""
    budget = np.array([0, 0, 0, 6])
    t, stats = round_lists(budget, POOL, GROUPS_T, mg(c3=0.5), hard_share=0.5)
    assert t["row"].to_list()[0] == 200 and t.height == 1 + 4  # one hard; all four featurised uniform rows
    assert stats["groups_short_uniform"] == 1
    assert np.allclose(t["logw"].tail(4).to_numpy(), math.log(999 / 4))


def test_margins_take_each_candidates_largest_over_its_groups_queries():
    t = pl.DataFrame({"qid": [0, 0, 0, 1, 1, 1, 2, 2], "group": [5] * 6 + [6] * 2,
                      "cand": [-1, 1, 2, -1, 1, 2, -1, 4], "is_true": [True, False, False] * 2 + [True, False]})
    score = pl.Series([1.0, 2.0, 0.5, 3.0, 1.0, None, None, 9.0])  # query 2's truth unscored: its rows are left out
    m = margins(t, score).sort("cand")
    assert m["group"].to_list() == [5, 5] and m["cand"].to_list() == [1, 2]
    assert m["margin"].to_list() == [1.0, -0.5] and m["beats"].to_list() == [1, 0] and m["queries"].to_list() == [2, 1]


def test_universe_holds_every_featurised_candidate_at_weight_zero():
    u = universe_table(POOL)
    assert u.columns == ["group", "row", "kind", "key", "near", "logw"] and u.height == 9 and (u["logw"] == 0).all()
    assert u["near"].to_list() == [7] + [-1] * 8


def test_table_puts_each_querys_truth_first_then_its_groups_candidates(tmp_path):
    dest, out = tmp_path / "store", tmp_path / "work"
    for d in (dest / "packed", tmp_path / "spec" / "spectra", out):
        d.mkdir(parents=True)
    POOL.write_parquet(dest / "pool.parquet")
    pl.DataFrame({"qid": [0, 1], "mol_id": [7, 8], "group": [3, 3], "spectra": [[1, 2], [5]], "truth_row": [10, 11]},
                 schema_overrides={"qid": pl.UInt32}).write_parquet(out / "queries.parquet")
    d = table(out, dest, tmp_path / "spec", "t")
    t = pl.read_parquet(d / "table.parquet")
    q0 = t.filter(pl.col("qid") == 0)
    assert q0["row"].to_list() == [10, 100, 101, 102, 200, 201, 300, 301, 302, 303]
    assert q0["is_true"].to_list() == [True] + [False] * 9 and t["ok"].all() and t.height == 20
    assert pl.read_parquet(d / "queries.parquet").columns == ["qid", "spectra"]
    build = json.loads((d / "build.json").read_text())
    assert (d / "packed").resolve() == (dest / "packed").resolve() and "store" in build and "edges_base" not in build
    assert build["instances"] == 10 * 2 + 10 * 1  # each query's rows through each of its spectra
    d = table(out, dest, tmp_path / "spec", "t1", members=1, per_query=1, edges_base=tmp_path / "e.npz")
    build = json.loads((d / "build.json").read_text())
    assert pl.read_parquet(d / "queries.parquet")["spectra"].to_list() == [[1]] and build["instances"] == 10
    assert build["edges_base"] == str(tmp_path / "e.npz")


def test_tanimoto_max_over_uint64_words():
    fp = np.array([[0b1111, 0], [0b0011, 1]], np.uint64)
    of = np.array([[0b0011, 0], [0, 1]], np.uint64)
    assert np.allclose(tanimoto_max(fp, of), [2 / 4, 2 / 3])


def test_a_hard_write_outside_the_catalogue_leaves_the_mass_whole():
    """A write the catalogue lacks is listed as itself and stands for no pool row; one it holds is a pool row."""
    writes = pl.DataFrame({"cand": [10, 11], "group": [3, 3], "src": ["write", "write"], "kind": [MINED, MINED],
                           "owner": [-1, -1], "row": [400, 401], "key": ["W0", "W1"], "featurised": [True, True],
                           "prow": [-1, 70]})
    pool = pl.concat([POOL, writes.select(POOL.columns)])
    budget = np.array([0, 0, 0, 4])
    t, _ = round_lists(budget, pool, GROUPS_T, mg(c10=5.0, c11=4.0), hard_share=0.5,
                       sources=("list", "near", "uniform", "write"))
    assert t["row"].head(2).to_list() == [400, 401]
    assert np.allclose(t["logw"].tail(2).to_numpy(), math.log(999 / 2))  # only the catalogued write leaves the mass


def test_writes_are_a_flagged_slice_left_out_of_the_lists_by_default():
    """Writes are in-sample for the writer, so a round lists none unless asked; their margins are read against the
    hard cut either way."""
    writes = pl.DataFrame({"cand": [10, 11], "group": [3, 3], "src": ["write", "write"], "kind": [MINED, MINED],
                           "owner": [-1, -1], "row": [400, 401], "key": ["W0", "W1"], "featurised": [True, True],
                           "prow": [-1, 70]})
    pool = pl.concat([POOL, writes.select(POOL.columns)])
    budget = np.array([0, 0, 0, 4])
    m = mg(c0=2.0, c2=3.0, c10=5.0, c11=1.0)
    t, stats = round_lists(budget, pool, GROUPS_T, m, hard_share=0.5)
    assert not t["row"].is_in([400, 401]).any() and t["row"].head(2).to_list() == [102, 100]
    # The hard cut is c0's 2.0: W0 (5.0) would have made it, W1 (1.0) not; both beat their truth.
    assert stats["writes"] == {"scored": 2, "beaters": 2, "over_hard_cut": 1, "groups_over_hard_cut": 1}
    assert "write" not in stats["hard_by_src"] and stats["sources"] == ["list", "near", "uniform"]
    t, stats = round_lists(budget, pool, GROUPS_T, m, hard_share=0.5, sources=("list", "near", "uniform", "write"))
    assert t["row"].head(2).to_list() == [400, 102] and stats["hard_by_src"] == {"write": 1, "list": 1}
