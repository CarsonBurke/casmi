"""`casmi.omni.mine`: a round's lists (hard rows by margin, uniform rows per origin stratum weighted for the mass
they stand for, the per-group budget, near marks, the origin probe), the margins they read, the universe table, the
scoring table and the store's appends, on hand-built tables."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_forward import setup  # noqa: F401  (module fixture)

from casmi.e2s.kgroups import KINDS, NEAREST, REACH_GEN
from casmi.omni.data import MINED
from casmi.omni.mine import (
    allocate,
    append,
    draw_regime,
    edit_sample,
    lists,
    margins,
    round_lists,
    same_regime,
    table,
    tanimoto_max,
    unbanned,
    universe_table,
)

UNIFORM = KINDS.index("uniform")
# Group 3: three list rows (a NEAREST pair of owner 7, a uniform one), two near and five uniform catalogue rows (the
# last unfeaturised), three generated rows.
POOL = pl.DataFrame({
    "cand": list(range(13)), "group": [3] * 13,
    "src": ["list"] * 3 + ["near"] * 2 + ["uniform"] * 5 + ["edit"] * 3,
    "kind": [NEAREST, NEAREST, UNIFORM] + [MINED] * 7 + [REACH_GEN] * 3, "owner": [7, 7, 7] + [-1] * 7 + [8] * 3,
    "row": [100, 101, 102, 200, 201, 300, 301, 302, 303, 304, 400, 401, 402], "key": list("ABCDEFGHIJKLM"),
    "prow": [-1, -1, -1, 50, 51, 60, 61, 62, 63, 64, -1, -1, -1], "krow": [10, 11, 12] + [-1] * 10,
    "featurised": [True] * 9 + [False] + [True] * 3,
    "drawn": [False] * 10 + [True] * 3})
GROUPS_T = pl.DataFrame({"group": [3], "formula": ["C6H6O"], "pool": [1000], "gen_pool": [500]})
TRUTHS = pl.DataFrame({"group": [3, 3], "drawn": [True, False]})


def mg(**m) -> pl.DataFrame:
    return pl.DataFrame({"group": [3] * len(m), "cand": [int(c[1:]) for c in m], "margin": list(m.values()),
                         "beats": [int(v > 0) for v in m.values()], "queries": [1] * len(m)})


# The strata of POOL: certain (list and near rows) 5, the catalogue sample 4 featurised of a frame of 1000 - 5, the
# generated sample 3 of 500. A sampled row stands for its stratum's size over its rows here.
B_CAT, B_GEN = 995 / 4, 500 / 3


def test_round_lists_take_hard_rows_by_margin_then_uniform_rows_weighted_per_stratum():
    budget = np.zeros(4, np.int64)
    budget[3] = 4
    t, stats = round_lists(budget, POOL, GROUPS_T, mg(c0=2.0, c1=-1.0, c2=3.0, c5=1.0, c9=9.0), TRUTHS, hard_share=0.5)
    assert t.columns == ["group", "row", "kind", "key", "near", "logw"]
    # Two hard rows (the unfeaturised c9 never enters), highest margin first: both enumerated, each standing for
    # itself; then the two uniform rows go to the strata of most mass left, the catalogue and the generated one.
    assert t["row"].head(2).to_list() == [102, 100] and np.allclose(t["logw"].head(2).to_numpy(), 0)
    cat, gen = t.row(2, named=True), t.row(3, named=True)
    assert cat["row"] in {300, 301, 302, 303} and cat["kind"] == MINED and gen["row"] in {400, 401, 402}
    # One row of each stands for its stratum's whole sample: b |R| / m.
    assert np.isclose(cat["logw"], math.log(B_CAT * 4)) and np.isclose(gen["logw"], math.log(B_GEN * 3))
    assert t["near"].to_list() == [-1, 7, -1, -1]  # c0 is owner 7's first NEAREST row listed
    assert stats["hard"] == 2 and stats["uniform"] == {"certain": 0, "catalogue": 1, "generated": 1}
    assert stats["hard_beaters"] == 2
    # Negatives drawn: the generated row, a quarter of the rows; by weight, the pool's own generated share.
    o = stats["origin"]
    assert o["truths_drawn"] == 0.5 and o["negatives_drawn"]["unweighted"] == 0.25
    share = 500 / (2 + 995 + 500)
    assert np.isclose(o["negatives_drawn"]["weighted"], share) and np.isclose(o["auc"]["weighted"], 0.5 * (1.5 - share))
    assert np.isclose(stats["generated_mass"]["group_median"], 500 / 1500)


def test_a_hard_row_of_a_sampled_stratum_keeps_its_sampling_weight():
    """Two-phase sampling: a hard row drawn from the generated sample stands for b = N / s rows, as it did before
    the cut, and the stratum's rest carries the remainder."""
    budget = np.array([0, 0, 0, 2])
    t, stats = round_lists(budget, POOL, GROUPS_T, mg(c11=4.0, c5=1.0), TRUTHS, hard_share=0.5)
    assert t["row"].to_list()[0] == 401 and np.isclose(t["logw"][0], math.log(B_GEN))
    rest = t.row(1, named=True)  # the one uniform row: the catalogue's mass (995) beats the generated rest's (333)
    assert rest["row"] in {300, 301, 302, 303} and np.isclose(rest["logw"], math.log(B_CAT * 4))
    # The listed weights estimate the strata's sizes: 1 hard generated row + 1 for the catalogue's 4 rows.
    assert np.isclose(t["logw"].exp().sum(), B_GEN + 995)
    assert stats["hard_by_src"] == {"edit": 1}


def test_hard_rows_beyond_the_margins_cut_the_budget_to_uniform_rows():
    """With fewer scored rows than the hard share, the rest of the budget is uniform, every stratum's rows standing
    for its mass; when the uniform rows run short, the group says so and the list is shorter."""
    t, stats = round_lists(np.array([0, 0, 0, 12]), POOL, GROUPS_T, mg(c3=0.5), TRUTHS, hard_share=0.5)
    assert t["row"].to_list()[0] == 200 and t.height == 12 and stats["groups_short_uniform"] == 0
    logw = dict(zip(t["row"].to_list(), t["logw"].to_list(), strict=True))
    assert np.allclose([logw[r] for r in (100, 101, 102, 201)], 0)  # the enumerated rest: each itself
    assert np.allclose([logw[r] for r in (300, 301, 302, 303)], math.log(B_CAT))
    assert np.allclose([logw[r] for r in (400, 401, 402)], math.log(B_GEN))
    t, stats = round_lists(np.array([0, 0, 0, 20]), POOL, GROUPS_T, mg(c3=0.5), TRUTHS, hard_share=0.5)
    assert t.height == 12 and stats["groups_short_uniform"] == 1


def test_allocate_splits_the_uniform_rows_by_mass_with_one_each_while_rows_allow():
    assert allocate(5, {"a": 900, "b": 100}, {"a": 10, "b": 10}) == {"a": 4, "b": 1}
    assert allocate(10, {"a": 500, "b": 500}, {"a": 10, "b": 10}) == {"a": 5, "b": 5}
    assert allocate(1, {"a": 900, "b": 100}, {"a": 10, "b": 10}) == {"a": 1, "b": 0}
    assert allocate(5, {"a": 900, "b": 0}, {"a": 10, "b": 10}) == {"a": 5, "b": 0}
    assert allocate(5, {"a": 900, "b": 100}, {"a": 2, "b": 10}) == {"a": 2, "b": 3}  # a short: b takes the rest
    assert allocate(0, {"a": 900, "b": 100}, {"a": 2, "b": 10}) == {"a": 0, "b": 0}


def test_margins_take_each_candidates_largest_over_its_groups_queries():
    t = pl.DataFrame({"qid": [0, 0, 0, 1, 1, 1, 2, 2], "group": [5] * 6 + [6] * 2,
                      "cand": [-1, 1, 2, -1, 1, 2, -1, 4], "is_true": [True, False, False] * 2 + [True, False]})
    score = pl.Series([1.0, 2.0, 0.5, 3.0, 1.0, None, None, 9.0])  # query 2's truth unscored: its rows are left out
    m = margins(t, score).sort("cand")
    assert m["group"].to_list() == [5, 5] and m["cand"].to_list() == [1, 2]
    assert m["margin"].to_list() == [1.0, -0.5] and m["beats"].to_list() == [1, 0] and m["queries"].to_list() == [2, 1]


def test_universe_holds_every_featurised_candidate_at_weight_zero():
    u = universe_table(POOL)
    assert u.columns == ["group", "row", "kind", "key", "near", "logw"] and u.height == 12 and (u["logw"] == 0).all()
    assert u["near"].to_list() == [7] + [-1] * 11


def test_table_puts_each_querys_truth_first_then_its_groups_candidates(tmp_path):
    dest, out = tmp_path / "store", tmp_path / "work"
    for d in (dest / "packed", tmp_path / "spec" / "spectra", out):
        d.mkdir(parents=True)
    (dest / "packed/packed.json").write_text(json.dumps({"molecules": 500, "rows_id": "r1"}))
    POOL.write_parquet(dest / "pool.parquet")
    pl.DataFrame({"qid": [0, 1], "mol_id": [7, 8], "group": [3, 3], "spectra": [[1, 2], [5]], "truth_row": [10, 11]},
                 schema_overrides={"qid": pl.UInt32}).write_parquet(out / "queries.parquet")
    d = table(out, dest, tmp_path / "spec", "t")
    t = pl.read_parquet(d / "table.parquet")
    q0 = t.filter(pl.col("qid") == 0)
    assert q0["row"].to_list() == [10, 100, 101, 102, 200, 201, 300, 301, 302, 303, 400, 401, 402]
    assert q0["is_true"].to_list() == [True] + [False] * 12 and t["ok"].all() and t.height == 26
    assert pl.read_parquet(d / "queries.parquet").columns == ["qid", "spectra"]
    build = json.loads((d / "build.json").read_text())
    assert (d / "packed").resolve() == (dest / "packed").resolve() and "store" in build and "edges_base" not in build
    assert build["rows_id"] == "r1"  # the store's row ids it was built over (`evaluate.score` refuses others)
    assert build["instances"] == 13 * 2 + 13 * 1  # each query's rows through each of its spectra
    d = table(out, dest, tmp_path / "spec", "t1", members=1, per_query=1, edges_base=tmp_path / "e.npz")
    build = json.loads((d / "build.json").read_text())
    assert pl.read_parquet(d / "queries.parquet")["spectra"].to_list() == [[1]] and build["instances"] == 13
    assert build["edges_base"] == str(tmp_path / "e.npz")


def test_slice_rows_are_catalogue_rows_of_the_uniform_stratum_and_hard_rows_by_margin():
    """`widen`'s rows (src "slice") are uniform draws over the same catalogue: hard by margin like any row, and
    otherwise in the catalogue stratum beside the draw's uniform rows."""
    extra = pl.DataFrame({"cand": [13, 14, 15], "group": [3] * 3, "src": ["slice"] * 3, "kind": [MINED] * 3,
                          "owner": [-1] * 3, "row": [500, 501, 502], "key": list("NOP"), "prow": [70, 71, 72], "krow": [-1] * 3,
                          "featurised": [True] * 3, "drawn": [False] * 3})
    pool = pl.concat([POOL, extra])
    budget = np.array([0, 0, 0, 15])  # every row: the uniform rows then stand for their sample alone
    t, stats = round_lists(budget, pool, GROUPS_T, mg(c14=5.0, c3=0.5), TRUTHS, hard_share=0.5)
    assert t["row"].head(2).to_list() == [501, 200] and stats["hard_by_src"] == {"slice": 1, "near": 1}
    # The slice joins the uniform rows as one sample of the catalogue's frame: 7 rows of 995, the hard one too.
    cat = t.filter(pl.col("row").is_between(300, 304) | pl.col("row").is_in([500, 501, 502]))
    assert cat.height == 7 and np.allclose(cat["logw"].to_numpy(), math.log(995 / 7))


def test_a_table_of_one_source_reads_its_groups_queries_only(tmp_path):
    dest, out = tmp_path / "store", tmp_path / "work"
    for d in (dest / "packed", tmp_path / "spec" / "spectra", out):
        d.mkdir(parents=True)
    (dest / "packed/packed.json").write_text(json.dumps({"molecules": 500, "rows_id": "r1"}))
    extra = POOL.filter(pl.col("src") == "uniform").head(2).with_columns(
        cand=pl.Series([20, 21]), group=pl.lit(4, pl.Int64), src=pl.lit("slice"), row=pl.Series([600, 601]))
    pl.concat([POOL, extra]).write_parquet(dest / "pool.parquet")
    pl.DataFrame({"qid": [0, 1, 2], "mol_id": [7, 8, 9], "group": [3, 3, 4], "spectra": [[1], [5], [6]],
                  "truth_row": [10, 11, 12]}, schema_overrides={"qid": pl.UInt32}).write_parquet(out / "queries.parquet")
    t = pl.read_parquet(table(out, dest, tmp_path / "spec", "s", src="slice") / "table.parquet")
    assert t["qid"].unique().to_list() == [2] and t["row"].to_list() == [12, 600, 601]


def test_lists_merge_the_margins_of_a_second_table_and_refuse_a_candidate_scored_twice(tmp_path, monkeypatch):
    import casmi.omni.mine as mine

    dest, out = tmp_path / "store", tmp_path / "work"
    dest.mkdir()
    extra = pl.DataFrame({"cand": [13], "group": [3], "src": ["slice"], "kind": [MINED], "owner": [-1], "row": [500],
                          "key": ["N"], "prow": [70], "krow": [-1], "featurised": [True], "drawn": [False]})
    pl.concat([POOL, extra]).write_parquet(dest / "pool.parquet")
    GROUPS_T.write_parquet(dest / "groups.parquet")

    class G:  # one list group (3) of four non-truth rows and two truths
        g_off = np.array([0, 0, 0, 0, 6])
        l_kind = np.array([0, 0, 1, 1, 1, 1])
        l_drawn = np.array([True, False, False, False, False, False])

    monkeypatch.setattr(mine, "load_groups", lambda groups: (G, None, None))
    # Banned since the store was drawn: list row 1 by its structure's key (its stored key B is not), uniform row 5 by key.
    monkeypatch.setattr(mine, "banned_keys", lambda groups, held, exclude: (np.array(["F", "Z"]), set()))
    monkeypatch.setattr(mine, "structure_keys", lambda groups: pl.DataFrame({"row": [10, 11], "key": ["A", "Z"]}))

    def scored(name, cands, scores):
        d = out / name
        (d / "scores").mkdir(parents=True)
        t = pl.DataFrame({"qid": [0] * (len(cands) + 1), "group": [3] * (len(cands) + 1), "cand": [-1, *cands],
                          "is_true": [True] + [False] * len(cands)}, schema_overrides={"qid": pl.UInt32})
        t.write_parquet(d / "table.parquet")
        pl.DataFrame({"qid": t["qid"], "score": [0.0, *scores]}).write_parquet(d / "scores" / "r.parquet")

    scored("base", [0, 3], [1.0, -2.0])
    scored("wide", [13], [4.0])
    lists(out, dest, "base", "r", also=[("wide", "r")], out_name="r1")
    t = pl.read_parquet(dest / "lists_r1.parquet")
    assert t["row"].head(2).to_list() == [500, 100]  # the slice row's margin (4) above the list row's (1)
    assert not set(t["row"]) & {101, 300}
    assert json.loads((dest / "lists_r1.json").read_text())["banned_candidates"] == 2
    scored("again", [13], [1.0])
    with pytest.raises(AssertionError, match="two tables"):
        lists(out, dest, "wide", "r", also=[("again", "r")], out_name="r2")


def test_tanimoto_max_over_uint64_words():
    fp = np.array([[0b1111, 0], [0b0011, 1]], np.uint64)
    of = np.array([[0b0011, 0], [0, 1]], np.uint64)
    assert np.allclose(tanimoto_max(fp, of), [2 / 4, 2 / 3])


def test_append_maps_catalogue_rows_to_store_rows_appending_only_what_the_store_lacks(setup, tmp_path, monkeypatch):  # noqa: F811
    """A prow whose SMILES the store holds (a kgroups list row, a pool candidate, an earlier append) maps to that
    row; the rest are appended after the last row, with their records, two prows of one SMILES sharing one; the map
    is cumulative; a record a dead call committed but never mapped is found again, not appended twice."""
    from test_e2s_kpack import chunks_of

    import casmi.molstore as molstore
    from casmi.e2s.kpack import PackedStore, append_store, pack_store

    store, _ = setup
    dest = tmp_path / "kmine"
    pack_store([(store, i) for i in (0, 1, 2)], dest / "packed")  # rows 0, 1 kgroups'; 2 a pool candidate's
    (tmp_path / "kmine512").mkdir()
    pl.DataFrame({"row": [0, 1], "smiles": ["S0", "S1"]}, schema_overrides={"row": pl.Int64}).write_parquet(dest / "smiles.parquet")
    pl.DataFrame({"prow": [-1, 10, 11], "row": [0, 1, 2], "smiles": ["S0", "S1", "S2"]},
                 schema_overrides={"prow": pl.Int64, "row": pl.Int64}).write_parquet(dest / "pool.parquet")
    record = {"S3": 2, "S4": 1, "S5": 0, "S6": 1}  # each SMILES' record: the toy store's row
    asked = []

    def featurise(smiles, workers):
        asked.append(sorted(smiles))
        return iter(chunks_of(store, [record[x] for x in smiles], 1))

    monkeypatch.setattr(molstore, "featurise", featurise)
    of = {10: "S1", 11: "S2", 12: "S3", 13: "S3", 14: "S4", 15: "S3", 16: "S2", 17: "S5", 18: "S6"}
    smiles_of = lambda rows: [of[int(r)] for r in rows]  # noqa: E731
    quiet = lambda m: None  # noqa: E731

    r = append(dest, np.array([16, 12, 14, 13, 10, 12]), smiles_of, log=quiet)
    assert r["prow"].to_list() == [16, 12, 14, 13, 10] and r["row"].to_list() == [2, 3, 4, 3, 1]
    assert r["appended"].to_list() == [False, True, True, True, False] and asked == [["S3", "S4"]]
    packed = PackedStore(dest / "packed")
    assert len(packed) == 5 and [packed.atoms(i).tolist() for i in (3, 4)] == [store.atoms(i).tolist() for i in (2, 1)]
    r = append(dest, np.array([15, 12]), smiles_of, log=quiet)  # 15 shares S3, appended by the first call
    assert r["row"].to_list() == [3, 3] and not r["appended"].any() and len(asked) == 1
    m = pl.read_parquet(dest / "rows.parquet").sort("prow")
    assert m["prow"].to_list() == [10, 11, 12, 13, 14, 15, 16] and m["row"].to_list() == [1, 2, 3, 3, 4, 3, 2]
    assert (tmp_path / "kmine512/rows.parquet").resolve() == (dest / "rows.parquet").resolve()

    # A dead call: its journal written and its records committed (S5 at row 5), its map never written.
    pl.concat([pl.read_parquet(dest / "appended.parquet"),
               pl.DataFrame({"smiles": ["S5"], "row": [5]}, schema_overrides={"row": pl.Int64})]).write_parquet(dest / "appended.parquet")
    append_store(dest / "packed", store, [0])
    r = append(dest, np.array([17, 18]), smiles_of, log=quiet)
    assert r["row"].to_list() == [5, 6] and r["appended"].to_list() == [False, True] and asked[-1] == ["S6"]
    assert len(PackedStore(dest / "packed")) == 7


def test_a_store_build_that_dies_after_its_packing_commit_resumes_at_the_pool(setup, tmp_path, monkeypatch):  # noqa: F811
    """The pool and universe phases run after `append_store` commits; a build that dies there reruns only them, the
    partial pack kept (not copied or appended again), and lands the store a clean build would."""
    import casmi.e2s.kgroups as kgroups
    import casmi.e2s.kpack as kpack
    import casmi.molstore as molstore
    from casmi.e2s.kpack import PackedStore, pack_store
    from casmi.omni import mine

    store, _ = setup
    groups, out, s512 = tmp_path / "kgroups", tmp_path / "draw", tmp_path / "kgroups512"
    pack_store([(store, i) for i in (0, 1)], groups / "packed")
    for d in (groups / "spectra", s512 / "spectra", out):
        d.mkdir(parents=True)
    for f in ("members.parquet", "build.json", "smiles.parquet", "smiles.json"):
        (groups / f).write_text("{}")
    cands = pl.DataFrame({"cand": [0, 1, 2, 3], "group": [3] * 4, "src": ["list", "near", "uniform", "edit"],
                          "kind": [NEAREST, MINED, MINED, REACH_GEN], "owner": [7, -1, -1, 8], "krow": [1, -1, -1, -1],
                          "key": list("ABCD"), "smiles": ["S1", "S3", "S4", "S3"]})
    for d in (groups, out):
        cands.write_parquet(d / "cands.parquet")
    GROUPS_T.write_parquet(out / "groups.parquet")
    monkeypatch.setattr(kgroups, "records", lambda s, w, log: pl.DataFrame({"smiles": ["S4", "S3"], "idx": [1, 2]}))
    monkeypatch.setattr(molstore, "mol_cache", lambda: None)
    monkeypatch.setattr(molstore, "MolStore", lambda _: store)
    quiet = lambda m: None  # noqa: E731

    def dies(_):
        raise MemoryError

    with monkeypatch.context() as m:
        m.setattr(mine, "universe_table", dies)
        with pytest.raises(MemoryError):
            mine.store(out, tmp_path / "kmine", groups, s512, log=quiet)
    assert not (tmp_path / "kmine").exists() and len(PackedStore(tmp_path / "kmine.partial/packed")) == 4

    def again(*a, **k):
        raise AssertionError("the committed pack was appended again")

    monkeypatch.setattr(kpack, "append_store", again)
    summary = mine.store(out, tmp_path / "kmine", groups, s512, log=quiet)
    packed = PackedStore(tmp_path / "kmine/packed")
    assert summary["records"] == len(packed) == 4 and [packed.atoms(i).tolist() for i in (2, 3)] == [
        store.atoms(i).tolist() for i in (2, 1)]  # group order: S3's record (cand 1; idx 2) first
    assert summary["rows_id"] == kpack.rows_id(tmp_path / "kmine/packed") is not None
    pool = pl.read_parquet(tmp_path / "kmine/pool.parquet")
    assert pool["row"].to_list() == [1, 2, 3, 2] and (tmp_path / "kmine/universe.parquet").exists()
    assert np.load(tmp_path / "kmine/order.npy").tolist() == [0, 1, 3, 2]
    assert not [p for p in (tmp_path / "kmine").iterdir() if p.name.startswith("packed.")]
    assert (tmp_path / "kmine512/pool.parquet").resolve() == (tmp_path / "kmine/pool.parquet").resolve()


def _old_store(store, tmp_path):
    """A store `store` built before group order (rows 0, 1 kgroups'; 2-4 sampled, in the cache's order), with its
    pool, universe, a list, an edge count, a link to kgroups' file, and a table built over it."""
    from casmi.e2s.kpack import pack_store
    from casmi.e2s.ktrain import keys_of

    dest = tmp_path / "kmine"
    pack_store([(store, i) for i in (0, 1, 2, 1, 0)], dest / "packed")
    (dest / "store.json").write_text(json.dumps({"base_records": 2, "records": 5}))
    pool = pl.DataFrame({"cand": [0, 1, 2, 0, 1], "group": [4, 4, 4, 3, 3], "src": ["list", "near", "uniform", "near", "edit"],
                         "kind": [NEAREST, MINED, MINED, MINED, REACH_GEN], "owner": [7, -1, -1, -1, 8],
                         "key": list("ABCDE"), "row": [1, 3, 2, 4, 3], "featurised": [True] * 5},
                        schema_overrides={"row": pl.Int64})
    pool.write_parquet(dest / "pool.parquet")
    pool.select("group", "row").write_parquet(dest / "universe.parquet")
    pl.DataFrame({"group": [3, 4], "row": [4, 2]}).write_parquet(dest / "lists_r0.parquet")
    np.savez(dest / "edges_m1.npz", keys=keys_of([1, 2, 3], [5, 5, 5]), edges=np.array([1, 2, 3]),
             widest=np.int64(3), hits=np.int64(2))
    (dest / "edges_m1.json").write_text(json.dumps({"missing": 3}))
    pl.DataFrame({"row": [4, 3]}).write_parquet(tmp_path / "kgroups.parquet")
    (dest / "smiles.parquet").symlink_to(tmp_path / "kgroups.parquet")
    t = tmp_path / "work/t"
    t.mkdir(parents=True)
    (t / "packed").symlink_to(dest / "packed", target_is_directory=True)
    pl.DataFrame({"qid": [0, 0, 0], "row": [0, 2, 4]}, schema_overrides={"row": pl.Int64}).write_parquet(t / "table.parquet")
    np.savez(t / "edges.npz", keys=keys_of([0, 2, 4, 4], [5, 5, 5, 6]), edges=np.array([10, 12, 14, 15]),
             widest=np.int64(3), hits=np.int64(2))
    (t / "build.json").write_text(json.dumps({"rows": 3}))
    return dest, t


def test_reorder_puts_an_old_store_in_group_order_and_re_rows_its_files_and_tables(setup, tmp_path):  # noqa: F811
    """After `reorder`, the sampled rows follow (group, cand) with kgroups' rows in place, every record moved with
    its row; each row-keyed file the store holds (pool, universe, list, edge count: keys re-sorted, record naming
    the new rows id) and a table built over it name the same records as before; a link to kgroups' file is not
    written through; store.json records both rows ids. A second reorder changes nothing."""
    from casmi.e2s.kpack import PackedStore, rows_id
    from casmi.e2s.ktrain import keys_of
    from casmi.omni.mine import reorder
    from casmi.omni.train import stale_rows

    store, _ = setup
    dest, t = _old_store(store, tmp_path)
    atoms = lambda p, rows: [p.atoms(int(r)).tolist() for r in rows]  # noqa: E731
    before = PackedStore(dest / "packed")
    rec_pool, rec_table = atoms(before, [1, 3, 2, 4, 3]), atoms(before, [0, 2, 4])

    reorder(dest, [t, t / "."], log=lambda m: None)
    after = PackedStore(dest / "packed")
    new = pl.read_parquet(dest / "pool.parquet")
    assert np.load(dest / "order.npy").tolist() == [0, 1, 4, 3, 2]  # group 3 (cands 0, 1), then group 4's row 2
    assert new["row"].to_list() == [1, 3, 4, 2, 3] and atoms(after, new["row"]) == rec_pool
    assert pl.read_parquet(dest / "universe.parquet")["row"].to_list() == new["row"].to_list()
    assert pl.read_parquet(dest / "lists_r0.parquet")["row"].to_list() == [2, 4]
    assert pl.read_parquet(tmp_path / "kgroups.parquet")["row"].to_list() == [4, 3]  # the link's target untouched
    assert (dest / "smiles.parquet").is_symlink()
    rid = rows_id(dest / "packed")
    assert rid is not None and json.loads((dest / "store.json").read_text()) == {
        "base_records": 2, "records": 5, "rows_from": None, "rows_id": rid}
    e = np.load(dest / "edges_m1.npz")
    assert e["keys"].tolist() == keys_of([1, 3, 4], [5, 5, 5]).tolist() and e["edges"].tolist() == [1, 3, 2]
    assert json.loads((dest / "edges_m1.json").read_text()) == {
        "missing": 3, "store": str((dest / "packed").resolve()), "rows_id": rid}
    assert stale_rows(dest / "edges_m1.npz", dest / "packed") == rid
    tt = pl.read_parquet(t / "table.parquet")
    assert tt["row"].to_list() == [0, 4, 2] and atoms(after, tt["row"]) == rec_table
    e = np.load(t / "edges.npz")
    assert e["keys"].tolist() == sorted(keys_of([0, 4, 2, 2], [5, 5, 5, 6]).tolist())
    assert dict(zip(e["keys"].tolist(), e["edges"].tolist(), strict=True)) == dict(
        zip(keys_of([0, 4, 2, 2], [5, 5, 5, 6]).tolist(), [10, 12, 14, 15], strict=True))
    assert json.loads((t / "build.json").read_text()) == {"rows": 3, "rows_id": rid}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kgroups.parquet", "kmine", "work"]
    assert sorted(p.name for p in t.iterdir()) == ["build.json", "edges.npz", "packed", "table.parquet"]

    snapshot = {p: p.read_bytes() for p in [*dest.glob("*.*"), *t.glob("*.*")] if not p.is_symlink()}
    reorder(dest, [t], log=lambda m: None)
    assert rows_id(dest / "packed") == rid
    assert {p: p.read_bytes() for p in snapshot} == snapshot


def test_reorder_resumes_after_a_crash_and_refuses_what_it_cannot_re_row(setup, tmp_path, monkeypatch):  # noqa: F811
    """A reorder that died between its swap's renames, or inside a table's renames (journal written), finishes on a
    rerun without re-applying anything; a table at another rows id, or a degraded one (linked files), is refused
    before the store is touched; an edge count recorded over the old rows id is refused by training."""
    from casmi.e2s.kpack import PackedStore, rows_id
    from casmi.omni import mine
    from casmi.omni.train import stale_rows

    store, _ = setup
    dest, t = _old_store(store, tmp_path)
    rec_table = [PackedStore(dest / "packed").atoms(r).tolist() for r in [0, 2, 4]]
    (t / "build.json").write_text(json.dumps({"rows": 3, "rows_id": "other"}))
    with pytest.raises(ValueError, match="rebuild"):
        mine.reorder(dest, [t], log=lambda m: None)
    assert rows_id(dest / "packed") is None
    (t / "build.json").write_text(json.dumps({"rows": 3}))
    d = tmp_path / "work/degraded"
    d.mkdir()
    (d / "packed").symlink_to(dest / "packed", target_is_directory=True)
    for name in ("table.parquet", "edges.npz"):
        (d / name).symlink_to(t / name)
    with pytest.raises(ValueError, match="link"):
        mine.reorder(dest, [t, d], log=lambda m: None)
    assert rows_id(dest / "packed") is None and not (dest / "order.npy").exists()

    real = Path.rename
    def die_on_swap(self, target):  # the reorder dies after moving `dest` aside, before the copy goes in
        real(self, target)
        if self == dest:
            raise KeyboardInterrupt
    monkeypatch.setattr(Path, "rename", die_on_swap)
    with pytest.raises(KeyboardInterrupt):
        mine.reorder(dest, [t], log=lambda m: None)
    monkeypatch.setattr(Path, "rename", real)
    assert not dest.exists()

    staged = Path.replace
    def die_in_table(self, target):  # the retable dies after its journal and first rename
        staged(self, target)
        if Path(target).name == "table.parquet":
            raise KeyboardInterrupt
    monkeypatch.setattr(Path, "replace", die_in_table)
    with pytest.raises(KeyboardInterrupt):
        mine.reorder(dest, [t], log=lambda m: None)
    monkeypatch.setattr(Path, "replace", staged)
    assert (t / ".retable.json").exists() and json.loads((t / "build.json").read_text()) == {"rows": 3}

    mine.reorder(dest, [t], log=lambda m: None)
    rid = rows_id(dest / "packed")
    assert pl.read_parquet(t / "table.parquet")["row"].to_list() == [0, 4, 2]  # mapped once, not twice
    assert json.loads((t / "build.json").read_text()) == {"rows": 3, "rows_id": rid}
    assert sorted(p.name for p in t.iterdir()) == ["build.json", "edges.npz", "packed", "table.parquet"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kgroups.parquet", "kmine", "work"]
    assert pl.read_parquet(dest / "pool.parquet")["row"].to_list() == [1, 3, 4, 2, 3]
    after = PackedStore(dest / "packed")
    assert [after.atoms(r).tolist() for r in [0, 4, 2]] == rec_table

    (tmp_path / "elsewhere").mkdir()  # a table over another store is refused, this store permuted or not
    (t / "packed").unlink()
    (t / "packed").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError, match="not a table"):
        mine.reorder(dest, [t], log=lambda m: None)

    (dest / "edges_m1.json").write_text(json.dumps({"store": str(dest / "packed"), "rows_id": None}))
    with pytest.raises(ValueError, match="re-row"):  # this store, counted before its permutation
        stale_rows(dest / "edges_m1.npz", dest / "packed")
    (dest / "edges_m1.json").write_text(json.dumps({"store": str(tmp_path / "kgroups/packed"), "rows_id": None}))
    assert stale_rows(dest / "edges_m1.npz", dest / "packed") == rid  # kgroups' count: its rows never move


def test_reorder_refuses_rows_an_unfinished_append_left_before_touching_the_store(setup, tmp_path):  # noqa: F811
    from casmi.e2s.kpack import rows_id
    from casmi.omni import mine

    store, _ = setup
    dest, _ = _old_store(store, tmp_path)
    pl.DataFrame({"row": [2, 5]}).write_parquet(dest / "appended.parquet")  # row 5: past the store's committed 5
    with pytest.raises(ValueError, match="finish its append"):
        mine.reorder(dest, [], log=lambda m: None)
    assert rows_id(dest / "packed") is None and pl.read_parquet(dest / "pool.parquet")["row"].to_list() == [1, 3, 2, 4, 3]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kgroups.parquet", "kmine", "work"]


def test_unbanned_drops_a_row_banned_by_its_stored_key_or_its_list_rows_structure_key():
    c = pl.DataFrame({"key": ["A", "B", "", "C", "D"], "krow": [10, 11, 12, -1, 13]})
    structure = pl.DataFrame({"row": [10, 11, 12, 13], "key": ["A", "S", "S", "D"]})
    # B's row is an S2 truth's structure under another stored key; the empty stored key (a drawn row) too.
    assert unbanned(c, np.array(["S", "C"]), structure)["key"].to_list() == ["A", "D"]
    assert unbanned(c, np.array([], str), structure).equals(c)
    # An empty ban key bans no row off the lists, and a null key is kept, not silently dropped.
    assert unbanned(c, np.array(["", "C"]), structure)["key"].to_list() == ["A", "B", "", "D"]
    nulls = pl.DataFrame({"key": [None, "A"], "krow": [-1, -1]}, schema={"key": pl.String, "krow": pl.Int64})
    assert unbanned(nulls, np.array(["A"]), structure)["key"].to_list() == [None]


def test_a_widen_takes_its_draws_regime_and_refuses_a_pool_under_another(tmp_path):
    from types import SimpleNamespace

    dest, d = tmp_path / "store", tmp_path / "draw"
    dest.mkdir()
    d.mkdir()
    (tmp_path / "roster").mkdir()
    (dest / "store.json").write_text(json.dumps({"draw": str(d)}))
    (d / "draw.json").write_text(json.dumps({"config": {"roster": str(tmp_path / "roster"), "exclude": 51}}))
    regime = draw_regime(dest)
    assert regime == {"roster": str(tmp_path / "roster"), "exclude": 51, "draw": str(d)}
    same_regime(SimpleNamespace(exclude=51, roster=SimpleNamespace(path=tmp_path / "x/../roster")), regime)
    with pytest.raises(ValueError, match="not its draw's"):
        same_regime(SimpleNamespace(exclude=34, roster=SimpleNamespace(path=tmp_path / "roster")), regime)
    with pytest.raises(ValueError, match="not its draw's"):
        same_regime(SimpleNamespace(exclude=51, roster=SimpleNamespace(path=tmp_path / "v2")), regime)
    (d / "draw.json").write_text(json.dumps({"config": {"near": 32}}))
    with pytest.raises(ValueError, match="records no regime"):
        draw_regime(dest)


def test_round_lists_refuse_a_reach_era_store():
    with pytest.raises(ValueError, match="reach-era"):
        round_lists(np.array([0, 0, 0, 4]), POOL.with_columns(src=pl.lit("reach")), GROUPS_T, mg(c0=1.0), TRUTHS)


class _EditRoster:
    """A roster's table and served one-edit routes: bags 0 and 1 are member 10's (one bag a member is routed), bag 2
    member 11's, bag 3 another group's member. Window rows [0, 100)."""
    path = Path("fake-roster")
    table = pl.DataFrame({"qid": [0, 1, 2, 3], "pop": ["train"] * 4, "mol_id": [10, 10, 11, 12],
                          "formula": ["C6H6O"] * 3 + ["C7H8O"], "kgroup": [3, 3, 3, 4], "tgroup": [5, 5, 5, 6],
                          "w_start": [0] * 4, "w_stop": [100] * 4}, schema_overrides={"qid": pl.UInt32})
    # product: (ik14, group, cat_row, is_truth). 2 is of another formula, 3 a database row of the window, 4 the bag's
    # truth; 11 a database compound whose record is outside the window (served as generated); 12 another spelling
    # of 1's compound.
    ROUTES = {0: [(1, "I1", 5, -1, False), (2, "I2", 6, -1, False), (3, "I3", 5, 7, False), (4, "I4", 5, -1, True),
                  (5, "I5", 5, -1, False), (12, "I1", 5, -1, False)],
              1: [(9, "I9", 5, -1, False)],
              2: [(5, "I5", 5, -1, False), (6, "I6", 5, -1, False), (7, "I7", 5, -1, False), (8, "I8", 5, -1, False),
                  (11, "I11", 5, 500, False)]}

    def __init__(self):
        self.routed, self.calls = [], []

    def edit_routes_many(self, qids, exclude, smiles, group=None):
        self.routed += list(qids)
        self.calls.append(sorted(int(q) for q in qids))
        # `group`: the bag's own isomer group only, as the roster's (`test_roster`'s check of it)
        want = dict(zip((int(q) for q in qids), group, strict=True)) if group is not None else {}
        rows = [(q, *r) for q in qids for r in self.ROUTES.get(int(q), []) if int(q) not in want or r[2] == want[int(q)]]
        return pl.DataFrame(rows, schema={"qid": pl.UInt32, "product": pl.Int64, "ik14": pl.String, "group": pl.Int32,
                                          "cat_row": pl.Int64, "is_truth": pl.Boolean}, orient="row")

    def product_smiles(self, products):
        return pl.DataFrame({"product": np.asarray(products, np.int64), "smiles": [f"P{p}" for p in products]})


def _edit_run(monkeypatch, k, chunk=4096, other=False):
    from types import SimpleNamespace

    keys = {"P1": "K1", "P5": "BAN", "P6": "OWN", "P7": "K7", "P8": "TAK", "P11": "K11"}
    monkeypatch.setattr("casmi.e2s.isomers.metric_keys_of", lambda sm, w: np.array([keys[s] for s in sm], "S14"))
    monkeypatch.setattr("casmi.structure.digests.skeletons",
                        lambda sm, w, extend=True: np.array([99 if s == "P7" else 1 for s in sm], np.uint64))
    roster = _EditRoster()
    pool = SimpleNamespace(roster=roster, exclude=0, skels=np.array([99], np.uint64))
    g = SimpleNamespace(mol_id=np.array([10, 11, 12]))
    info = [(3, "C6H6O", 100, np.array([0, 1]))] + ([(4, "C7H8O", 100, np.array([2]))] if other else [])
    own = pl.DataFrame({"group": [3], "key": ["OWN"]})
    taken = pl.DataFrame({"group": [3], "key": ["TAK"]})
    return roster, *edit_sample(g, info, pool, np.array(["BAN"]), own, taken, k,
                                np.random.default_rng(0), 1, log=lambda m: None, chunk=chunk)


def test_edit_sample_reads_the_members_served_edit_products_in_their_formula(monkeypatch):
    """The generated stratum: one training bag a member, its products in the group's formula that are neither its
    truth nor a database row of its window, one per (group, compound); then the key and skeleton filters, and the
    stratum's size as its distinct compounds times the sample's survival."""
    roster, t, sizes, counts = _edit_run(monkeypatch, 8)
    assert sorted(roster.routed) == [0, 2]  # member 10's second bag is not routed
    # Compounds 1 (two spellings, one row), 5 (from both members), 6, 7, 8 and 11: all sampled (k + k // 4 >= 6).
    assert counts["edit_products"] == 6 and counts["edit_blocked"] == 1 and counts["edit_keyed_out"] == 3
    assert sorted(t.rows()) == [(3, 10, "K1", "P1"), (3, 11, "K11", "P11")]
    assert sizes == {3: 2} and counts["edit_bags"] == 2


def test_edit_sample_sizes_its_stratum_by_the_survival_of_a_smaller_sample(monkeypatch):
    _, t, sizes, counts = _edit_run(monkeypatch, 4)  # 5 of the 6 compounds sampled
    assert counts["edit_sampled"] == t.height and set(t["key"]) <= {"K1", "K11"}
    assert sizes.get(3, 0) == round(6 * t.height / 5)


def test_edit_sample_routes_a_groups_bags_in_one_chunk(monkeypatch):
    """Chunks end only at a group's end: a compound both members reach is still one row with chunks of one bag."""
    roster, t, sizes, counts = _edit_run(monkeypatch, 8, chunk=1, other=True)
    assert roster.calls == [[0, 2], [3]]
    assert counts["edit_products"] == 6 and sizes == {3: 2}
    assert sorted(t.rows()) == [(3, 10, "K1", "P1"), (3, 11, "K11", "P11")]


def test_edit_sample_refuses_a_member_whose_training_bag_is_of_another_group():
    from types import SimpleNamespace

    roster = _EditRoster()
    pool = SimpleNamespace(roster=roster, exclude=0, skels=np.zeros(0, np.uint64))
    with pytest.raises(ValueError, match="another kgroups group or formula"):
        edit_sample(SimpleNamespace(mol_id=np.array([12])), [(3, "C6H6O", 1, np.array([0]))], pool, np.array([]),
                    pl.DataFrame({"group": [], "key": []}, schema={"group": pl.Int64, "key": pl.String}),
                    pl.DataFrame({"group": [], "key": []}, schema={"group": pl.Int64, "key": pl.String}), 4,
                    np.random.default_rng(0), 1, log=lambda m: None)
