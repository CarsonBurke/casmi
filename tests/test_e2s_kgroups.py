"""Formula groups, the scaffold split, the reach v5 reader, drawings and candidate selection of
`casmi.e2s.kgroups`, on small fixtures."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.cache import CSRCache
from casmi.data.splits import CLASS_MIX
from casmi.e2s import kgroups
from casmi.e2s.kdraw import drawings, scaffold_split
from casmi.e2s.kgroups import (
    CAND_SCHEMA,
    DB_DRAWN,
    NEAREST,
    NP_KIND,
    REACH_DB,
    REACH_GEN,
    UNIFORM,
    Candidates,
    Reach,
    chunk_formulas,
    draw_truths,
    drop_ambiguous,
    generated_truth_share,
    list_tiers,
    member,
    select,
    tier_streams,
)
from casmi.e2s.ksel import SelConfig, draw_held
from casmi.generate.products import digests, product_graph, seed_of, skeleton_digest
from casmi.generate.reach import ROW_SCHEMA, ROWS, SEED_SCHEMA, VERSION, seed_graphs
from casmi.structure.certify import certificates
from casmi.structure.digests import skeletons
from casmi.structure.skeleton import SKELETON


def _length_chunk(smiles: list[str]) -> tuple[dict, dict]:
    return {"n": np.array([len(s) for s in smiles], np.int64)}, {}


def test_records_extend_the_shared_cache(tmp_path, monkeypatch):
    from casmi.molstore import GraphRecordCache, MolStore, process_smiles
    from casmi.structure.graph import GROUPS
    from casmi.structure.graph import _graph_chunk as drawn_chunk

    drawn = CSRCache(tmp_path / "drawn", drawn_chunk, GROUPS)
    cache = GraphRecordCache(tmp_path / "mols", drawn)
    (cco,) = cache.rows(pl.Series(["CCO"]), workers=1)
    monkeypatch.setattr(kgroups, "mol_cache", lambda: cache)
    got = kgroups.records(pl.Series(["CCCC", "CCO", "CCCC", "C"]), workers=2, log=lambda m: None)
    assert got.height == 3 and set(got["smiles"]) == {"CCCC", "CCO", "C"}
    assert len(cache) == 3 and dict(got.iter_rows())["CCO"] == cco  # the misses appended; a cached row keeps its row
    store = MolStore(cache)
    for s, i in got.iter_rows():  # the shared store's own records
        np.testing.assert_array_equal(store.atoms(i), process_smiles(s).atom_feat)
    assert len(drawn) == 0  # a drawn store without its database rows is not written


def test_committed_before_is_the_first_row_written_after(tmp_path):
    """A store packed at time t can hold only the rows whose index parts were written by then."""
    cache = CSRCache(tmp_path / "mols", _length_chunk, {None: {"n": (np.int64, ())}})
    cache.rows(pl.Series(["C", "CC"]), workers=1)
    cache.rows(pl.Series(["CCC"]), workers=1)
    first, second = sorted((cache.root / "index").glob("*.parquet"))
    os.utime(first, (100.0, 100.0))
    os.utime(second, (200.0, 200.0))
    assert kgroups.committed_before(cache, 150.0) == int(second.stem) == 2
    assert kgroups.committed_before(cache, 50.0) == 0
    assert kgroups.committed_before(cache, 250.0) == len(cache) == 3


def test_member_is_isin_on_sorted_keys():
    keys = np.array([b"AA", b"BB", b"DD"], "S2")
    x = np.array([b"AA", b"CC", b"DD", b"ZZ", b"00"], "S2")
    assert member(keys, x).tolist() == np.isin(x, keys).tolist() == [True, False, True, False, False]
    assert not member(keys[:0], x).any()


def test_chunk_formulas_balanced_and_within_formula():
    formula = np.array(["A"] * 7 + ["B"] * 2 + ["C"])
    group = chunk_formulas(np.arange(10), formula, 6, np.random.default_rng(0))
    for g in np.unique(group):
        assert len(set(formula[group == g])) == 1
    sizes = sorted(np.bincount(group[formula == "A"])[np.unique(group[formula == "A"])].tolist())
    assert sizes == [3, 4]  # 7 in ceil(7 / 6) = 2 balanced chunks, not 6 + 1
    assert len(np.unique(group[formula == "B"])) == 1 and len(np.unique(group)) == 4


def test_scaffold_split_follows_the_scaffold():
    smiles = ["c1ccccc1CCO", "c1ccccc1CCN", "c1ccccc1C(=O)O", "C1CCNCC1C", "CCCCO", "CCCCN"]
    a = scaffold_split(smiles, 0.5, 1)
    assert a[0] == a[1] == a[2]  # one benzene scaffold
    np.testing.assert_array_equal(a, scaffold_split(smiles, 0.5, 1))  # deterministic
    assert not scaffold_split(smiles, 0.0, 1).any() and scaffold_split(smiles, 1.0, 1).all()


def test_member_skeletons_are_reach_digests():
    # A truth without a store row: its skeleton by its id in the drawn-graph store. Tautomers share it, and it is
    # `skeleton_digest`'s, the one reach's rows carry.
    got = skeletons(["Oc1ccccn1", "O=c1cccc[nH]1", "CCO"], 1)
    assert got[0] == got[1] != got[2] and got[2] == skeleton_digest("CCO")


def frame(rows):
    """Candidate rows (group, kind, owner, key, ident[, db_row]) in `CAND_SCHEMA`."""
    rows = [r if len(r) == 6 else (*r, -1) for r in rows]
    t = pl.DataFrame(rows, schema={"group": pl.Int64, "kind": pl.UInt8, "owner": pl.Int64, "key": pl.String,
                                   "ident": pl.UInt64, "db_row": pl.Int64}, orient="row")
    return t.with_columns(skel=pl.lit(0, pl.UInt64), drawn=pl.col("db_row") < 0, seed=pl.lit(None, pl.Int16),
                          site=pl.lit(None, pl.Int16), sub=pl.lit(None, pl.String)).select(list(CAND_SCHEMA))


def test_select_drops_members_and_repeats_and_keeps_quotas():
    # One group of 2 members (owners 10, 11), cands 10: quota per member (10 - 2) // 2 = 4.
    # Shares of 4: nearest round(.25 * 4) = 1, reach round(.35 * 4) = 1; uniform fills to 4.
    rows = [
        (0, NEAREST, 10, "K_MEMBER11", 1, 1),  # member 11's key: dropped
        (0, NEAREST, 10, "K_N2", 2, 2),
        (0, NEAREST, 10, "K_N3", 3, 3),  # over nearest's cap of 1
        (0, REACH_GEN, 10, "", 100),
        (0, REACH_GEN, 10, "", 100),  # repeat drawing, no key: dropped
        (0, UNIFORM, 10, "K_U1", 11, 11),
        (0, UNIFORM, 10, "K_U2", 12, 12),
        (0, UNIFORM, 10, "K_U3", 13, 13),
        (0, UNIFORM, 10, "K_U4", 14, 14),
        (0, NEAREST, 11, "K_N2", 2, 2),  # member 10's row already: dropped as a repeat
        (0, REACH_GEN, 11, "K_G1", 101),
        (0, REACH_GEN, 11, "K_G1", 102),  # another drawing (tautomer) of a keyed compound: one compound
        (0, UNIFORM, 11, "K_U1", 11, 11),  # repeat
        (0, UNIFORM, 11, "K_U5", 15, 15),
    ]
    mem = pl.DataFrame({"group": [0, 0], "key": ["K_MEMBER10", "K_MEMBER11"]})
    out = select(frame(rows), mem, np.array([2]), 10)
    got = {o: out.filter(pl.col("owner") == o)["ident"].to_list() for o in (10, 11)}
    assert got[10] == [2, 100, 11, 12]  # source order; uniform fills the quota of 4
    assert got[11] == [101, 15]  # nothing left to fill
    assert out["key"].is_in(["K_MEMBER10", "K_MEMBER11"]).sum() == 0
    assert out.columns == list(CAND_SCHEMA)


def ambiguity_frame(rows):
    """(group, skel, key, db_row, ident) rows."""
    return pl.DataFrame(rows, schema={"group": pl.Int64, "skel": pl.UInt64, "key": pl.String, "db_row": pl.Int64,
                                      "ident": pl.UInt64}, orient="row")


def test_drop_ambiguous_keeps_keyed_and_unshared_rows():
    c = ambiguity_frame([(0, 5, "", -1, 1), (0, 6, "", -1, 2), (0, 6, "K", -1, 3), (0, 7, "", -1, 4), (1, 5, "", -1, 5)])
    mem = pl.DataFrame({"group": [0], "skel": [5]}, schema={"group": pl.Int64, "skel": pl.UInt64})
    out = drop_ambiguous(c, mem)
    # Dropped: (0, 5) shares a member's skeleton; (0, 6) keyless shares another compound's. Kept: the keyed (0, 6),
    # the lone (0, 7), and (1, 5) whose group has no such member.
    assert out.select("group", "skel", "key").rows() == [(0, 6, "K"), (0, 7, ""), (1, 5, "")]


def test_drop_ambiguous_keeps_identified_and_repeated_rows():
    c = ambiguity_frame([
        (0, 5, "", 7, 70),  # drawn database row 7, keyless: its store row names it
        (0, 5, "IKSTORE", 7, 0),  # the same compound as the database row: no rival of its drawn copy
        (0, 9, "", -1, 42),
        (0, 9, "", -1, 42),  # the same drawing twice (main and self rows): one compound, kept for `select`
        (0, 11, "", -1, 43),
        (0, 11, "", -1, 44),  # two keyless drawings on one skeleton: either could be the other
    ])
    out = drop_ambiguous(c, pl.DataFrame({"group": [0], "skel": [5]}, schema={"group": pl.Int64, "skel": pl.UInt64}))
    assert out["ident"].to_list() == [70, 0, 42, 42]


def test_select_keeps_the_copy_within_its_members_cap():
    # Two members, quota (10 - 2) // 2 = 4, nearest cap 1. Member 10's nearest copy of db 3 is over its cap (db 2
    # is first); member 11's copy is within its cap and is the one kept, so member 11 is not left short.
    rows = [(0, NEAREST, 10, "K2", 0, 2), (0, NEAREST, 10, "K3", 0, 3), (0, NEAREST, 11, "K3", 0, 3)]
    out = select(frame(rows), pl.DataFrame({"group": [0], "key": ["KM"]}), np.array([2]), 10)
    assert out.select("owner", "db_row").rows() == [(10, 2), (11, 3)]


def test_select_dedupes_database_rows_by_identity_and_keeps_one_of_each_source():
    # One group of 6 members, cands 64: quota (64 - 6) // 6 = 9; natural products' share .05 x 9 rounds to 0 but
    # keeps one. The same database row drawn as a nearest isomer (store InChIKey) and as a drawn reach row
    # (metric key, its own drawing) is one compound.
    rows = [
        (0, NEAREST, 10, "IK_STORE", 0, 7),
        (0, REACH_DB, 10, "K_METRIC", 55, 7),
        (0, NP_KIND, 10, "K_NP1", 0, 8),
        (0, NP_KIND, 10, "K_NP2", 0, 9),
    ]
    mem = pl.DataFrame({"group": [0], "key": ["K_MEMBER"]})
    out = select(frame(rows), mem, np.array([6]), 64)
    assert out["db_row"].to_list() == [7, 8]


def test_generated_truth_share_is_c3_at_the_made_rate():
    owners = pl.DataFrame({"known": [False, False, False, False, True, False],
                           "unblocked": [False, False, False, False, False, True],
                           "status": [None, None, None, None, None, None],
                           "made": [3, None, ROWS, 10, 0, 0]}, schema_overrides={"status": pl.String, "made": pl.UInt16})
    # Novel training owners: the first four; made within ROWS rows: 2 of them (ROWS itself is past the budget).
    c3 = CLASS_MIX["C3"] * 0.5
    assert generated_truth_share(owners) == pytest.approx(c3 / (c3 + CLASS_MIX["C1"] + CLASS_MIX["C2"]))


def test_list_tiers_keep_the_first_draw_and_the_builds_stream():
    eligible = np.sort(np.random.default_rng(7).choice(10_000, 3_000, replace=False))
    # The draw a one-tier build makes (the build before `all_eligible`), and the stream it leaves.
    ref = np.random.default_rng(0)
    ref.random(5)  # the draws before it (formula chunks)
    one = np.sort(ref.choice(eligible, 1_000, replace=False))
    for every in (False, True):
        rng = np.random.default_rng(0)
        rng.random(5)
        tiers = list_tiers(eligible, 1_000, every, rng)
        np.testing.assert_array_equal(tiers[0], one)
        assert rng.bit_generator.state == ref.bit_generator.state  # what follows on the build's stream is unmoved
        if every:
            rest = tiers[1]
            assert len(tiers) == 2 and np.all(np.diff(rest) > 0) and not np.isin(rest, one).any()
            np.testing.assert_array_equal(np.sort(np.r_[one, rest]), eligible)
        else:
            assert len(tiers) == 1
    # A cap above the eligible count lists them all in the first tier and leaves the rest empty.
    tiers = list_tiers(eligible, 50_000, True, np.random.default_rng(0))
    np.testing.assert_array_equal(tiers[0], eligible)
    assert len(tiers[1]) == 0


def test_held_groups_are_listed_alike_with_every_group_listed():
    """S2 (ksel's `draw_held` over a one-tier build's list groups) is drawn from the first tier, which listing every
    eligible group leaves as it was: every held group is listed, and from the same draw."""
    eligible = np.sort(np.random.default_rng(3).choice(80_000, 34_480, replace=False))
    old = list_tiers(eligible, 20_000, False, np.random.default_rng(0))
    new = list_tiers(eligible, 20_000, True, np.random.default_rng(0))
    held = draw_held(np.random.default_rng(SelConfig().seed), old[0], SelConfig().heldout)
    np.testing.assert_array_equal(new[0], old[0])
    np.testing.assert_array_equal(held, draw_held(np.random.default_rng(SelConfig().seed), new[0], SelConfig().heldout))
    assert np.isin(held, new[0]).all() and not np.isin(held, new[1]).any()


def test_draw_truths_first_tier_is_a_one_tier_builds():
    n, target = 5_000, 0.3
    gen = np.random.default_rng(11)
    tier = np.where(gen.random(n) < 0.6, 0, np.where(gen.random(n) < 0.7, 1, -1))
    reachable = (tier >= 0) & (gen.random(n) < 0.5)
    # The one-tier build: one probability over its list members, one uniform per member from the build's stream.
    ref = np.random.default_rng(0)
    p0 = min(1.0, target * int((tier == 0).sum()) / int((reachable & (tier == 0)).sum()))
    one = reachable & (tier == 0) & (ref.random(n) < p0)
    drawn, p = draw_truths(reachable, np.where(tier == 0, 0, -1), tier_streams(np.random.default_rng(0), 0, 1), target)
    np.testing.assert_array_equal(drawn, one)
    assert p == [p0]
    rngs = tier_streams(np.random.default_rng(0), 0, 2)
    drawn, p = draw_truths(reachable, tier, rngs, target)
    np.testing.assert_array_equal(drawn[tier == 0], one[tier == 0])  # tier 1 moves none of tier 0's draws
    assert p[0] == p0 and not drawn[tier < 0].any() and not drawn[~reachable].any()
    for t in (0, 1):  # each tier at the target share of drawn truths among its list truths
        assert drawn[tier == t].mean() == pytest.approx(target, abs=0.03)
    # Tier 1's stream is its own: the same with any state of the build's stream.
    a, b = tier_streams(np.random.default_rng(0), 0, 2)[1], tier_streams(np.random.default_rng(99), 0, 2)[1]
    assert a.bit_generator.state == b.bit_generator.state


SEED = "CCOc1ccc(N)cc1"


@pytest.fixture
def reach_dir(tmp_path):
    """A sealed reach directory of VERSION 5 for owners 3 and 5 (owner 5's self rows, one row deleted)."""
    def rows(spec):
        base = {k: None for k in ROW_SCHEMA}
        return pl.DataFrame([{**base, **r} for r in spec], schema=ROW_SCHEMA)

    main = rows([{"mol_id": 5, "order": 0, "seed": 0, "site": 0, "sub": "*CC", "skel": 1, "ident": 11, "db_row": -1, "deleted": False},
                 {"mol_id": 3, "order": 0, "seed": 0, "site": 2, "sub": "*N", "skel": 2, "ident": 12, "db_row": 4, "deleted": False},
                 {"mol_id": 5, "order": 1, "seed": 1, "site": 0, "sub": "*N", "skel": 3, "ident": 13, "db_row": -1, "deleted": True},
                 {"mol_id": 5, "order": 2, "seed": 1, "site": 1, "sub": "*C", "key": "K", "skel": 4, "ident": 14, "db_row": -1, "deleted": False}])
    own = rows([{"mol_id": 5, "order": 0, "seed": -1, "site": 3, "sub": "[H]*", "skel": 5, "ident": 15, "db_row": -1, "deleted": False}])
    main.write_parquet(tmp_path / "rows.parquet")
    own.write_parquet(tmp_path / "self.parquet")
    pl.DataFrame([{"mol_id": 5, "seed": 0, "smiles": SEED}, {"mol_id": 5, "seed": 1, "smiles": "CCO"}],
                 schema={k: SEED_SCHEMA[k] for k in ("mol_id", "seed", "smiles")}).write_parquet(tmp_path / "seeds.parquet")
    pl.DataFrame({"mol_id": [3, 5, 9], "known": [False, True, False], "unblocked": [False] * 3, "status": [None] * 3,
                  "made": [7, None, ROWS], "made_smiles": ["CCN", None, "CCC"]},
                 schema_overrides={"mol_id": pl.UInt32, "status": pl.String, "made": pl.UInt16}).write_parquet(tmp_path / "owners.parquet")
    (tmp_path / "manifest.json").write_text(json.dumps({"inputs": {"version": VERSION, "parameters": {"rows": ROWS}}}))
    return tmp_path


def test_reach_reads_main_then_self_rows_without_deleted(reach_dir):
    r = Reach(reach_dir, np.array([5, 3]))
    assert r.rows(5)["ident"].to_list() == [11, 14, 15]  # main rows by order, then self rows; 13 deleted
    assert r.rows(5, self_rows=False)["ident"].to_list() == [11, 14]
    assert r.rows(3)["db_row"].to_list() == [4] and r.rows(4).height == 0
    made, made_smiles = r.made(np.array([3, 5, 9, 42]))
    assert made.tolist() == [7, -1, -1, -1] and made_smiles[0] == "CCN"  # 9: ROWS rows is past the budget


def test_reach_refuses_another_version(reach_dir):
    (reach_dir / "manifest.json").write_text(json.dumps({"inputs": {"version": VERSION - 1, "parameters": {"rows": ROWS}}}))
    with pytest.raises(ValueError, match="version"):
        Reach(reach_dir, np.array([5]))
    assert Reach(reach_dir, np.array([5]), version=VERSION - 1).mols.tolist() == [5]  # pinned to the tables' making
    with pytest.raises(ValueError, match="version"):
        Reach(reach_dir, np.array([5]), version=VERSION + 1)


def test_drawings_are_reachs_products(tmp_path):
    # graphs/ holds one seed; the other is made from its SMILES as reach makes a seed it lacks.
    seed_graphs(tmp_path, [SEED])
    seed = seed_of(SEED)
    other = "CC(=O)Oc1ccccc1"
    work = pl.DataFrame({"seed_smiles": [SEED, other, SEED, SEED], "site": [0, 0, 5, 7], "sub": ["*CC", "*N", "[H]*", "*OCC"]},
                        schema={"seed_smiles": pl.String, "site": pl.Int16, "sub": pl.String})
    got = drawings(work, tmp_path, 1, batch=1)
    assert got[0] == "CCC" and got[2] == "Nc1ccccc1" and got[3] == "CCON"
    for (smiles, site, sub), drawn in zip(work.rows(), got, strict=True):
        s = seed if smiles == SEED else seed_of(smiles)
        # The drawing's identity digest is the product graph's: the row reach's `ident` names.
        assert digests(Chem.MolFromSmiles(drawn))[0] == int(certificates(*product_graph(s, site, sub))[1])


class FakeReachSkeletons:
    ik14 = np.array([b"IK%012d" % i for i in range(10)], "S14")
    skel = np.arange(10, dtype=np.uint64) + 100


def reach_rows(n_db: int, n_gen: int) -> pl.DataFrame:
    base = {k: None for k in ROW_SCHEMA}
    rows = [{**base, "mol_id": 5, "order": i, "seed": 0, "site": 1, "sub": "*C", "skel": 900 + i, "ident": 500 + i,
             "db_row": i + 1, "deleted": False} for i in range(n_db)]
    rows += [{**base, "mol_id": 5, "order": n_db + i, "seed": 1, "site": 2, "sub": "*N", "skel": 950 + i, "ident": 600 + i,
              "db_row": -1, "deleted": False} for i in range(n_gen)]
    return pl.DataFrame(rows, schema=ROW_SCHEMA)


def test_pass_one_lists_reach_database_rows_in_reach_order_in_either_form():
    f = FakeReachSkeletons
    cands = Candidates(f.ik14, f.skel)
    cands.add_reach(0, 5, reach_rows(5, 4), np.array([2]), 3, 2, np.random.default_rng(1))
    c = cands.frame()
    db = c.filter(pl.col("kind") == REACH_DB)
    assert db["db_row"].to_list() == [1, 3, 4]  # reach order; db row 2 is a member's
    for r in db.iter_rows(named=True):
        if r["drawn"]:  # reach's drawing: its skeleton, identity and edit
            assert (r["skel"], r["ident"], r["site"], r["key"]) == (900 + r["db_row"] - 1, 500 + r["db_row"] - 1, 1, "")
        else:  # the database row: the store's key and reach's digest of it
            assert (r["skel"], r["ident"], r["site"], r["key"]) == (100 + r["db_row"], 0, None, f"IK{r['db_row']:012d}")
    gen = c.filter(pl.col("kind") == REACH_GEN)
    assert gen.height == 2 and gen["drawn"].all() and (gen["db_row"] == -1).all()


def test_drawn_share_of_reach_database_rows_survives_select():
    # A 6-member group: quota 9, reach_db cap 1, 3 drawn per member. The kept row is listed drawn at DB_DRAWN.
    f = FakeReachSkeletons
    rng = np.random.default_rng(0)
    kept = []
    for _ in range(400):
        cands = Candidates(f.ik14, f.skel)
        cands.add_reach(0, 5, reach_rows(5, 0), np.array([], np.int64), 3, 0, rng)
        kept += select(cands.frame(), pl.DataFrame({"group": [0], "key": ["KM"]}), np.array([6]), 64)["drawn"].to_list()
    assert len(kept) == 400 and abs(np.mean(kept) - DB_DRAWN) < 0.08


def test_reach_refuses_other_inputs(reach_dir):
    inputs = {"build": "b1", "splits": {"a": 1}, "masks": "m", "blocked_skeletons": "s", "skeleton": SKELETON}
    made = json.loads((reach_dir / "manifest.json").read_text())
    made["inputs"] |= inputs
    (reach_dir / "manifest.json").write_text(json.dumps(made))
    Reach(reach_dir, np.array([5])).check(inputs)
    with pytest.raises(ValueError, match="build"):
        Reach(reach_dir, np.array([5])).check(inputs | {"build": "b2"})
    with pytest.raises(ValueError, match="skeleton"):  # rows whose `skel` is of another definition
        Reach(reach_dir, np.array([5])).check(inputs | {"skeleton": "elementgraph"})


def test_worker_modules_import_no_torch():
    # kdraw's forkserver workers import the main module again (`python -m casmi.e2s.kgroups`).
    code = "import sys, casmi.e2s.kgroups, casmi.e2s.kdraw; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
