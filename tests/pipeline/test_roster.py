"""The served roster's pure parts: windows, the theoretical-precursor rule and exact-probability sampling."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.roster import GUARD, LEGACY, MEASURED, Sampler, window_masses, windows


def test_windows_include_both_ends_and_empty_for_nan():
    mass = np.array([100.0, 100.001, 100.002, 200.0])
    lo, hi = windows(mass, np.array([100.001, 300.0, np.nan]), ppm=10.0)
    assert (lo[0], hi[0]) == (0, 3)  # 100.001 +- 1.0e-3 covers 100.000 .. 100.002 inclusive
    assert lo[1] == hi[1] == 4
    assert lo[2] == hi[2] == 0


def test_window_masses_replace_flagged_bags_deterministically_per_epoch():
    q = np.array([300.0, 300.0, 300.0])
    truth = np.array([300.0, 300.0, np.nan])
    replace = np.array([True, False, True])
    ids = np.array([1, 2, 3], np.uint64)
    errors = np.linspace(-3.0, 3.0, 61)
    m1, swap = window_masses(q, truth, replace, ids, errors)
    m2, _ = window_masses(q, truth, replace, ids, errors[::-1])  # order of the errors does not matter
    assert swap.tolist() == [True, False, False]  # no truth mass: kept
    assert m1[1] == m1[2] == 300.0 and m1[0] == m2[0]
    far, swap_far = window_masses(np.array([300.1]), np.array([300.0]), np.array([True]), ids[:1], errors)
    assert not swap_far[0] and far[0] == 300.1  # 333 ppm off: a wrong precursor, which serving would miss too
    shifts = {window_masses(q, truth, replace, ids, errors, epoch=e)[0][0] for e in range(20)}
    assert len(shifts) > 5 and all(abs(m - 300.0) <= 300.0 * 3e-6 + 1e-12 for m in shifts)


def test_prior_mask_matches_key_ids():
    from casmi.aligned.pack import key_ids
    from casmi.roster.build import _prior_mask

    keys = pl.Series(["AAAAAAAAAAAAAA", "BQJCRHHNABKAKU", "ZZZZZZZZZZZZZZ"])
    prior = np.sort(key_ids(keys[[0, 2]]))
    ik14 = np.array([b"BQJCRHHNABKAKU", b"ZZZZZZZZZZZZZZ", b"", b"AAAAAAAAAAAAAA"], "S14")
    assert _prior_mask(ik14, prior, chunk=3).tolist() == [False, True, False, True]


def _roster(roles, truth_row, tgroup, win):
    # Three groups: rows 0-3 (reps 0-2, row 3 a duplicate of 0), rows 4-5 (reps 4-5), rows 6-9 (reps 6-9).
    group_off = np.array([0, 4, 6, 10])
    group_rep = np.array([3, 2, 4])
    store = SimpleNamespace(group_off=group_off, group_rep=group_rep,
                            group_of=lambda r: np.searchsorted(group_off, r, side="right") - 1)
    table = pl.DataFrame({"truth_row": truth_row, "tgroup": tgroup, "win_lo": [w[0] for w in win],
                          "win_hi": [w[1] for w in win]})
    return SimpleNamespace(store=store, table=table, roles=np.asarray(roles, np.uint16),
                           rep_cum=np.concatenate([[0], np.cumsum(group_rep)]))


def test_formula_sampler_excludes_truth_and_masked_rows_with_exact_q():
    roles = np.zeros(10, np.uint16)
    roles[[7, 8]] = GUARD
    roles[6] = MEASURED  # a label, not an exclusion
    r = _roster(roles, truth_row=[9, -1], tgroup=[2, 0], win=[(2, 3), (0, 1)])
    s = Sampler(r, "formula", exclude=GUARD | LEGACY)
    assert s.allowed.tolist() == [1, 3]  # group 2: 4 reps - 2 guarded - the truth; group 0: 3 reps
    rows, logq = s.draw(np.array([0, 1]), 5, np.random.default_rng(0))
    assert set(rows[0]) == {6}  # with replacement: the one allowed row, every time
    assert set(rows[1]) <= {0, 1, 2}
    assert np.allclose(logq, -np.log([1, 3]))


def test_window_sampler_spans_groups_uniformly_over_representatives():
    roles = np.zeros(10, np.uint16)
    roles[4] = LEGACY
    r = _roster(roles, truth_row=[0], tgroup=[0], win=[(0, 3)])
    s = Sampler(r, "window", exclude=LEGACY)
    assert s.allowed.tolist() == [3 + 2 + 4 - 1 - 1]
    rows, _ = s.draw(np.array([0] * 20000), 1, np.random.default_rng(1))
    got, n = np.unique(rows, return_counts=True)
    assert set(got.tolist()) == {1, 2, 5, 6, 7, 8, 9}  # never the truth 0, its duplicate 3, or the masked 4
    assert n.min() / n.max() > 0.9


def test_sampler_rejects_unknown_scope():
    with pytest.raises(ValueError):
        Sampler(_roster(np.zeros(10, np.uint16), [0], [0], [(0, 1)]), "pool")


def test_catalogue_in_library_follows_the_bag_not_the_row():
    from casmi.roster import LIBRARY, LIBRARY_PANEL, LIBRARY_TRAIN, Roster

    roles = np.zeros(10, np.uint16)
    roles[[0, 1]] = LIBRARY | LIBRARY_TRAIN  # the truth 0 and a rival 1, both with trainable library scans
    roles[2] = LIBRARY  # a rival whose library scans training may not read
    fake = _roster(roles, truth_row=[0, 0], tgroup=[0, 0], win=[(0, 1), (0, 1)])
    r = Roster.__new__(Roster)
    r.store, r.roles = fake.store, fake.roles
    r.table = fake.table.with_columns(qid=pl.Series([0, 1]), pop=pl.Series(["train", "enveda"]),
                                      truth_in_library=pl.Series([False, True]))
    train = r.catalogue(0, exclude=0)
    assert train.rows.tolist() == [0, 1, 2]
    assert train.in_library.tolist() == [False, True, False]  # no other acquisition: the truth is C2/C3 here
    panel = r.catalogue(1, exclude=0)
    assert panel.in_library.tolist() == [True, False, False]  # panels read bench's serving reference only
    r.roles[1] |= LIBRARY_PANEL
    assert r.catalogue(1, exclude=0).in_library.tolist() == [True, True, False]
    r.table = r.table.with_columns(pop=pl.Series(["train", "test"]))
    assert r.catalogue(1, exclude=0).in_library.tolist() == [True, True, True]  # the rehearsal reads LIBRARY
    r.table = r.table.with_columns(pop=pl.Series(["train", "eval"]))
    assert r.catalogue(1, exclude=0).in_library.tolist() == [True, False, False]  # eval reads LIBRARY_EVAL


def test_default_negatives_allow_held_structures_but_not_the_embargo():
    from casmi.roster import C3_ABSENT, EMBARGO, HELD_EXCLUDE, TRAIN_EXCLUDE

    assert TRAIN_EXCLUDE & (GUARD | LEGACY) == 0  # a held structure is a negative, as a hidden truth is
    assert TRAIN_EXCLUDE & EMBARGO and TRAIN_EXCLUDE & C3_ABSENT
    assert HELD_EXCLUDE & GUARD and HELD_EXCLUDE & LEGACY  # the old rule, kept for reproduction


def test_seed_ranges_match_served_find_seeds_tolerance():
    from casmi.roster import seed_ranges

    # |seed + 14 - 114| <= 10 ppm of 114 (.00114): seeds in [99.99886, 100.00114]
    seeds = np.array([90.0, 99.9988, 99.999, 100.0, 100.0011, 100.0012, 110.0])
    lo, hi = seed_ranges(seeds, np.array([114.0, np.nan]), 14.0)
    assert (lo[0], hi[0]) == (2, 5)
    assert hi[1] == lo[1]


def test_edit_routes_read_the_seed_csr_and_drop_c3_seeds(tmp_path):
    from casmi.generate.edits import EDITS
    from casmi.roster import C3_ABSENT, Roster
    from casmi.roster.build import _heap

    n_e = len(EDITS)
    e0 = 0  # products of seed s under edit e: route_product[off[e * n + s] : off[e * n + s + 1]]
    target = EDITS[e0].mass
    seeds = pl.DataFrame({"seed": np.arange(3, dtype=np.uint32), "seed_ik14": ["S0", "S1", "S2"],
                          "seed_smiles": ["C", "CC", "CCC"], "mono": [50.0, 100.0, 100.0005],
                          "seed_coconut": True, "seed_lotus": False, "seed_np_likeness": 0.0,
                          "seed_organisms": [1, 5, 5], "seed_literature": [0, 1, 2], "seed_row": [-1, -1, -1]})
    counts = np.zeros((n_e, 3), np.int64)
    counts[e0, 1], counts[e0, 2] = 3, 1  # seed 1 -> products 0, 1, 3; seed 2 -> product 1
    counts[1, 1] = 1  # another edit's route of seed 1, at another mass: never in range for edit 0's window
    d = tmp_path / "edits"
    d.mkdir()
    seeds.write_parquet(d / "seeds.parquet")
    np.save(d / "route_off.npy", np.concatenate([[0], np.cumsum(counts.ravel())]))
    np.save(d / "route_product.npy", np.array([0, 1, 3, 1, 2], np.uint32))
    # products 0..3: 0 catalogued at row 7, 1 uncatalogued (key K1), 2 another edit's, 3 no InChIKey (dropped)
    np.save(d / "product_ik14.npy", np.array([b"K0", b"K1", b"K2", b""], "S14"))
    np.save(d / "product_mono.npy", np.zeros(4))
    np.save(d / "product_group.npy", np.zeros(4, np.int32))
    np.save(d / "product_cat_row.npy", np.array([7, -1, -1, -1]))
    np.save(d / "product_in_db.npy", np.array([True, False, False, False]))
    heap, end = _heap(["P0", "P1", "P2", "P3"])
    heap.tofile(d / "product_smiles.u8")
    np.save(d / "product_smiles_end.npy", end)
    pl.DataFrame({"qid": [1], "seed": [2]}).write_parquet(d / "c3_excluded.parquet")
    r = Roster.__new__(Roster)
    r.path = tmp_path
    r.roles = np.zeros(10, np.uint16)
    mass = 100.0002 + target
    r.table = pl.DataFrame({"qid": [0, 1, 2], "pop": ["train", "eval", "eval"], "cls": [None, "C3", "C3"],
                            "mass": [mass] * 3, "truth_row": [7, -1, 7], "key": ["Z", "K1", "K0"],
                            "w_start": [0, 0, 0], "w_stop": [10, 5, 10]})
    routes = r.edit_routes(0)
    assert sorted(zip(routes["seed"].to_list(), routes["product"].to_list(), strict=True)) == [(1, 0), (1, 1), (2, 1)]
    assert routes.filter(pl.col("product") == 0)["is_truth"].item() and routes["in_catalogue"].sum() == 1
    assert routes.sort("product")["smiles"].to_list() == ["P0", "P1", "P1"]
    prod = r.edit_products(0).sort("product")
    assert prod["n_routes"].to_list() == [1, 2]
    assert prod.filter(pl.col("product") == 1)["seed_ik14"].item() == "S2"  # organisms tie, more literature wins
    assert r.generated(0).sort("ik14")["n_routes"].to_list() == [1, 2]
    c3 = r.edit_routes(1)  # seed 2 implied by the C3 truth is gone; the uncatalogued truth matches by key
    assert sorted(c3["seed"].to_list()) == [1, 1]
    assert c3.filter(pl.col("is_truth"))["product"].to_list() == [1]
    assert not c3["in_catalogue"].any()
    r.roles[7] = C3_ABSENT  # a C3 truth an edit regenerates is a new row: served eval removed its record
    withheld = r.edit_routes(2)
    assert withheld.filter(pl.col("product") == 0)["is_truth"].item()
    assert not withheld["in_catalogue"].any()
    # `group`: a bag's routes into its own isomer group only, the same rows as filtering the full table after
    np.save(d / "product_group.npy", np.array([0, 1, 0, 0], np.int32))
    del r._edits
    full = r.edit_routes_many([0, 2], smiles=False)
    want = full.join(pl.DataFrame({"qid": pl.Series([0, 2], dtype=pl.UInt32), "g": [1, 0]}), on="qid").filter(
        pl.col("group") == pl.col("g")).drop("g")
    got = r.edit_routes_many([0, 2], smiles=False, group=[1, 0])
    assert got.height and got.height < full.height and got.equals(want)


def test_build_edits_serves_every_bag_its_seeds_products(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import casmi.roster.build as build
    from casmi.generate.edits import EDITS, apply_edit
    from casmi.roster import Roster

    smiles = ["CCO", "c1ccccc1O", "CC(=O)O"]
    from rdkit.Chem import MolFromSmiles
    from rdkit.Chem.Descriptors import ExactMolWt

    mono = [ExactMolWt(MolFromSmiles(s)) for s in smiles]
    order = np.argsort(mono)
    seeds = pl.DataFrame({"seed_ik14": [f"S{i}" for i in order], "seed_smiles": [smiles[i] for i in order],
                          "mono": [mono[i] for i in order], "seed_coconut": True, "seed_lotus": False,
                          "seed_np_likeness": 0.0, "seed_organisms": 0, "seed_literature": 0}).with_row_index(
        "seed").with_columns(seed_row=pl.lit(-1, pl.Int64))
    monkeypatch.setattr(build, "edit_seeds", lambda: seeds)
    monkeypatch.setattr(build, "EDIT_SLICE", 1)  # every task its own slice: the edit's part streams from several
    monkeypatch.setattr("casmi.generate.pipeline.EDIT_CACHE", tmp_path / "cache/edits")
    monkeypatch.setattr("casmi.generate.pipeline.IDENTITY_CACHE", tmp_path / "cache/identities")
    monkeypatch.setattr(build, "c3_exclusions", lambda out, s, w: pl.DataFrame(
        {"qid": [], "seed": []}, schema={"qid": pl.Int64, "seed": pl.UInt32}).write_parquet(
        out / "edits/c3_excluded.parquet") or 0)
    monkeypatch.setattr(build, "IsomerStore", SimpleNamespace(open=lambda unmasked: SimpleNamespace(
        rows_by_key=lambda keys, formulas: np.full(len(keys), 5), groups_of=lambda v: np.full(len(v), 2))))
    (tmp_path / "data/db").mkdir(parents=True)
    monkeypatch.setattr(build, "DATA", tmp_path / "data")
    # the database holds one product of the phenol methylation, cresol, under its key
    pl.DataFrame({"ik14": ["IWDCLRJOBJJRNH"], "formula": ["C7H8O"]}).write_parquet(tmp_path / "data/db/structures.parquet")
    methyl = next(e for e in EDITS if e.name == "attach:methyl")
    phenol = mono[1]
    # bag 0: phenol + methyl; bag 1: phenol itself (same-mass edits: moves and none else); bag 2: no seed at all
    pl.DataFrame({"mass": [phenol + methyl.mass, phenol, 1000.0]}).write_parquet(tmp_path / "queries.parquet")
    report = build.build_edits(tmp_path, workers=1)
    assert report["seeds"] == 3 and report["routes"] > 0
    r = Roster.__new__(Roster)
    r.path = tmp_path
    r.roles = np.zeros(10, np.uint16)
    r.table = pl.DataFrame({"qid": [0, 1, 2], "pop": "train", "cls": None, "mass": [phenol + methyl.mass, phenol, 1000.0],
                            "truth_row": -1, "key": "Z", "w_start": 0, "w_stop": 0})
    expect0 = set().union(*(apply_edit("c1ccccc1O", e) for e in EDITS if abs(e.mass - methyl.mass) < 1e-6))
    got = r.edit_products(0)
    assert set(got["smiles"].to_list()) == expect0
    cresol = got.filter(pl.col("ik14") == "IWDCLRJOBJJRNH")
    assert cresol.height == 1 and cresol["in_db"].item() and cresol["cat_row"].item() == 5
    assert got.filter(~pl.col("in_db"))["cat_row"].eq(-1).all() and got["group"].eq(2).all()
    expect1 = set().union(*(apply_edit("c1ccccc1O", e) for e in EDITS if abs(e.mass) < 1e-6))
    assert set(r.edit_products(1)["smiles"].to_list()) == expect1
    assert r.edit_products(2).height == 0
    many = r.edit_products_many([2, 0, 1])  # one sweep for several bags: each bag's rows as served alone
    for qid in (0, 1, 2):
        assert many.filter(pl.col("qid") == qid).drop("qid").sort("product").equals(r.edit_products(qid).sort("product"))
    gen = r.generated_many([0, 1])
    assert gen.filter(pl.col("qid") == 0).drop("qid").sort("ik14").equals(r.generated(0).sort("ik14"))
    assert gen.select("qid", "ik14").is_unique().all()
    assert r.edit_routes_many([0, 1]).height == r.edit_routes(0).height + r.edit_routes(1).height
    # Same-formula pairs: every product of bag 0 is in group 2 (the fixture store's), none of bag 1's when its
    # truth formula is another group.
    r.table = r.table.with_columns(tgroup=pl.Series([2, 1, 2]))
    pairs = build.same_formula_pairs(r, [0, 1, 2])
    assert set(pairs["product"].to_list()) == set(got["product"].to_list()) and pairs["qid"].unique().to_list() == [0]
    # A metric label from the truths stage marks the product the truth, whatever its catalogue row says.
    m_cresol = got.filter(pl.col("smiles") == "Cc1cccc(O)c1")["product"].item()
    pl.DataFrame({"qid": pl.Series([0], dtype=pl.UInt32), "product": pl.Series([m_cresol], dtype=pl.UInt32)}).write_parquet(
        tmp_path / "edits/truth_products.parquet")
    del r.__dict__["_edits"]
    labelled = r.edit_products(0)
    assert labelled.filter("is_truth")["product"].to_list() == [m_cresol]
    assert not r.edit_products_many([1])["is_truth"].any()
    assert not (tmp_path / "edits/routes.parts").exists() and not (tmp_path / "edits/products.parts").exists()


def test_bag_provenance_merges_every_origin_onto_one_row_per_identity(monkeypatch):
    from casmi.roster import LIBRARY_PANEL, Roster
    from casmi.roster.build import ORIGIN_CATALOGUE, ORIGIN_EDIT, ORIGIN_LIBRARY, ORIGIN_WRITE, bag_provenance

    roles = np.zeros(10, np.uint16)
    roles[5] = LIBRARY_PANEL
    fake = _roster(roles, truth_row=[4], tgroup=[1], win=[(1, 2)])  # window: group 1, reps 4 and 5
    r = Roster.__new__(Roster)
    r.roles = fake.roles
    r.store = SimpleNamespace(**vars(fake.store), ik14=np.array([b"K%013d" % i for i in range(10)], "S14"),
                              key_rows=np.array([5]), key=np.array([b"METRICKEYFIVE5"], "S14"))
    r.table = fake.table.with_columns(qid=pl.Series([0], dtype=pl.UInt32), pop=pl.Series(["np"]),
                                      local=pl.Series(["np-7"]), truth_in_library=pl.Series([False]),
                                      mass=pl.Series([100.0]), key=pl.Series(["K0000000000004"]))
    # The library keys structures by metric key; outside the catalogue identity is the standard InChIKey14 (`ik14`).
    library = pl.DataFrame({
        "lib_mol_id": [1, 2, 3, 4], "key": ["METRICKEYFIVE5", "LIBMETRICAAAAA", "WITHHELDAAAAAA", "NOFORMULAAAAAA"],
        "smiles": ["C5", "CCO", "CCN", "[Xx]"], "mono": [100.0] * 4, "group": pl.Series([1, 1, 1, -1], dtype=pl.Int32),
        "ident_row": [5, -1, -1, -1], "sid": [50, 51, 52, 53], "guard": [False] * 4, "legacy": [False] * 4,
        "panel_withheld": [False, False, True, False], "in_prior": [False] * 4,
        "ik14": ["K0000000000005", "LIBONLYAAAAAAA", "WITHHELDSTDAAA", "NOFORMULASTDAA"]})
    generated = pl.DataFrame({
        "edit_name": ["attach:hexose", "move:methyl", "redox:h2"], "ik14": ["K0000000000004", "LIBONLYAAAAAAA",
                                                                            "TAUTOMERAAAAAA"],
        "group": pl.Series([1, 1, 1], dtype=pl.Int32), "cat_row": [4, -1, -1], "in_catalogue": [True, False, False],
        "is_truth": [True, False, False], "smiles": ["truth-drawn", "OCC", "truth-tautomer"],
        "seed_ik14": ["SEEDAAAAAAAAAA", "SEEDBBBBBBBBBB", "SEEDCCCCCCCCCC"],
        "n_routes": pl.Series([3, 1, 2], dtype=pl.UInt32)})
    writes = pl.DataFrame({"qid": [0] * 5, "source": ["w"] * 5,
                           "smiles": ["C5-drawn", "c1ccccc1", "OCC-best", "not a smiles", "also not one"],
                           "sid": [60, 61, 62, 63, 64],
                           "metric_key": ["METRICKEYFIVE5", "UHOVQNZJYSORNB", "LIBMETRICAAAAA", None, None],
                           "write_logp": pl.Series([-1.0, -2.0, -0.5, -3.0, -4.0], dtype=pl.Float32),
                           "rank": pl.Series([4, 2, 1, 5, 6], dtype=pl.UInt32), "ident_row": [5, -1, -1, -1, -1],
                           "group": pl.Series([1, 1, 1, -1, -1], dtype=pl.Int32), "is_truth": [False] * 5,
                           "generator": ["w@abc"] * 5})
    std = {"c1ccccc1": "UHOVQNZJYSORNB", "OCC-best": "LIBONLYAAAAAAA"}
    monkeypatch.setattr("casmi.roster.build._ik14", lambda smiles: [std.get(s) for s in smiles])
    p = bag_provenance(r, 0, library, writes, generated, "deadbeef0000")
    got = {(row["cat_row"], row["ik14"] or row["smiles"]): row for row in p.iter_rows(named=True)}
    # rows 4, 5; the library-only key (an edit product and a write too); the tautomer product; the no-formula library
    # entry; benzene; two unparseable writes, one row each
    assert len(p) == 8, got.keys()
    truth = got[(4, "K0000000000004")]
    assert truth["origins"] == ORIGIN_CATALOGUE | ORIGIN_EDIT and truth["is_truth"] and truth["origin"] == "catalogue"
    assert (truth["edit_name"], truth["n_routes"], truth["edit_generator"]) == ("attach:hexose", 3, "edits@deadbeef0000")
    assert truth["smiles"] is None and truth["sid"] is None  # a catalogue row's structure is the store's
    five = got[(5, "K0000000000005")]
    assert five["origins"] == ORIGIN_CATALOGUE | ORIGIN_LIBRARY | ORIGIN_WRITE
    assert (five["metric_key"], five["write_rank"], five["write_generator"]) == ("METRICKEYFIVE5", 4, "w@abc")
    lib_only = got[(-1, "LIBONLYAAAAAAA")]
    assert lib_only["origins"] == ORIGIN_LIBRARY | ORIGIN_EDIT | ORIGIN_WRITE and lib_only["origin"] == "edit_product"
    assert (lib_only["smiles"], lib_only["sid"], lib_only["metric_key"]) == ("CCO", 51, "LIBMETRICAAAAA")
    assert (lib_only["edit_generator"], lib_only["write_generator"], lib_only["write_rank"]) == (
        "edits@deadbeef0000", "w@abc", 1)
    tautomer = got[(-1, "TAUTOMERAAAAAA")]
    assert not tautomer["is_truth"] and tautomer["metric_key"] is None  # labels are the reader's, not recomputed
    no_formula = got[(-1, "NOFORMULASTDAA")]
    assert no_formula["origin"] == "library_only" and no_formula["in_window"] and not no_formula["in_truth_formula"]
    benzene = got[(-1, "UHOVQNZJYSORNB")]
    assert benzene["origin"] == "served_write" and benzene["write_logp"] == -2.0 and benzene["in_window"]
    assert {(-1, "not a smiles"), (-1, "also not one")} <= got.keys()
    assert not got[(-1, "not a smiles")]["in_window"]  # a write the store has no formula for
    assert "WITHHELDSTDAAA" not in p["ik14"].to_list()  # bench's serving reference withholds it
    assert p["qid"].unique().to_list() == [0] and p["is_truth"].sum() == 1
    bare = bag_provenance(r, 0, library, None, None, None)
    assert len(bare) == 4 and bare["edit_name"].null_count() == 4 and bare["write_generator"].null_count() == 4


def test_panel_writes_keep_only_guard_clean_bags_of_the_panels(tmp_path):
    import json

    from casmi.roster import Roster
    from casmi.roster.build import panel_writes

    d = tmp_path / "writes/c2"
    d.mkdir(parents=True)
    pl.DataFrame({"qid": pl.Series([0, 0, 1, 2, 3], dtype=pl.UInt32), "smiles": list("ABCDE")}).write_parquet(
        d / "rows.parquet")
    pl.DataFrame({"qid": pl.Series([0, 1, 2], dtype=pl.UInt32),
                  "exposure": ["unseen", "scan", "analogue"]}).write_parquet(d / "exposure.parquet")
    (d / "writer.json").write_text(json.dumps({"checkpoint": {"sha256": "0123456789abcdef"}}))
    r = Roster.__new__(Roster)
    r.path = tmp_path
    r.table = pl.DataFrame({"qid": pl.Series([0, 1, 2, 3], dtype=pl.UInt32), "pop": ["np", "enveda", "train", "np"]})
    by_qid, dropped = panel_writes(r)
    assert list(by_qid) == [0] and by_qid[0]["smiles"].to_list() == ["A", "B"]
    assert by_qid[0]["generator"].unique().to_list() == ["c2@0123456789ab"]
    assert dropped == {"c2": {"rows": 2, "bags": 2}}  # qid 1 trained on its scans; qid 3's exposure is unknown
