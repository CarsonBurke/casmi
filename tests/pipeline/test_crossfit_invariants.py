from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.pipeline.crossfit import FOLDS, OUT, catalogue, folds, roster

pytestmark = [pytest.mark.slow("reads the 274k-molecule relations and the 90M-row store"), pytest.mark.skipif(not (OUT / "roster.parquet").exists(), reason="crossfit artefacts not built")]


@pytest.fixture(scope="module")
def table() -> pl.DataFrame:
    return folds.load().sort("mol_id")


@pytest.fixture(scope="module")
def relations() -> dict:
    return folds.relations()


def test_no_family_or_cluster_crosses_folds(table):
    for unit in ("family", "cluster"):
        assert table.group_by(unit).agg(pl.col("fold").n_unique())["fold"].max() == 1
    if folds.generation() == folds.GENERATION:
        assert table.group_by("family").agg(pl.col("cluster").n_unique())["cluster"].max() == 1


def test_fit_holds_no_relative_of_a_held_molecule(table, relations):
    fold, buffer = table["fold"].to_numpy(), table["buffer"].to_numpy()
    held_sets = [(k,) for k in range(FOLDS)] + [(j, k) for j in range(FOLDS) for k in range(j + 1, FOLDS)]
    spec = folds.specific_scaffolds(relations) if "scaffold_rings" in relations else (relations["scaffold"] >= 0)
    labels = [("skeleton", relations["skeleton"], relations["skeleton"] != 0), ("scaffold", relations["scaffold"], spec)]
    for held in held_sets:
        fit = folds.fit_mask(fold, buffer, held)
        judged = np.isin(fold, held)
        assert not (fit & judged).any()
        for name, label, real in labels:
            assert not np.isin(label[judged & real], label[fit & real]).any(), (held, name)
        for a, b in ((relations["alias_a"], relations["alias_b"]), (relations["morgan_a"], relations["morgan_b"])):
            assert not ((fit[a] & judged[b]) | (fit[b] & judged[a])).any(), held


def test_no_held_out_truth_key_in_fit(table):
    fold, buffer = table["fold"].to_numpy(), table["buffer"].to_numpy()
    key = table["key"].rank("dense").to_numpy()
    for k in range(FOLDS):
        fit = folds.fit_mask(fold, buffer, (k,))
        assert not np.isin(key[fold == k], key[fit]).any()


def test_absent_roster_disjoint_from_catalogue_under_metric_key():
    from casmi.models.e2s.isomers import IsomerStore

    t = roster.load()
    absent = t.filter("absent").unique("mol_id")
    cat = catalogue.Catalogue()
    assert not absent["key"].is_in(cat.ext["metric_key"].implode()).any()
    assert (cat.ext_row_of(absent["key"].to_list()) < 0).all()
    store = IsomerStore(unmasked=True)
    rng = np.random.default_rng(0)
    sample = absent.sample(100, seed=0)
    for key, mass in zip(sample["key"].to_list(), sample["mass"].to_list(), strict=True):
        lo, hi, _, _ = cat.window(np.array([mass]), 1.0)
        rows = np.arange(lo[0], hi[0])
        rows = np.sort(rows[rng.permutation(len(rows))[:300]])
        assert key not in set(store.metric_keys(rows).astype(str).tolist())


def test_present_truth_rows_carry_the_truth_key():
    from casmi.models.e2s.isomers import IsomerStore

    t = roster.load().filter(~pl.col("absent")).unique("mol_id").sample(300, seed=1)
    cat, store = catalogue.Catalogue(), IsomerStore(unmasked=True)
    rows = t["truth_row"].to_numpy()
    in_store = rows < cat.n
    keys = np.array(t["key"].to_list())
    assert store.metric_keys(rows[in_store]).astype(str).tolist() == keys[in_store].tolist()
    assert cat.ext["metric_key"].to_numpy()[rows[~in_store] - cat.n].tolist() == keys[~in_store].tolist()


@pytest.fixture(scope="module")
def source():
    from casmi.pipeline.crossfit import lists

    table = roster.load()
    return lists.Lists(lists.instrument_ppm(table, np.arange(table.height)), table)


def test_lists_show_the_truth_only_when_catalogued_and_never_when_withheld(source):
    t = source.table
    rng = np.random.default_rng(0)
    bags = np.sort(rng.choice(np.flatnonzero(source.usable & (t["domain"].to_numpy() == "timstof")), 600, replace=False))
    scans, mass = source.view(bags, None)
    for part in source.plan(bags, mass, 64, 200_000)[:6]:
        plain = source.batch(bags[part], scans[part], mass[part])
        held = source.batch(bags[part], scans[part], mass[part], np.ones(len(part), bool))
        absent = source.truth_row[plain.bag] < 0
        assert (plain.target[absent] < 0).all() and (held.target < 0).all()
        listed = plain.target >= 0
        assert (plain.rows[plain.target[listed]] == source.truth_row[plain.bag][listed]).all()
        seen, hidden = plain.seen(), held.seen()
        assert seen[np.flatnonzero(listed), plain.target[listed]].all()
        assert not hidden[np.flatnonzero(listed), plain.target[listed]].any()
        assert not (hidden & ~seen).any()
        gone = seen & ~hidden
        assert ((plain.skel[None, :] & plain.bit[:, None]) != 0)[gone].all()
        assert (plain.fp == held.fp).all() and (plain.rows == held.rows).all()


def test_fit_and_watch_bags_hold_no_held_fold_molecule(source, table):
    import importlib.util

    from casmi.pipeline.crossfit import ROOT

    spec = importlib.util.spec_from_file_location("train_scorer", ROOT / "scripts/crossfit/train_scorer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fold, buffer = table["fold"].to_numpy(), table["buffer"].to_numpy()
    for k in (0, 3):
        train, watch = module.split(source.table, (k,))
        used = np.r_[train, watch]
        assert not np.intersect1d(train, watch).size
        assert folds.fit_mask(fold, buffer, (k,))[source.mol_id[used]].all()
        assert (source.fold[used] != k).all()
        assert not np.isin(source.table["cluster"].to_numpy()[watch], source.table["cluster"].to_numpy()[train]).any()
        assert (module.usable_bags(source.table) == source.usable).all()


def test_cells_partition_the_roster(source):
    t = roster.judged(source.table)
    cells = roster.cell(t)
    assert cells.null_count() == 0
    parts = cells.str.split("|")
    assert set(parts.list.get(0).unique()) == {"absent", "present"}
    assert set(parts.list.get(1).unique()) == {"np", "other", "synth"}
    assert not t.filter(pl.col("absent") & (pl.col("domain") == "timstof") & pl.col("np")).height


def test_folds_s2_balance_metadata_and_single_library_bags(table, relations):
    import json

    meta = json.loads((OUT / "folds.json").read_text())
    if meta.get("generation") != folds.GENERATION:
        pytest.skip("folds artefact is from an earlier generation")
    assert meta["cluster_definition"] == folds.CLUSTER_DEFINITION
    assert meta["min_scaffold_rings"] == folds.MIN_SCAFFOLD_RINGS
    assert max(meta["largest_clusters"]) < 10_000
    npt = [f["np_timstof"] for f in meta["folds"]]
    npl = [f["np_like"] for f in meta["folds"]]
    assert max(npt) - min(npt) <= 5
    assert max(npl) - min(npl) <= 500
    assert min(f["np_timstof_clusters"] for f in meta["folds"]) >= 25
    t = roster.load()
    from casmi.pipeline.crossfit import pack

    p = pack.load()
    row_of = np.asarray(p["row_of"])
    shared = np.asarray(p["shared"])
    all_rows = row_of[t["all_scans"].explode().to_numpy()]
    assert not shared[all_rows].any()
    store_meta = pl.read_parquet(folds.ROOT / "data/corpus/spectra_store/meta.parquet", columns=["lib"]).with_row_index("scan")
    sample = t.sample(min(2000, t.height), seed=0)
    exp = sample.select("bag", "source", "all_scans").explode("all_scans").rename({"all_scans": "scan"}).join(store_meta, on="scan")
    assert (exp["lib"] == exp["source"]).all()
    assert t.select(pl.col("libs").list.contains(pl.col("source"))).to_series().all()


def test_cluster_bootstrap_se_not_anti_conservative_against_cut_edges(table, relations):
    import json

    meta = json.loads((OUT / "folds.json").read_text())
    if meta.get("generation") != folds.GENERATION:
        pytest.skip("folds artefact is from an earlier generation")
    s2_rr = folds.ROOT / "runs/crossfit/panel_s2/heldout/rr/all/analog__class.parquet"
    s2_staged = OUT / "panel_s2/staged_bags.parquet"
    if s2_rr.exists() and s2_staged.exists():
        rr_path, staged_path = s2_rr, s2_staged
    else:
        rr_path = folds.ROOT / "runs/crossfit/heldout/rr/all/analog__class.parquet"
        staged_path = folds.ROOT / "data/tmp/v13_crossfit_20261212/staged_bags.parquet"
    if not rr_path.exists() or not staged_path.exists():
        pytest.skip("heldout analog rr or staged bag map not available")
    staged = pl.read_parquet(staged_path, columns=["bag", "mol_id", "cell"])
    df = pl.read_parquet(rr_path).join(staged, on="bag")
    clu_of = table["cluster"].to_numpy()
    fold_of = table["fold"].to_numpy()
    a, b = relations["morgan_a"].astype(np.int64), relations["morgan_b"].astype(np.int64)
    same = fold_of[a] == fold_of[b]
    af, bf = a[same], b[same]
    sub = df.filter(pl.col("cell") == "present|np|timstof")
    mols = sub["mol_id"].to_numpy()
    stats = folds.cluster_se_comparison(mols, sub["rr"].to_numpy(), clu_of[mols], af, bf)
    assert stats["se_gap"] <= 0.005, stats
