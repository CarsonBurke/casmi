from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.crossfit import FOLDS, OUT, catalogue, folds, roster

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
    assert table.group_by("family").agg(pl.col("cluster").n_unique())["cluster"].max() == 1


def test_fit_holds_no_relative_of_a_held_molecule(table, relations):
    fold, buffer = table["fold"].to_numpy(), table["buffer"].to_numpy()
    held_sets = [(k,) for k in range(FOLDS)] + [(j, k) for j in range(FOLDS) for k in range(j + 1, FOLDS)]
    labels = {"skeleton": relations["skeleton"], "scaffold": relations["scaffold"]}
    for held in held_sets:
        fit = folds.fit_mask(fold, buffer, held)
        judged = np.isin(fold, held)
        assert not (fit & judged).any()
        for name, label in labels.items():
            real = label != (0 if name == "skeleton" else -1)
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
    from casmi.e2s.isomers import IsomerStore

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
    from casmi.e2s.isomers import IsomerStore

    t = roster.load().filter(~pl.col("absent")).unique("mol_id").sample(300, seed=1)
    cat, store = catalogue.Catalogue(), IsomerStore(unmasked=True)
    rows = t["truth_row"].to_numpy()
    in_store = rows < cat.n
    keys = np.array(t["key"].to_list())
    assert store.metric_keys(rows[in_store]).astype(str).tolist() == keys[in_store].tolist()
    assert cat.ext["metric_key"].to_numpy()[rows[~in_store] - cat.n].tolist() == keys[~in_store].tolist()
