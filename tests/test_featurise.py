"""`casmi.structure.featurise`: one parse a structure gives each store exactly its own records."""

import numpy as np
import polars as pl
import pytest
from structure_cases import SMILES

from casmi.cache import CSRCache, FingerprintCache
from casmi.graph_records import GraphCache, _graph_chunk
from casmi.inverse.fingerprint import _fp_chunk
from casmi.molstore import GROUPS, _record_columns, _stored_columns
from casmi.structure import featurise
from casmi.structure.graph import GROUPS as DRAWN_GROUPS
from casmi.structure.graph import _graph_chunk as _drawn_chunk

# edge cases each store treats specially: charges and 4 H (clipped), unusable (unknown element, > 128 atoms, no
# atoms, unparsable), a salt, stereo (dropped by the graph, kept by the key), a fragment-heavy ring system
EDGE = ["[NH4+]", "[O-][S+2]([O-])C", "[P+3]", "[CH3-]", "C[Xe]C", "C" * 129, "C" * 128, "", "not a smiles",
        "[NH4+].[Cl-]", "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "c1ccc2c(c1)c1ccccc1c1ccccc21", "[SiH4]", "[2H]C"]
CASES = [*SMILES, *EDGE]


SEED = "OCCCCCCCCCCO"  # the record a full-layout molstore is made with (`_stores`), in no case


def _own(name: str, smiles: list[str], full: bool = False):
    """What the store's own `compute_chunk` gives for `smiles` (the reference); molstore's in either layout."""
    if name == "drawn":
        return _drawn_chunk(smiles)
    if name == "fp":
        idx, val, lens = _fp_chunk(smiles)
        return {"idx": idx, "val": val}, {"off": lens}
    if name == "molgraph":
        data, _, lens = _graph_chunk(smiles)
        return {"idx": data}, {"off": lens}
    return _record_columns(smiles) if full else _stored_columns(smiles)


@pytest.mark.parametrize(("name", "full"), [*((n, False) for n in featurise.STORES), ("molstore", True)])
def test_features_are_each_stores_own_records(name, full):
    got, want = featurise.features(CASES, [name], full)[name], _own(name, CASES, full)
    assert got[0].keys() == want[0].keys() and got[1].keys() == want[1].keys()
    for part in (0, 1):
        for k in want[part]:
            np.testing.assert_array_equal(np.asarray(got[part][k]), np.asarray(want[part][k]), err_msg=f"{name}.{k}")


def test_features_of_several_stores_are_each_alone():
    together = featurise.features(CASES, featurise.STORES)
    for name in featurise.STORES:
        alone = featurise.features(CASES, [name])[name]
        for part in (0, 1):
            for k, v in alone[part].items():
                np.testing.assert_array_equal(together[name][part][k], v)


def _stores(root, database: bool, full: bool = False) -> dict[str, CSRCache]:
    """Fresh stores at `root`: the drawn one with its database rows in (`database`), a molstore of full records
    (`full`: as before `compact`, made by appending `SEED`) or of graph columns (every new one)."""
    from casmi.molstore import GraphRecordCache

    drawn = CSRCache(root / "drawn", _drawn_chunk, DRAWN_GROUPS)
    if database:
        drawn.root.mkdir(parents=True)
        (drawn.root / "database.json").write_text("{}\n")
    if full:
        CSRCache(root / "molstore", _record_columns, GROUPS).rows(pl.Series([SEED]), workers=1)
    molstore = GraphRecordCache(root / "molstore", drawn)
    assert molstore.computed is not full
    return {"drawn": drawn, "fp": FingerprintCache(root / "fp", _fp_chunk),
            "molgraph": GraphCache(root / "molgraph", drawn), "molstore": molstore}


def _record(cache: CSRCache, row: int) -> dict[str, np.ndarray]:
    cols = cache.columns()
    out = {}
    for group, names in cache.groups.items():
        for c in names:
            out[c] = (cols[c][row] if group is None else cols[c][cols[group][row]:cols[group][row + 1]])
    return out


@pytest.mark.slow(reason="~5 CPU-s: a pool, and every store's own rows to compare with")
@pytest.mark.parametrize(("database", "held", "full"), [(True, True, False), (False, False, False), (True, False, True)])
def test_ensure_rows_hold_what_each_stores_rows_would(tmp_path, database, held, full):
    """`ensure`'s rows, in one pass, hold the records each store's own `rows` computes, in the molstore's layout
    (`full`, or graph columns); repeats and a second call add nothing; the drawn store is written only with its
    database rows in."""
    mine, theirs = _stores(tmp_path / "mine", database, full), _stores(tmp_path / "theirs", False, full)
    asked = pl.Series([*CASES[::-1], *CASES[:5]])  # repeats
    pool = featurise.pool(1) if held else None  # one worker: a held pool, within the test memory budget
    try:
        rows = featurise.ensure(asked, mine, workers=2, held=pool, chunk=7, commit_rows=16)
        again = featurise.ensure(asked[:10], mine, workers=2, held=pool)
    finally:
        if pool is not None:
            pool.close()
    distinct = asked.n_unique()
    for name, cache in mine.items():
        if name == "drawn" and not database:
            assert len(cache) == 0 and (rows[name] == -1).all()
            continue
        assert len(cache) == distinct + (full and name == "molstore"), name
        np.testing.assert_array_equal(again[name], rows[name][:10])
        ref = theirs[name].rows(asked, workers=1)
        for s, r, q in zip(asked.to_list(), rows[name].tolist(), ref.tolist(), strict=True):
            a, b = _record(cache, r), _record(theirs[name], q)
            for k in b:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{name}.{k} of {s!r}")


def test_commit_keeps_held_rows_and_the_first_of_a_repeat(tmp_path):
    stores = _stores(tmp_path, True)
    first = featurise.ensure(["CCO", "c1ccccc1"], stores, workers=1)
    smiles = ["c1ccccc1", "CC#N", "CC#N", "CCO"]
    added = featurise.commit(stores, smiles, {n: [featurise.features(smiles, [n])[n]] for n in featurise.STORES})
    assert added == dict.fromkeys(featurise.STORES, 1)
    rows = featurise.ensure(smiles, stores, workers=1)
    for name in featurise.STORES:
        assert rows[name].tolist() == [first[name][1], 2, 2, first[name][0]]
    assert all(len(c) == 3 for c in stores.values())  # nothing appended twice


def test_a_drawn_store_not_written_does_not_make_the_others_recompute(tmp_path, monkeypatch):
    stores = _stores(tmp_path, False)
    featurise.ensure(CASES, stores, workers=1)
    computed = []
    real = featurise._task
    monkeypatch.setattr(featurise, "_task", lambda task: computed.extend(task[0]) or real(task))
    rows = featurise.ensure([*CASES, "CCCCO"], stores, workers=1)
    assert computed == ["CCCCO"] and (rows["drawn"] == -1).all()


def test_a_mounted_drawn_store_is_read_not_written(tmp_path):
    source = _stores(tmp_path / "source", True)
    featurise.ensure(["CCO"], source, workers=1)
    mount = tmp_path / "mount"
    mount.mkdir()
    for f in source["drawn"].root.iterdir():  # Kaggle's layout: every shipped file a symlink to read-only input
        (mount / f.name).symlink_to(f)
    stores = _stores(tmp_path / "run", False)
    stores["drawn"] = CSRCache(mount, _drawn_chunk, DRAWN_GROUPS)
    assert not featurise.writes_drawn(stores["drawn"])
    rows = featurise.ensure(["CCO", "CC#N"], stores, workers=1)
    assert rows["drawn"].tolist() == [0, -1] and len(stores["drawn"]) == 1 and len(stores["fp"]) == 2


def test_a_molstore_whose_layout_moved_is_never_appended_to(tmp_path):
    """A compact molstore opened, then its layout reads full (a rollback stopped after `frag_lo.bin` moved back):
    every append refuses it, `ensure`'s included, as the store's own `rows` does."""
    stores = _stores(tmp_path, True)
    featurise.ensure(["CCO"], stores, workers=1)
    molstore = stores["molstore"]
    (molstore.root / "frag_lo.bin").write_bytes(b"")
    for append in (lambda: molstore.rows(pl.Series(["CCN"]), workers=1),
                   lambda: featurise.ensure(["CCCN"], stores, workers=1)):
        with pytest.raises(RuntimeError, match="layout changed"):
            append()
    assert len(molstore) == 1


def test_a_run_that_waited_for_the_locks_computes_only_what_is_still_missing(tmp_path, monkeypatch):
    """Another run commits the same structures while this one waits for the stores' locks: none is computed again."""
    stores = _stores(tmp_path, True)
    smiles = [f"C{'C' * i}O" for i in range(10)]
    real_order, real_task, computed = featurise._lock_order, featurise._task, []

    def other_run_first(names):
        monkeypatch.setattr(featurise, "_lock_order", real_order)
        featurise.ensure(smiles[:7], stores, workers=1)
        computed.clear()
        return real_order(names)

    monkeypatch.setattr(featurise, "_lock_order", other_run_first)
    monkeypatch.setattr(featurise, "_task", lambda task: computed.extend(task[0]) or real_task(task))
    rows = featurise.ensure(smiles, stores, workers=1, chunk=3)
    assert sorted(computed) == sorted(smiles[7:]) and all(len(c) == 10 for c in stores.values())
    assert all(sorted(r.tolist()) == list(range(10)) for r in rows.values())
