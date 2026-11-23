"""`casmi.structure.featurise`: the one path into the shared stores gives each store exactly its own records, from
one parse a structure or from the drawn store's graph."""

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from structure_cases import SMILES

from casmi.cache import CSRCache
from casmi.fragments import mol_graph
from casmi.graph_records import EMPTY as EMPTY_RECORD
from casmi.graph_records import GraphCache
from casmi.inverse.fingerprint import FpCache, _fp_chunk
from casmi.molstore import (
    GROUPS,
    STORED_GROUPS,
    GraphRecordCache,
    _columns,
    _record_columns,
    atom_features,
    bond_features,
    process_smiles,
)
from casmi.structure import featurise
from casmi.structure.graph import DrawnCache, drawn_graph
from casmi.structure.graph import _columns as drawn_columns

# edge cases each store treats specially: charges and 4 H (clipped), unusable (unknown element, > 128 atoms, no
# atoms, unparsable), a salt, stereo (dropped by the graph, kept by the key), a fragment-heavy ring system
EDGE = ["[NH4+]", "[O-][S+2]([O-])C", "[P+3]", "[CH3-]", "C[Xe]C", "C" * 129, "C" * 128, "", "not a smiles",
        "[NH4+].[Cl-]", "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "c1ccc2c(c1)c1ccccc1c1ccccc21", "[SiH4]", "[2H]C"]
CASES = [*SMILES, *EDGE]
SEED = "OCCCCCCCCCCO"  # the record a full-layout molstore is made with (`_stores`), in no case


def _molgraph_reference(smiles: str) -> np.ndarray:
    """A molgraph record from RDKit directly (`atom_features`, `bond_features`), not through the drawn graph."""
    from casmi.chem import ELEMENT_INDEX

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not 0 < mol.GetNumAtoms() <= 128 or any(a.GetSymbol() not in ELEMENT_INDEX for a in mol.GetAtoms()):
        return EMPTY_RECORD
    bonds, bfeat = bond_features(mol)
    n, m = mol.GetNumAtoms(), len(bonds)
    return np.concatenate([np.array([n, m & 0xFF, m >> 8], np.uint8), atom_features(mol).astype(np.uint8).ravel(),
                           bonds.astype(np.uint8).ravel(), bfeat.astype(np.uint8).ravel()])


def _reference(name: str, smiles: list[str], full: bool = False):
    """Each store's records of `smiles` made without `casmi.structure.featurise`: RDKit's fingerprints, `drawn_graph`,
    molgraph from RDKit's features, molstore from `process_smiles` (with `fragments.mol_graph`'s exact hydrogens)."""
    if name == "drawn":
        return drawn_columns([drawn_graph(Chem.MolFromSmiles(s)) for s in smiles])
    if name == "fp":
        idx, val, lens = _fp_chunk(smiles)
        return {"idx": idx, "val": val}, {"off": lens}
    if name == "molgraph":
        recs = [_molgraph_reference(s) for s in smiles]
        return {"idx": np.concatenate(recs)}, {"off": np.array([len(r) for r in recs], np.int64)}
    if full:
        return _record_columns(smiles)
    recs = [process_smiles(s) for s in smiles]
    hs = [np.zeros(0, np.int8) if r.status == 2 else mol_graph(Chem.MolFromSmiles(s)).hydrogens
          for s, r in zip(smiles, recs, strict=True)]
    return _columns(recs, hs, STORED_GROUPS)


def _same(got, want, what):
    assert got[0].keys() == want[0].keys() and got[1].keys() == want[1].keys(), what
    for part in (0, 1):
        for k in want[part]:
            np.testing.assert_array_equal(np.asarray(got[part][k]), np.asarray(want[part][k]), err_msg=f"{what}.{k}")


@pytest.mark.parametrize(("name", "full"), [*((n, False) for n in featurise.STORES), ("molstore", True)])
def test_features_are_each_stores_own_records(name, full):
    _same(featurise.features(CASES, [name], full)[name], _reference(name, CASES, full), name)


def test_features_of_several_stores_are_each_alone():
    together = featurise.features(CASES, featurise.STORES)
    for name in featurise.STORES:
        _same(together[name], featurise.features(CASES, [name])[name], name)


def _stores(root, database: bool, full: bool = False) -> dict[str, CSRCache]:
    """Fresh stores at `root`: the drawn one with its database rows in (`database`), a molstore of full records
    (`full`: as before `compact`, made by appending `SEED`) or of graph columns (every new one)."""
    drawn = DrawnCache(root / "drawn")
    if database:
        drawn.root.mkdir(parents=True)
        (drawn.root / "database.json").write_text("{}\n")
    if full:
        CSRCache(root / "molstore", _record_columns, GROUPS).rows(pl.Series([SEED]), workers=1)
    molstore = GraphRecordCache(root / "molstore", drawn)
    assert molstore.computed is not full
    return {"drawn": drawn, "fp": FpCache(root / "fp"), "molgraph": GraphCache(root / "molgraph", drawn),
            "molstore": molstore}


def _record(cache: CSRCache, row: int) -> dict[str, np.ndarray]:
    cols = cache.columns()
    out = {}
    for group, names in cache.groups.items():
        for c in names:
            out[c] = (cols[c][row] if group is None else cols[c][cols[group][row]:cols[group][row + 1]])
    return out


def _holds_references(stores: dict[str, CSRCache], rows: dict[str, np.ndarray], smiles: list[str], full=False):
    """Each store's row of each of `smiles` holds `_reference`'s record of it."""
    for name, r in rows.items():
        cache = stores[name]
        for s, row in zip(smiles, r.tolist(), strict=True):
            if row < 0:
                continue
            values, lengths = _reference(name, [s], full and name == "molstore")
            got = _record(cache, row)
            for k, v in values.items():
                np.testing.assert_array_equal(np.asarray(got[k]).reshape(np.asarray(v).shape), v, err_msg=f"{name}.{k} of {s!r}")


@pytest.mark.slow(reason="~5 CPU-s: a pool, and every store's references to compare with")
@pytest.mark.parametrize(("database", "held", "full"), [(True, True, False), (False, False, False), (True, False, True)])
def test_ensure_rows_hold_each_stores_own_records(tmp_path, monkeypatch, database, held, full):
    """`ensure`'s rows, in one pass, hold each store's own records, in the molstore's layout (`full`, or graph
    columns), on a held pool or one it starts (made to, for so few structures); repeats and a second call add
    nothing; the drawn store is written only with its database rows in."""
    monkeypatch.setattr(featurise, "PER_WORKER", 1)
    monkeypatch.setattr(featurise, "grant", lambda: 2)
    mine = _stores(tmp_path, database, full)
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
    _holds_references(mine, rows, asked.to_list(), full)


def test_derived_records_come_from_the_drawn_store_without_a_parse(tmp_path, monkeypatch):
    """A structure the drawn store holds gets its molgraph and molstore records from the stored graph: no parse,
    the same records; one it lacks is parsed once and fills the drawn store too."""
    stores = _stores(tmp_path, True)
    held = CASES[:20]
    featurise.ensure(held, {"drawn": stores["drawn"]}, workers=1)
    parsed = []
    real = featurise.Chem.MolFromSmiles
    monkeypatch.setattr(featurise.Chem, "MolFromSmiles", lambda s: parsed.append(s) or real(s))
    asked = [*CASES[:24], *CASES[:3]]
    rows = featurise.ensure(asked, {"molgraph": stores["molgraph"], "molstore": stores["molstore"]}, workers=1)
    assert sorted(parsed) == sorted(CASES[20:24]) and len(stores["drawn"]) == 24
    _holds_references(stores, rows, asked)


def test_make_mixes_stored_graphs_catalogue_records_and_parses(tmp_path, monkeypatch):
    """One chunk of every source: graphs from the drawn store (some of them parsed for their fingerprints alone),
    fp and molgraph records the catalogue holds (interleaved by it, not made), and structures parsed for all.
    Each store gets its own records of exactly the structures it asked, in order, and only those are parsed."""
    from casmi.inverse import catalogue

    stores = _stores(tmp_path, True)
    smiles = CASES[:20]
    featurise.ensure(smiles[:10], {"drawn": stores["drawn"]}, workers=1)
    drawn_rows = featurise._rows(pl.Series(smiles), stores["drawn"].found(pl.Series(smiles)))
    assert (drawn_rows[:10] >= 0).all() and (drawn_rows[10:] < 0).all()
    copied = featurise.BIT["fp"] | featurise.BIT["molgraph"]
    cat = np.full(len(smiles), -1, np.int64)
    cat[[3, 12]] = (0, 1)  # one with a stored graph, one without
    need = np.full(len(smiles), featurise.DERIVED | featurise.BIT["fp"], np.uint8)
    need[10:] |= featurise.BIT["drawn"]
    interleaved = {}

    def interleave(name, rows, values, lengths):  # the made records alone, and the catalogue rows asked
        interleaved[name] = rows
        return values, lengths

    monkeypatch.setattr(catalogue, "interleave", interleave)
    parsed = []
    real = featurise.Chem.MolFromSmiles
    monkeypatch.setattr(featurise.Chem, "MolFromSmiles", lambda s: parsed.append(s) or real(s))
    out = featurise._make(smiles, need, drawn_rows, str(stores["drawn"].root), catalogue=(cat, copied))
    made_here = [s for i, s in enumerate(smiles) if cat[i] < 0]
    assert parsed == [s for i, s in enumerate(smiles) if cat[i] < 0 or i >= 10]
    np.testing.assert_array_equal(interleaved["fp"], cat)
    for name, want in (("fp", made_here), ("molgraph", made_here), ("molstore", smiles), ("drawn", smiles[10:])):
        _same(out[name], _reference(name, want), name)


def test_each_stores_own_rows_is_ensure_of_it(tmp_path):
    """A store's `rows` appends its own records through `ensure`: the drawn store's whenever it is not a mount, a
    derived store's filling the drawn store only once it holds its database rows."""
    stores = _stores(tmp_path, False)
    for name in ("fp", "molgraph", "molstore"):
        rows = stores[name].rows(pl.Series(CASES[:6]), workers=1)
        assert sorted(rows.tolist()) == list(range(6))
        _holds_references(stores, {name: rows}, CASES[:6])
    assert len(stores["drawn"]) == 0
    rows = stores["drawn"].rows(pl.Series(CASES[:6]), workers=1)
    _holds_references(stores, {"drawn": rows}, CASES[:6])
    (stores["drawn"].root / "database.json").write_text("{}\n")
    stores["molgraph"].rows(pl.Series(CASES[:9]), workers=1)
    assert len(stores["drawn"]) == 9 and len(stores["fp"]) == 6


def test_records_are_full_molstore_records_and_write_only_the_drawn_store(tmp_path):
    stores = _stores(tmp_path, True)
    got = list(featurise.records(CASES, stores["drawn"], workers=1, chunk=8))
    assert len(got) == -(-len(CASES) // 8) and len(stores["drawn"]) == len(set(CASES)) and len(stores["molstore"]) == 0
    for k, part in enumerate(got):
        _same(part, _reference("molstore", CASES[8 * k:8 * k + 8], full=True), f"chunk {k}")


def test_plan_sizes_the_pool_from_the_work_and_the_grant(monkeypatch):
    monkeypatch.setattr(featurise, "grant", lambda: 4)
    assert featurise.plan(3000, 8, 1024) == (1, 750)  # under 2 x PER_WORKER: in process
    assert featurise.plan(20000, 8, 1024) == (4, 1024)  # the grant
    assert featurise.plan(5000, 8, 1024) == (2, 625)  # 4 tasks a worker
    assert featurise.plan(5000, 8, 7) == (2, 7)  # a caller's smaller chunk stands
    assert featurise.plan(100, 8, 1024) == (1, 128)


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
    stores["drawn"] = DrawnCache(mount)
    stores["molgraph"].drawn = stores["molstore"].drawn = stores["drawn"]
    assert not featurise.writes_drawn(stores["drawn"]) and featurise.mounted(stores["drawn"])
    rows = featurise.ensure(["CCO", "CC#N"], stores, workers=1)
    assert rows["drawn"].tolist() == [0, -1] and len(stores["drawn"]) == 1 and len(stores["fp"]) == 2
    _holds_references(stores, rows, ["CCO", "CC#N"])
    assert stores["drawn"].rows(pl.Series(["CCO"]), workers=1).tolist() == [0]
    with pytest.raises(AssertionError, match="rows missing"):  # its own rows: a mount lacking one fails, never -1
        stores["drawn"].rows(pl.Series(["CCO", "CCCl"]), workers=1)
    assert len(stores["drawn"]) == 1


def test_a_molstore_whose_layout_moved_is_never_appended_to(tmp_path):
    """A compact molstore opened, then its layout reads full (a rollback stopped after `frag_lo.bin` moved back):
    every append refuses it, `ensure`'s and the store's own `rows`."""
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
