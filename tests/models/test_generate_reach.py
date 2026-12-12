"""`casmi.generate.reach`: the database-identity store the rows build reads, and serving's generated rows."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.generate import reach
from casmi.generate.exchange import normal
from casmi.generate.products import (
    Generator,
    SeedGraphs,
    cuts,
    database_identities,
    digests,
    seed_of,
    skeleton_digest,
    write_substituents,
)

SMILES = ["CCO", "[H]/N=C/C", "c1ccccc1", "[2H]C", "[Hg]", "OC[H]"]


class FakeStore(SimpleNamespace):
    def __len__(self) -> int:
        return len(self.smiles_off) - 1


def fake_store(smiles=SMILES, build="b"):
    return FakeStore(smiles_off=np.cumsum([0, *map(len, smiles)]), meta={"build": build}, group_off=np.array([0, 3, len(smiles)]),
                     skel=np.array([5, 5, 6, 7, 7, 8], np.uint64), smiles=lambda rows: [smiles[r] for r in rows])


def test_database_identities_are_kept_for_later_builds(tmp_path):
    store = fake_store()
    groups = np.array([0, 1])
    first = reach._Database(store, tmp_path, groups)
    at, rows = first.pairs(np.array([0, 1]), np.array([5, 7], np.uint64))
    assert sorted(zip(at.tolist(), rows.tolist(), strict=True)) == [(0, 0), (0, 1), (1, 3), (1, 4)]
    need = first.missing(rows)
    made = np.array([database_identities(s) for s in store.smiles(need)], np.uint64)
    first.learn(need, made)
    first.keep(need, made, "part")
    again = reach._Database(store, tmp_path, groups)
    assert len(again.missing(rows)) == 0 and again.known == first.known
    with pytest.raises(ValueError, match="another store build"):  # rows of one build are not another's
        reach._Database(fake_store(build="other"), tmp_path, groups)


# --- serving -----------------------------------------------------------------------------------------------

VOCABULARY = {"C2H3O2": [("*CC(=O)O", 4, 300), ("*C(=O)OC", 4, 200), ("*OC(C)=O", 4, 100)],
              "CH3O": [("*OC", 2, 900), ("*CO", 2, 500)], "HO": [("*O", 1, 1000)], "CH3": [("*C", 1, 800)]}
EXCHANGES = [("*CC(=O)O", "*C(=O)OC", .5), ("*CC(=O)O", "*OC(C)=O", .3), ("*OC", "*CO", .2), ("[H]*", "*O", .05),
             ("[H]*", "*C", .04), ("*O", "*C", .03)]
SEEDS = ["OC(=O)Cc1ccc(O)cc1", "COc1ccccc1CCN", "Oc1ccccc1CCN"]
# Per formula group its rows; (row, representative) pairs: tautomeric duplicates, after a group's representatives.
GROUPS = [["COC(=O)Cc1ccc(O)cc1", "CC(=O)Oc1ccc(CO)cc1", "O=C(O)Cc1ccc(OC)cc1"], ["COc1ccccc1CCN", "Cc1ccccc1CCNO"]]


class FakeDatabase:
    """`reach.serve`'s database, as a pack carries it: groups of rows, each row's skeleton, representative and
    identity digest as drawn (picklable, for workers)."""

    def __init__(self, groups=GROUPS, duplicates=(), build="fake"):
        rows = [s for g in groups for s in g]
        self.rows = rows
        self.meta = {"build": build}
        self.group_off = np.cumsum([0, *map(len, groups)])
        self.skel = np.array([skeleton_digest(s) for s in rows], np.uint64)
        self.ident = np.arange(len(rows))
        for row, representative in duplicates:
            self.ident[row] = representative
        self.identity = np.array([database_identities(s)[0] for s in rows], np.uint64)
        self.formulas = [CalcMolFormula(Chem.MolFromSmiles(g[0])) for g in groups]

    def smiles(self, rows):
        return [self.rows[r] for r in np.asarray(rows).tolist()]

    def formula(self, group):
        return self.formulas[group]


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    path = tmp_path_factory.mktemp("generator")
    pl.DataFrame([(sub, cores, n, formula, 1.0) for formula, subs in VOCABULARY.items() for sub, n, cores in subs],
                 schema=["sub", "cores", "n_sub", "formula", "share"], orient="row").write_parquet(path / "vocabulary.parquet")
    for name in ("rates", "rates_lib"):
        pl.DataFrame(EXCHANGES, schema=["a", "b", "rate"], orient="row").write_parquet(path / f"{name}.parquet")
    write_substituents(path)
    return path


def queries(seeds=SEEDS):
    return [reach.Query(0, [0, 1], list(seeds), [True, False, False]), reach.Query(1, [1], list(seeds[1:]), [False, False])]


def test_a_querys_rows_are_the_generators_lists_with_their_database_rows_marked(tables):
    database = FakeDatabase()
    rows, stats = reach.serve(database, queries(), tables, budget=(6, 3))
    generator = Generator.load(tables)
    for (query, group), mine in rows.group_by(["query", "group"], maintain_order=True):
        task = queries()[query]
        count = (6, 3)[task.groups.index(group)]
        made = generator.products(generator.seeds(task.seeds, task.library), normal(database.formula(group)), count)
        assert mine["order"].to_list() == list(range(len(made))) and mine["ident"].to_list() == made.ident.tolist()
        assert mine["sub"].to_list() == [made.subs[i] for i in made.sub.tolist()]
        for p, row in zip(made, mine["db_row"].to_list(), strict=True):  # a database row exactly when it is its graph
            is_row = [r for r in range(database.group_off[group], database.group_off[group + 1])
                      if Chem.CanonSmiles(p.smiles) == Chem.CanonSmiles(database.rows[r])]
            assert row == (is_row[0] if is_row else -1)
    assert rows.select("query", "group").unique(maintain_order=True).rows() == [(0, 0), (0, 1), (1, 1)]
    assert stats["database"] == int((rows["db_row"] >= 0).sum()) >= 2 and stats["rows"] == rows.height == stats["products"]
    assert stats["failed"] == stats["abandoned"] == 0 and stats["short"] == 0


def test_stored_seeds_and_worker_processes_serve_the_same_rows(tables, tmp_path):
    want, _ = reach.serve(FakeDatabase(), queries(), tables, budget=(6, 3))
    assert reach.seed_graphs(tmp_path, SEEDS) == len(SEEDS)
    stored = reach.stored_seeds(tmp_path, [*SEEDS, "CCCC"])
    assert set(stored) == set(SEEDS)
    got, stats = reach.serve(FakeDatabase(), queries([stored[s] for s in SEEDS]), tables, budget=(6, 3))
    assert got.equals(want) and stats["seeds_stored"] == stats["seeds"]
    sent, stats = reach.serve(FakeDatabase(), queries([stored[s] for s in SEEDS]), tables, workers=1, budget=(6, 3))
    assert sent.equals(want) and stats["failed"] == 0  # a stored seed travels as its table's path


def test_a_query_that_raises_or_runs_out_of_time_loses_only_its_own_rows(tables, monkeypatch):
    want, _ = reach.serve(FakeDatabase(), queries(), tables, budget=(6, 3))
    broken = [dataclasses.replace(queries()[0], seeds=[1], library=[False]), queries()[1]]  # not a seed: raises
    kept, stats = reach.serve(FakeDatabase(), broken, tables, budget=(6, 3))
    assert stats["failed"] == 1 and kept.equals(want.filter(pl.col("query") == 1))
    none, stats = reach.serve(FakeDatabase(), queries(), tables, budget=(6, 3), wall=0.0)
    assert none.height == 0 and stats["abandoned"] == 2 and none.schema == pl.Schema(reach.SERVE_SCHEMA)


def test_seeds_alternate_analogs_and_database_rows():
    assert reach.seeds_of(["a", "b", "c"], [("x", False), ("a", False)], 4) == [("a", True), ("x", False), ("b", True), ("c", True)]


def test_a_seed_is_flagged_a_library_structure_as_training_flags_it():
    # A database row the library holds is a library structure, as training's `_library` flags a world seed that is a
    # library row; it is flagged whichever of its entries comes first.
    assert reach.seeds_of(["a"], [("x", True), ("y", False)], 3) == [("a", True), ("x", True), ("y", False)]
    assert reach.seeds_of(["b", "x"], [("x", False), ("y", False)], 3) == [("b", True), ("x", True), ("y", False)]


def test_a_product_drawn_as_a_tautomeric_duplicate_is_its_representatives_row():
    keto, enol = "CC(=O)CC(C)=O", "CC(O)=CC(C)=O"  # the enol is neither the keto's drawing nor its canonical tautomer
    ident, skel = digests(Chem.MolFromSmiles(enol))
    assert ident not in database_identities(keto)
    database = FakeDatabase([["CCCCCC=O", keto, enol]], duplicates=[(2, 1)])
    rows = reach.ServedRows(database)
    assert rows.match(0, np.array([skel, skel + 1], np.uint64), np.array([ident, ident], np.uint64)).tolist() == [1, -1]
    alone = reach.ServedRows(FakeDatabase([["CCCCCC=O", keto]]))  # without the duplicate's drawing: not found
    assert alone.match(0, np.array([skel], np.uint64), np.array([ident], np.uint64)).tolist() == [-1]


def test_a_product_that_is_a_rows_canonical_tautomer_is_that_row_read_from_the_store_where_it_holds_it(tmp_path, monkeypatch):
    enol, keto = "CC(O)=CC(C)=O", "CC(=O)CC(C)=O"  # the database draws the enol; the product is the keto
    ident, skel = digests(Chem.MolFromSmiles(keto))
    drawn, canonical = database_identities(enol)
    assert ident == canonical != drawn
    database = FakeDatabase([["CCCCCC=O", enol]])
    product = np.array([skel], np.uint64), np.array([ident], np.uint64)
    assert reach.ServedRows(database).match(0, *product).tolist() == [1]  # made by RDKit, the row not being stored
    store = tmp_path / "identities"
    store.mkdir()
    (store / "manifest.json").write_text('{"build": "fake"}')
    pl.DataFrame({"row": [1], "drawn": [drawn], "canonical": [canonical]}, schema={"row": pl.Int64, "drawn": pl.UInt64, "canonical": pl.UInt64}).write_parquet(store / "part.parquet")

    def no_rdkit(smiles):
        raise AssertionError(f"made {smiles}'s digests again")

    monkeypatch.setattr(reach, "database_identities", no_rdkit)
    assert reach.ServedRows(database, store).match(0, *product).tolist() == [1]  # read, not made
    rows = reach.ServedRows(FakeDatabase([["CCCCCC=O", keto]]), store)
    assert rows.match(0, *product).tolist() == [1]  # a row drawn as the product needs no tautomer
    with pytest.raises(ValueError, match="another store build"):
        reach.ServedRows(FakeDatabase([["CCCCCC=O", enol]], build="other"), store)
    (store / "manifest.json").unlink()
    with pytest.raises(ValueError, match="an unnamed store build"):  # rows no build names are no build's
        reach.ServedRows(database, store)


# --- seed graphs ---------------------------------------------------------------------------------------------

def test_structures_cut_elsewhere_join_the_cuts_and_structures_arrow(tmp_path):
    first, more = ["OC(=O)Cc1ccc(O)cc1", "COc1ccccc1CCN"], ["Oc1ccccc1CCN", "CCOC(=O)c1ccccc1"]
    reach._add_cut_part(tmp_path, pl.DataFrame([reach._cut(s) for s in first], schema=reach.CUT_SCHEMA, orient="row"))
    reach.write_structures(tmp_path / reach.GRAPHS, [reach.graph_batch(reach._cut(s) for s in first)[0]])
    (tmp_path / reach.GRAPHS / "manifest.json").write_text('{"structures": 2}')
    precut = tmp_path / "precut.parquet"

    def write(smiles):
        made = [(s, k, [c for c, *_ in cs], [u for _, u, *_ in cs]) for s in smiles for k, cs in [cuts(s)]]
        pl.DataFrame(made, schema=["smiles", "key", "core", "sub"], orient="row").write_parquet(precut)

    write([first[0], *more])  # one the cuts hold already: left
    reach.extend_graphs(tmp_path, precut, 1)
    graphs = SeedGraphs(tmp_path / reach.GRAPHS)
    for s in [*first, *more]:
        stored, made = graphs.seed(graphs.find(s)), seed_of(s)
        assert stored.key == made.key and list(stored.cuts) == list(made.cuts) and np.array_equal(stored.label, made.label)
    assert reach._cut_structures(tmp_path) == {*first, *more} and (tmp_path / "cuts/count").read_text() == "2"
    manifest = json.loads((tmp_path / reach.GRAPHS / "manifest.json").read_text())
    assert manifest["structures"] == 4 and manifest["extended"][0]["structures"] == 2 and manifest["extended"][0]["rebuilt"] == 2
    key, cs = cuts("CCCCOC(=O)c1ccccc1")
    pl.DataFrame([("CCCCOC(=O)c1ccccc1", key, [c for c, *_ in cs][1:], [u for _, u, *_ in cs][1:])],  # a cut missing
                 schema=["smiles", "key", "core", "sub"], orient="row").write_parquet(precut)
    with pytest.raises(ValueError, match="not the stored cuts"):
        reach.extend_graphs(tmp_path, precut, 1)
