import ast
import json
import os
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi import molstore
from casmi.cache import CSRCache
from casmi.e2s.kpack import GROUP_OF, append_store, gather_into, layout_of, pack_store
from casmi.forward.score import candidate_store
from casmi.fragments import fragment, mol_graph
from casmi.molgraph import HEADER, encode
from casmi.molstore import (
    COLUMNS,
    COMPUTED,
    GROUPS,
    MAX_K,
    N_ATOM_FEAT,
    N_BOND_FEAT,
    STORED_GROUPS,
    GraphRecordCache,
    MolRecord,
    MolStore,
    _featuriser_digest,
    _record_columns,
    _without_docstrings,
    build_store,
    process_smiles,
    record_from_graph,
    store_digest,
    stored_groups,
    unique_formulas,
)
from casmi.structure.graph import DrawnCache
from scripts.maint import compact_molstore as compact

SMILES = [
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  # quercetin
    "COC(=O)C1C(OC(=O)c2cc(OC)c(OC)c(OC)c2)CC2CN3CCc4c([nH]c5cc(OC)ccc45)C3CC2C1OC",  # reserpine
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
    "C[C@H](N)C(=O)O",  # L-alanine
    "C[C@@H](N)C(=O)O",  # D-alanine: its own record
    "OCC1OC(O)C(O)C(O)C1O",
    "CS(=O)(=O)c1ccc(Cl)cc1Br",
    "[Na+].[Cl-]",
    "not a smiles",
    "C[Xe]C",  # an element outside the table: unusable
    "CCCCCCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)OC(=O)CCCCCCCC=CCCCCCCCC",
]


def _record(store: MolStore, i: int) -> list[bytes]:
    """Molecule i's record, every column's bytes (stored or computed, `MolStore.record`), and its row lengths."""
    rec = store.record(i)
    out = [store.status[i : i + 1].tobytes()]
    for group, cols in GROUPS.items():
        if group is not None:
            off = getattr(store, group)
            out.append(int(off[i + 1] - off[i]))
            out += [np.ascontiguousarray(getattr(rec, c), COLUMNS[c][0]).tobytes() for c in cols]
    return out


def test_unique_formulas_is_np_unique():
    for smiles in SMILES:
        mol = Chem.MolFromSmiles(smiles)
        graph = mol_graph(mol) if mol is not None else None
        if graph is not None:
            _assert_unique_matches(fragment(graph, MAX_K, 1 << 15).formulas)


def _assert_unique_matches(formulas: np.ndarray) -> None:
    want, want_inv = np.unique(formulas, axis=0, return_inverse=True)
    got, got_inv = unique_formulas(formulas)
    assert got.dtype == want.dtype and got.tobytes() == want.tobytes()
    assert np.array_equal(got_inv.ravel(), want_inv.ravel())


def test_unique_formulas_signed_wide_and_empty():
    rng = np.random.default_rng(0)
    _assert_unique_matches(rng.integers(-3, 4, (500, 16)).astype(np.int16))  # negative entries
    _assert_unique_matches(rng.integers(0, 2000, (300, 16)).astype(np.int16))  # ranges overflow int64: row sort
    _assert_unique_matches(np.zeros((0, 16), np.int16))


def test_shared_store_records_match_built_store(tmp_path):
    """Records in the shared store are byte-identical to a store built for the same SMILES at a path; a
    second, overlapping request builds only the molecules not yet present and keeps the others' rows."""
    build_store(SMILES, tmp_path / "ref", workers=2)
    ref = MolStore(tmp_path / "ref")
    first_store, first = candidate_store(SMILES[:5], workers=2)
    assert len(first_store) == 5 and sorted(first) == list(range(5))
    assert [SMILES[i] for i in np.argsort(first)] == sorted(SMILES[:5])  # appended in SMILES order
    order = [7, 0, 9, 5, 7, 10, 1, 8, 2, 6, 3, 4]
    store, rows = candidate_store([SMILES[i] for i in order], workers=2)
    assert len(store) == len(SMILES) and rows[0] == rows[4]
    assert [rows[order.index(i)] for i in range(5)] == first.tolist()
    for k, i in enumerate(order):
        assert _record(store, int(rows[k])) == _record(ref, i), SMILES[i]
    assert (store.status[rows[[order.index(8), order.index(9)]]] == 2).all()


def test_shared_store_recovers_from_interrupted_append(tmp_path):
    """Bytes of rows that were never committed (in every column and offsets file) are dropped by the next
    append, so its records follow the committed ones exactly."""
    cache = CSRCache(tmp_path, _record_columns, GROUPS)
    cache.rows(pl.Series(SMILES[:3]), workers=2, chunk=1, commit_rows=1)
    names = [*COLUMNS, *(g for g in GROUPS if g is not None)]
    for name in names:
        with open(tmp_path / f"{name}.bin", "ab") as f:
            f.write(b"\x07" * 40)
    rows = cache.rows(pl.Series(SMILES[3:7]), workers=2, chunk=3, commit_rows=2)
    build_store(SMILES[:7], tmp_path / "ref", workers=2)
    ref, store = MolStore(tmp_path / "ref"), MolStore(cache)
    for k, i in enumerate(range(3, 7)):
        assert _record(store, int(rows[k])) == _record(ref, i)
    for name in names:  # nothing left over beyond the committed rows
        assert (tmp_path / f"{name}.bin").stat().st_size == getattr(store, name).nbytes


def test_featuriser_identity_ignores_docstrings_and_comments():
    a = 'def f(x):\n    """Doc."""\n    return x + 1  # one\n'
    b = 'def f(x):\n    """Another doc,\n    longer."""\n    # a comment\n    return x + 1\n'
    c = 'def f(x):\n    """Doc."""\n    return x + 2\n'
    ident = [ast.dump(_without_docstrings(ast.parse(s))) for s in (a, b, c)]
    assert ident[0] == ident[1] != ident[2]


# Beyond `SMILES`: more than 64 atoms (fragments reach `frag_hi`), a cage, a charged aromatic ring, NH4+ (4 H, the
# clip) and a fragment count over `MAX_FRAGMENTS` at three cuts (status 1).
GRAPH_SMILES = [*SMILES, "C" * 70 + "O", "C12C3C4C1C5C2C3C45", "c1cc[n+](C)cc1", "[NH4+].[Cl-]", "C1CC2CCC1CC2",
                "CC(C)" * 40 + "C"]


def _decode(record: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(atom_feat, bonds, bond_feat) of a molgraph byte record (`casmi.molgraph.encode`)."""
    n, m = int(record[0]), int(record[1]) + 256 * int(record[2])
    at = HEADER + n * N_ATOM_FEAT
    return (record[HEADER:at].astype(np.int8).reshape(n, N_ATOM_FEAT), record[at:at + 2 * m].astype(np.int16).reshape(m, 2),
            record[at + 2 * m:at + 5 * m].astype(np.int8).reshape(m, N_BOND_FEAT))


def test_record_from_graph_is_process_smiles():
    """The shared store's record of a SMILES, made from its molgraph record (and exact hydrogen counts) without
    RDKit, equals the one `process_smiles` parses for, every column; under the store's featuriser digest, since
    `record_from_graph` repeats `process_smiles`'s fragment half outside it."""
    assert _featuriser_digest() == "8bfe9e55ecc3", "the featuriser changed: check record_from_graph still matches"
    assert store_digest() == "b370d7adc364", "the store this featuriser reads moved"
    statuses = set()
    for smiles in GRAPH_SMILES:
        mol = Chem.MolFromSmiles(smiles)
        hydrogens = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], np.int8) if mol else np.zeros(0, np.int8)
        got, want = record_from_graph(*_decode(encode(smiles)), hydrogens), process_smiles(smiles)
        statuses.add(want.status)
        for name in MolRecord.__dataclass_fields__:
            a, b = getattr(got, name), getattr(want, name)
            assert np.asarray(a).dtype == np.asarray(b).dtype or name == "status", (smiles, name)
            np.testing.assert_array_equal(a, b, err_msg=f"{smiles}: {name}")
    assert statuses == {0, 1, 2}


def test_graph_filled_cache_records_match_built_store(tmp_path):
    """Records the shared store makes from drawn graphs (`GraphRecordCache`) are byte-identical to the ones
    `process_smiles` makes; the graph store parses what it lacks (once) and is used only once its database rows
    are in (`database.json`)."""
    from casmi.molstore import GraphRecordCache

    build_store(GRAPH_SMILES, tmp_path / "ref", workers=2)
    ref = MolStore(tmp_path / "ref")
    graphs = DrawnCache(tmp_path / "graphs")
    cache = GraphRecordCache(tmp_path / "records", graphs)
    rows = cache.rows(pl.Series(GRAPH_SMILES[:4]), workers=2)  # no database rows yet: process_smiles
    assert len(graphs) == 0
    graphs.rows(pl.Series(GRAPH_SMILES[2:8]), workers=2)
    (graphs.root / "database.json").write_text("{}")
    rows = np.r_[rows, cache.rows(pl.Series(GRAPH_SMILES[4:]), workers=2, chunk=3)]
    assert len(graphs) == len(GRAPH_SMILES) - 2  # the graphs of 0 and 1 were never needed
    store = MolStore(cache)
    for k, smiles in enumerate(GRAPH_SMILES):
        assert _record(store, int(rows[k])) == _record(ref, k), smiles


def test_featurise_packs_the_records_the_shared_store_would_without_touching_it(tmp_path):
    """`featurise.records`' chunks, appended to a packed store (`kpack.append_records`), give the store packing
    `process_smiles`' records byte for byte: from the drawn graphs once the graph store has its database rows, by
    `process_smiles` before. The shared record store is neither read nor grown; the graph store keeps what it parsed."""
    from casmi.e2s.kpack import append_records, pack_store
    from casmi.molstore import GraphRecordCache
    from casmi.structure.featurise import records

    build_store(GRAPH_SMILES, tmp_path / "ref", workers=2)
    ref = MolStore(tmp_path / "ref")
    pack_store([(ref, i) for i in range(len(ref))], tmp_path / "want")
    graphs = DrawnCache(tmp_path / "graphs")
    cache = GraphRecordCache(tmp_path / "records", graphs)
    for with_graphs in (False, True):
        if with_graphs:
            graphs.root.mkdir(parents=True, exist_ok=True)
            (graphs.root / "database.json").write_text("{}")
        got = tmp_path / f"got{with_graphs}"
        pack_store([], got)
        rows = append_records(got, records(GRAPH_SMILES[:3], graphs, workers=0, chunk=2), batch=1)
        rows = np.r_[rows, append_records(got, records(GRAPH_SMILES[3:], graphs, workers=2, chunk=3))]
        assert rows.tolist() == list(range(len(GRAPH_SMILES)))
        for f in sorted((tmp_path / "want").iterdir()):
            assert f.read_bytes() == (got / f.name).read_bytes(), (with_graphs, f.name)
        assert len(cache) == 0
        assert len(graphs) == (len(GRAPH_SMILES) if with_graphs else 0)


# ---------------------------------------------------------------- the shared store compacted, computed on read
MORE = ["CCO", "c1ccccc1O", "CC(C)(C)OC(=O)N1CCC(CC1)C(=O)O"]


def _full_store(root: Path, smiles: list[str]) -> CSRCache:
    """A shared store as it is before compaction: every record column (`GROUPS`)."""
    cache = CSRCache(root, _record_columns, GROUPS)
    cache.rows(pl.Series(smiles), workers=1, chunk=4, commit_rows=4)
    return cache


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    """`build_store`'s records of GRAPH_SMILES then MORE, row for row."""
    root = tmp_path_factory.mktemp("ref")
    build_store(GRAPH_SMILES + MORE, root / "ref", workers=1)
    return MolStore(root / "ref")


@pytest.fixture(scope="module")
def compacted(tmp_path_factory):
    """A full shared store of GRAPH_SMILES (rows in SMILES order), verified and swapped."""
    root = tmp_path_factory.mktemp("shared")
    smiles = sorted(GRAPH_SMILES)
    _full_store(root / "store", smiles)
    tally = compact.verify(root / "store", root / "out", workers=2, log=lambda _: None)
    assert tally["exceptions"] == 0 and tally["verified"] == len(smiles)
    compact.swap(root / "store", root / "out", workers=1, log=lambda _: None)
    return root, smiles


def test_compaction_keeps_every_record_and_refuses_old_readers(compacted, ref):
    root, smiles = compacted
    store_root = root / "store"
    assert stored_groups(store_root) is STORED_GROUPS
    store = MolStore(CSRCache(store_root, None, STORED_GROUPS))
    assert store.computed and len(store) >= len(smiles)
    for i, s in enumerate(smiles):
        assert _record(store, i) == _record(ref, GRAPH_SMILES.index(s)), s
    with pytest.raises(AttributeError, match="computes its frag_lo"):
        store.frag_lo  # noqa: B018
    for name in COMPUTED:  # code from before reads none of them
        assert (store_root / f"{name}.bin").is_dir()
    with pytest.raises(OSError):
        CSRCache(store_root, None, GROUPS).columns()
    assert set(store._mapped) == {n for cols in STORED_GROUPS.values() for n in cols} | {g for g in GROUPS if g}


def test_a_computed_store_appends_graph_columns_and_packs_as_the_full_store(compacted, ref, tmp_path):
    """Appends to a compacted store hold their graph columns only and read back the full records; packing,
    appending and gathering its records give the full store's packs byte for byte."""
    root, smiles = compacted
    graphs = DrawnCache(tmp_path / "graphs")
    cache = GraphRecordCache(root / "store", graphs)
    assert cache.computed
    rows = cache.rows(pl.Series(MORE), workers=1)
    assert sorted(rows.tolist()) == list(range(len(smiles), len(smiles) + len(MORE)))  # in SMILES order
    store = MolStore(cache)
    for k, s in enumerate(MORE):
        assert _record(store, int(rows[k])) == _record(ref, len(GRAPH_SMILES) + k), s

    order = [int(rows[2]), 0, 5, 5, int(rows[0]), *range(len(smiles))]
    want_rows = [len(GRAPH_SMILES) + 2, *[GRAPH_SMILES.index(smiles[i]) for i in (0, 5, 5)], len(GRAPH_SMILES),
                 *[GRAPH_SMILES.index(s) for s in smiles]]
    pack_store([(ref, i) for i in want_rows], tmp_path / "want")
    for threads in (1, 3):
        pack_store([(store, i) for i in order], tmp_path / f"pack{threads}", chunk=3, threads=threads)
        _same_files(tmp_path / "want", tmp_path / f"pack{threads}")
    pack_store([(store, i) for i in order[:2]], tmp_path / "grown")
    tally = []
    append_store(tmp_path / "grown", store, order[2:], block=600, threads=3, log=tally.append)
    assert tally[0]["records"] == len(order) - 2 and tally[0]["bytes"] > 0
    _same_files(tmp_path / "want", tmp_path / "grown")
    from casmi.e2s.kpack import source_of

    assert source_of(tmp_path / "grown")[2].tolist() == order  # the cache's rows, packed then appended

    offs = layout_of(store, order)
    out = {name: np.zeros((int(offs[GROUP_OF[name]][-1]) + 2, *np.load(tmp_path / "want" / f"{name}.npy",
                                                                         mmap_mode="r").shape[1:]),
                          np.load(tmp_path / "want" / f"{name}.npy", mmap_mode="r").dtype) for name in GROUP_OF}
    for threads in (1, 3):
        for x in out.values():
            x[:] = 0
        gather_into(store, order, out, offs, threads=threads)
        for name in GROUP_OF:
            want = np.load(tmp_path / "want" / f"{name}.npy")
            assert out[name][: len(want)].tobytes() == want.tobytes(), (threads, name)
            assert not out[name][len(want):].any()  # nothing past the layout
    with pytest.raises(ValueError, match="layout"):
        gather_into(store, order[::-1], out, offs)
    for name in ("frag_lo", "atom_feat"):  # a short buffer is refused, not written past
        short = out | {name: out[name][: int(offs[GROUP_OF[name]][-1]) - 5]}
        with pytest.raises(ValueError, match="room"):
            gather_into(store, order, short, offs)
    with pytest.raises(ValueError, match="room"):
        store.fill(order[:2], {n: x[:1] for n, x in out.items()}, {"frag_off": np.zeros(2, np.int64),
                                                                  "formula_off": np.zeros(2, np.int64)})


@pytest.mark.parametrize("piece", [1, 1 << 20])  # a piece a row (threads at work) and one piece in all
@pytest.mark.parametrize("computed", [True, False])
def test_a_window_of_a_store_is_its_rows_byte_for_byte(compacted, ref, piece, computed):
    """`graphtable.molstore_window`: its row k reads as the source's row rows[k] (record, fill, gather_into), any
    order and repeats included, in the source's layout (a computed store's graph columns, a full store's every
    column) held in memory; a pickled copy (a collator's) reads the same."""
    import pickle

    from casmi.e2s.graphtable import molstore_window, pinned_bytes, window_bytes

    root, smiles = compacted
    store = MolStore(CSRCache(root / "store", None, STORED_GROUPS)) if computed else ref
    want = (lambda i: _record(ref, GRAPH_SMILES.index(smiles[i]))) if computed else (lambda i: _record(ref, i))
    n = len(smiles) if computed else len(ref)
    rows = np.array([5, 0, 5, n - 1, *range(n)], np.int64)
    window = molstore_window(store, rows, threads=3, piece=piece)
    assert window.computed is computed and window._groups is store._groups
    assert len(window) == len(rows) and window._checked
    assert set(window._mapped) == set(store._mapped)
    assert all(type(x) is np.ndarray and not x.flags.writeable for x in window._mapped.values())  # copies, read-only
    assert pinned_bytes(window) == sum(x.nbytes for x in window._mapped.values()) > 0
    assert window_bytes(store, rows) == pinned_bytes(window)
    for k, i in enumerate(rows.tolist()):
        assert _record(window, k) == _record(store, i) == want(i)
    copy = pickle.loads(pickle.dumps(window))
    assert [_record(copy, k) for k in range(len(rows))] == [_record(window, k) for k in range(len(rows))]

    order = np.array([3, 1, 1, 0, len(rows) - 1], np.int64)
    offs = layout_of(store, rows[order])
    assert all(np.array_equal(offs[g], o) for g, o in layout_of(window, order).items())
    got, want = ({name: np.zeros((int(offs[GROUP_OF[name]][-1]), *COLUMNS[name][1]) if name != "code" else
                                 int(offs[GROUP_OF[name]][-1]), COLUMNS[name][0] if name != "code" else np.uint8)
                  for name in GROUP_OF} for _ in range(2))
    gather_into(window, order, got, threads=2)
    gather_into(store, rows[order], want, threads=2)
    assert all(got[n].tobytes() == want[n].tobytes() for n in GROUP_OF)

    with pytest.raises(IndexError):
        molstore_window(store, np.array([len(store)]))


def test_a_csr_window_copies_rows_in_pieces_of_bytes():
    from casmi.e2s.graphtable import csr_window, pieces

    rng = np.random.default_rng(0)
    lengths = rng.integers(0, 9, 500)
    lengths[[7, 300]] = 4000  # two heavy rows: each is a piece alone at a small piece size
    off = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    a = rng.integers(-100, 100, (int(off[-1]), 3)).astype(np.int16)
    b = rng.integers(0, 255, int(off[-1])).astype(np.uint8)
    nbytes = lengths * (a.itemsize * 3 + b.itemsize)
    work = pieces(nbytes, 1000)
    assert [x for ab in work for x in range(*ab)] == list(range(len(lengths)))  # every row once, in order
    assert all(nbytes[s:e].sum() < 1000 + nbytes[e - 1] for s, e in work)  # a piece passes its size by one row at most
    assert (7, 8) in work and (300, 301) in work
    assert pieces(np.zeros(0, np.int64)) == []
    for rows in (np.arange(500), np.sort(rng.choice(500, 200, replace=False)), rng.integers(0, 500, 300),
                 np.zeros(0, np.int64)):
        for threads in (1, 4):
            values, offs = csr_window({"a": (a, off), "b": (b, off)}, rows, threads=threads, piece=1000)
            want_a = np.concatenate([a[off[i] : off[i + 1]] for i in rows]) if len(rows) else a[:0]
            assert values["a"].tobytes() == want_a.tobytes() and values["a"].shape == want_a.shape
            assert values["b"].tobytes() == (np.concatenate([b[off[i] : off[i + 1]] for i in rows]) if len(rows)
                                             else b[:0]).tobytes()
            assert np.array_equal(offs["a"], np.r_[0, np.cumsum(lengths[rows])]) and offs["b"] is not offs["a"]


def test_a_computed_store_reads_ahead_and_computes_wide_formula_ranges_as_computed_record(compacted, ref):
    """`read_ahead` computes a batch into the held records, which `record` serves; rows whose formula ranges are too
    wide for the compiled key (all of them, with the key's limit at 1) are computed as `computed_record` does."""
    root, smiles = compacted
    store = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
    rows = np.arange(len(smiles))
    store.read_ahead(rows[::-1], threads=2)
    for i in rows.tolist():
        assert _record(store, i) == _record(ref, GRAPH_SMILES.index(smiles[i]))
    assert set(store._held) == set(rows.tolist()) and not store._pending
    lengths = {g: getattr(store, g)[rows + 1] - getattr(store, g)[rows] for g in ("frag_off", "formula_off")}
    at = {g: np.r_[0, np.cumsum(n)[:-1]] for g, n in lengths.items()}
    want = molstore._computed_arrays(int(lengths["frag_off"].sum()), int(lengths["formula_off"].sum()))
    store.fill(rows, want, at)
    wide = {name: np.zeros_like(x) for name, x in want.items()}
    store._fill(rows, wide, at["frag_off"], at["formula_off"], radix=1)
    for name in COMPUTED:
        assert wide[name].tobytes() == want[name].tobytes(), name


def test_read_ahead_holds_copies_and_a_failed_batch_fails_only_its_bad_row(compacted, ref, monkeypatch):
    """A held record owns its arrays (a view would keep its batch alive past eviction, unaccounted). A batch that
    fails leaves its rows to be computed alone when read: each good one is served, the bad one raises its own
    error."""
    root, smiles = compacted
    store = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
    rows = np.arange(len(smiles))
    store.read_ahead(rows, threads=1)
    for i in rows[1:].tolist():  # row 0 computed by `read_ahead` itself: its graph columns are the map's
        rec = store.record(i)
        assert all(x.base is None for x in vars(rec).values() if isinstance(x, np.ndarray)), i
    assert store._held_bytes == sum(molstore._record_bytes(r) for r in store._held.values())

    store = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
    store.record(0)  # loaded and checked: the batch below is the read-ahead thread's
    bad, compute = int(rows[-1]), MolStore._fill

    def failing(self, rows_, out, fa, ua, radix=molstore._RADIX):
        if bad in rows_.tolist():
            raise ValueError(f"row {bad} is bad")
        return compute(self, rows_, out, fa, ua, radix)

    monkeypatch.setattr(MolStore, "_fill", failing)
    store.read_ahead(rows[1:], threads=1)
    for i in rows[1:-1].tolist():
        assert _record(store, i) == _record(ref, GRAPH_SMILES.index(smiles[i]))
    with pytest.raises(ValueError, match=f"row {bad} is bad"):
        store.record(bad)
    assert not store._pending


def test_a_forked_reader_reads_ahead_on_one_thread_with_the_compiled_pass_loaded_before(compacted, ref, monkeypatch):
    """A loader's worker shares the grant (one thread each), and the first `read_ahead` computes a record before any
    thread does: a fork while the thread runs finds numba's compiler lock free."""
    root, smiles = compacted
    store = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
    seen = []
    hold = MolStore._hold
    monkeypatch.setattr(MolStore, "_hold", lambda self, rows, threads: (seen.append(threads), hold(self, rows, threads))[1])
    store.read_ahead(np.arange(len(smiles)))
    assert 0 in store._held  # computed here, first
    pid = os.fork()
    if pid == 0:  # the child: its own state, one thread
        code = 1
        try:
            store.record(1)
            store.read_ahead(np.arange(len(smiles))[::-1])
            ok = _record(store, 2) == _record(ref, GRAPH_SMILES.index(smiles[2]))
            code = 0 if ok and store._shared and seen[-1] == 1 else 1
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0 and not store._shared


def test_a_dropped_store_is_freed_and_its_read_ahead_thread_ends(compacted):
    """The read-ahead thread holds its store only while computing a batch: a store dropped is freed, held records
    and all, and its thread ends."""
    import gc
    import threading
    import weakref

    root, smiles = compacted
    refs, threads = [], []
    for _ in range(3):
        store = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
        store.read_ahead(np.arange(len(smiles)), threads=1)
        store.record(len(smiles) - 1)  # its batch done
        refs.append(weakref.ref(store))
        threads.append(next(t for t in threading.enumerate() if t.name == "molstore-ahead" and t.is_alive()
                            and t not in threads))
        del store
    assert molstore._load_dispatchers.cache_info().currsize == 1  # before the first thread ran
    gc.collect()
    assert all(r() is None for r in refs)
    for t in threads:
        t.join(5)
        assert not t.is_alive()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_read_ahead_thread_that_dies_fails_its_batches_and_is_started_again(compacted, ref, monkeypatch):
    """A thread killed by a BaseException fails its batch and every queued one: their rows are computed alone when
    read (no reader waits forever), released for the next `read_ahead`, which starts a thread again."""
    root, smiles = compacted
    store = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
    store.record(0)
    rows = np.arange(1, len(smiles))
    hold, entered, release = MolStore._hold, __import__("threading").Event(), __import__("threading").Event()

    def dying(self, rows_, threads):
        entered.set()
        release.wait(5)
        raise SystemExit

    monkeypatch.setattr(MolStore, "_hold", dying)
    store.read_ahead(rows[:2], threads=1)
    entered.wait(5)
    store.read_ahead(rows[2:], threads=1)  # queued behind the dying batch
    release.set()
    for i in rows.tolist():
        assert _record(store, i) == _record(ref, GRAPH_SMILES.index(smiles[i]))
    assert not store._pending and store._ahead is None
    monkeypatch.setattr(MolStore, "_hold", hold)
    store._held.clear()
    store._held_bytes = 0
    store.read_ahead(rows, threads=1)
    store.record(int(rows[-1]))
    assert set(rows.tolist()) <= set(store._held)


def test_append_store_computes_at_most_the_grant_at_once(compacted, tmp_path, monkeypatch):
    """Blocks read on `threads` threads, but no more computes run at once than the job's CPU grant."""
    import threading
    import time

    from casmi.e2s import kpack

    root, smiles = compacted
    store = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
    monkeypatch.setattr(kpack, "grant", lambda: 2)
    records, lock, now, peak = MolStore.records, threading.Lock(), [0], [0]

    def counted(self, *args, **kwargs):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        time.sleep(0.05)
        try:
            yield from records(self, *args, **kwargs)
        finally:
            with lock:
                now[0] -= 1

    monkeypatch.setattr(MolStore, "records", counted)
    pack_store([(store, 0)], tmp_path / "grown")
    append_store(tmp_path / "grown", store, np.arange(1, len(smiles)), block=1, threads=8)
    assert 1 < peak[0] <= 2


def _same_files(want: Path, got: Path) -> None:
    """The records' files byte for byte; where each pack says its rows came from (`kpack.source_of`: packs of two
    stores) aside."""
    import json

    from casmi.e2s.kpack import SOURCE_ROWS

    for f in sorted(want.iterdir()):
        if f.name == "packed.json":
            mine = ("source", "source_generation")
            assert ({k: v for k, v in json.loads(f.read_text()).items() if k not in mine}
                    == {k: v for k, v in json.loads((got / f.name).read_text()).items() if k not in mine})
        elif f.name != SOURCE_ROWS:
            assert f.read_bytes() == (got / f.name).read_bytes(), f.name


def test_a_store_held_records_bound_and_a_moved_computation_fails_the_canary(compacted, monkeypatch):
    root, smiles = compacted
    store = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
    monkeypatch.setattr(MolStore, "HELD_BYTES", 1)  # one held record: every read past it computed again
    a = [np.array(x) for x in store.fragments(3)]
    store.formula_table(4)
    assert len(store._held) == 1 and all((x == y).all() for x, y in zip(a, store.fragments(3), strict=True))
    path = root / "store" / "canary.json"
    kept = path.read_text()
    canary = json.loads(kept)
    canary["records"][next(iter(canary["records"]))] = "0" * 16
    path.write_text(json.dumps(canary))
    try:
        moved = MolStore(CSRCache(root / "store", None, STORED_GROUPS))
        for _ in range(2):  # and stays failed: no read after the first is served
            with pytest.raises(RuntimeError, match="canary"):
                moved.fragments(0)
    finally:
        path.write_text(kept)
    with pytest.raises(ValueError, match="read-only"):  # a held record is every reader's: not to be written
        store.fragments(3)[0][0] = 1
    assert store.atoms(0).shape[1] == COLUMNS["atom_feat"][1][0]  # graph columns need no computation


def test_verify_reports_a_differing_row_and_swap_refuses(tmp_path):
    root = tmp_path / "store"
    _full_store(root, GRAPH_SMILES[:6])
    store = MolStore(CSRCache(root, None, GROUPS))
    usable = int(np.flatnonzero(np.diff(store.frag_off) > 1)[0])
    at = int(store.frag_off[usable]) + 1
    with open(root / "frag_formula.bin", "r+b") as f:  # one fragment's formula index moved
        f.seek(at * 4)
        f.write(np.int32(store.frag_formula[at] + 1).tobytes())
    tally = compact.verify(root, tmp_path / "out", workers=1, log=lambda _: None)
    assert tally["exceptions"] == 1
    bad = pl.read_parquet(tmp_path / "out" / "exceptions.parquet")
    assert bad["row"].to_list() == [usable] and bad["differs"].to_list() == ["frag_formula"]
    with pytest.raises(SystemExit, match="1 rows differ"):
        compact.swap(root, tmp_path / "out", workers=1, log=lambda _: None)
    assert stored_groups(root) is GROUPS and (root / "frag_lo.bin").is_file()


def test_rollback_restores_the_full_store_with_the_rows_appended_since(tmp_path):
    smiles = sorted(GRAPH_SMILES[:8])
    root = tmp_path / "store"
    _full_store(root, smiles)
    compact.verify(root, tmp_path / "out", workers=1, log=lambda _: None)
    compact.swap(root, tmp_path / "out", workers=1, log=lambda _: None)
    graphs = DrawnCache(tmp_path / "graphs")
    GraphRecordCache(root, graphs).rows(pl.Series(MORE[:2]), workers=1)
    stale = GraphRecordCache(root, graphs)  # opened compact, appending after the rollback
    compact.rollback(root, tmp_path / "out", log=lambda _: None)
    assert stored_groups(root) is GROUPS and (root / "hydrogens.bin").is_dir()
    with pytest.raises(RuntimeError, match="layout changed"):
        stale.rows(pl.Series(MORE[2:]), workers=1)
    GraphRecordCache(root, graphs).rows(pl.Series(MORE[2:]), workers=1)
    want = _full_store(tmp_path / "want", smiles)
    want.rows(pl.Series(MORE[:2]), workers=1)
    want.rows(pl.Series(MORE[2:]), workers=1)
    for name in [*COLUMNS, *(g for g in GROUPS if g)]:
        assert (root / f"{name}.bin").read_bytes() == (tmp_path / "want" / f"{name}.bin").read_bytes(), name

    compact.verify(root, tmp_path / "out", workers=1, log=lambda _: None)  # a rolled-back store compacts again
    compact.swap(root, tmp_path / "out", workers=1, log=lambda _: None)
    assert stored_groups(root) is STORED_GROUPS and (root / "hydrogens.bin").is_file()


class _Stop(Exception):
    pass


def _stop_at(monkeypatch, k: int, after: bool) -> list:
    """Stops just before (or just after) the k-th rename (a durable write's, a move's or an exchange's), as a kill
    would; the calls made so far."""
    calls, replace, exchange = [], os.replace, compact._exchange

    def at(real):
        def call(*args, **kwargs):
            calls.append(args)
            if len(calls) == k and not after:
                raise _Stop
            got = real(*args, **kwargs)
            if len(calls) == k:
                raise _Stop
            return got
        return call

    monkeypatch.setattr(os, "replace", at(replace))
    monkeypatch.setattr(compact, "_exchange", at(exchange))
    return calls


@pytest.mark.slow(reason="a store copied, swapped or rolled back, and rerun twice per rename, about 60 times")
def test_a_swap_or_rollback_stopped_at_any_rename_finishes_on_a_rerun(tmp_path, monkeypatch):
    """Stopped at each of its renames in turn, with rows appended before the rerun, a swap gives the records of the
    full store, and a rollback its files byte for byte."""
    smiles = sorted(GRAPH_SMILES[:8])
    graphs = DrawnCache(tmp_path / "graphs")
    want = _full_store(tmp_path / "want", smiles)
    want.rows(pl.Series(MORE[:2]), workers=1)
    full = MolStore(CSRCache(tmp_path / "want", None, GROUPS))
    expect = [_record(full, i) for i in range(len(full))]
    want.rows(pl.Series(MORE[2:]), workers=1)
    quiet, stops = {"log": lambda _: None}, {}
    _full_store(tmp_path / "base" / "store", smiles)
    compact.verify(tmp_path / "base" / "store", tmp_path / "base" / "out", workers=1, **quiet)
    shutil.copytree(tmp_path / "base", tmp_path / "again", symlinks=True)  # a rolled-back store, verified again
    compact.swap(tmp_path / "again" / "store", tmp_path / "again" / "out", workers=1, **quiet)
    compact.rollback(tmp_path / "again" / "store", tmp_path / "again" / "out", **quiet)
    compact.verify(tmp_path / "again" / "store", tmp_path / "again" / "out", workers=1, **quiet)
    plan = [("swap", "base", after) for after in (False, True)] + [("swap", "again", True)] + \
        [("rollback", "swapped", after) for after in (False, True)]
    for step, start, after in plan:
        for k in range(1, 40):
            case = tmp_path / f"{step}-{start}-{after}-{k}"
            shutil.copytree(tmp_path / start, case, symlinks=True)
            root, out = case / "store", case / "out"
            run = partial(compact.swap, root, out, workers=1, **quiet) if step == "swap" else \
                partial(compact.rollback, root, out, **quiet)
            with monkeypatch.context() as m:
                _stop_at(m, k, after)
                try:
                    run()
                except _Stop:
                    stopped = True
                else:
                    stopped = False
            if step == "swap" and not stopped and k == 1:
                raise AssertionError("a swap renames")
            more = MORE[:2] if step == "swap" else MORE[2:]
            GraphRecordCache(root, graphs).rows(pl.Series(more), workers=1)
            if stopped:
                run()
            if step == "swap":
                assert stored_groups(root) is STORED_GROUPS and (root / "hydrogens.bin").is_file(), k
                store = MolStore(CSRCache(root, None, STORED_GROUPS))
                assert [_record(store, i) for i in range(len(store))] == expect, k
                if not stopped and not (tmp_path / "swapped").exists():
                    shutil.copytree(case, tmp_path / "swapped", symlinks=True)
            else:
                assert stored_groups(root) is GROUPS and (root / "hydrogens.bin").is_dir(), k
                for name in [*COLUMNS, *(g for g in GROUPS if g)]:
                    assert (root / f"{name}.bin").read_bytes() == (tmp_path / "want" / f"{name}.bin").read_bytes(), (k, name)
            if not stopped:
                stops[step, start, after] = k - 1
                break
        else:
            raise AssertionError(f"{step} never finished unstopped")
    assert min(stops.values()) >= 8, stops  # each rename a stop: none skipped
