import ast

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.cache import CSRCache
from casmi.fragments import fragment, mol_graph
from casmi.molstore import (
    COLUMNS,
    GROUPS,
    MAX_K,
    MolStore,
    _record_columns,
    _without_docstrings,
    build_store,
    mol_cache,
    unique_formulas,
)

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


def candidate_store(smiles: list[str], workers: int) -> tuple[MolStore, np.ndarray]:
    """The shared store (`mol_cache`, private to the test) holding `smiles`, and their rows in it."""
    cache = mol_cache()
    rows = cache.rows(pl.Series(smiles, dtype=pl.String), workers=workers, chunk=256)
    return MolStore(cache), rows


def _record(store: MolStore, i: int) -> list[bytes]:
    """Molecule i's record, every column's bytes."""
    out = [store.status[i : i + 1].tobytes()]
    for group, cols in GROUPS.items():
        if group is not None:
            off = getattr(store, group)
            out += [np.ascontiguousarray(getattr(store, c)[off[i] : off[i + 1]]).tobytes() for c in cols]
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
