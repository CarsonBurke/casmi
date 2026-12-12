"""`exclude_listed` must match the original DataFrame formulation exactly."""

import numpy as np
import polars as pl
import pytest

from casmi.forward.rag_eval import exclude_listed
from casmi.forward.reference import Neighbours


def reference(neighbours: Neighbours, candidates: pl.DataFrame, pool_keys: pl.DataFrame):
    """The original join-based implementation: n*k-row entry frame, then joins."""
    n, k = neighbours.mol.shape
    rows = np.arange(n) if neighbours.rows is None else neighbours.rows
    entries = pl.DataFrame({"t": np.repeat(np.arange(n), k), "j": np.tile(np.arange(k), n),
                            "store_row": np.repeat(rows, k), "mol_id": neighbours.mol.ravel().astype(np.int64)})
    listed = candidates.select("qid", "store_row", "metric_key").drop_nulls("metric_key")
    hit = (entries.filter(pl.col("mol_id") >= 0)
           .join(pool_keys, on="mol_id")
           .join(listed.select("metric_key").unique(), on="metric_key", how="semi")
           .join(listed.select("qid", "store_row").unique(), on="store_row")
           .join(listed.select("qid", "metric_key").unique(), on=["qid", "metric_key"], how="semi")
           .select("t", "j").unique())
    drop = np.zeros((n, k), bool)
    drop[hit["t"].to_numpy(), hit["j"].to_numpy()] = True
    order = np.argsort(drop, axis=1, kind="stable")
    mol = np.take_along_axis(np.where(drop, -1, neighbours.mol), order, 1)
    sim = np.take_along_axis(np.where(drop, 0, neighbours.sim), order, 1)
    return mol, sim


def synthetic(seed: int, subset: bool, qid_str: bool):
    rng = np.random.default_rng(seed)
    pool, store, k, nkeys = 300, 120, 12, 60
    # Several pool molecules share a structure; some pool molecules have no key row at all.
    mol_ids = np.sort(rng.choice(pool, 260, replace=False)).astype(np.uint32)
    pool_keys = pl.DataFrame({"mol_id": mol_ids, "metric_key": [f"K{v}" for v in rng.integers(0, nkeys, 260)]})
    rows = np.sort(rng.choice(store, 70, replace=False)).astype(np.int64) if subset else None
    n = 70 if subset else store
    mol = rng.integers(0, pool + 20, (n, k)).astype(np.int32)  # ids past the key table occur too
    mol[rng.random((n, k)) < 0.15] = -1  # padding, also mid-row
    sim = rng.random((n, k)).astype(np.float32)
    # Queries list store rows (rows shared across queries, rows outside the table) with keys, some null.
    q, r, key = [], [], []
    for qi in range(40):
        for _ in range(rng.integers(1, 9)):
            q.append(qi)
            r.append(int(rng.integers(0, store)))
            key.append(None if rng.random() < 0.1 else f"K{rng.integers(0, nkeys + 10)}")
    qid = [f"q{v}" for v in q] if qid_str else q
    candidates = pl.DataFrame({"qid": qid, "store_row": np.array(r, np.int64), "metric_key": key,
                               "other": np.arange(len(q))})
    return Neighbours(mol=mol, sim=sim, rows=rows), candidates, pool_keys


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize("qid_str", [False, True])
@pytest.mark.parametrize("chunk", [7, 65536])
def test_exclude_listed_matches_join_reference(seed, subset, qid_str, chunk):
    nb, cand, keys = synthetic(seed, subset, qid_str)
    mol, sim = reference(nb, cand, keys)
    assert (mol != nb.mol).any()  # the case is not vacuous
    out = exclude_listed(nb, cand, keys, chunk=chunk)
    assert out.mol.dtype == nb.mol.dtype and out.sim.dtype == nb.sim.dtype
    np.testing.assert_array_equal(out.mol, mol)
    np.testing.assert_array_equal(out.sim, sim)
    assert out.rows is nb.rows


def test_exclude_listed_leaves_input_untouched():
    nb, cand, keys = synthetic(0, True, False)
    mol, sim = nb.mol.copy(), nb.sim.copy()
    exclude_listed(nb, cand, keys)
    np.testing.assert_array_equal(nb.mol, mol)
    np.testing.assert_array_equal(nb.sim, sim)


@pytest.mark.parametrize("subset", [False, True])
def test_shared_neighbours_round_trip(tmp_path, subset):
    nb, _, _ = synthetic(1, subset, False)
    nb.share(tmp_path / "nb")
    back = Neighbours.mapped(tmp_path / "nb")
    np.testing.assert_array_equal(back.mol, nb.mol)
    np.testing.assert_array_equal(back.sim, nb.sim)
    assert (back.rows is None) == (nb.rows is None)
    if subset:
        np.testing.assert_array_equal(back.rows, nb.rows)
        assert back.of(int(nb.rows[3])) == 3
    assert type(back.mol) is np.ndarray and not back.mol.flags.writeable
