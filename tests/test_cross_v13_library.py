import numpy as np
import polars as pl
import pytest

from scripts.discovery import cross_v13_library as ref


class Fingerprints:
    def rows(self, smiles, workers):
        return np.array([int(s) for s in smiles])

    def arrays(self):
        # A={1}, B={2}, C={1,2}
        return np.array([1, 2, 1, 2], np.uint16), None, np.array([0, 1, 2, 4])


def test_splits_preserve_similarity_order_and_nulls():
    cand = pl.DataFrame(dict(qid=[1, 1, 1, 3], smiles=["0", "1", "2", "0"]))
    hits = pl.DataFrame(dict(qid=[1, 1], smiles=["1", "2"], sim=[1.0, 0.5]))
    r = ref.analog_columns(cand, hits, Fingerprints(), 1, chunk=2)
    assert r.columns == ["ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1"]
    np.testing.assert_allclose(
        r.head(3).to_numpy(), [[0.25, 0.5 / 17, 0, 0.5, 1], [1, 16.5 / 17, 1, 1, 1], [0.5, 9 / 17, 0.5, 1, 1]]
    )
    assert r.row(-1) == (None,) * 5
    assert ref.analog_columns(cand.head(0), hits, Fingerprints(), 1).schema == r.schema


def test_wrong_owner_rejected_before_reads():
    candidates = pl.DataFrame(dict(qid=[2], ik14=["a"]))
    with pytest.raises(ValueError, match="owner"):
        ref.build(candidates, pl.DataFrame(dict(qid=[1])), None, None, None, None, 1)


def test_before_scan_cut_then_minimum_winning_row():
    from scripts.discovery.cross_v13_masked_search import collapse

    mol = np.array([[2, 7, 3, 5, -1], [2, 3, 7, 4, -1]])
    sim = np.array([[1, 0.9, 0.9, 0.8, 0], [1, 0.9, 0.9, 0.8, 0]])
    row = np.array([[4, 10, 6, 8, -1], [9, 5, 13, 3, -1]])

    def reduce(blocked):
        return tuple(z.tolist() for z in collapse(mol, sim, row, blocked, limit=2))

    assert reduce(set()) == ([2, 3], [1, 0.9], [4, 5])
    assert reduce({2}) == ([3, 7], [0.9, 0.9], [5, 10])
    assert reduce({2, 7}) == ([3, 4], [0.9, 0.8], [5, 3])
    assert reduce({2, 7, 3, 4, 5}) == ([], [], [])


def test_alias_closure_crosses_indirect_donors():
    from scripts.discovery.cross_v13_masked_search import alias_graph, closure

    lib = pl.DataFrame(dict(lib_mol_id=[1, 2, 3, 4], train_ik14s=[["a"], ["a", "b"], ["b"], ["c"]]))
    g = alias_graph(lib)
    assert closure(g, {1}) == {1, 2, 3}
    assert closure(g, {4}) == {4}


def test_no_excluded_donor_or_reference_alias_survives():
    from scripts.discovery.cross_v13_masked_library import direct, validate

    denied = pl.DataFrame(dict(qid=[0], lib_mol_id=[8]))
    forbidden = pl.DataFrame(dict(qid=[0], ik14=["X"]))
    candidate = pl.DataFrame(dict(qid=[0], lib_mol_id=[9], ik14=["X"], in_library=[True]))
    with pytest.raises(ValueError, match="forbidden"):
        validate(candidate, denied, forbidden)
    with pytest.raises(ValueError, match="forbidden"):
        validate(candidate.with_columns(lib_mol_id=pl.lit(8), ik14=pl.lit("other")), denied, forbidden)
    independent = candidate.with_columns(in_library=False, lib_mol_id=pl.lit(None, pl.Int64))
    validate(independent, denied, forbidden)
    assert direct(independent, "new", 0, {})["lib_n"].null_count() == 1
    validate(candidate.with_columns(qid=pl.lit(1)), denied, forbidden)
