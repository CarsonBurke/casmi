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
