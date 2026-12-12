import numpy as np
import polars as pl
import pytest

from scripts.discovery.graph_index_cost import DIGEST, direct, first_ranks, prefix_ranks, reversed_join


@pytest.mark.parametrize("method", [direct, first_ranks, prefix_ranks, reversed_join])
def test_same_owner_nulls_full_hash_collisions_and_sliced_chunks(method):
    a, b, c = ("dead" + k * 60 for k in "abc")
    candidates = pl.DataFrame(
        {
            "molecule_id": ["z", "a", "a", "b", "b", "c"],
            "rank": pl.Series([1, 1, 2, 1, 2, 1], dtype=pl.Int32),
            DIGEST: [c, a, b, b, None, c],
        }
    )
    chunks = pl.concat([candidates.slice(1, 3), candidates.slice(4)], rechunk=False)
    targets = pl.DataFrame(
        {
            "molecule_id": ["z", "c", "b", "a", "b", "a", "q", "a", "a"],
            DIGEST: [None, c, a, b, None, c, a, a, b],
        }
    ).slice(1)
    result = method(chunks, targets)
    assert result.dtype == np.int32
    assert result.tolist() == [1, 0, 2, 0, 0, 0, 1, 2]
    assert method(chunks.head(0), targets).tolist() == [0] * len(targets)
    assert method(chunks, targets.head(0)).shape == (0,)


def test_duplicate_keyed_ranks_refused():
    key = "0" * 64
    candidates = pl.DataFrame(
        {"molecule_id": ["a", "a"], "rank": pl.Series([1, 2], dtype=pl.Int32), DIGEST: [key, key]}
    )
    with pytest.raises(ValueError, match="duplicate"):
        first_ranks(candidates, candidates.head(1).drop("rank"))
