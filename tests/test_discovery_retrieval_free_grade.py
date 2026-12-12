import numpy as np
import polars as pl
import pytest

from scripts.discovery.retrieval_free_grade import source_positions


def test_rank_transport_respects_source_formula_owner():
    slots = pl.DataFrame(dict(qid=[1, 1, 1, 1, 1, 2], ik14=list("ABCDEF"), formula=list("AAAABA")))
    z = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0])
    member = np.array([True, False, True, False, True, True])
    positions = source_positions(slots, z, member)
    signal = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 3.0])
    assert np.array_equal(positions.adjust(signal, 2), -np.arange(6))
    assert np.array_equal(positions.adjust(signal, 3), np.array([-2, -3, 0, -1, -4, -5]))
    with pytest.raises(ValueError, match="unknown formula"):
        source_positions(slots.with_columns(pl.lit("").alias("formula")), z, member)
