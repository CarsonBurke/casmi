"""Compact W delivery keeps masks, order and probabilities on the original axes."""

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from scripts.discovery import analog_parent, observed_writer_w


def test_exact_intersection_keeps_prefix_and_independent_support():
    rows = dict(
        ptr=np.array([0, 2, 3]),
        eq=np.arange(3, dtype=np.int32),
        narrow_ptr=np.array([0, 1, 1]),
        narrow_eq=np.array([0], dtype=np.int32),
    )

    def chunk(keys, legal):
        words = np.array([[1, key] for key in keys], np.int32).ravel()
        return (
            np.array([len(keys)], np.int32),
            np.array([legal], np.int32),
            np.full(len(keys), 2, np.int32),
            np.array(keys, np.uint64),
            pa.compress(words, codec="zstd", asbytes=True),
        )

    # 5 is a narrow-only offer. 7 is offered by two parents of the same query.
    # 9 has a matching digest only across queries and cannot supply a vote.
    chunks = [chunk([5, 7], 2), chunk([7, 8, 9], 6), chunk([9], 4)]
    width, legal, size, keys, raw = analog_parent._accepted(rows, chunks)
    assert np.array_equal(width, [2, 1, 0])
    assert np.array_equal(legal, [2, 6, 4])
    assert np.array_equal(size, [2, 2, 2])
    assert np.array_equal(keys, [5, 7, 7])
    assert np.array_equal(raw, [1, 5, 1, 7, 1, 7])


def test_menu_preserves_compact_slots_and_repeated_physical_formulas():
    data = dict(
        ptr=np.array([0, 2, 2, 3]),
        slots=np.array([0, 1, 1]),
        raw=np.array([1, 2, 1, 3], np.int32),
        off=np.array([0, 2, 4]),
        digest=np.array([5, 6], np.uint64),
        formula=np.arange(32, dtype=np.int16).reshape(2, 16),
        precursor=np.zeros(3),
        log_mass=np.zeros(3),
        gain=np.array([3.5, 4.5, 0.0]),
    )
    result = analog_parent.acquire(data, np.array([-2, 1, 5], np.float32), 2)
    x = observed_writer_w.menu(result)
    assert np.array_equal(x.index, [[2, 1], [0, 0], [2, 0]])
    assert x.formula.dtype == np.int32
    assert np.array_equal(x.formula[0, 0], data["formula"][1])
    assert np.array_equal(x.formula[0, 0], x.formula[2, 0])
    assert not x.formula[1].any()
    assert np.array_equal(x.gain, [[4.5, 3.5], [0, 0], [0, 0]])
    assert np.array_equal(x.native, [[1, -2], [0, 0], [5, 0]])
    assert np.isneginf(x.before[1]).all()
    assert x.before[2, 0] == analog_parent.law.LOG_ODDS
    result["gain"][1, 0] = 1
    with pytest.raises(ValueError, match="inconsistent W prices"):
        observed_writer_w.menu(result)


def test_refuse_parent_search_with_another_catalogue_mask():
    with pytest.raises(ValueError, match="different W proposal"):
        observed_writer_w.propose(
            None,
            None,
            None,
            SimpleNamespace(banned=np.array([3])),
            None,
            SimpleNamespace(banned=np.array([1])),
            1,
        )
