from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from casmi.aligned.score import _prefetch_token_batches, _scatter_tokens


def test_token_batch_prefetch_preserves_original_order_and_propagates_errors():
    class Wire:
        def __init__(self, index):
            self.index = index

        def pin_memory(self):
            return ("pinned", self.index)

    def batches():
        yield 2, Wire(0), np.array([5])
        yield 0, Wire(1), np.array([2, 4])
        raise ValueError("pack failed")

    with ThreadPoolExecutor(max_workers=1) as executor:
        loaded = _prefetch_token_batches(batches(), executor)
        for bucket, pinned, records in [(2, ("pinned", 0), [5]), (0, ("pinned", 1), [2, 4])]:
            k, buf, rows = next(loaded)
            assert (k, buf) == (bucket, pinned)
            np.testing.assert_array_equal(rows, records)
        with pytest.raises(ValueError, match="pack failed"):
            next(loaded)


def test_token_scatter_preserves_record_order_and_excludes_padding():
    lengths = np.array([3, 1, 2])
    off = np.array([0, 3, 4, 6])
    out = np.full((6, 2), np.nan, dtype=np.float16)
    batch = np.arange(16, dtype=np.float16).reshape(2, 4, 2)
    _scatter_tokens(out, off, lengths, np.array([2, 0]), batch)
    np.testing.assert_array_equal(out[:3], batch[1, :3])
    assert np.isnan(out[3]).all()
    np.testing.assert_array_equal(out[4:], batch[0, :2])
