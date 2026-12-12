"""V4 carrier-matched retrieval on tiny hand-defined spectra."""

import numpy as np

from casmi.aligned import analog_retrieval as retrieval
from scripts.aligned import build_analog_store_v4_clean as builder


def _scan(carrier, pmz, *mzs):
    return carrier, np.array(mzs, np.float32), np.ones(len(mzs), np.float32), pmz


def _queries():
    return [
        [_scan(0, 141, 40, 60, 79), _scan(0, 141, 40.002, 20, 140), _scan(1, 163, 90, 110)],
        [_scan(0, 151, 50, 70, 89)],
        [_scan(2, 179, 85, 102), _scan(3, 139, 71)],
        [_scan(0, 101, 10, 20, 30)],
        [],
    ]


def _index():
    masses = np.array([140.0, 150.0, 140.0, 140.0, 140.0, 140.0])
    table = [(0, [40, 60, 79]), (0, [50, 70, 89]), (0, [60]), (1, [90, 110]), (2, [85, 102]), (3, [71])]
    spectra = [peaks if j == cc else [] for cc, peaks in table for j in range(4)]
    cc_off = np.cumsum([0, *map(len, spectra)], dtype=np.int64)
    mz = np.concatenate([np.array(row, np.float32) for row in spectra])
    common = np.ones(len(table), bool), cc_off, mz, np.ones_like(mz), masses
    lib = builder._precompute_lib_norm_peaks(*common)
    index = builder._build_ss_index(*common, 24)[:10]
    keys = np.arange(101, 107, dtype=np.uint64)
    excluded = np.array([False, False, False, False, True, False])
    return *index, *lib, masses, keys, excluded


def _cases(pack, query):
    packed = pack(_queries())
    args = _index()
    outputs = []
    for cap, drop, threads in ((256, False, 1), (2, False, 2), (256, True, 2)):
        exclude = np.array([101 if drop else 0, 102 if drop else 0, 0, 0, 0], np.uint64)
        outputs.append(query(*packed, exclude, *args, drop, cap, 4, threads))
    return packed, outputs


def test_compatibility_and_retrieval_before_extraction():
    # Frozen channel and order expectations from main 6b86f17e9, independent
    # of where the builder imports those functions after the move.
    assert builder._pack_eval_queries is retrieval.pack_queries
    assert builder._query_batch_clean is retrieval.query_batch
    assert builder._merge_cc_peaks is retrieval.merge_carrier_peaks
    packed, ((full, scores), (short, _), (held, _)) = _cases(retrieval.pack_queries, retrieval.query_batch)
    np.testing.assert_array_equal(packed[1][:5], [40, 60, 79, 90, 110])
    np.testing.assert_array_equal(full[:3], [[0, 3, 2, 1], [1, 0, 2, -1], [4, 5, -1, -1]])
    np.testing.assert_array_equal(short[:3], [[0, 2, -1, -1], [1, 0, -1, -1], [4, 5, -1, -1]])
    np.testing.assert_array_equal(held[:3], [[3, 2, 1, -1], [0, 2, -1, -1], [5, -1, -1, -1]])
    assert np.all(full[3:] == -1) and not scores[3:].any()
    np.testing.assert_allclose(scores[0], [[0.6, 0.6], [0.5, 0.5], [0.192987, 0.180284], [0, 0]], atol=1e-6)
    np.testing.assert_allclose(scores[2, :2], [[0.5, 0.5], [1 / 3, 1 / 3]], atol=1e-6)


def test_carrier_merge_precursor_shift_and_empty_channels():
    # Unequal peaks within 5 mDa merge by intensity. Shifting an entire
    # acquisition by 10 Da preserves all neutral losses.
    query = [
        [
            _scan(0, 151.007276, 50, 70, 89),
            (0, np.array([50.001], np.float32), np.array([0.2], np.float32), 151.007276),
        ]
    ]
    packed = retrieval.pack_queries(query)
    np.testing.assert_array_equal(packed[1], [50, 70, 89])
    np.testing.assert_array_equal(packed[0], [0, 3, 3, 3, 3])
    ids, scores = retrieval.query_batch(*packed, np.zeros(1, np.uint64), *_index(), False, 256, 4, 1)
    assert ids[0, :2].tolist() == [1, 0]
    assert np.all(scores[0, :2] > 0.59)
