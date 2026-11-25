import numpy as np

from casmi.isoformer.library import PEAK_FIELDS
from scripts.iso_rag.shift_audit import summarize_bags


def test_mixed_counts_require_the_same_scan_and_donor_and_distinct_query_peaks():
    keys = np.array([[4, 16, i] for i in range(6)] + [[8, 20, 0], [8, 21, 0], [9, 25, 0]])
    peak = np.zeros((len(keys), 2, len(PEAK_FIELDS)), dtype=np.float32)
    peak[:, :, 0] = 1
    peak[[0, 1, 6, 8], 0, 1] = 1
    peak[[2, 3, 4, 7], 0, 5] = 1
    peak[[5, 8], 0, 3] = 1
    direct = peak[:, :, 1] > 0
    valid = direct | (peak[:, :, 3] > 0) | (peak[:, :, 5] > 0)
    totals = summarize_bags(np.array([4, 8, 9, 10]), keys, peak, valid, direct)

    assert totals["mixed"].to_list() == [True, False, False, False]
    assert totals["mixed_six"].to_list() == [True, False, False, False]
    assert totals["shift_only"].to_list() == [4, 1, 0, 0]
    assert totals["ambiguous_direct_shift"].to_list() == [0, 0, 1, 0]
