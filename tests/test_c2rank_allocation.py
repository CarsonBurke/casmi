import numpy as np
import polars as pl

from casmi.aligned.pack import Acquired
from scripts.c2rank.allocation import fixed_writer_peaks


def test_freeze_real_writer_support_before_perturbing_weights():
    # Two scans share a budget of four peaks. The first has a tie for its second slot.
    queries = pl.DataFrame({"qid": [4, 4, 4], "variant": ["shuf", "real", "flat"],
                            "spectra": [[0, 1], [2, 3], [4, 5]]})
    input_mz = np.tile([50, 60, 70, 80, 90, 100], 3).astype(np.float32)
    weights = np.asarray([[1, .7, .2, .7, .5, 1], [.2, .7, 1, .7, 1, .5], [1] * 6], np.float32)
    pack = Acquired(peak_off=np.array([0, 4, 6, 10, 12, 16, 18]), p_mz=input_mz, p_w=weights.ravel(),
                    s_adduct=np.zeros(6), s_ce=np.zeros((6, 1)), s_pmz=np.full(6, 400.), adduct_deltas=np.zeros((1, 2)),
                    vocab=None)
    fixed = fixed_writer_peaks(pack, queries, peak_budget=4)
    np.testing.assert_array_equal(fixed.peak_off, np.arange(0, 13, 2))
    np.testing.assert_array_equal(fixed.p_mz.reshape(3, -1), [[60, 70, 90, 100]] * 3)
    shuffled, real, flat = fixed.p_w.reshape(3, -1)
    np.testing.assert_array_equal(real, weights[1, [1, 2, 4, 5]])
    np.testing.assert_array_equal(np.sort(shuffled[:2]), np.sort(real[:2]))
    np.testing.assert_array_equal(shuffled[2:], weights[0, 4:])
    np.testing.assert_array_equal(flat, np.ones(4))
