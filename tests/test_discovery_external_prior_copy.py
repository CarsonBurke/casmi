import numpy as np

from casmi.retrieval import reflib_v2 as ref
from scripts.discovery import external_prior_copy as guard


def test_short_mirrors_and_cross_adduct_precursor_stripping():
    pmz = np.array([500.0, 500.0, 500.0 + ref.COPY_ADDUCT_DELTAS_POS[-1], 500.0, 500.0])
    off = np.arange(6) * 3
    mz = np.array([[10.0, 20.0, pmz[i]] for i in range(5)]).ravel()
    y = np.tile([0.2, 0.4, 0.4], 5).astype(np.float32)
    owner = np.array([1, 1, 2, 3, 4])
    ids = np.argsort(pmz)
    shifts = np.r_[0.0, ref.COPY_ADDUCT_DELTAS_POS, -ref.COPY_ADDUCT_DELTAS_POS]

    def read(ii):
        return guard._one(0, ii, pmz[ii], shifts, pmz, owner, off, mz, y)

    assert read(ids[:2])[0] == 0
    assert read(ids[-1:])[0] == 8
    assert read(ids[2:3])[0] == 1
    mz[6] += 1.0
    assert read(ids[-1:])[0] == 0


def test_equal_length_subset_and_reversed_ppm():
    source = np.arange(8.0) + 1.0
    target = np.r_[1.0, 1.0001, source[1:7]]
    y = np.ones(8, np.float32)
    assert guard.match.processed(source, target, y, y, 0.01) == 2
    assert guard.match.processed(target, source, y, y, 0.01) == 2
    assert guard.match.processed(target, source, y, y, 0.051) == 0
    high = np.array([1500.0])
    low = high - 0.01499999
    one = np.ones(1, np.float64)
    assert ref._match(high, one, low, one)[0] > 0.95
    assert ref._match(low, one, high, one)[0] == 0
    assert guard._entropy((low, one), high, one, np.inf)


def test_all_siblings_quarantined():
    group = np.array([-1, 20, 20, 40, 50, 50])
    owner = np.array([1, 1, 2, 3, 3, 4])
    mask = guard.veto(group, np.array([0, 1, 0, 0, 0, 0]), owner, group >= 0)
    assert mask.tolist() == [False, False, False, True, True, True]
