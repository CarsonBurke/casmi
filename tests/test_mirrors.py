import numpy as np

from casmi.data.mirrors import Mirrors, annotate, candidate_pairs, groups, is_copy


def csr(spectra):
    mz = np.concatenate([np.asarray(m, np.float64) for m, _ in spectra])
    it = np.concatenate([np.asarray(i, np.float32) for _, i in spectra])
    off = np.concatenate([[0], np.cumsum([len(m) for m, _ in spectra])]).astype(np.int64)
    return mz, it, off


SPECTRA = [
    ([100.0, 150.0, 180.0, 200.0], [1, 2, 2, 3]),  # 0
    ([100.0004, 150.0009, 180.0, 200.0002], [10, 20, 20, 30]),  # 1: copy of 0, intensities rescaled
    ([100.0, 150.0, 180.0, 200.0], [3, 0.1, 0.1, 0.1]),  # 2: same m/z as 0, other intensities: not a copy
    ([100.0, 150.003, 180.0, 200.0], [1, 2, 2, 3]),  # 3: one m/z off by 3 mDa: a candidate at TOL_BUILD, not a copy
    ([100.0, 150.0], [1, 2]),  # 4: fewer peaks
    ([100.0008, 150.0017, 180.0, 200.0009], [1, 2, 2, 3]),  # 5: copy of 1 (within 1e-3 of it), not of 0 (1.7 mDa)
    ([300.0, 400.0, 450.0, 500.0], [1, 1, 1, 1]),  # 6
    ([100.0, 150.0, 180.0, 200.0], [1, 2, 2, 3]),  # 7: peaks of 0, other polarity
    ([100.0, 150.0, 180.0, 200.0], [1, 2, 2, 3]),  # 8: peaks of 0, precursor 40 Da away (an MSn spectrum)
    ([100.0, 150.0], [1, 2]),  # 9: equals 4, below N_MIN peaks
]
PRECURSOR = np.array([250.0, 250.4, 250.0, 250.0, 180.0, 250.0, 520.0, 250.0, 290.0, 180.0])
MODE = np.array(["positive"] * 7 + ["negative", "positive", "positive"])


def test_candidate_pairs_exact_and_filtered():
    mz, it, off = csr(SPECTRA)
    p = candidate_pairs(mz, it, off)
    found = {(int(a), int(b)) for a, b in zip(p["a"], p["b"], strict=True)}
    # every equal-count pair within 5 mDa everywhere, and nothing else
    close = [0, 1, 2, 3, 5, 7, 8]
    assert found == {(a, b) for a in close for b in close if a < b} | {(4, 9)}
    p = annotate(p, off, PRECURSOR, MODE)
    copy = is_copy(p)
    copies = {(int(a), int(b)) for a, b in zip(p["a"][copy], p["b"][copy], strict=True)}
    assert copies == {(0, 1), (1, 5)}
    assert is_copy(p, n_min=2)[list(zip(p["a"], p["b"], strict=True)).index((4, 9))]
    k = list(zip(p["a"], p["b"], strict=True)).index((0, 1))
    assert abs(p["dmz"][k] - 9e-4) < 1e-6 and p["icos"][k] > 0.9999


def test_groups_are_components():
    g = groups(7, np.array([0, 1]), np.array([1, 5]))
    assert g.tolist() == [0, 0, 2, 3, 4, 0, 6]


def test_mirrors_copies_mask():
    none = np.zeros(0, np.int64)
    m = Mirrors(group=np.array([0, 0, 2, 3, 4, 0, 6]), a=none, b=none, dmz=none, icos=none, n=none, dprec=none,
                same_mode=none.astype(bool))
    assert np.flatnonzero(m.copies(np.array([5]))).tolist() == [0, 1, 5]
    assert np.flatnonzero(m.copies(np.array([2, 6]))).tolist() == [2, 6]
