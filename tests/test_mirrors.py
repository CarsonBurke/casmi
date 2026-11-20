import numpy as np
import polars as pl

from casmi.data.mirrors import Mirrors, annotate, candidate_pairs, copies_of, groups, is_copy, pairs_with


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


class _Store:
    """The arrays of a spectrum store that `pairs_with` reads."""

    def __init__(self, spectra, precursor, mode):
        self.mz, self.intensity, self.peak_off = csr(spectra)
        self.precursor_mz = np.asarray(precursor, np.float64)
        self.meta = pl.DataFrame({"mode": mode})

    def __len__(self):
        return len(self.peak_off) - 1


def test_pairs_with_new_spectra_are_the_extended_store_pairs():
    """A store of the first rows and the rest as new spectra: the pairs of the whole set that touch a new one."""
    for split in (3, 6, 8):
        store = _Store(SPECTRA[:split], PRECURSOR[:split], MODE[:split])
        mz, it, off = csr(SPECTRA[split:])
        got = pairs_with(store, mz, it, off, PRECURSOR[split:], MODE[split:])
        mz, it, off = csr(SPECTRA)
        want = annotate(candidate_pairs(mz, it, off), off, PRECURSOR, MODE)
        touch = want["b"] >= split
        assert {(int(a), int(b)) for a, b in zip(got["a"], got["b"], strict=True)} == \
            {(int(a), int(b)) for a, b in zip(want["a"][touch], want["b"][touch], strict=True)}
        order = np.lexsort((got["b"], got["a"]))
        for k in ("dmz", "icos", "n", "dprec", "same_mode"):
            np.testing.assert_allclose(got[k][order], want[k][touch], rtol=1e-6)


def test_copies_of_store_rows_under_the_rule():
    """The rows that copy given store rows: 1 copies 0; 5 copies 1 only; 4 is below N_MIN peaks."""
    store = _Store(SPECTRA, PRECURSOR, MODE)
    assert copies_of(store, np.array([0])).tolist() == [1]
    assert copies_of(store, np.array([1])).tolist() == [0, 5]
    assert copies_of(store, np.array([0, 1])).tolist() == [5]
    assert copies_of(store, np.array([4])).tolist() == []  # 9 has its peaks, but fewer than N_MIN
    assert copies_of(store, np.array([4]), n_min=1).tolist() == [9]
