import numpy as np
import polars as pl

from scripts.discovery import prospective_b4_sign as sign


def test_conflict_or_unknown_mode_but_not_unknown_adduct():
    modes = np.array([1, -1, 1, -1, 1, -1, 0])
    adduct = pl.Series(["[M-H]-", "[M+H]+", "[M+H]+", "[M-H]-", None, "unknown", "unknown"])
    assert sign.contradictory(modes, adduct).tolist() == [True, True, False, False, False, False, True]


def test_mirror_and_shorter_list_both_polarities():
    q = sign.obs.Peaks(
        np.array([250.0, 260.0, 300.0]),
        np.array([-1, 1, -1], np.int8),
        np.array([0, 1, 9, 18]),
        np.r_[120.0, np.arange(8.0) + 30, np.arange(9.0) + 40],
        np.ones(18, np.float32),
    )
    r = sign.obs.Peaks(
        np.array([251.0, 260.02, 300.02]),
        np.array([1, -1, -1], np.int8),
        np.array([0, 1, 10, 18]),
        np.r_[120.0, np.arange(9.0) + 30, np.arange(8.0) + 40],
        np.ones(18, np.float32),
    )
    result, _ = sign.contacts(np.arange(3), q, r, np.arange(3), r.pmz)
    assert result.tolist() == [2, 2, 1]
