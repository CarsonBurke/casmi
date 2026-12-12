from types import SimpleNamespace as Namespace

import numpy as np

from scripts.discovery import product_power_opportunity as exam


def spectra():
    x = np.zeros((2, 5, 16))
    x[:, :, 0] = [43, 45, 47, 49, 51]
    x[:, :, 1] = [3, 2, 1, 2, 2]
    x[:, :, 3] = [[0.4, 0.4, 0.2, 0.12, 0.88], [0.12, 0.4, 0.4, 0.5, 0.5]]
    x[:, :, 5] = [0, 0, 0, 112, 112]
    x[:, :, 9] = 113
    return x


def test_support_deduplicates_hits_and_preserves_exact_signed_errors():
    hits = np.zeros((5, 8), np.uint8)
    hits[:, 0] = [0, 0, 2, 3, 1]
    hits[:, 4:6] = np.array([0, 501, -501, -500, 500], "<i2").view(np.uint8).reshape(-1, 2)
    broad, narrow = exam.incidence([1, 2, 0], np.array([0, 3, 3, 5]), hits, 4)
    assert broad.tolist() == [[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0]]
    assert narrow.tolist() == [[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 0, 0]]


def test_fractions_never_cross_scans_or_include_precursor():
    a = exam.Acquisition(spectra())
    rows = a.summary(np.ones((2, 5), bool))
    assert rows["scans2"].tolist() == [2, 2]
    assert rows["scans3"].tolist() == [0, 0]
    np.testing.assert_allclose(rows["power1"], [1.8, 1.52])
    assert (rows["oracle"] > 0).all()
    only = np.zeros((2, 5), bool)
    only[:, [0, 3]] = True
    assert not a.summary(only)["oracle"].any()


def test_fixed_alternative_rejects_other_formula_and_slot_padding():
    hits = np.zeros((4, 8), np.uint8)
    hits[:, 0] = [0, 1, 0, 1]
    off = np.array([0, 2, 4, 4, 4, 4, 4])
    physical = Namespace(index=np.arange(6).reshape(2, 3), values=spectra(), hit_off=off, hits=hits)
    q = exam.Query(
        np.array([0, 3]),
        np.array([[0, 0, 1], [0, 1, -1]]),
        physical.index,
        dict(seed=np.array([[1, 1, 3], [0, 1, 2]]), cross=np.array([[0, 1, 2], [1, 1, 1]])),
        {},
        physical,
        Namespace(off=off, hits=hits),
        "test",
    )
    out = exam.contrast(q, "seed")["strata"]["all_wrong"]
    assert out["one"]["same2"] == dict(pairs=1, seed=1, cross=0)
