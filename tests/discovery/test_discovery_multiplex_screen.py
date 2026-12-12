import numpy as np
import pytest

from casmi.retrieval import reflib_v2 as ref
from scripts.discovery import external_prior_copy as previous
from scripts.discovery import multiplex_screen as fast


@pytest.mark.slow(reason="Numba compilation of occupancy and authoritative entropy predicates")
def test_complete_screen_matches_exhaustive_across_bitmap_tile_boundary():
    n = fast.WIDTH + 125
    pmz = np.linspace(799.0, 801.0, n)
    pmz[:8] = 800.0
    pmz[n - 1] = 800.0
    pmz[fast.WIDTH + 2] = 800.0 + ref.COPY_ADDUCT_DELTAS_POS[-1]
    labels = np.arange(1, n + 1, dtype=np.int64)
    labels[2] = labels[3]
    rng = np.random.default_rng(22)
    spectra = [np.sort(rng.uniform(20.0, 799.0, 9)) for _ in range(n)]
    intensity = [rng.uniform(0.1, 1.0, 9) for _ in range(n)]
    for k, v in ((0, fast.WIDTH + 1), (1, fast.WIDTH + 2), (2, 3), (4, n - 1)):
        spectra[v] = spectra[k].copy()
        intensity[v] = intensity[k].copy()
    # Donor can be a subset without explaining most of the query intensity.
    spectra[4] = np.r_[spectra[4], 799.5]
    intensity[4] = np.r_[intensity[4], 1000.0]
    spectra[6] = np.array([800.01])
    intensity[6] = np.ones(1)
    spectra[7] = np.array([800.0103])
    intensity[7] = np.ones(1)
    off = np.r_[np.int64(0), np.cumsum(list(map(len, spectra)))]
    peaks = (off, np.concatenate(spectra), np.concatenate(intensity).astype(np.float32))
    order = np.argsort(pmz)
    shifts = np.r_[0.0, ref.COPY_ADDUCT_DELTAS_POS, -ref.COPY_ADDUCT_DELTAS_POS]
    bitmap = fast.index(order, *peaks[:2])
    target = np.array([0, 1, 2, 4, 5, 6, fast.WIDTH + 2, n - 1])
    expected = [previous._one(q, order, pmz[order], shifts, pmz, labels, *peaks)[0] for q in target]
    flags, volume, inspected = fast._read(target, order, pmz[order], bitmap, shifts, pmz, labels, *peaks)
    assert np.array_equal(flags, expected)
    assert np.array_equal(flags > 0, [True, True, False, True, False, True, True, True])
    assert np.all(volume >= inspected)
    assert inspected[4] * 2 < volume[4]
