"""The detection-floor pack and draw (`casmi.omni.floors`) against the spectra a floored acquisition records."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from casmi.data.corpus import MAX_PEAKS
from casmi.e2s.kpack import PackedSpectra
from casmi.omni import floors as fl
from casmi.omni.data import UnitStream

CUT = 6  # the pack's peak cut (the trainer's is 128)


class Store:
    """A spectrum store stand-in (what `PackedSpectra.build` reads), optionally recorded under a floor."""

    def __init__(self, mz, it, off, floor=None):
        self.mz, self.it, self.peak_off, self.floor = mz, it, off, floor
        n = len(off) - 1
        self.adduct_id = np.zeros(n, np.int64)
        self.lib_id = self.domain_id = np.zeros(n, np.int64)
        self.ce = np.full(n, 20.0, np.float32)
        self.precursor_mz = np.full(n, 300.0)
        self.adducts = SimpleNamespace(names=["[M+H]+"], charge=np.array([1]), carrier_mass=np.array([1.007276]))

    def peaks(self, s):
        mz, it = self.mz[self.peak_off[s]:self.peak_off[s + 1]], self.it[self.peak_off[s]:self.peak_off[s + 1]]
        if self.floor is not None:
            keep = it >= np.float32(self.floor) * it.max()
            mz, it = mz[keep], it[keep]
        return mz, it


@pytest.fixture
def source(tmp_path):
    """Spectra with few and many peaks (some past the cut, one at the store's 512-peak limit), one not kept, and one
    recorded on a grid (base peak 1, steps of .0005: peaks exactly on the decimal floors, which they keep)."""
    rng = np.random.default_rng(0)
    grid = np.array([1.0, 0.016, 0.01, 0.01, 0.01, 0.01, 0.005, 0.0025, 0.0025, 0.002, 0.0005])
    sizes = [3, 5, 9, 40, MAX_PEAKS, 12, 7, len(grid)]
    mz = np.concatenate([np.sort(rng.uniform(50, 300, n)) for n in sizes])
    it = np.concatenate([rng.lognormal(0, 2.5, n) for n in sizes[:-1]] + [rng.permutation(grid)]).astype(np.float32)
    it[np.cumsum([0, *sizes[:-1]])[3]] = it.max() * 10  # one dominant base peak: most floors thin that spectrum
    off = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    d = tmp_path / "store"
    d.mkdir()
    np.save(d / "peak_off.npy", off)
    np.save(d / "intensity.npy", it)
    ids = np.array([0, 1, 2, 3, 4, 6, 7])
    PackedSpectra.build(Store(mz, it, off), ids, max_peaks=CUT, power=fl.PEAK_POWER).save(tmp_path / "spectra")
    return mz, it, off, ids, d


def test_each_block_is_the_floored_acquisition_packed_with_its_raw_counts(source, tmp_path):
    mz, it, off, ids, store = source
    info = fl.build(tmp_path / "spectra", tmp_path / "floors", store, chunk=4, log=lambda _: None)
    pack = PackedSpectra.load(tmp_path / "floors")
    raw = np.load(tmp_path / "floors/raw_peaks.npy")
    N = len(off) - 1
    assert len(pack.off) - 1 == N * (1 + len(fl.FLOORS)) and info["spectra"] == N
    base = PackedSpectra.load(tmp_path / "spectra")
    for k, f in enumerate((None, *fl.FLOORS)):
        want = base if f is None else PackedSpectra.build(Store(mz, it, off, f), ids, max_peaks=CUT, power=fl.PEAK_POWER)
        for s in ids:
            a, b = pack.off[k * N + s], pack.off[k * N + s + 1]
            np.testing.assert_array_equal(pack.mz[a:b], want.mz[want.off[s]:want.off[s + 1]])
            np.testing.assert_allclose(pack.w[a:b], want.w[want.off[s]:want.off[s + 1]], rtol=1e-6)
            n = len(Store(mz, it, off, f).peaks(s)[0])
            clipped = off[s + 1] - off[s] == MAX_PEAKS
            assert raw[k * N + s] == (MAX_PEAKS + 1 if clipped and n == MAX_PEAKS else n), (k, s)
        assert (np.asarray(pack.kept[k * N:(k + 1) * N]) == np.asarray(base.kept)).all()
    assert info["thinned_share"][f"{fl.FLOORS[-1]:.4g}"] > 0


def test_the_draw_is_a_function_of_seed_step_and_spectrum_at_the_mixture():
    d = fl.FloorDraw(n=1000, floors=7, none=0.5, seed=3)
    spec = np.arange(1000)
    k = d.blocks(spec, 11)
    assert (d.blocks(spec, 11) == k).all() and not (d.blocks(spec, 12) == k).all()
    assert (fl.FloorDraw(1000, 7, 0.5, 4).blocks(spec, 11) != k).any()
    big = fl.FloorDraw(n=10**6, floors=7).blocks(np.arange(10**6), 0)
    share = np.bincount(big, minlength=8) / len(big)
    assert abs(share[0] - 0.5) < 0.005 and np.allclose(share[1:], 0.5 / 7, atol=0.003)
    ids = d(np.array([5, 5, 9]), 11)
    assert ids[0] == ids[1] and ids[0] % 1000 == 5 and ids[2] % 1000 == 9


def test_a_steps_batches_read_each_spectrum_through_one_block():
    d = fl.FloorDraw(n=100, floors=7, seed=1)
    nll = (np.array([0, 1]), np.array([0, 2, 3]), np.array([4, 7, 4]))
    us = UnitStream(np.array([0]), np.array([0, 1]), np.array([0]), np.array([0]), np.array([False]),
                    np.array([0, 2]), np.array([7, 4]), np.array([0, 1]), np.array([0]))
    out_nll, out_us = d.batches((nll, us), 5)
    want = d(np.array([4, 7]), 5)
    assert out_nll[2].tolist() == [want[0], want[1], want[0]] and out_us.spec.tolist() == [want[1], want[0]]
    assert out_nll[:2] == nll[:2]
