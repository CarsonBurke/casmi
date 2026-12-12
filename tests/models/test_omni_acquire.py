"""The acquisition augmentation (`casmi.omni.acquire`): its slot kernel against the rules it stands for (a detection
floor, an export's cap: `DegradedSpectra`'s), its raw counts from the count curves, and its prior's draws."""

import numpy as np
import pytest

from casmi.data.corpus import MAX_PEAKS
from casmi.omni.acquire import FLOOR_X, GRID, Acquire, Prior, _apply
from casmi.omni.contracts import PEAK_POWER

CUT = 128


def source(rng, n):
    """A source spectrum's m/z (sorted) and intensities (base peak 1, distinct, log-uniform over 5 decades)."""
    mz = np.sort(rng.uniform(40, 600, n))
    it = 10.0 ** rng.uniform(-5, 0, n)
    it[rng.integers(n)] = 1.0
    return mz, it


def curve_of(it):
    """`build`'s count curve of one source spectrum."""
    x = it.astype(np.float32)
    return np.array([(x >= np.float32(f) * x.max()).sum() for f in GRID], np.uint16)


def pack(spectra):
    """Slots of the source spectra as the pack holds them (each one's `CUT` strongest, in m/z order; w normalised),
    their raw counts (`store_peak_counts`' rule) and count curves."""
    mz, w, n, raw, curve = [], [], [], [], []
    for m, it in spectra:
        keep = np.sort(np.argsort(-it, kind="stable")[:CUT])
        x = it[keep] ** PEAK_POWER
        mz.append(m[keep]), w.append((x / x.sum()).astype(np.float32)), n.append(len(keep))
        raw.append(MAX_PEAKS + 1 if len(it) == MAX_PEAKS else len(it))
        curve.append(curve_of(it))
    pad = 7  # entries past the slots: the buffer's padding
    return {"p_mz": np.r_[np.concatenate(mz), np.zeros(pad)], "p_w": np.r_[np.concatenate(w), np.zeros(pad, np.float32)],
            "s_peaks": np.array(n, np.int32), "s_raw_peaks": np.array(raw, np.int32)}, np.stack(curve)


def run(v, curve, t, width=0.0, k=10**6, scatter=0.0, key=None, raw=True):
    ns = len(v["s_peaks"])

    def full(x, dt):
        return np.broadcast_to(np.asarray(x, dt), (ns,)).copy()

    key = np.arange(ns, dtype=np.uint64) * np.uint64(7919) if key is None else key
    _apply(v["p_mz"], v["p_w"], v["s_peaks"], v["s_raw_peaks"] if raw else None, ns, curve, GRID, full(t, np.float64),
           full(width, np.float64), full(k, np.int64), full(scatter, np.float64), key, PEAK_POWER, MAX_PEAKS)


def slots(v):
    off = np.r_[0, np.cumsum(v["s_peaks"])]
    return [(v["p_mz"][a:b], v["p_w"][a:b]) for a, b in zip(off[:-1], off[1:], strict=True)], off[-1]


def degraded(m, it, floor=None, cap=None):
    """`DegradedSpectra.peaks` on the pack's peaks, as weights."""
    keep = np.sort(np.argsort(-it, kind="stable")[:CUT])
    m, it = m[keep], it[keep]
    ok = np.ones(len(it), bool) if floor is None else it >= floor * it.max()
    if cap is not None and ok.sum() > cap:
        idx = np.flatnonzero(ok)
        ok[:] = False
        ok[idx[np.argsort(-it[idx], kind="stable")[:cap]]] = True
    x = it[ok] ** PEAK_POWER
    return m[ok], x / x.sum()


def test_a_hard_floor_or_a_cap_is_degraded_spectra_on_the_packs_peaks_with_its_raw_counts():
    rng = np.random.default_rng(0)
    spectra = [source(rng, n) for n in (5, 40, 128, 300, MAX_PEAKS)]
    for floor, cap in ((10**-2.3, None), (None, 17), (10**-1.7, 9)):
        v, curve = pack(spectra)
        run(v, curve, t=floor or 1e-300, k=cap or 10**6)
        got, total = slots(v)
        for (m, it), (gm, gw) in zip(spectra, got, strict=True):
            wm, ww = degraded(m, it, floor, cap)
            np.testing.assert_array_equal(gm, wm)
            np.testing.assert_allclose(gw, ww, rtol=1e-5)
        assert not v["p_mz"][total:].any() and not v["p_w"][total:].any()
        for (_, it), r, n in zip(spectra, v["s_raw_peaks"], v["s_peaks"], strict=True):
            # The whole recording's count: the cap's when it bites, else the floor's on the source (the floor is no
            # grid point here, so a tail bin across it counts at its centre: within that bin's peaks).
            whole = (it >= floor).sum() if floor else len(it)
            if cap is not None and whole > cap:
                assert r == n == cap
            elif len(it) <= CUT:
                assert r == n == whole
            else:
                g = np.searchsorted(GRID, floor or 0)
                lo, hi = (it >= GRID[g]).sum(), (it >= GRID[max(g - 1, 0)]).sum()
                assert lo <= r <= hi and r > n


def test_a_floor_on_the_grid_counts_the_tail_exactly_and_a_store_limit_survives_only_a_lossless_variant():
    rng = np.random.default_rng(1)
    spectra = [source(rng, 300), source(rng, MAX_PEAKS)]
    for g in (8, 12, 16):
        v, curve = pack(spectra)
        run(v, curve, t=GRID[g])
        for (_, it), r in zip(spectra, v["s_raw_peaks"], strict=True):
            assert r == (it.astype(np.float32) >= np.float32(GRID[g])).sum()
    v, curve = pack(spectra)
    run(v, curve, t=1e-300)  # nothing lost
    assert v["s_raw_peaks"].tolist() == [300, MAX_PEAKS + 1]
    v, curve = pack(spectra)
    run(v, curve, t=1e-300, k=200)  # an export cap below the limit: exact
    assert v["s_raw_peaks"].tolist() == [200, 200] and v["s_peaks"].tolist() == [CUT, CUT]


def test_a_variant_that_loses_nothing_unscattered_leaves_the_buffer_byte_for_byte():
    rng = np.random.default_rng(2)
    v, curve = pack([source(rng, n) for n in (3, 60, 128, 200)])
    before = {k: x.copy() for k, x in v.items()}
    run(v, curve, t=1e-300)
    for k in v:
        assert v[k].tobytes() == before[k].tobytes(), k
    run(v, curve, t=1e-300, raw=False)
    assert v["p_w"].tobytes() == before["p_w"].tobytes()


def test_scatter_and_soft_detection_keep_the_base_peak_and_draw_from_the_key():
    rng = np.random.default_rng(3)
    spectra = [source(rng, 120) for _ in range(4)]
    a, curve = pack(spectra)
    b, _ = pack(spectra)
    c, _ = pack(spectra)
    run(a, curve, t=1e-2, width=0.3, scatter=0.3)
    run(b, curve, t=1e-2, width=0.3, scatter=0.3)
    run(c, curve, t=1e-2, width=0.3, scatter=0.3, key=np.arange(4, dtype=np.uint64) + np.uint64(99))
    assert all(a[k].tobytes() == b[k].tobytes() for k in a)  # a function of the key alone
    assert a["p_w"].tobytes() != c["p_w"].tobytes()
    got, _ = slots(a)
    for (gm, gw) in got:
        assert np.isclose(gw.sum(), 1, atol=1e-5) and (gw > 0).all() and (np.diff(gm) > 0).all()
    # Detection at the threshold is a coin: over many draws of one spectrum about half its peaks near t stay.
    m = np.sort(rng.uniform(40, 600, CUT))
    it = np.full(CUT, 10**-2.0)
    it[0] = 1.0
    v, curve = pack([(m, it)] * 400)
    run(v, curve, t=1e-2, width=0.2)
    assert abs((v["s_peaks"] - 1).mean() / (CUT - 1) - 0.5) < 0.01


def synthetic(n=40_000, seed=5):
    """Training spectra by their own floor x (log10 r_min, uniform over [-5, -1]) and peak count c (log-uniform over
    [4, 512]), peaks log-uniform in intensity between x and the base peak: their count curves."""
    rng = np.random.default_rng(seed)
    x, c = rng.uniform(-5, -1, n), np.round(10 ** rng.uniform(np.log10(4), np.log10(512), n))
    lg = np.log10(GRID)[None]
    curve = np.where(lg <= x[:, None], c[:, None], np.round(c[:, None] * -lg / -x[:, None]))
    return x, c, curve.astype(np.uint16)


def quantiles(v):
    return {p: float(np.quantile(v, p)) for p in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)}


def test_a_target_that_is_training_draws_neither_a_floor_nor_a_cap():
    x, c, curve = synthetic()
    p = Prior.matched({"log10_rmin": quantiles(x), "peaks": quantiles(c)}, curve, np.arange(len(x)), train=quantiles(x))
    assert p.floor_cdf[0] == 1 and p.cap_sf[-1] > 0.99
    assert Prior().floor_cdf[0] == 1 and Prior().cap_sf[-1] == 1  # the default: training matched to itself


def test_a_floored_target_is_matched_by_the_maximum_of_each_spectrums_floor_and_the_drawn_one():
    x, c, curve = synthetic()
    target = {"log10_rmin": quantiles(x + 0.5), "peaks": quantiles(c)}
    p = Prior.matched(target, curve, np.arange(len(x)), train=quantiles(x), broad=0.0)
    d = p.draw(np.arange(len(x)), 1)
    got = np.maximum(x, np.log10(d["t"]))
    # Past training's own floors (x <= -1) the target's quantiles are interpolated to 0: coarser there.
    for q, tol in ((0.1, 0.03), (0.25, 0.03), (0.5, 0.03), (0.75, 0.03), (0.9, 0.15)):
        assert abs(np.quantile(got, q) - np.quantile(x + 0.5, q)) < tol


def test_a_sparser_target_is_matched_by_a_cap_after_the_drawn_floors():
    x, c, curve = synthetic()
    target = {"log10_rmin": quantiles(x), "peaks": quantiles(np.maximum(c // 2, 1))}
    p = Prior.matched(target, curve, np.arange(len(x)), train=quantiles(x), broad=0.0)
    assert p.floor_cdf[0] == 1 and p.cap_sf[-1] < 0.6
    got = np.minimum(c, p.draw(np.arange(len(x)), 1)["k"])
    for q in (0.25, 0.5, 0.75, 0.9):
        want = np.quantile(np.maximum(c // 2, 1), q)
        assert abs(np.quantile(got, q) - want) <= 0.08 * want + 1


def test_the_prior_draws_one_variant_per_spectrum_and_step_and_its_broad_part_in_range():
    x, c, curve = synthetic()
    p = Prior.matched({"log10_rmin": quantiles(x + 0.5), "peaks": quantiles(c)}, curve, np.arange(len(x)),
                      train=quantiles(x), broad=0.3)
    spec = np.arange(200_000)
    d = p.draw(spec, 5)
    again = p.draw(spec[::-1], 5)
    assert np.array_equal(again["t"][::-1], d["t"]) and np.array_equal(again["key"][::-1], d["key"])
    assert not np.array_equal(p.draw(spec, 6)["t"], d["t"])
    broad = Prior(broad=1.0).draw(spec, 5)
    assert np.log10(broad["t"]).min() >= -4 and np.log10(broad["t"]).max() <= np.log10(5e-2)
    assert broad["k"].min() >= 16 and broad["k"].max() <= 256
    assert (Prior(broad=0.0).draw(spec, 5)["t"] == 1e-300).all()
    with pytest.raises(ValueError, match="broad"):
        Prior(broad=1.5)
    with pytest.raises(ValueError, match="floor_cdf"):
        Prior(floor_cdf=np.zeros(len(FLOOR_X)))


def test_acquire_reads_a_spectrum_in_two_slots_alike():
    rng = np.random.default_rng(4)
    s = source(rng, 300)
    v, curve = pack([s, source(rng, 50), s])
    curves = np.zeros((10, len(GRID)), np.uint16)  # per spectrum id: the slots read spectra 4, 9, 4
    curves[4], curves[9] = curve[0], curve[1]
    acq = Acquire(Prior(broad=1.0), curves)
    acq(v, np.array([4, 9, 4]), step=3, has_raw=True)
    (a, _, c), _ = slots(v)
    assert np.array_equal(a[0], c[0]) and np.array_equal(a[1], c[1])
    assert v["s_raw_peaks"][0] == v["s_raw_peaks"][2]
    with pytest.raises(ValueError, match="step"):
        acq(v, np.array([4, 9, 4]), step=-1, has_raw=True)


def test_source_peaks_under_the_curves_grid_still_count_and_an_empty_slot_is_left_alone():
    rng = np.random.default_rng(6)
    m, it = source(rng, 128)
    m = np.r_[m, rng.uniform(40, 600, 50)]
    it = np.r_[it, np.full(50, 1e-7)]  # under GRID[0]: in the raw count, not in the curve
    v, curve = pack([(m, it)])
    run(v, curve, t=1e-300, scatter=0.3)  # every peak detected, scattered
    assert v["s_raw_peaks"].tolist() == [178] and v["s_peaks"].tolist() == [CUT]
    rng = np.random.default_rng(7)
    a, b = source(rng, 30), source(rng, 20)
    v, curve = pack([a, b])
    w, _ = pack([a, b])
    n0 = int(v["s_peaks"][0])
    # An empty slot between them: the kernel steps over it.
    for k in ("p_mz", "p_w"):
        v[k] = np.r_[v[k][:n0], v[k][n0:]]
    v["s_peaks"] = np.array([n0, 0, v["s_peaks"][1]], np.int32)
    v["s_raw_peaks"] = np.array([v["s_raw_peaks"][0], 0, v["s_raw_peaks"][1]], np.int32)
    run(v, np.stack([curve[0], curve[0], curve[1]]), t=10**-2.5, key=np.array([0, 5, 7919], np.uint64))
    run(w, curve, t=10**-2.5, key=np.array([0, 7919], np.uint64))
    assert v["s_peaks"][1] == 0 and v["s_raw_peaks"][1] == 0
    assert v["p_w"].tobytes() == w["p_w"].tobytes() and v["s_peaks"][[0, 2]].tolist() == w["s_peaks"].tolist()


def test_a_shape_with_peak_features_is_refused():
    acq = Acquire(Prior(), np.zeros((1, len(GRID)), np.uint16))
    with pytest.raises(ValueError, match="features"):
        acq({"p_feat": np.zeros(1)}, np.zeros(1, np.int64), step=0, has_raw=False)
