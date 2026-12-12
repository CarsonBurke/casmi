"""Acquisition augmentation: each training spectrum read, per step, as another acquisition might have recorded it.

What an acquisition does to a spectrum, in its order: intensities scatter (shot noise, ion statistics), a peak is
detected with a probability rising with its intensity (soft near a threshold t, hard as the width goes to 0, which
is a detection floor), and an export keeps at most its k strongest. A variant applies all three to the pack's peaks
(its strongest 128, in m/z order), then normalises the weights again (intensity ** PEAK_POWER, summing to 1).

Detection is already explicit in the model (kinetics emission): its floor is the weakest kept peak's weight plus a
learned shift per (domain, cut) (`forward.kinetics`, `_row_logits`), and a predicted ion below it is censored, not
charged as absent (`_detected`). A variant raises that floor with its peaks, so the model reads the acquisition it
is given; augmentation teaches the rest of the network (the peak gate, Q) the pairs a single acquisition cannot:
the same structure under another detection process.

Prior (`Prior`). Per spectrum and step: a threshold t, a width (decades, 0 a hard floor), a cap k and an intensity
scatter s. A variant's floor is the larger of the spectrum's own and t, and its count the smaller of its own and k,
so t and k are drawn to match: the variants' weakest peaks and peak counts are distributed as a target set records
its own (`Prior.matched`, from the target's quantiles: hidden-test or rehearsal statistics) where a removal can get
there, and as recorded where it cannot (a denser, lower-floor target than training: no floor or cap at all). A target
that is training itself draws neither. With probability `broad` they are drawn log-uniformly over wide ranges
instead (coverage of acquisitions neither set shows). The share of spectra read as recorded follows from the prior
against each spectrum (kgroups at broad .25, any of training, W1 or Enveda-S1 as target: .73-.75 keep their peak
set, mean peaks 67 -> 54.5; data/tmp/omniscale_20261120/acq_emergent.log).

Raw counts. The cut flag (raw > kept peaks) and Q's raw count follow the variant. A spectrum the pack cut has source
peaks past its 128, all weaker than its kept ones: its count curve (`build`: per spectrum, the source store's peaks
at or above each of `GRID`'s relative intensities, `DegradedSpectra`'s float32 compare) gives how many of them the
variant's detection keeps (in expectation, rounded at random). A cap that bites is the whole recording (exact,
not cut: `DegradedSpectra`'s rule); a store holding a spectrum at its 512-peak limit whose variant loses none of its
peaks stays 513.

Every candidate of a list reads the same variant of a spectrum (the draw is a function of seed, step and spectrum),
and a variant only removes peaks, so the base plan's capacities bound every batch. Not drawn: added noise peaks and
m/z scatter, which add or move peaks and so edges the plan never counted.

  python -m casmi.omni.acquire --spectra data/e2s/kgroups/spectra --out data/e2s/acq/kgroups     (CPU, chunked)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit

from casmi.omni.contracts import PEAK_POWER

GRID = 10.0 ** np.linspace(-6.0, 0.0, 25)  # the count curve's relative intensities, 4 a decade
CHUNK = 1 << 15  # spectra a chunk of the build: its peaks are what memory holds


def _segments(off: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Entries of spectra `ids` (each non-empty) in a CSR column with offsets `off`: their indices, each spectrum's
    start within them and its length."""
    a, n = off[ids], off[ids + 1] - off[ids]
    assert (n > 0).all(), "a kept spectrum without peaks"
    start = np.r_[0, np.cumsum(n)[:-1]]
    return np.repeat(a - start, n) + np.arange(int(n.sum())), start, n


def build(spectra: Path, out: Path, store: Path | None = None, chunk: int = CHUNK, log=print) -> dict:
    """The count curves of the pack at `spectra` (kept spectra; zeros elsewhere), from the `SpectrumStore` at `store`
    (default the corpus's; rows aligned), into `out` (curve.npy, acquire.json), which must not exist."""
    from casmi.e2s.kpack import PackedSpectra
    from casmi.spectra import CORPUS

    t0 = time.monotonic()
    store = CORPUS / "spectra_store" if store is None else store
    if out.exists():
        raise FileExistsError(f"{out}: count curves are written once")
    src = PackedSpectra.load(spectra)
    ids = np.flatnonzero(np.asarray(src.kept))
    off = np.load(store / "peak_off.npy", mmap_mode="r")
    assert len(off) == len(src.off), f"{spectra}: {len(src.off) - 1} spectra against {store}'s {len(off) - 1}"
    it = np.load(store / "intensity.npy", mmap_mode="r")
    curve = np.zeros((len(off) - 1, len(GRID)), np.uint16)
    for c in range(0, len(ids), chunk):
        s = ids[c:c + chunk]
        idx, start, n = _segments(off, s)
        x = np.asarray(it[idx], np.float32)
        top = np.repeat(np.maximum.reduceat(x, start), n)
        for g, f in enumerate(GRID):
            curve[s, g] = np.add.reduceat(x >= np.float32(f) * top, start)
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True)
    np.save(tmp / "curve.npy", curve)
    info = {"source": str(spectra.resolve()), "store": str(store.resolve()), "spectra": len(off) - 1,
            "kept": len(ids), "grid": GRID.tolist(), "seconds": time.monotonic() - t0}
    (tmp / "acquire.json").write_text(json.dumps(info, indent=1) + "\n")
    tmp.rename(out)
    log(json.dumps(info))
    return info


# What the training spectra themselves show (data/tmp/omniscale_20261120/acq_stats.json, kgroups' 1.90M kept
# spectra): quantiles of log10 (weakest peak / base peak) in the store, against which a target's are matched.
TRAIN_FLOOR = {0.05: -4.99, 0.1: -4.65, 0.25: -3.93, 0.5: -2.78, 0.75: -2.0, 0.9: -1.4, 0.95: -0.97}
FLOOR_X = np.linspace(-7.0, 0.0, 281)  # log10 relative intensities the floor's CDF is held on
NO_FLOOR, NO_CAP = 1e-300, 1 << 30


def _cdf(q: dict, x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The CDF at `x` of a distribution given by quantiles `q` (probability -> value), piecewise linear between
    them and out to probability 0 at `lo` and 1 at `hi`."""
    p = np.array(sorted(float(k) for k in q))
    v = np.array([float(q[k]) for k in sorted(q, key=float)])
    return np.interp(x, np.r_[lo, v, hi], np.r_[0.0, p, 1.0])


def _quantiles(x: np.ndarray, q: dict) -> dict:
    return {float(k): float(v) for k, v in zip(q, np.quantile(x, [float(k) for k in q]), strict=True)}


@dataclass(frozen=True, eq=False)
class Prior:
    """The acquisition prior (module docstring). The matched part: a drawn floor y with CDF `floor_cdf` on
    `FLOOR_X` (mass below its first point: no floor), a cap with survival `cap_sf` (P(cap >= k) for k = 1, 2, ...;
    past its end: no cap). The default matches training to itself: no floor, no cap. `broad`: the share drawn
    log-uniformly over `floor_range` and `cap_range` instead."""

    floor_cdf: np.ndarray = field(default_factory=lambda: np.ones(len(FLOOR_X)))
    cap_sf: np.ndarray = field(default_factory=lambda: np.ones(1))
    broad: float = 0.25
    floor_range: tuple[float, float] = (1e-4, 5e-2)
    cap_range: tuple[float, float] = (16.0, 256.0)
    width_max: float = 0.5  # decades: the detection probability's rise, uniform from 0 (a hard floor)
    scatter_max: float = 0.3  # the intensities' log-normal scatter, uniform from 0
    seed: int = 0

    def __post_init__(self):
        if not 0 <= self.broad <= 1:
            raise ValueError(f"broad {self.broad}: a share in [0, 1]")
        f, c = np.asarray(self.floor_cdf), np.asarray(self.cap_sf)
        if f.shape != FLOOR_X.shape or (np.diff(f) < 0).any() or f[-1] != 1 or f[0] < 0:
            raise ValueError("floor_cdf: a CDF on FLOOR_X, ending at 1")
        if (np.diff(c) > 0).any() or c[0] != 1 or c[-1] < 0:
            raise ValueError("cap_sf: a survival function from P(cap >= 1) = 1")

    @classmethod
    def matched(cls, target: dict, curve: np.ndarray, kept: np.ndarray, train: dict | None = None,
                sample: int | None = None, **kw) -> Prior:
        """The prior whose matched part reads training spectra as the target set records its own: `target`'s
        quantiles of log10 (weakest peak / base peak) ("log10_rmin") and of peak counts ("peaks"), `acq_stats.py`'s
        per-set record. A variant's floor is the larger of a spectrum's own and the drawn y, so the CDF of y is the
        target's over training's (`train`, default `TRAIN_FLOOR`; the CDF of a maximum of independent draws is the
        product), made a CDF from the right (where the target's floors are lower than training's no floor can
        reach them: the variant stays as recorded). The cap likewise: its survival is the target's peak counts'
        over training's after the drawn floors (simulated through the count curves `curve` of the `kept` spectra; both read through their quantiles at the target's probabilities, so a target that is
        training draws no cap; `sample` of them, default all), made a survival function from the left."""
        train = TRAIN_FLOOR if train is None else train
        lo = min(min(target["log10_rmin"].values()), min(train.values())) - 1.0
        f_trn = _cdf(train, FLOOR_X, lo, 0.0)
        ratio = np.where(f_trn > 0, _cdf(target["log10_rmin"], FLOOR_X, lo, 0.0) / np.maximum(f_trn, 1e-300), 1.0)
        floor_cdf = np.minimum.accumulate(np.minimum(ratio, 1.0)[::-1])[::-1]
        floor_cdf[-1] = 1.0
        rng = np.random.default_rng(0)
        ids = kept if sample is None or sample >= len(kept) else np.sort(rng.choice(kept, sample, replace=False))
        y = _floors(floor_cdf, rng.random(len(ids)))
        post = np.concatenate([_count_above(np.asarray(curve[ids[c:c + CHUNK]], np.float64), y[c:c + CHUNK])
                               for c in range(0, len(ids), CHUNK)])
        k = np.arange(1, 514)
        x = np.log10(k - 0.5)
        hi = np.log10(513.5)
        s_tgt = 1.0 - _cdf({p: np.log10(v) for p, v in target["peaks"].items()}, x, 0.0, hi)
        s_post = 1.0 - _cdf(_quantiles(np.log10(np.maximum(post, 1)), target["peaks"]), x, 0.0, hi)
        cap_sf = np.minimum.accumulate(np.minimum(np.where(s_post > 0, s_tgt / np.maximum(s_post, 1e-300), 1.0), 1.0))
        cap_sf[0] = 1.0
        return cls(floor_cdf=floor_cdf, cap_sf=cap_sf, **kw)

    def summary(self) -> dict:
        """The matched part in brief: its no-floor and no-cap shares and the quantiles of the floors and caps it
        does draw."""
        u = np.linspace(0.0005, 0.9995, 1999)
        y, c = _floors(self.floor_cdf, u), _caps(self.cap_sf, u)
        y, c = np.log10(y[y > NO_FLOOR]), c[c < NO_CAP]
        q = (0.1, 0.5, 0.9)
        return {"broad": self.broad, "no_floor": float(self.floor_cdf[0]), "no_cap": float(self.cap_sf[-1]),
                "log10_floor_q": np.round(np.quantile(y, q), 3).tolist() if len(y) else [],
                "cap_q": np.quantile(c, q).astype(int).tolist() if len(c) else [], "width_max": self.width_max,
                "scatter_max": self.scatter_max}

    def draw(self, spec: np.ndarray, step: int) -> dict[str, np.ndarray]:
        """Each spectrum's variant at step `step`: threshold t (relative), width (decades), cap k, scatter s, and
        the key its per-peak draws hash from."""
        spec = np.asarray(spec, np.int64)
        key = _key(self.seed, step, spec)
        u = [_uniform(key, j) for j in range(6)]
        lo, hi = np.log10(self.floor_range)
        t = np.where(u[0] < self.broad, 10.0 ** (lo + (hi - lo) * u[1]), _floors(self.floor_cdf, u[1]))
        clo, chi = np.log10(self.cap_range)
        k = np.where(u[2] < self.broad, np.round(10.0 ** (clo + (chi - clo) * u[3])), _caps(self.cap_sf, u[3]))
        return {"t": t, "width": self.width_max * u[4], "k": np.maximum(k, 1).astype(np.int64),
                "scatter": self.scatter_max * u[5], "key": key}


def _floors(cdf: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF floors (relative intensities) of uniforms `u`; `NO_FLOOR` below the CDF's first point."""
    i = np.searchsorted(cdf, u, side="left")
    return np.where(u < cdf[0], NO_FLOOR, 10.0 ** FLOOR_X[np.minimum(i, len(FLOOR_X) - 1)])


def _caps(sf: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Caps of uniforms `u` from a survival function over k = 1, 2, ...: the largest k with P(cap >= k) >= u;
    `NO_CAP` past its end."""
    n = np.searchsorted(-sf, -u, side="right")  # entries with sf >= u (sf nonincreasing)
    return np.where(n >= len(sf), NO_CAP, n).astype(np.int64)


def _count_above(curve: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per spectrum (its count curve) its source peaks at or above relative intensity `y`, interpolated in log
    intensity between the grid's points (the whole curve's first point below it)."""
    g = np.clip((np.log10(y) - np.log10(GRID[0])) / (np.log10(GRID[1]) - np.log10(GRID[0])), 0, len(GRID) - 1)
    a = np.floor(g).astype(np.int64)
    b = np.minimum(a + 1, len(GRID) - 1)
    r = np.arange(len(curve))
    return curve[r, a] + (g - a) * (curve[r, b] - curve[r, a])


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser, elementwise on uint64."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _key(seed: int, step: int, spec: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        k = _mix(np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(step))
        return _mix(np.asarray(spec, np.uint64) ^ k)


def _uniform(key: np.ndarray, j: int) -> np.ndarray:
    """The j-th uniform in [0, 1) of each key."""
    with np.errstate(over="ignore"):
        return (_mix(key + np.uint64(j + 1) * np.uint64(0xD1B54A32D192ED03)) >> np.uint64(11)).astype(np.float64) * 2.0**-53


@njit(cache=True, nogil=True, inline="always")
def _u(key, j):
    """`_uniform`'s draw for one key (uint64 arithmetic wraps)."""
    x = key + np.uint64(j + 1) * np.uint64(0xD1B54A32D192ED03)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return np.float64(x >> np.uint64(11)) * 2.0**-53


@njit(cache=True, nogil=True, inline="always")
def _detect(x, lt, width):
    """The probability a peak at log10 relative intensity `x` is detected at threshold `lt` (log10) and `width`
    (decades; 0 a hard floor)."""
    if width == 0:
        return 1.0 if x >= lt else 0.0
    return 1.0 / (1.0 + math.exp(-(x - lt) / width))


@njit(cache=True, nogil=True)
def _apply(p_mz, p_w, s_peaks, raw, ns, curve, grid, t, width, k, scatter, key, power, max_peaks):
    """Each of the first `ns` slots' variant, in place: the slots' peaks (concatenated in slot order, `s_peaks`
    each) compacted to the kept ones with their weights normalised again (a slot that keeps all its peaks unscattered
    keeps its weights as they are), `s_peaks` and the raw counts `raw` (None: none shipped) rewritten; entries past
    the new total zeroed. Draws by index (`_u`): 0-5 the spectrum's own (`Prior.draw`), 16 + 2j and 17 + 2j peak j's
    scatter normal, 1000 + j its detection, 999 the tail's rounding."""
    inv = 1.0 / power
    lg = np.log10(grid)
    src, dst = 0, 0
    for s in range(ns):
        n = s_peaks[s]
        if n == 0:  # nothing to read (no kept spectrum is empty)
            continue
        lt, wd = math.log10(t[s]), width[s]
        rel0 = np.empty(n)
        rel = np.empty(n)
        wmax = 0.0
        for j in range(n):
            wmax = max(wmax, np.float64(p_w[src + j]))
        for j in range(n):
            rel0[j] = (np.float64(p_w[src + j]) / wmax) ** inv
            z = 0.0
            if scatter[s] > 0:  # Box-Muller
                u1 = max(_u(key[s], 16 + 2 * j), 1e-300)
                z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * _u(key[s], 17 + 2 * j))
            rel[j] = rel0[j] * math.exp(scatter[s] * z)
        top = 0
        for j in range(n):
            if rel[j] > rel[top]:
                top = j
        m = rel[top]  # the scattered base peak, on the source's scale (its base peak 1)
        keep = np.zeros(n, np.bool_)
        for j in range(n):
            rel[j] /= m
            keep[j] = j == top or _u(key[s], 1000 + j) < _detect(math.log10(rel[j]), lt, wd)
        detected = keep.sum()
        kept = min(detected, k[s])
        if kept < detected:  # the export's k strongest
            idx = np.flatnonzero(keep)
            order = np.argsort(-rel[idx], kind="mergesort")
            keep[:] = False
            for i in range(kept):
                keep[idx[order[i]]] = True
        if kept == n and scatter[s] == 0:  # read as recorded
            for j in range(n):
                p_mz[dst + j] = p_mz[src + j]
                p_w[dst + j] = p_w[src + j]
            dst += n
        else:
            total = 0.0
            for j in range(n):
                if keep[j]:
                    total += rel[j] ** power
            for j in range(n):
                if keep[j]:
                    p_mz[dst] = p_mz[src + j]
                    p_w[dst] = np.float32(rel[j] ** power / total)
                    dst += 1
        if raw is not None:
            r0 = raw[s]
            whole = detected  # the acquisition's detections before the export's cap
            if r0 > n:
                # The source's peaks past the pack's cut, by relative intensity: the curve less the pack's peaks;
                # those of a bin [grid[g-1], grid[g]) at its centre, read on the variant's scale.
                tail = np.empty(len(grid))
                for g in range(len(grid)):
                    above = 0
                    for j in range(n):
                        if rel0[j] >= grid[g]:
                            above += 1
                    tail[g] = max(np.float64(curve[s, g]) - above, 0.0)
                expected = tail[len(grid) - 1] * _detect(-math.log10(m), lt, wd)
                # The source's peaks under the grid's first point (a count the store knows only below its limit):
                # a bin below it.
                under = max(np.float64(r0) - np.float64(curve[s, 0]), 0.0) if r0 <= max_peaks else 0.0
                expected += under * _detect(lg[0] - 0.125 - math.log10(m), lt, wd)
                for g in range(len(grid) - 1, 0, -1):
                    c = tail[g - 1] - tail[g]
                    if c > 0:
                        expected += c * _detect(0.5 * (lg[g - 1] + lg[g]) - math.log10(m), lt, wd)
                left = int(expected + _u(key[s], 999))
                if r0 == max_peaks + 1 and detected == n and left >= tail[0] + under:
                    whole = max_peaks + 1  # nothing lost: the store's limit still cut it
                else:
                    whole = detected + left
            # A cap at or past the store's limit cannot tell more of a spectrum it holds whole (`DegradedSpectra`).
            raw[s] = whole if whole == max_peaks + 1 and k[s] >= max_peaks else min(whole, k[s])
        s_peaks[s] = kept
        src += n
    p_mz[dst:src] = 0
    p_w[dst:src] = 0


@dataclass(frozen=True)
class Acquire:
    """The augmentation a training collator applies (`omni.data.OmniCollator`): the prior and the count curves of
    the pack it reads."""

    prior: Prior
    curve: np.ndarray  # (spectra, len(GRID)) uint16

    @classmethod
    def load(cls, curves: Path, source: Path, target: str | None = None, **kw) -> Acquire:
        """The count curves at `curves`, asserted built from the spectra pack at `source`, and the prior matched to
        the target set `target` (FILE[:SET]: a JSON of its quantiles, or of such records by set, `Prior.matched`;
        None: training's own) with `kw`."""
        from casmi.e2s.kpack import PackedSpectra

        info = json.loads((curves / "acquire.json").read_text())
        assert Path(info["source"]) == source.resolve(), f"{curves} holds the curves of {info['source']}"
        assert np.allclose(info["grid"], GRID), f"{curves}: another grid"
        curve = np.load(curves / "curve.npy", mmap_mode="r")
        if target is None:
            return cls(Prior(**kw), curve)
        kept = np.flatnonzero(np.asarray(PackedSpectra.load(source).kept))
        file, _, key = str(target).partition(":")
        record = json.loads(Path(file).read_text())
        return cls(Prior.matched(record[key] if key else record, curve, kept, **kw), curve)

    def __call__(self, v: dict, slot_spec: np.ndarray, step: int, has_raw: bool) -> None:
        """Step `step`'s variants of a collated buffer's spectrum slots (`write_slots`' layout), in place."""
        from casmi.data.corpus import MAX_PEAKS

        if step < 0:
            raise ValueError("an augmented batch is drawn for its step")
        if "p_feat" in v:
            raise ValueError("per-peak features would not follow the compacted peaks")
        ns = len(slot_spec)
        d = self.prior.draw(slot_spec, step)
        _apply(v["p_mz"], v["p_w"], v["s_peaks"], v["s_raw_peaks"] if has_raw else None, ns,
               np.ascontiguousarray(self.curve[slot_spec]), GRID, d["t"], d["width"], d["k"], d["scatter"],
               d["key"], PEAK_POWER, MAX_PEAKS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--store", type=Path)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    args = ap.parse_args()
    build(args.spectra, args.out, args.store, args.chunk)


if __name__ == "__main__":
    main()
