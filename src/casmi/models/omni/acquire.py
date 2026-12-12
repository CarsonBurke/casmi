from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit

from casmi.models.omni.contracts import PEAK_POWER

GRID = 10.0 ** np.linspace(-6.0, 0.0, 25)
CHUNK = 1 << 15


def _segments(off: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, n = off[ids], off[ids + 1] - off[ids]
    assert (n > 0).all(), "a kept spectrum without peaks"
    start = np.r_[0, np.cumsum(n)[:-1]]
    return np.repeat(a - start, n) + np.arange(int(n.sum())), start, n


def build(spectra: Path, out: Path, store: Path | None = None, chunk: int = CHUNK, log=print) -> dict:
    from casmi.models.e2s.kpack import PackedSpectra
    from casmi.core.spectra import CORPUS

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


TRAIN_FLOOR = {0.05: -4.99, 0.1: -4.65, 0.25: -3.93, 0.5: -2.78, 0.75: -2.0, 0.9: -1.4, 0.95: -0.97}
FLOOR_X = np.linspace(-7.0, 0.0, 281)
NO_FLOOR, NO_CAP = 1e-300, 1 << 30


def _cdf(q: dict, x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    p = np.array(sorted(float(k) for k in q))
    v = np.array([float(q[k]) for k in sorted(q, key=float)])
    return np.interp(x, np.r_[lo, v, hi], np.r_[0.0, p, 1.0])


def _quantiles(x: np.ndarray, q: dict) -> dict:
    return {float(k): float(v) for k, v in zip(q, np.quantile(x, [float(k) for k in q]), strict=True)}


@dataclass(frozen=True, eq=False)
class Prior:
    floor_cdf: np.ndarray = field(default_factory=lambda: np.ones(len(FLOOR_X)))
    cap_sf: np.ndarray = field(default_factory=lambda: np.ones(1))
    broad: float = 0.25
    floor_range: tuple[float, float] = (1e-4, 5e-2)
    cap_range: tuple[float, float] = (16.0, 256.0)
    width_max: float = 0.5
    scatter_max: float = 0.3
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
        u = np.linspace(0.0005, 0.9995, 1999)
        y, c = _floors(self.floor_cdf, u), _caps(self.cap_sf, u)
        y, c = np.log10(y[y > NO_FLOOR]), c[c < NO_CAP]
        q = (0.1, 0.5, 0.9)
        return {"broad": self.broad, "no_floor": float(self.floor_cdf[0]), "no_cap": float(self.cap_sf[-1]),
                "log10_floor_q": np.round(np.quantile(y, q), 3).tolist() if len(y) else [],
                "cap_q": np.quantile(c, q).astype(int).tolist() if len(c) else [], "width_max": self.width_max,
                "scatter_max": self.scatter_max}

    def draw(self, spec: np.ndarray, step: int) -> dict[str, np.ndarray]:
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
    i = np.searchsorted(cdf, u, side="left")
    return np.where(u < cdf[0], NO_FLOOR, 10.0 ** FLOOR_X[np.minimum(i, len(FLOOR_X) - 1)])


def _caps(sf: np.ndarray, u: np.ndarray) -> np.ndarray:
    n = np.searchsorted(-sf, -u, side="right")
    return np.where(n >= len(sf), NO_CAP, n).astype(np.int64)


def _count_above(curve: np.ndarray, y: np.ndarray) -> np.ndarray:
    g = np.clip((np.log10(y) - np.log10(GRID[0])) / (np.log10(GRID[1]) - np.log10(GRID[0])), 0, len(GRID) - 1)
    a = np.floor(g).astype(np.int64)
    b = np.minimum(a + 1, len(GRID) - 1)
    r = np.arange(len(curve))
    return curve[r, a] + (g - a) * (curve[r, b] - curve[r, a])


def _mix(x: np.ndarray) -> np.ndarray:
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _key(seed: int, step: int, spec: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        k = _mix(np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(step))
        return _mix(np.asarray(spec, np.uint64) ^ k)


def _uniform(key: np.ndarray, j: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        return (_mix(key + np.uint64(j + 1) * np.uint64(0xD1B54A32D192ED03)) >> np.uint64(11)).astype(np.float64) * 2.0**-53


@njit(cache=True, nogil=True, inline="always")
def _u(key, j):
    x = key + np.uint64(j + 1) * np.uint64(0xD1B54A32D192ED03)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return np.float64(x >> np.uint64(11)) * 2.0**-53


@njit(cache=True, nogil=True, inline="always")
def _detect(x, lt, width):
    if width == 0:
        return 1.0 if x >= lt else 0.0
    return 1.0 / (1.0 + math.exp(-(x - lt) / width))


@njit(cache=True, nogil=True)
def _apply(p_mz, p_w, s_peaks, raw, ns, curve, grid, t, width, k, scatter, key, power, max_peaks):
    inv = 1.0 / power
    lg = np.log10(grid)
    src, dst = 0, 0
    for s in range(ns):
        n = s_peaks[s]
        if n == 0:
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
            if scatter[s] > 0:
                u1 = max(_u(key[s], 16 + 2 * j), 1e-300)
                z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * _u(key[s], 17 + 2 * j))
            rel[j] = rel0[j] * math.exp(scatter[s] * z)
        top = 0
        for j in range(n):
            if rel[j] > rel[top]:
                top = j
        m = rel[top]
        keep = np.zeros(n, np.bool_)
        for j in range(n):
            rel[j] /= m
            keep[j] = j == top or _u(key[s], 1000 + j) < _detect(math.log10(rel[j]), lt, wd)
        detected = keep.sum()
        kept = min(detected, k[s])
        if kept < detected:
            idx = np.flatnonzero(keep)
            order = np.argsort(-rel[idx], kind="mergesort")
            keep[:] = False
            for i in range(kept):
                keep[idx[order[i]]] = True
        if kept == n and scatter[s] == 0:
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
            whole = detected
            if r0 > n:
                tail = np.empty(len(grid))
                for g in range(len(grid)):
                    above = 0
                    for j in range(n):
                        if rel0[j] >= grid[g]:
                            above += 1
                    tail[g] = max(np.float64(curve[s, g]) - above, 0.0)
                expected = tail[len(grid) - 1] * _detect(-math.log10(m), lt, wd)
                under = max(np.float64(r0) - np.float64(curve[s, 0]), 0.0) if r0 <= max_peaks else 0.0
                expected += under * _detect(lg[0] - 0.125 - math.log10(m), lt, wd)
                for g in range(len(grid) - 1, 0, -1):
                    c = tail[g - 1] - tail[g]
                    if c > 0:
                        expected += c * _detect(0.5 * (lg[g - 1] + lg[g]) - math.log10(m), lt, wd)
                left = int(expected + _u(key[s], 999))
                if r0 == max_peaks + 1 and detected == n and left >= tail[0] + under:
                    whole = max_peaks + 1
                else:
                    whole = detected + left
            raw[s] = whole if whole == max_peaks + 1 and k[s] >= max_peaks else min(whole, k[s])
        s_peaks[s] = kept
        src += n
    p_mz[dst:src] = 0
    p_w[dst:src] = 0


@dataclass(frozen=True)
class Acquire:
    prior: Prior
    curve: np.ndarray

    @classmethod
    def load(cls, curves: Path, source: Path, target: str | None = None, **kw) -> Acquire:
        from casmi.models.e2s.kpack import PackedSpectra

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
        from casmi.core.data.corpus import MAX_PEAKS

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
